# Copyright 2024 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""OmegaConf / Hydra 配置工具：把 YAML 树转成 dataclass，并在训练启动前做一致性校验。

================================================================================
【教师导读 · 调用时机】
================================================================================
- ``omega_conf_to_dataclass``：把 ``DictConfig`` 合并进结构化 dataclass 默认值，或走 ``_target_`` + ``instantiate``。
- ``validate_config``：在 ``main_ppo.TaskRunner.run`` 里 **已登记 Worker、已 resolve 配置之后**、
  **copy_to_local / 建 Dataset 之前** 调用；失败则快速断言退出，避免浪费下载与起 Ray。

【与 trainer 配置的关系】字段路径如 ``actor_rollout_ref.actor``、``data.train_batch_size`` 与
``verl/trainer/config/ppo_trainer.yaml`` 一一对应；改 YAML 后若断言失败，应优先对照本函数里的检查逻辑。
================================================================================
"""

from dataclasses import is_dataclass
from typing import Any, Optional

from omegaconf import DictConfig, ListConfig, OmegaConf

__all__ = ["omega_conf_to_dataclass", "validate_config"]


def omega_conf_to_dataclass(config: DictConfig | dict, dataclass_type: Optional[type[Any]] = None) -> Any:
    """
    将 ``DictConfig`` / ``dict`` 转为 **dataclass 实例**，或 Hydra **任意可实例化对象**。

    【分支 A：``dataclass_type is None``】
    要求 ``config`` 含 ``_target_``（类路径），用 ``hydra.utils.instantiate(..., _convert_="partial")``。
    用于 algorithm 插件、reward 实现等「YAML 里写类名」的场景。

    【分支 B：提供 ``dataclass_type``】
    用 ``OmegaConf.structured(dataclass_type)`` 得到默认值，再 ``merge`` 用户 config，最后 ``to_object``。
    这样未写的字段走 dataclass 默认，写了的覆盖；类型校验由 OmegaConf 结构化模式部分承担。

    【边界】空 config：无 ``dataclass_type`` 时返回 ``None`` 的歧义——代码里 ``if not config`` 对 ``None`` 也真；
    若 ``dataclass_type`` 非空则 ``dataclass_type()`` 空构造。

    Args:
        config: 待转换的配置节点。
        dataclass_type: 目标 dataclass 类；为 None 则走 instantiate。

    Returns:
        dataclass 实例或 instantiate 结果。
    """
    if not config:
        return dataclass_type if dataclass_type is None else dataclass_type()
    # Got an object
    if not isinstance(config, DictConfig | ListConfig | dict | list):
        return config

    if dataclass_type is None:
        assert "_target_" in config, (
            "When dataclass_type is not provided, config must contain _target_. "
            "See trainer/config/ppo_trainer.yaml algorithm section for an example. "
            f"Got config: {config}"
        )
        from hydra.utils import instantiate

        return instantiate(config, _convert_="partial")

    if not is_dataclass(dataclass_type):
        raise ValueError(f"{dataclass_type} must be a dataclass")
    cfg = OmegaConf.create(config)  # in case it's a dict
    # pop _target_ to avoid hydra instantiate error, as most dataclass do not have _target_
    # Updated (vermouth1992) We add _target_ to BaseConfig so that it is compatible.
    # Otherwise, this code path can't support recursive instantiation.
    # if "_target_" in cfg:
    #     cfg.pop("_target_")
    cfg_from_dataclass = OmegaConf.structured(dataclass_type)
    # let cfg override the existing vals in `cfg_from_dataclass`
    cfg_merged = OmegaConf.merge(cfg_from_dataclass, cfg)
    # now convert to `dataclass_type`
    config_object = OmegaConf.to_object(cfg_merged)
    return config_object


def update_dict_with_config(dictionary: dict, config: DictConfig):
    """用 ``config`` 上 **与 dictionary 键同名** 的属性覆盖 ``dictionary`` 的值（原地修改）。

    【用途】少量脚本把默认 dict 与 OmegaConf 合并；仅遍历 ``dictionary`` 的 key，不会把 config 里多出来的键写进 dict。
    """
    for key in dictionary:
        if hasattr(config, key):
            dictionary[key] = getattr(config, key)


def validate_config(
    config: DictConfig,
    use_reference_policy: bool,
    use_critic: bool,
) -> None:
    """对 PPO 相关配置做 **静态** 断言与若干 ``ActorConfig`` / ``CriticConfig`` 内嵌校验。

    【参数】``use_reference_policy`` / ``use_critic`` 来自 ``need_reference_policy(config)`` 等，
    与算法是否启用 KL/ref、价值网络一致；避免为不存在的角色检查 micro-batch。

    【主要检查类别】
    1. 固定 batch 模式下：GPU 总数与 Megatron 并行度、``train_batch_size * rollout.n`` 的整除关系。
    2. Actor dataclass 的 ``validate``（策略、模型路径等细节在 actor 配置类内部）。
    3. Ref/Rollout 的 ``log_prob_micro_batch_size*`` 新旧字段互斥。
    4. Critic 存在时的 dataclass ``validate``。
    5. 验证集采样、LoRA+vLLM 等杂项。

    Args:
        config: 完整训练配置。
        use_reference_policy: 是否需要独立 Ref 策略（影响 ref 段检查）。
        use_critic: 是否启用 Critic（影响 critic 段检查）。
    """
    # 集群「可见 GPU 槽位」总数：nnodes * 每节点卡数；Megatron 下还要被 TP/PP/CP 整除
    n_gpus = config.trainer.n_gpus_per_node * config.trainer.nnodes

    if not config.actor_rollout_ref.actor.use_dynamic_bsz:
        if config.actor_rollout_ref.actor.strategy == "megatron":
            model_parallel_size = (
                config.actor_rollout_ref.actor.megatron.tensor_model_parallel_size
                * config.actor_rollout_ref.actor.megatron.pipeline_model_parallel_size
            )
            assert (
                n_gpus % (model_parallel_size * config.actor_rollout_ref.actor.megatron.context_parallel_size) == 0
            ), (
                f"n_gpus ({n_gpus}) must be divisible by model_parallel_size ({model_parallel_size}) times "
                f"context_parallel_size ({config.actor_rollout_ref.actor.megatron.context_parallel_size})"
            )
            megatron_dp = n_gpus // (
                model_parallel_size * config.actor_rollout_ref.actor.megatron.context_parallel_size
            )
            minimal_bsz = megatron_dp * config.actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu
        else:
            minimal_bsz = n_gpus

        # 每条 prompt 采 rollout.n 个 response，全局「逻辑 batch」放大；必须能被各 GPU micro-batch 划分吃满
        real_train_batch_size = config.data.train_batch_size * config.actor_rollout_ref.rollout.n
        assert real_train_batch_size % minimal_bsz == 0, (
            f"real_train_batch_size ({real_train_batch_size}) must be divisible by minimal possible batch size "
            f"({minimal_bsz})"
        )

    def check_mutually_exclusive(mbs, mbs_per_gpu, name: str):
        """仅对 ``name`` 属于内置表（ref / rollout 的 log_prob 相关）时强制二选一。

        【规则】两者都未设 → 报错；两者都设 → 报错（旧字段已废弃，避免语义重复）。
        """
        settings = {
            "actor_rollout_ref.ref": "log_prob_micro_batch_size",
            "actor_rollout_ref.rollout": "log_prob_micro_batch_size",
        }

        if name in settings:
            param = settings[name]
            param_per_gpu = f"{param}_per_gpu"

            if mbs is None and mbs_per_gpu is None:
                raise ValueError(f"[{name}] Please set at least one of '{name}.{param}' or '{name}.{param_per_gpu}'.")

            if mbs is not None and mbs_per_gpu is not None:
                raise ValueError(
                    f"[{name}] You have set both '{name}.{param}' AND '{name}.{param_per_gpu}'. Please remove "
                    f"'{name}.{param}' because only '*_{param_per_gpu}' is supported (the former is deprecated)."
                )

    actor_config = omega_conf_to_dataclass(config.actor_rollout_ref.actor)
    actor_config.validate(n_gpus, config.data.train_batch_size, config.actor_rollout_ref.model)

    if not config.actor_rollout_ref.actor.use_dynamic_bsz:
        if use_reference_policy:
            # reference: log_prob_micro_batch_size vs. log_prob_micro_batch_size_per_gpu
            check_mutually_exclusive(
                config.actor_rollout_ref.ref.log_prob_micro_batch_size,
                config.actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu,
                "actor_rollout_ref.ref",
            )

        #  The rollout section also has log_prob_micro_batch_size vs. log_prob_micro_batch_size_per_gpu
        check_mutually_exclusive(
            config.actor_rollout_ref.rollout.log_prob_micro_batch_size,
            config.actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu,
            "actor_rollout_ref.rollout",
        )

    if config.algorithm.use_kl_in_reward and config.actor_rollout_ref.actor.use_kl_loss:
        print("NOTICE: You have both enabled in-reward kl and kl loss.")

    if use_critic:
        critic_config = omega_conf_to_dataclass(config.critic)
        critic_config.validate(n_gpus, config.data.train_batch_size)

    if config.data.get("val_batch_size", None) is not None:
        print(
            "WARNING: val_batch_size is deprecated."
            + " Validation datasets are sent to inference engines as a whole batch,"
            + " which will schedule the memory themselves."
        )

    if config.actor_rollout_ref.rollout.val_kwargs.do_sample:
        assert config.actor_rollout_ref.rollout.temperature > 0, (
            "validation gen temperature should be greater than 0 when enabling do_sample"
        )

    # vLLM 对 LoRA rank 有上限；此处提前调 utils，避免引擎启动后才爆
    lora_config = config.actor_rollout_ref.model.get("lora", {})
    lora_rank = lora_config.get("rank", 0)
    if lora_rank <= 0:
        lora_rank = config.actor_rollout_ref.model.get("lora_rank", 0)
    if lora_config.get("merge", False):
        lora_rank = 0
    if lora_rank > 0 and config.actor_rollout_ref.rollout.name == "vllm":
        from verl.workers.rollout.vllm_rollout.utils import get_vllm_max_lora_rank

        get_vllm_max_lora_rank(lora_rank)

    print("[validate_config] All configuration checks passed successfully!")
