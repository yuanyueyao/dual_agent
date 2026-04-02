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
"""
================================================================================
【教师导读】本文件是 PPO 训练的命令行入口；不负责具体 Loss，只负责「接 Hydra + 接 Ray」
================================================================================

为什么 main 不和 ray_trainer 写在一起？
  其他场景（如 recipe）可能直接 import RayPPOTrainer，而不走本文件的 hydra.main。

---------------------------------------------------------------------------
一、Ray 与本文件的关系（必读）
---------------------------------------------------------------------------

Ray 是什么？
  分布式调度框架：把「训练 Worker」作为 **Actor**（长期存活的远程对象）起在多台机器的 GPU 上，
  本机上的 **Driver**（你执行 python 的进程）通过 **句柄** 调用它们的方法。

本文件里会出现的 Ray API：
  ray.init(...)
      启动或接入 Ray 集群；runtime_env 里的环境变量会下发到子进程 / Worker。
  ray.remote(Class) 或 @ray.remote
      把普通 Python 类变成「可在集群上实例化」的 Actor 类。
  actor = Cls.remote(...)
      异步创建 Actor：立刻得到句柄；Actor 的 __init__ 在远程慢慢跑。
  ref = actor.method.remote(args)
      异步调用远程方法，返回 ObjectRef（期货）。
  ray.get(ref)
      阻塞直到远程完成，取回 Python 返回值。
  PlacementGroup
      先向集群「占位」一组 GPU/CPU bundle，再起 Actor 时用 PlacementGroupSchedulingStrategy
      绑到固定 bundle，避免多机训练时进程漂到错误的卡。

verl 的分工：
  · main() 进程：Hydra 解析 YAML → 得到 config → 调 run_ppo。
  · run_ppo：ray.init 后，只起一个 **TaskRunner** Actor（默认占 1 CPU），不占训练 GPU。
  · TaskRunner.run：在这里组装 Trainer，再 init_workers() **批量创建 GPU Ray Actor**，
    然后 fit() 里反复 RPC。

---------------------------------------------------------------------------
二、import 区：每个包在本文件里干什么
---------------------------------------------------------------------------
  os / socket          → 打印 TaskRunner 所在机器名与进程号（调试用）
  hydra                → @hydra.main：自动解析 config/ppo_trainer.yaml 等
  ray                  → 分布式 Actor、init、get
  OmegaConf            → 合并 runtime_env、把 DictConfig 转成普通 dict 给 ray.init
  AbstractSampler      → 课程学习采样器的类型检查
  migrate_legacy_reward_impl → 配置迁移，保持旧 reward 配置兼容
  get_ppo_ray_runtime_env    → 默认环境变量（NCCL、VLLM…）
  is_distillation_enabled    → 是否启用蒸馏相关资源池
  RayPPOTrainer        → 真正的训练循环（在别的文件）
  need_critic / need_reference_policy → 根据算法决定要不要 Critic / Ref
  validate_config      → 启动前检查配置自洽性
  auto_set_device      → 在昇腾 NPU 上自动改 config.trainer.device
  is_cuda_available    → 判断是否走 Nsight 特殊 runtime_env
  load_extern_object   → 按路径加载用户自定义的 curriculum 采样器类
================================================================================
"""

# 标准库：跨平台环境变量、网络地址（打印调度到的机器）
import os
import socket

# Hydra：命令行 + YAML → 结构化 config
import hydra
# Ray：分布式执行核心
import ray
# OmegaConf：读写 Hydra 的 DictConfig（可 merge、可 to_container）
from omegaconf import OmegaConf

from verl.experimental.dataset.sampler import AbstractSampler
from verl.experimental.reward_loop import migrate_legacy_reward_impl
from verl.trainer.constants_ppo import get_ppo_ray_runtime_env
from verl.trainer.distillation import is_distillation_enabled
from verl.trainer.ppo.ray_trainer import RayPPOTrainer
from verl.trainer.ppo.utils import need_critic, need_reference_policy
from verl.utils.config import validate_config
from verl.utils.device import auto_set_device, is_cuda_available
from verl.utils.import_utils import load_extern_object


@hydra.main(config_path="config", config_name="ppo_trainer", version_base=None)
def main(config):
    """
    【入口函数】由 Hydra 调用；config 已是合并后的 DictConfig。

    教学要点：
      1. 本函数跑在 **你启动 python 的那个进程**（Driver），此时 Ray 可能尚未 init。
      2. 真正「占 GPU 的训练」在 run_ppo → TaskRunner.run 里才开始准备。
      3. auto_set_device：在华为昇腾等环境自动把 device 设成 npu，避免手写错。

    Args:
        config: Hydra 解析得到的完整训练配置树。
    """
    # 若检测到 NPU 等，自动修正 config.trainer.device（无 NPU 时通常无操作）
    auto_set_device(config)
    # 把旧版 reward 相关配置字段迁到新结构，避免用户 YAML 升级后静默错行为
    config = migrate_legacy_reward_impl(config)
    # 进入 Ray 生命周期：init 集群、起 TaskRunner、阻塞到训练结束
    run_ppo(config)


def run_ppo(config, task_runner_class=None) -> None:
    """
    【Ray 生命周期管理】初始化集群并同步跑完整个训练任务。

    教学要点：
      · task_runner_class 给 recipe 用：可传入自定义的 Ray Actor 类（例如子类 TaskRunner）。
      · 默认 TaskRunner 只占 1 CPU：训练 GPU 由 Trainer.init_workers 里创建的 Worker 占用。

    Args:
        config: 完整训练配置（含 ray_kwargs.ray_init 等）。
        task_runner_class: 可选；若为 None，则使用 ray.remote(num_cpus=1)(TaskRunner)。

    Returns:
        None（函数结束时训练已完成或已抛异常）。
    """
    # -------- Ray 集群：整个进程生命周期内通常只 init 一次 --------
    if not ray.is_initialized():
        # 默认 PPO 环境变量（可被用户 ray_init.runtime_env 覆盖/合并）
        default_runtime_env = get_ppo_ray_runtime_env()
        # 用户在 YAML 里写的 ray.init 参数（如 num_cpus、address）
        ray_init_kwargs = config.ray_kwargs.get("ray_init", {})
        # runtime_env 常包含 env_vars、working_dir、pip 等
        runtime_env_kwargs = ray_init_kwargs.get("runtime_env", {})

        if config.transfer_queue.enable:
            # 实验特性：传输队列打开时给所有 Worker 打上环境变量开关
            runtime_env_vars = runtime_env_kwargs.get("env_vars", {})
            runtime_env_vars["TRANSFER_QUEUE_ENABLE"] = "1"
            runtime_env_kwargs["env_vars"] = runtime_env_vars

        # 默认与用户配置深度合并：用户优先级在 merge 规则里体现（后者覆盖前者，视 OmegaConf.merge 而定）
        runtime_env = OmegaConf.merge(default_runtime_env, runtime_env_kwargs)
        ray_init_kwargs = OmegaConf.create({**ray_init_kwargs, "runtime_env": runtime_env})
        print(f"ray init kwargs: {ray_init_kwargs}")
        # 真正启动本地或连接远程 Ray；之后才能 .remote()
        ray.init(**OmegaConf.to_container(ray_init_kwargs))

    # -------- 决定「谁」来跑 TaskRunner.run --------
    if task_runner_class is None:
        # num_cpus=1：向调度器声明该 Actor 需要 1 个 CPU；避免默认抢太多 head 资源
        task_runner_class = ray.remote(num_cpus=1)(TaskRunner)

    # -------- 可选：用 Nsight 包一层 runtime_env，便于 GPU 时间线采集 --------
    if (
        is_cuda_available
        and config.global_profiler.tool == "nsys"
        and config.global_profiler.get("steps") is not None
        and len(config.global_profiler.get("steps", [])) > 0
    ):
        from verl.utils.import_utils import is_nvtx_available

        assert is_nvtx_available(), "nvtx is not available in CUDA platform. Please 'pip3 install nvtx'"
        nsight_options = OmegaConf.to_container(
            config.global_profiler.global_tool_config.nsys.controller_nsight_options
        )
        # options().remote()：在带 nsight 的 runtime 里起 TaskRunner
        runner = task_runner_class.options(runtime_env={"nsight": nsight_options}).remote()
    else:
        # 普通起 Actor：返回 ActorHandle，不是本地 TaskRunner 实例
        runner = task_runner_class.remote()

    # .remote(config)：异步提交 TaskRunner.run 方法；ray.get 阻塞直到训练全流程结束
    ray.get(runner.run.remote(config))

    # -------- 可选：导出 Ray 全局时间线，给 ray timeline 或 Chrome tracing 分析 --------
    timeline_json_file = config.ray_kwargs.get("timeline_json_file", None)
    if timeline_json_file:
        ray.timeline(filename=timeline_json_file)


class TaskRunner:
    """
    【Ray Actor 类】训练编排器：在 **被 Ray 选中的某台机器** 上跑 run()。

    教学要点：
      · 本类的实例不在本地 `TaskRunner()` 创建，而是 `TaskRunner.remote()` 在集群里创建。
      · `role_worker_mapping`：键是 Role 枚举，值是 **已经 ray.remote() 包装后的类**（不是普通类）。
      · `mapping`：每个 Role 使用哪个「命名资源池」（如 global_pool、reward_pool）。

    Attributes:
        role_worker_mapping:
            Role → 用于该角色的 Worker **Ray Actor 类**（ray.remote(WorkerCls)）。
        mapping:
            Role → 资源池名字符串，必须与 init_resource_pool_mgr 里 resource_pool_spec 的 key 对齐。
    """

    def __init__(self):
        # 下面两个字典在 add_* 方法里逐步填充，最后交给 RayPPOTrainer + ResourcePoolManager
        self.role_worker_mapping = {}
        self.mapping = {}

    def add_actor_rollout_worker(self, config):
        """
        【登记 Actor+Rollout 用哪个 Python 类】此时还不创建 GPU 进程。

        教学要点：
          · use_legacy_worker_impl=="disable"：走新引擎 ActorRolloutRefWorker（EngineRegistry）。
          · 否则：FSDP/FSDP2 用 fsdp_workers.AsyncActorRolloutRefWorker；Megatron 用 megatron_workers 同名。
          · LoRA 时 ref 可融进同一 Worker，此时 Role 用 ActorRollout 而非 ActorRolloutRef。

        Args:
            config: 完整配置。

        Returns:
            (actor_rollout_cls, ray_worker_group_cls):
                前者是 **未** remote 的 Python 类（仅用于 ref_policy 注册等）；
                后者固定为 RayWorkerGroup（如何 spawn Worker）。
        """
        from verl.single_controller.ray import RayWorkerGroup
        from verl.trainer.ppo.ray_trainer import Role

        use_legacy_worker_impl = config.trainer.get("use_legacy_worker_impl", "auto")

        if use_legacy_worker_impl == "disable":
            from verl.workers.engine_workers import ActorRolloutRefWorker

            actor_rollout_cls = ActorRolloutRefWorker
            ray_worker_group_cls = RayWorkerGroup

            # LoRA rank：从嵌套 dict 或扁平字段读，兼容两种 YAML 写法
            lora_rank = config.actor_rollout_ref.model.get("lora", {}).get("rank", 0)
            if lora_rank <= 0:
                lora_rank = config.actor_rollout_ref.model.get("lora_rank", 0)
            # 有 LoRA 时 ref 的 logprob 常从「去掉 adapter 的 actor」算，不必单独 Ref Worker
            ref_in_actor = lora_rank > 0 or config.actor_rollout_ref.model.get("lora_adapter_path") is not None
            if need_reference_policy(config) and not ref_in_actor:
                role = Role.ActorRolloutRef
            else:
                role = Role.ActorRollout
            # 注意：ray.remote(Cls) 得到的是 ActorClass，真正的 N 个实例在 RayWorkerGroup._create_worker
            self.role_worker_mapping[role] = ray.remote(actor_rollout_cls)
            self.mapping[role] = "global_pool"
            return actor_rollout_cls, ray_worker_group_cls

        # 以下为 legacy：异步 Worker，同步模式已在配置校验阶段拒绝
        if config.actor_rollout_ref.actor.strategy in {"fsdp", "fsdp2"}:
            from verl.workers.fsdp_workers import AsyncActorRolloutRefWorker

            actor_rollout_cls = AsyncActorRolloutRefWorker
            ray_worker_group_cls = RayWorkerGroup

        elif config.actor_rollout_ref.actor.strategy == "megatron":
            from verl.workers.megatron_workers import AsyncActorRolloutRefWorker

            actor_rollout_cls = AsyncActorRolloutRefWorker
            ray_worker_group_cls = RayWorkerGroup

        elif (
            config.actor_rollout_ref.actor.strategy == "veomni"
            or config.actor_rollout_ref.actor.strategy == "torchtitan"
        ):
            raise NotImplementedError(
                f"{config.actor_rollout_ref.actor.strategy} does not support legacy worker implementation"
            )

        else:
            raise NotImplementedError

        self.role_worker_mapping[Role.ActorRollout] = ray.remote(actor_rollout_cls)
        self.mapping[Role.ActorRollout] = "global_pool"
        return actor_rollout_cls, ray_worker_group_cls

    def add_critic_worker(self, config):
        """
        【登记 Critic 用哪个类】与 Actor 相同，仅填表；实例化在 init_workers。

        教学要点：
          · critic.strategy 与 actor 一样可以是 fsdp/fsdp2/megatron/…
          · disable legacy 时 Critic 也用通用 TrainingWorker（价值头由 model_type 等区分）。

        Args:
            config: 完整配置。
        """
        use_legacy_worker_impl = config.trainer.get("use_legacy_worker_impl", "auto")
        if config.critic.strategy in {"fsdp", "fsdp2"}:
            if use_legacy_worker_impl in ["auto", "enable"]:
                from verl.workers.fsdp_workers import CriticWorker
            elif use_legacy_worker_impl == "disable":
                from verl.workers.engine_workers import TrainingWorker

                CriticWorker = TrainingWorker
                print("Using new worker implementation")
            else:
                raise ValueError(f"Invalid use_legacy_worker_impl: {use_legacy_worker_impl}")

        elif config.critic.strategy == "megatron":
            if use_legacy_worker_impl in ["auto", "enable"]:
                from verl.workers.megatron_workers import CriticWorker
            elif use_legacy_worker_impl == "disable":
                from verl.workers.engine_workers import TrainingWorker

                CriticWorker = TrainingWorker
                print("Using new worker implementation")
        elif config.critic.strategy == "veomni" or config.critic.strategy == "torchtitan":
            if use_legacy_worker_impl == "disable":
                from verl.workers.engine_workers import TrainingWorker

                CriticWorker = TrainingWorker
                print(f"Using new worker implementation for {config.critic.strategy}")
            else:
                raise ValueError(
                    f"Invalid use_legacy_worker_impl for {config.critic.strategy}: {use_legacy_worker_impl}"
                )

        else:
            raise NotImplementedError

        from verl.trainer.ppo.ray_trainer import Role

        self.role_worker_mapping[Role.Critic] = ray.remote(CriticWorker)
        self.mapping[Role.Critic] = "global_pool"

    def init_resource_pool_mgr(self, config):
        """
        【构造资源池描述 + Role→池名映射】返回的 Manager 稍后在 create_resource_pool() 里向 Ray 申请 PG。

        教学要点：
          · resource_pool_spec["global_pool"] = [每节点 GPU 数] * 节点数，列表长度 = 节点数。
          · 若 RM / Teacher 要独立机器，会多一个 reward_pool / teacher_pool。

        Args:
            config: 完整配置。

        Returns:
            ResourcePoolManager：内含 resource_pool_dict（延迟创建 PG）与 mapping。
        """
        global_pool_id = "global_pool"
        # 列表每一项对应「一个节点上有几个训练进程/GPU」；与 trainer.nnodes 一致
        resource_pool_spec = {
            global_pool_id: [config.trainer.n_gpus_per_node] * config.trainer.nnodes,
        }

        if config.reward.reward_model.enable_resource_pool:
            if config.reward.reward_model.n_gpus_per_node <= 0:
                raise ValueError("config.reward.reward_model.n_gpus_per_node must be greater than 0")
            if config.reward.reward_model.nnodes <= 0:
                raise ValueError("config.reward.reward_model.nnodes must be greater than 0")

            reward_pool = [config.reward.reward_model.n_gpus_per_node] * config.reward.reward_model.nnodes
            resource_pool_spec["reward_pool"] = reward_pool
        else:
            # 与主训练同池：把 RM 的节点/卡数配置改成与 trainer 一致，避免下游读到 0
            config.reward.reward_model.nnodes = config.trainer.nnodes
            config.reward.reward_model.n_gpus_per_node = config.trainer.n_gpus_per_node

        distillation_config = config.get("distillation")
        if is_distillation_enabled(distillation_config):
            if distillation_config.teacher_model.enable_resource_pool:
                if distillation_config.teacher_model.n_gpus_per_node <= 0:
                    raise ValueError("config.distillation.teacher_model.n_gpus_per_node must be greater than 0")
                if distillation_config.teacher_model.nnodes <= 0:
                    raise ValueError("config.distillation.teacher_model.nnodes must be greater than 0")

                teacher_pool = [
                    distillation_config.teacher_model.n_gpus_per_node
                ] * distillation_config.teacher_model.nnodes
                resource_pool_spec["teacher_pool"] = teacher_pool
            else:
                distillation_config.teacher_model.nnodes = config.trainer.nnodes
                distillation_config.teacher_model.n_gpus_per_node = config.trainer.n_gpus_per_node

        # ResourcePoolManager 定义在 single_controller.ray.base，经 ray_trainer 再导出给本文件 import
        from verl.trainer.ppo.ray_trainer import ResourcePoolManager

        resource_pool_manager = ResourcePoolManager(resource_pool_spec=resource_pool_spec, mapping=self.mapping)
        return resource_pool_manager

    def add_reward_model_resource_pool(self, config):
        """
        【仅修改 mapping】把 RewardModel 角色指到 global_pool 或 reward_pool。

        教学要点：
          · 这里**不**往 role_worker_mapping 里加 RM Worker 类；RM 的 Actor 由 RewardLoopManager 等逻辑创建。

        Args:
            config: 完整配置。
        """
        from verl.trainer.ppo.ray_trainer import Role

        if config.reward.reward_model.enable:
            if config.reward.reward_model.enable_resource_pool:
                self.mapping[Role.RewardModel] = "reward_pool"
            else:
                self.mapping[Role.RewardModel] = "global_pool"

    def add_teacher_model_resource_pool(self, config):
        """
        【仅修改 mapping】蒸馏 Teacher 用 global_pool 还是 teacher_pool。

        Args:
            config: 完整配置。
        """
        from verl.trainer.ppo.ray_trainer import Role

        if is_distillation_enabled(config.get("distillation")):
            if config.distillation.teacher_model.enable_resource_pool:
                self.mapping[Role.TeacherModel] = "teacher_pool"
            else:
                self.mapping[Role.TeacherModel] = "global_pool"

    def add_ref_policy_worker(self, config, ref_policy_cls):
        """
        【登记独立 Ref 策略 Worker】新引擎且 ref 融在 actor 里时直接 return。

        Args:
            config: 完整配置。
            ref_policy_cls: 与 actor 相同的 **未 remote** 类（用于 ray.remote(ref_policy_cls)）。
        """
        from verl.trainer.ppo.ray_trainer import Role

        use_legacy_worker_impl = config.trainer.get("use_legacy_worker_impl", "auto")
        if use_legacy_worker_impl == "disable":
            return

        if need_reference_policy(config):
            self.role_worker_mapping[Role.RefPolicy] = ray.remote(ref_policy_cls)
            self.mapping[Role.RefPolicy] = "global_pool"

    def run(self, config):
        """
        【TaskRunner 主流程】在 Ray Actor 进程内执行：组配置 → 建数据 → Trainer → init_workers → fit。

        教学要点：
          · 与 `main()` 不在同一进程：tokenizer、dataset 在 **TaskRunner 节点**各有一份。
          · init_workers() 会向 Ray 申请 PlacementGroup 并创建 world_size 个 GPU Actor（最耗时阶段之一）。
          · fit() 内通过 WorkerGroup RPC 反复调用 generate / update_actor 等。

        Args:
            config: 完整配置（已 OmegaConf.resolve）。
        """
        from pprint import pprint

        from omegaconf import OmegaConf

        from verl.utils.fs import copy_to_local

        # 便于对照日志：确认 TaskRunner 被调度到哪台机器
        print(f"TaskRunner hostname: {socket.gethostname()}, PID: {os.getpid()}")
        # resolve=True：把配置里的插值算成最终值，打印出来便于排错
        pprint(OmegaConf.to_container(config, resolve=True))
        OmegaConf.resolve(config)

        # ---- 阶段 A：只填充 role_worker_mapping / mapping，尚未创建 GPU Actor ----
        actor_rollout_cls, ray_worker_group_cls = self.add_actor_rollout_worker(config)
        self.add_critic_worker(config)

        self.add_reward_model_resource_pool(config)

        self.add_teacher_model_resource_pool(config)

        self.add_ref_policy_worker(config, actor_rollout_cls)

        # 【中文】在加载大模型与起 Dataset 之前做静态校验，避免数 GB 下载后才发现配置互斥
        validate_config(
            config=config,
            use_reference_policy=need_reference_policy(config),
            use_critic=need_critic(config),
        )

        # ---- 阶段 B：模型路径拉到本地（或 shm），构造 tokenizer / processor ----
        local_path = copy_to_local(
            config.actor_rollout_ref.model.path, use_shm=config.actor_rollout_ref.model.get("use_shm", False)
        )

        from verl.utils import hf_processor, hf_tokenizer

        trust_remote_code = config.data.get("trust_remote_code", False)
        tokenizer = hf_tokenizer(local_path, trust_remote_code=trust_remote_code)
        processor = hf_processor(local_path, trust_remote_code=trust_remote_code, use_fast=True)

        resource_pool_manager = self.init_resource_pool_mgr(config)

        from verl.utils.dataset.rl_dataset import collate_fn

        # ---- 阶段 C：数据集在 CPU 上；每个 step 的 batch 之后会序列化/传到 GPU Worker ----
        train_dataset = create_rl_dataset(
            config.data.train_files,
            config.data,
            tokenizer,
            processor,
            is_train=True,
            max_samples=config.data.get("train_max_samples", -1),
        )
        val_dataset = create_rl_dataset(
            config.data.val_files,
            config.data,
            tokenizer,
            processor,
            is_train=False,
            max_samples=config.data.get("val_max_samples", -1),
        )
        train_sampler = create_rl_sampler(config.data, train_dataset)

        # 【中文】此时仍无 Ray GPU Worker；仅持有配置与 CPU 侧数据管线。显存占用在 init_workers 创建 Actor 后发生。
        trainer = RayPPOTrainer(
            config=config,
            tokenizer=tokenizer,
            processor=processor,
            role_worker_mapping=self.role_worker_mapping,
            resource_pool_manager=resource_pool_manager,
            ray_worker_group_cls=ray_worker_group_cls,
            train_dataset=train_dataset,
            val_dataset=val_dataset,
            collate_fn=collate_fn,
            train_sampler=train_sampler,
        )
        # PlacementGroup + 每 rank 一个 Worker Actor；最耗集群申请与进程启动
        trainer.init_workers()

        trainer.fit()


def create_rl_dataset(data_paths, data_config, tokenizer, processor, is_train=True, max_samples: int = -1):
    """
    【工厂函数】根据 data_config 选择 Dataset 类并实例化。

    教学要点：
      · 与 Ray 无关；纯 PyTorch Dataset。
      · max_samples==-1 通常表示不截断；具体语义见各 Dataset 实现。

    Args:
        data_paths: 数据文件路径列表（parquet/json 等，取决于 Dataset）。
        data_config: data 段配置（含自定义 dataset 类路径等）。
        tokenizer: HuggingFace tokenizer。
        processor: 多模态 processor，纯文本可为 None。
        is_train: 是否训练集（影响增广/字段等）。
        max_samples: 最多用多少条样本；-1 表示全量。

    Returns:
        torch.utils.data.Dataset 子类实例。
    """
    from verl.utils.dataset.rl_dataset import get_dataset_class

    dataset_cls = get_dataset_class(data_config)

    dataset = dataset_cls(
        data_files=data_paths,
        tokenizer=tokenizer,
        processor=processor,
        config=data_config,
        max_samples=max_samples,
    )

    return dataset


def create_rl_sampler(data_config, dataset):
    """
    【工厂函数】构造训练用 Sampler，影响 shuffle 与课程学习顺序。

    教学要点：
      · 课程学习：通过 class_path/class_name 动态加载采样器，且必须 dataloader_num_workers=0。
      · 否则 shuffle=True 用 Stateful RandomSampler（支持 checkpoint 恢复步数）。
      · shuffle=False 用顺序遍历。

    Args:
        data_config: data 段配置。
        dataset: 已构造好的 Dataset。

    Returns:
        torch.utils.data.Sampler 实例。
    """
    import torch
    from torch.utils.data import SequentialSampler

    from torchdata.stateful_dataloader.sampler import RandomSampler

    if data_config.sampler is not None and data_config.sampler.get("class_path", None) is not None:
        curriculum_class = load_extern_object(
            data_config.sampler.class_path,
            data_config.sampler.class_name,
        )
        sampler = curriculum_class(
            data_source=dataset,
            data_config=data_config,
        )
        assert isinstance(sampler, AbstractSampler)
        assert data_config.get("dataloader_num_workers", 8) == 0, (
            "If using curriculum, num_workers must be 0 to prevent data caching. "
            "If the dataloader caches data before the batch is done the "
            "curriculum sampler won't have the opportunity to reorder it. "
        )

    elif data_config.shuffle:
        train_dataloader_generator = torch.Generator()
        seed = data_config.get("seed")
        if seed is not None:
            train_dataloader_generator.manual_seed(seed)
        sampler = RandomSampler(data_source=dataset, generator=train_dataloader_generator)
    else:
        sampler = SequentialSampler(data_source=dataset)

    return sampler


if __name__ == "__main__":
    # 直接 python main_ppo.py 时走 Hydra：从 config/ppo_trainer.yaml 起配置
    main()
