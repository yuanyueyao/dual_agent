# Copyright 2024 the verl recipe authors
#
# SPDX-License-Identifier: Apache-2.0
"""
双智能体 Recipe 的命令行入口。

【目录位置】
本文件位于仓库根下的 ``recipe/dual_agent/``，与 ``verl/`` 包目录**并列**，便于客制化代码与上游
``verl`` 安装分离；升级 verl 时主要维护 ``recipe/`` 即可。

【运行示例】
在**仓库根目录**（当前工作目录 = 含 ``recipe/`` 与 ``verl/`` 的那一层）执行::

    python -m recipe.dual_agent.main_train \\
        data.train_files=/path/to/train.parquet \\
        data.val_files=/path/to/val.parquet

**双智能体 + GRPO + 交替更新**（``DualAgentGRPORayPPOTrainer``）时，在示例参数基础上至少加上::

    dual_agent.enabled=true \\
    algorithm.adv_estimator=grpo \\
    critic.enable=false \\
    actor_rollout_ref.rollout.n=1 \\
    dual_agent.rollout_n_a=4 dual_agent.rollout_n_b=4 \\
    dual_agent.start_with_player_b=true

并按显存与两阶段生成为 ``data.train_batch_size`` 等选择合适取值。

可选：``actor_rollout_ref_b.model.path=...`` 指定与 A 不同的解题模型；未指定时 ``prepare_dual_agent_config`` 会复制
``actor_rollout_ref``。数据行需携带 ``reward_model.ground_truth``（或 ``reward_utils.score_answer`` 支持的字段）以便规则判分。

需已安装 ``verl``（如 ``pip install -e .``）；``recipe`` 由当前工作目录在 ``sys.path`` 中可被解析
（``python -m recipe...`` 时默认会把 cwd 加入 ``sys.path``）。

【与 ``python -m verl.trainer.main_ppo`` 的差异】
- ``config_path`` 仍指向 ``verl/trainer/config``，默认 ``config_name=ppo_trainer``；
- ``run_ppo(..., task_runner_class=DualAgentTaskRunnerRemote)`` 使用本 recipe 的 TaskRunner。
"""

from __future__ import annotations

import sys
from pathlib import Path

import os

import hydra
import ray
from omegaconf import OmegaConf, open_dict

from verl.trainer.main_ppo import run_ppo

from recipe.dual_agent.task_runner import DualAgentTaskRunner

# main_train.py 位于 recipe/dual_agent/，向上 2 级为仓库根（含 recipe/、verl/、pyproject 等）
_REPO_ROOT = Path(__file__).resolve().parents[2]
# Hydra 配置目录：与官方入口共用 verl 包内的 YAML
_CONFIG_DIR = _REPO_ROOT / "verl" / "trainer" / "config"

# ray.remote(num_cpus=1)(DualAgentTaskRunner)：
#   num_cpus=1 — 每个 TaskRunner Actor 向 Ray 调度器声明占用 1 个 CPU；
#   DualAgentTaskRunner — 普通 Python 类，继承 main_ppo.TaskRunner。
# 返回值 DualAgentTaskRunnerRemote — Ray Actor 类（非实例），供 run_ppo 内 .remote() 无参构造 Actor。
DualAgentTaskRunnerRemote = ray.remote(num_cpus=1)(DualAgentTaskRunner)


@hydra.main(
    # version_base=None：使用 Hydra 1.2+ 默认版本化规则；与官方 verl 入口常见写法一致
    version_base=None,
    # config_path：主配置所在目录的绝对路径；Hydra 在此目录下解析 config_name 与 defaults 中的相对引用
    config_path=str(_CONFIG_DIR),
    # config_name：主 YAML 文件名（不含 .yaml），此处与 python -m verl.trainer.main_ppo 相同
    config_name="ppo_trainer",
)
def main(config) -> None:
    """
    Hydra 解析 CLI + YAML 后的入口函数。

    Args:
        config (omegaconf.DictConfig):
            Hydra 合并后的配置根对象；字段与 ``verl/trainer/config/ppo_trainer.yaml`` 及其 defaults 一致。
            可通过命令行 ``key=value`` 覆盖任意叶子节点。

    Returns:
        None。实际阻塞在 ``run_ppo`` 内部的 ``ray.get(runner.run.remote(config))``。

    Note:
        下列调用与 ``verl.trainer.main_ppo.main`` 对齐，避免 NPU 设备与旧版 reward 配置在未走
        ``main_ppo.main`` 时遗漏迁移。
    """
    # auto_set_device(config)：若检测到昇腾等环境，把 config.trainer.device 设为 npu，减少手写错误
    from verl.utils.device import auto_set_device

    auto_set_device(config)

    # migrate_legacy_reward_impl(config)：把历史 reward 配置字段迁到新结构，返回更新后的 config
    from verl.experimental.reward_loop import migrate_legacy_reward_impl

    config = migrate_legacy_reward_impl(config)

    # TaskRunner.run 在 Ray Worker 进程里会 ``import recipe.dual_agent.dual_trainer``；
    # recipe 不在 verl wheel 里，须让子进程 sys.path 含仓库根。此处把 _REPO_ROOT  prepend 到 runtime_env.env_vars.PYTHONPATH
    _repo = str(_REPO_ROOT)
    with open_dict(config):
        if config.get("ray_kwargs") is None:
            config.ray_kwargs = OmegaConf.create({})
        rk = config.ray_kwargs
        if rk.get("ray_init") is None:
            rk.ray_init = OmegaConf.create({})
        ray_init = rk.ray_init
        if ray_init.get("runtime_env") is None:
            ray_init.runtime_env = OmegaConf.create({})
        re = ray_init.runtime_env
        if re.get("env_vars") is None:
            re.env_vars = OmegaConf.create({})
        ev = re.env_vars
        old = ev.get("PYTHONPATH", "") or ""
        parts = [p for p in str(old).split(os.pathsep) if p]
        if _repo not in parts:
            ev["PYTHONPATH"] = os.pathsep.join([_repo] + parts) if parts else _repo

    # run_ppo(config, task_runner_class=None) -> None
    #   参数 config：DictConfig，须含 ray_kwargs.ray_init、data、actor_rollout_ref 等；
    #   参数 task_runner_class：可选，须为 **已经** ray.remote(...) 包装后的 Actor 类。
    #       若为 None，内部会使用 ray.remote(num_cpus=1)(TaskRunner)。
    #   副作用：内部可能 ray.init；再 task_runner_class.remote() 起 Actor，并 ray.get(runner.run.remote(config)) 阻塞至训练结束。
    run_ppo(config, task_runner_class=DualAgentTaskRunnerRemote)


if __name__ == "__main__":
    # 直接 ``python recipe/dual_agent/main_train.py`` 时，保证仓库根在 sys.path 首位，以便 import recipe.xxx
    _repo = Path(__file__).resolve().parents[2]
    if str(_repo) not in sys.path:
        sys.path.insert(0, str(_repo))
    # hydra 会调用 main(config)；此处触发 Hydra 对 @hydra.main 装饰的解析流程
    main()
