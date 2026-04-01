# Copyright 2024 the verl recipe authors
#
# SPDX-License-Identifier: Apache-2.0
"""
双智能体 Recipe 的 ``TaskRunner``：把官方编排流程里的 Trainer 类替换为自定义子类。

【为何用「临时改 main_ppo 模块全局名」】
``verl.trainer.main_ppo.TaskRunner.run`` 源码里直接写 ``trainer = RayPPOTrainer(...)``，
其中的 ``RayPPOTrainer`` 在 **main_ppo 模块的全局命名空间** 解析。
在 ``super().run(config)`` 前后把 ``main_ppo.RayPPOTrainer`` 换成
``MinimalDualAgentRayPPOTrainer``，即可 **零复制** 复用整段 ``run`` 逻辑；
上游更新 ``run`` 时你也自动继承其行为，只需维护本文件与 ``dual_trainer``。

【线程与进程】
每个 Ray TaskRunner Actor 在独立进程里执行一次 ``run``；patch 仅在该进程、该次调用内有效，
``finally`` 恢复后不会影响其它 Worker。
"""

from __future__ import annotations

from verl.trainer.main_ppo import TaskRunner


class DualAgentTaskRunner(TaskRunner):
    """
    继承官方 ``TaskRunner``，仅改变「最后构造的 Trainer 类型」。

    基类提供的 ``add_actor_rollout_worker`` / ``add_critic_worker`` /
    ``init_resource_pool_mgr`` 等仍按原样填充 ``role_worker_mapping`` 与 ``mapping``；
    将来为智能体 B 增加第二资源池时，可在此子类中 override 相应方法，或新增
    ``add_actor_b_rollout_worker`` 并在 ``run`` 里手动调用（那时可去掉 patch，显式 ``Trainer(...)``）。
    """

    def run(self, config) -> None:
        """
        Ray Actor 入口：与 ``main_ppo.TaskRunner.run`` 流程相同，但 Trainer 使用 recipe 子类。

        Args:
            config (omegaconf.DictConfig):
                已由 Driver 侧 ``OmegaConf.resolve`` 解析的配置；含 ``trainer``、``data``、
                ``actor_rollout_ref``、``ray_kwargs`` 等。注意：本方法开头仍会再次
                ``OmegaConf.resolve(config)``（与父类一致）。

        Returns:
            None。训练在 ``trainer.fit()`` 内跑完；异常向上抛给 ``ray.get``。

        Raises:
            与父类相同：如 ``validate_config`` 失败、资源池不足、Worker 初始化失败等。
        """
        # 延迟 import：减少 Ray worker 进程在 import 本模块时的依赖链长度
        import verl.trainer.main_ppo as main_ppo_mod

        from recipe.dual_agent.dual_trainer import MinimalDualAgentRayPPOTrainer

        # _orig_trainer_cls：保存 main_ppo 模块里当前的 RayPPOTrainer 引用（通常为 ray_trainer.RayPPOTrainer）
        _orig_trainer_cls = main_ppo_mod.RayPPOTrainer
        # 将模块全局 RayPPOTrainer 临时指向本 recipe 的 MinimalDualAgentRayPPOTrainer
        main_ppo_mod.RayPPOTrainer = MinimalDualAgentRayPPOTrainer
        try:
            # super().run(config)：
            #   参数 config 同上；
            #   行为：与官方 TaskRunner.run 完全一致（add_*_worker、validate_config、建 tokenizer/dataset、
            #         trainer = RayPPOTrainer(...) 实际构造的是上面的子类、init_workers()、fit()）。
            super().run(config)
        finally:
            # 无论 run 成功或异常，都恢复 main_ppo.RayPPOTrainer，避免其它代码 import 后看到错误类
            main_ppo_mod.RayPPOTrainer = _orig_trainer_cls
