# Copyright 2024 the verl recipe authors
#
# SPDX-License-Identifier: Apache-2.0
# 学习用示例；与主项目许可证一致。
"""
双智能体对抗 RL 与 verl 对接的 Trainer 子模块。

【路线图（与 tutorials / 你的计划对应）】
1. 第二套 ``RayWorkerGroup`` + 独立资源池，对应智能体 B；
2. ``fit()`` 内交替更新：frozen A 训 B / frozen B 训 A，配合 GRPO 的 ``uid`` 与 ``rollout.n``；
3. 两阶段生成：A ``generate_sequences`` 出题 → B 条件于题目生成答案 → 判分 → 写入各自 ``rm_scores``。

【本文件当前职责】
只提供 ``MinimalDualAgentRayPPOTrainer``：继承 ``RayPPOTrainer``，暂不改写数据流，
便于先跑通环境与配置，再逐步 override ``fit()``。
"""

from __future__ import annotations

from verl.trainer.ppo.ray_trainer import RayPPOTrainer


class MinimalDualAgentRayPPOTrainer(RayPPOTrainer):
    """
    双智能体 Recipe 用的最小 Trainer 包装类。

    【关于构造函数】
    未定义 ``__init__``，与父类完全相同。父类 ``RayPPOTrainer.__init__`` 主要参数含义如下
    （便于你在子类或外部 ``main_train`` 里对照日志）：

    Args（均由 ``TaskRunner.run`` 在构造时传入，此处仅作文档）:
        config:
            Hydra/OmegaConf 合并后的完整配置树；含 ``data``、``actor_rollout_ref``、
            ``algorithm``（如 advantage_estimator=GRPO）、``trainer`` 等。
        tokenizer:
            HuggingFace ``PreTrainedTokenizer``，与数据集编解码一致。
        role_worker_mapping:
            字典，键为 ``Role`` 枚举，值为已 ``ray.remote`` 的 Worker **类**；
            决定每种角色用哪个 Python Worker 类起 Ray Actor。
        resource_pool_manager:
            ``ResourcePoolManager``，内含各命名资源池的规格与 ``Role→池名`` 映射。
        ray_worker_group_cls:
            默认 ``RayWorkerGroup``；用于 ``spawn`` 时如何封装 RPC。
        processor:
            多模态时用；纯文本训练常为 ``None``。
        train_dataset / val_dataset:
            可选；为 ``None`` 时父类 ``_create_dataloader`` 会按 ``config.data`` 自建。
        collate_fn:
            DataLoader 的批整理函数；默认与 ``rl_dataset.collate_fn`` 一致。
        train_sampler:
            训练集采样器；课程学习时为自定义 ``AbstractSampler`` 子类。
        device_name:
            覆盖 ``config.trainer.device``（如 ``"cuda"``、``"npu"``）。
    """

    def fit(self) -> None:
        """
        训练主循环：当前实现为「打印说明 + 调用父类」。

        【父类 ``RayPPOTrainer.fit`` 大致阶段（便于你后续 override 时对照）】
        遍历 ``train_dataloader``：组 ``DataProto`` → 异步 ``generate_sequences`` →
        奖励（RM/规则）→ ``extract_reward`` →（可选）KL → ``compute_advantage`` →
        ``update_actor`` / ``update_critic`` → 指标与 checkpoint。

        Args:
            无额外参数（与父类签名一致）。所有超参来自 ``self.config``。

        Returns:
            None。训练结束或抛异常后返回。

        Note:
            后续若拆成「先训 A 再训 B」，常见写法是根据 ``self.global_steps`` 或配置里的
            ``dual_agent.active_player`` 分支调用两段生成与两段 ``update_actor``。
        """
        # ---------- 以下为「第一步」仅用于观测；不改变任何张量或 RPC ----------
        # 横幅日志：确认 TaskRunner 进程里构造的是本类而非基类 RayPPOTrainer
        print(
            "\n"
            "======================================================================\n"
            "[recipe.dual_agent] MinimalDualAgentRayPPOTrainer.fit()\n"
            "  · 第一步：训练逻辑与 RayPPOTrainer 完全相同（单策略、单 actor_rollout 组）。\n"
            "  · 下一步：在本类中 override 本方法，接入第二 WorkerGroup 与 A/B 交替更新。\n"
            "======================================================================\n"
        )
        # super().fit()：无参数；在父类中遍历 dataloader、调 WorkerGroup RPC（generate / update_actor 等）
        super().fit()
