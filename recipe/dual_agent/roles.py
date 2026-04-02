# Copyright 2024 the verl recipe authors
# SPDX-License-Identifier: Apache-2.0
"""双智能体 Recipe 专用 Role：在不动上游 ``verl.trainer.ppo.utils.Role`` 的前提下扩展第二套 ActorRollout。"""

from __future__ import annotations

from verl.trainer.ppo.utils import Role


class DualAgentRole(Role):
    """继承官方 Role，仅增加 ``ActorRolloutB``，映射名 ``actor_rollout_b``（用于 WG 前缀与 checkpoint 子目录）。"""

    ActorRolloutB = 9

    def _get_role_string(self):
        if self is DualAgentRole.ActorRolloutB:
            return "actor_rollout_b"
        return super()._get_role_string()
