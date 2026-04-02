# SPDX-License-Identifier: Apache-2.0
"""启动前补全 ``dual_agent`` / ``actor_rollout_ref_b`` 默认值（可在 YAML 或 CLI 覆盖）。"""

from __future__ import annotations

from omegaconf import OmegaConf, open_dict


def prepare_dual_agent_config(config) -> None:
    """
    Args:
        config: Hydra DictConfig；原地修改。

    Note:
        若未配置 ``actor_rollout_ref_b``，则 deep-copy ``actor_rollout_ref``（两智能体可再各自改 ``model.path``）。
    """
    with open_dict(config):
        if "dual_agent" not in config or config.dual_agent is None:
            config.dual_agent = OmegaConf.create({})
        da = config.dual_agent
        da.setdefault("enabled", False)
        da.setdefault("rollout_n_a", 4)
        da.setdefault("rollout_n_b", 4)
        da.setdefault("start_with_player_b", True)
        da.setdefault(
            "solver_prompt_template",
            "Solve the following problem. Put only the final numeric answer in \\boxed{{}}.\n\n{problem}",
        )
        da.setdefault("actor_b_n_gpus_per_node", config.trainer.n_gpus_per_node)
        da.setdefault("actor_b_nnodes", config.trainer.nnodes)
        if "actor_rollout_ref_b" not in config or config.actor_rollout_ref_b is None:
            config.actor_rollout_ref_b = OmegaConf.create(
                OmegaConf.to_container(config.actor_rollout_ref, resolve=True)
            )
