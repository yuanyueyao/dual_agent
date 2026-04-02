# SPDX-License-Identifier: Apache-2.0
"""在 Driver 侧由 A 的生成结果拼 B 的 batch（``collate_fn`` 友好）。"""

from __future__ import annotations

import copy
from typing import Any

import numpy as np
import torch

from verl import DataProto


def _row_reward_model(batch: DataProto, i: int) -> dict:
    rm = batch.non_tensor_batch.get("reward_model", None)
    if rm is None:
        return {}
    row = rm[i]
    return dict(row) if isinstance(row, dict) else {}


def build_solver_rows_for_b(
    *,
    problems: list[str],
    base_batch: DataProto,
    n_b: int,
    problem_uids: list[str],
    user_template: str,
) -> list[dict]:
    """
    Args:
        problems: 每条 seed 上 A 生成的一道题（长度 = batch_size）。
        base_batch: 原始 DataLoader batch（已 ``from_single_dict``），取其 ``data_source`` / ``reward_model`` 等对齐到 expanded 行。
        n_b: 每道题 B 采样条数（GRPO 组大小）。
        problem_uids: 每道 seed 一个 uid 字符串，同一题的 n_b 条共享该 uid。
        user_template: 例如 ``"Solve the problem. Put the final answer in \\\\boxed{{}}.\\n\\n{problem}"``。

    Returns:
        长度 = ``len(problems) * n_b`` 的样本 list，可直接喂 ``collate_fn``。
    """
    rows: list[dict] = []
    bs = len(problems)
    ds = base_batch.non_tensor_batch.get("data_source", np.array(["unk"] * bs, dtype=object))
    for i in range(bs):
        prob = problems[i]
        uid = problem_uids[i]
        msg = user_template.format(problem=prob)
        rm_i = _row_reward_model(base_batch, i)
        for _ in range(n_b):
            row = {
                "raw_prompt": [{"role": "user", "content": msg}],
                "dummy_tensor": torch.tensor([0], dtype=torch.uint8),
                "data_source": ds[i] if hasattr(ds, "__getitem__") else "dual_agent",
                "reward_model": copy.deepcopy(rm_i),
                "extra_info": {"dual_agent": {"problem_uid": uid, "role": "solver"}},
            }
            rows.append(row)
    return rows


def attach_grpo_uid_and_rm_scores(
    batch: DataProto,
    *,
    uids: list[str],
    outcome_scores: list[float],
) -> None:
    """
    将 GRPO 所需 ``uid`` 与 **outcome** 写入 ``rm_scores``（末 token 打点，与 verl reward 管线一致）。

    Args:
        batch: 已含 ``responses`` / ``response_mask`` / ``attention_mask`` 的 ``DataProto``。
        uids: 与 batch 行数相同。
        outcome_scores: 每行一个标量奖励。
    """
    import torch as _torch

    batch.non_tensor_batch["uid"] = np.array(uids, dtype=object)
    rid = batch.batch["responses"].shape[1]
    rm = _torch.zeros_like(batch.batch["responses"], dtype=_torch.float32)
    for i, sc in enumerate(outcome_scores):
        rm[i, rid - 1] = float(sc)
    batch.batch["rm_scores"] = rm
