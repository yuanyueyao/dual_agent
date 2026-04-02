# SPDX-License-Identifier: Apache-2.0
"""双智能体判分：规则化 outcome，供 GRPO 的 ``rm_scores`` / ``token_level_scores`` 使用。"""

from __future__ import annotations

import re
from typing import Any


def _normalize_num(s: str) -> str | None:
    s = s.strip().replace(",", "")
    # GSM8K 风格 #### 后跟答案
    m = re.search(r"####\s*([^\n]+)", s)
    if m:
        s = m.group(1).strip()
    m2 = re.search(r"\\boxed\{([^}]*)\}", s)
    if m2:
        s = m2.group(1).strip()
    # 最后一个整数或小数
    nums = re.findall(r"[-+]?\d*\.?\d+", s.replace(",", ""))
    if not nums:
        return None
    return nums[-1].strip()


def score_answer(response_text: str, ground_truth: Any) -> float:
    """
    Args:
        response_text: 模型完整生成文本（decode 后）。
        ground_truth: 数据里 ``reward_model.ground_truth`` 或标量，会与提取数字比较。

    Returns:
        1.0 表示判对，0.0 表示判错（outcome reward for GRPO）。
    """
    if ground_truth is None:
        return 0.0
    gt = str(ground_truth).strip()
    pred_norm = _normalize_num(response_text)
    if pred_norm is None:
        return 0.0
    gt_norm = _normalize_num(gt) or gt
    try:
        return 1.0 if float(pred_norm) == float(gt_norm) else 0.0
    except ValueError:
        return 1.0 if pred_norm == gt_norm else 0.0
