# Copyright 2025 Bytedance Ltd. and/or its affiliates

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at

#     http://www.apache.org/licenses/LICENSE-2.0

# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""SFT / 监督微调侧数据集工具：变长序列的 NestedTensor 堆叠与 pad 模式枚举。

================================================================================
【教师导读 · 与 RL 的 rl_dataset.collate_fn 区别】
================================================================================
- 本模块面向 **SFT**（或需 NestedTensor / jagged 布局的训练），``SFTTensorCollator`` 可把变长 ``torch.Tensor``
  打成 ``torch.nested``，避免错误 pad 到固定长度。
- ``verl.utils.dataset.rl_dataset.collate_fn`` 面向 **RL**：tensor stack + 非 tensor 用 ``np.ndarray(object)``，
  供 ``DataProto`` 使用。二者 **不要** 混用在同一条数据管线，除非你明确下游期望的布局。

【依赖】``torch.nested``、``NonTensorData``（tensordict）；需较新 PyTorch 版本支持 jagged / nested_tensor_from_jagged。
================================================================================
"""

from enum import Enum

import torch
from tensordict.tensorclass import NonTensorData


class DatasetPadMode(str, Enum):
    """SFT DataLoader ``collate_fn`` 选择的填充/堆叠策略（与 ``SFTTensorCollator`` 搭配）。"""

    # 右 pad 或左右 pad：走 PyTorch ``default_collate``（要求 pad 后等长或已是等长 tensor）
    RIGHT = "right"
    LEFT_RIGHT = "left_right"
    # 不 pad：变长序列用 NestedTensor / jagged 表示（见 ``collate_variable_batch``）
    NO_PADDING = "no_padding"


class SFTTensorCollator:
    """
    SFT 用 ``collate_fn``：按 ``pad_mode`` 在「default 堆叠」与「NestedTensor 变长」之间切换。

    【中文】
    - ``NO_PADDING``：调用 ``collate_variable_batch``，1D/2D+ tensor 走不同 nested 路径；非 tensor 用 ``NonTensorData`` 包一层再 stack。
    - ``RIGHT`` / ``LEFT_RIGHT``：假定 Dataset 已把样本 pad 到可 ``default_collate``，直接 stack。
    """

    def __init__(self, pad_mode: DatasetPadMode = DatasetPadMode.LEFT_RIGHT):
        self.pad_mode = pad_mode

    def __call__(self, batch: list[dict[str, any]]) -> dict[str, any]:
        if self.pad_mode == DatasetPadMode.NO_PADDING:
            return self.collate_variable_batch(batch)
        elif self.pad_mode in [DatasetPadMode.RIGHT, DatasetPadMode.LEFT_RIGHT]:
            from torch.utils.data import default_collate

            return default_collate(batch)
        else:
            raise NotImplementedError(f"pad_mode {self.pad_mode} not implemented")

    def collate_variable_batch(self, batch: list[dict[str, any]]) -> dict[str, any]:
        """
        将 list[dict] 合并为单 batch dict；**逐 key** 判断类型后堆叠。

        【tensor · dim>=2】例如 ``position_ids`` 形状 ``(num_heads, seq_len)``：各样本 ``seq_len`` 可不同。
        在 **最后一维** 上 ``cat`` 拼成一长条，再用 ``lengths`` / ``offsets`` 调 ``nested_tensor_from_jagged``，
        避免「全员 seq_len 相同时 jagged 维歧义」。``_ragged_idx = 2`` 为内部标记 rag 维（与 PyTorch nested 约定相关）。

        【tensor · 1D 等】``as_nested_tensor(..., layout=torch.jagged)`` 直接由 list of 1D tensor 建 jagged nested。

        【非 tensor】``NonTensorData`` 包装后 ``torch.stack``，保留 Python 标量/字符串等到 batch 维。

        Args:
            batch: 单条样本 dict 列表，各 dict 键集合取并集后逐 key 处理。

        Returns:
            合并后的 batch dict，变长列为 nested tensor。
        """

        final_batch = {}

        tensor_keys = set().union(*(d.keys() for d in batch))

        for key in tensor_keys:
            if isinstance(batch[0][key], torch.Tensor):
                tensors = [item[key] for item in batch]
                if tensors[0].dim() >= 2:
                    # 多维且在最后一维变长：jagged 用 offsets 描述每条样本在 cat 后的切片
                    values = torch.cat(tensors, dim=-1)
                    lengths = torch.tensor([t.shape[-1] for t in tensors])
                    offsets = torch.zeros(len(tensors) + 1, dtype=torch.long)
                    torch.cumsum(lengths, dim=0, out=offsets[1:])
                    final_batch[key] = torch.nested.nested_tensor_from_jagged(values, offsets=offsets)
                    final_batch[key]._ragged_idx = 2
                else:
                    final_batch[key] = torch.nested.as_nested_tensor(tensors, layout=torch.jagged)
            else:
                tensors = [NonTensorData(item.get(key)) for item in batch]
                final_batch[key] = torch.stack(tensors, dim=0)

        return final_batch
