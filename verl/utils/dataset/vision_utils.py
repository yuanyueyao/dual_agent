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

"""多模态数据预处理：与 ``RLHFDataset.maybe_filter_out_long_prompts``、AgentLoop 共用。

================================================================================
【教师导读 · 与 rl_dataset 的关系】
================================================================================
- **图像**：``process_image`` 把 parquet 里的 ``PIL.Image`` / ``{bytes: ...}`` / Qwen-VL 风格 dict 统一成
  RGB ``PIL.Image``，内部依赖 ``qwen_vl_utils.fetch_image``（与 Qwen2-VL / Qwen2.5-VL 生态对齐）。
- **视频**：``process_video`` 把 ``{"type":"video", "video": ...}`` 交给 ``fetch_video``，得到帧张量
  ``[T,3,H,W]``；可选返回 metadata / 采样 fps，供 ``processor(..., videos_kwargs=...)``。
- **MiniCPM-o**：``process_multi_modal_inputs_for_minicpmo`` 在 **已有** token 与 ``multi_modal_inputs`` 上
  调整 ``image_bound`` / ``pixel_values`` 布局，适配左 padding 与 ``cu_seqlens``。

【依赖】未安装 ``qwen_vl_utils`` 时，``process_image`` / ``process_video`` 在首次调用 import 处失败；
训练纯文本可完全不 import 本模块。
================================================================================
"""

from io import BytesIO
from typing import Optional

import torch
from PIL import Image


def process_image(image: dict | Image.Image, image_patch_size: int = 14) -> Image.Image:
    """将单张「训练数据里的图像字段」规范为 RGB ``PIL.Image``。

    【输入形态】
    1. ``PIL.Image``：直接 ``convert("RGB")``（含 RGBA/L 等）。
    2. ``dict`` 且含 ``bytes``：视为内存图像，写入 ``image["image"]=PIL.open(BytesIO(...))``；
       与 ``image`` 键互斥，避免重复指定。
    3. 其他 dict（如 ``{"url": ...}``、``{"path": ...}``）：交给 ``qwen_vl_utils.fetch_image``，
       ``image_patch_size`` 影响部分模型的分辨率/切块逻辑。

    【容错】带 ``image_patch_size`` 调用失败时 **无参重试** ``fetch_image(image)``，兼容旧版工具函数签名。

    Args:
        image: 来自 parquet 单列元素或 ``_build_messages`` 展开后的结构。
        image_patch_size: 与数据集 ``data.image_patch_size``、processor 期望一致（默认 14）。

    Returns:
        可直接传入 ``processor(images=...)`` 的 ``PIL.Image``。
    """
    from qwen_vl_utils import fetch_image

    if isinstance(image, Image.Image):
        return image.convert("RGB")

    if "bytes" in image:
        assert "image" not in image, "Cannot have both `bytes` and `image`"
        image["image"] = Image.open(BytesIO(image["bytes"]))

    try:
        ans = fetch_image(image, image_patch_size=image_patch_size)
    except Exception:
        ans = fetch_image(image)
    return ans


# 抛 ``NotImplementedError`` 时附带，指导用户如何组织 parquet 里的 video 字段（与 Qwen2-VL README 一致）
VIDEO_FORMAT_HELP = """Currently, we only support the video formats introduced in qwen2-vl.
Refer to https://github.com/QwenLM/Qwen2.5-VL?tab=readme-ov-file#using---transformers-to-chat.

eg.
{
    "type": "video",
    "video": [
        "file:///path/to/frame1.jpg",
        "file:///path/to/frame2.jpg"
    ]
}

{
    "type": "video",
    "video": "file:///path/to/video.mp4"
}
# Defaults to fps=2, min_frames=4, max_frames=768

{
    "type": "video",
    "video": "file:///path/to/video.mp4",
    "fps": 2,
    "min_frames": 1,
    "max_frames": 32
}
"""


def process_video(
    video: dict,
    image_patch_size: int = 14,
    nframes: Optional[int] = None,
    fps: Optional[float] = None,
    fps_min_frames: Optional[int] = None,
    fps_max_frames: Optional[int] = None,
    return_video_sample_fps: bool = False,
    return_video_metadata: bool = False,
):
    """将 Qwen-VL 风格的 ``video`` dict 解码为帧张量（及可选元数据）。

    【数据格式】必须至少含键 ``"video"``：可为单路径/URL 字符串，或帧路径列表；可选 ``fps`` / ``min_frames`` /
    ``max_frames`` / ``nframes`` 等，含义见 ``VIDEO_FORMAT_HELP`` 与 Qwen2.5-VL 文档。

    【采样参数优先级】
    - 若 ``video`` 内已写 ``nframes`` 或 ``fps``，则 **不再** 用函数参数 ``nframes``/``fps`` 覆盖（由 dict 说了算）。
    - 否则：函数参数 ``nframes`` 与 ``fps`` **二选一**（assert 互斥）；选 ``fps`` 时可再传 ``fps_min_frames`` /
      ``fps_max_frames`` 写入 dict。

    【返回值】类型由 ``qwen_vl_utils.fetch_video`` 决定：通常核心为 ``[T, 3, H, W]``；
    ``return_video_metadata=True`` 时多为 tuple，含 metadata 供 ``videos_kwargs["video_metadata"]``；
    ``return_video_sample_fps=True`` 时可能额外带采样 fps。调用方需与 rl_dataset / AgentLoop 当前 unpack 方式一致。

    Args:
        video: 单行样本中的视频描述 dict。
        image_patch_size: 与视觉编码 patch 对齐。
        nframes / fps / fps_min_frames / fps_max_frames: 缺省采样规则时注入 ``video`` 的键。
        return_video_sample_fps / return_video_metadata: 传给 ``fetch_video`` 的布尔开关。

    Returns:
        ``fetch_video`` 的返回值（张量或 tuple，取决于上述 bool 参数）。
    """
    from qwen_vl_utils import fetch_video

    if not isinstance(video, dict) or "video" not in video:
        raise NotImplementedError(VIDEO_FORMAT_HELP)
    assert nframes is None or fps is None, "Can't use both `nframes` or `fps`"

    # 浅拷贝：避免修改调用方持有的原始 dict（随后可能往 video 里塞 nframes/fps）
    video = dict(video)

    contains_sampling_rules = "nframes" in video or "fps" in video
    if not contains_sampling_rules:
        if nframes is not None:
            video["nframes"] = nframes
        elif fps is not None:
            video["fps"] = fps
            if fps_min_frames is not None:
                video["min_frames"] = fps_min_frames
            if fps_max_frames is not None:
                video["max_frames"] = fps_max_frames

    return fetch_video(
        video,
        image_patch_size=image_patch_size,
        return_video_sample_fps=return_video_sample_fps,
        return_video_metadata=return_video_metadata,
    )


def process_multi_modal_inputs_for_minicpmo(input_ids, attention_mask, position_ids, cu_seqlens, multi_modal_inputs):
    """按 MiniCPM-o 要求重排 ``multi_modal_inputs``，并并入当前 batch 的序列张量。

    【背景】batch 左 padding 时，视觉 token 在序列中的「边界」需减掉左侧 pad 长度，并加上 ``cu_seqlens``
    带来的偏移，否则图文对齐错位。

    【步骤概览】
    1. ``left_padding_length = argmax(attention_mask, dim=1)``：每行第一个有效 token 的位置 ≈ 左 pad 长。
    2. 对每条样本的 ``image_bound`` 做平移后与 ``cu_seqlens[i]`` 相加。
    3. 将各样本 ``pixel_values`` 列表 **展平** 成单层 list，``image_bound`` / ``tgt_sizes`` 用 ``vstack`` 合并。
    4. 把 ``input_ids``、``attention_mask``、``position_ids`` 写回 ``multi_modal_inputs``，外层再包 ``{"data": ...}``
       以符合该模型 forward 的数据结构约定。

    Args:
        input_ids / attention_mask / position_ids: 当前 micro-batch 的文本侧张量。
        cu_seqlens: cumulative sequence lengths（与 flash-attn / varlen 约定一致）。
        multi_modal_inputs: 含 ``image_bound``、``pixel_values``、``tgt_sizes`` 等键的字典。

    Returns:
        ``{"data": multi_modal_inputs}``，供后续引擎消费。
    """
    left_padding_length = torch.argmax(attention_mask, dim=1)
    image_bounds = []
    for i in range(len(multi_modal_inputs["image_bound"])):
        image_bound = (
            multi_modal_inputs["image_bound"][i].to(left_padding_length.device) - left_padding_length[i] + cu_seqlens[i]
        )
        image_bounds.append(image_bound)

    # Flatten pixel values list for MiniCPM-o processing
    pixel_values = []
    for i in range(len(multi_modal_inputs["pixel_values"])):
        pixel_values.extend([p for p in multi_modal_inputs["pixel_values"][i]])

    multi_modal_inputs["pixel_values"] = [pixel_values]
    multi_modal_inputs["image_bound"] = [torch.vstack(image_bounds)]
    multi_modal_inputs["tgt_sizes"] = [torch.vstack(multi_modal_inputs["tgt_sizes"])]
    multi_modal_inputs["input_ids"] = input_ids
    multi_modal_inputs["attention_mask"] = attention_mask
    multi_modal_inputs["position_ids"] = position_ids
    return {"data": multi_modal_inputs}
