# Copyright 2024 Bytedance Ltd. and/or its affiliates
# Copyright 2023-2024 SGLang Team
# Copyright 2025 ModelBest Inc. and/or its affiliates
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

"""RL 训练用数据集：Parquet/JSON 读入、chat 模板、长度过滤、多模态；与 Ray 无关。

================================================================================
【教师导读 · 本文件在整条训练链路中的位置】
================================================================================

1. **谁创建它**：``verl.trainer.main_ppo.create_rl_dataset`` 调用 ``get_dataset_class(data_config)``
   得到类（默认 ``RLHFDataset``），再传入 ``data_files / tokenizer / processor / config`` 实例化。

2. **它产什么**：``__getitem__(i)`` 返回 **一条** ``dict``（**不是**已带 model response 的完整 RL 轨迹）。
   多数字段来自数据行；``raw_prompt`` 由 ``_build_messages`` 把占位符展开成 processor 可用的 message 结构；
   ``dummy_tensor`` 是为兼容旧版 ``DataProto`` 非空 ``batch`` 的权宜之计（见 ``__getitem__`` 内 TODO）。

3. **谁消费它**：``torch.utils.data.DataLoader`` + 本文件的 ``collate_fn`` → Trainer 里 ``DataProto.from_single_dict``。
   **真正生成 response** 在 Ray Worker 的 rollout / AgentLoop，不在 Dataset 里。

4. **与 config 的关系**：``config`` 为 Hydra 的 ``DictConfig``；字段多用 ``config.get(key, default)``，
   与 ``verl/trainer/config/ppo_trainer.yaml`` 里 ``data:`` 段对应。

================================================================================
【import 区 · 各依赖分工】
================================================================================
  copy / logging / os / re / traceback — 深拷贝路径列表、日志、路径展开、消息里 <image> 切分、过滤异常栈
  defaultdict — collate 时分桶 tensor vs 非 tensor
  BytesIO — 从 parquet 里 bytes 字段构造 PIL.Image
  datasets — HuggingFace datasets：读 parquet/json 并 ``filter`` 多进程过滤
  numpy / torch — 随机子采样索引、collate stack、dummy_tensor
  DictConfig, ListConfig — 配置类型；ListConfig 可与 list 一样参与 isinstance
  PIL.Image — 多模态图像 RGB 转换
  Dataset — 自定义数据集基类；``get_dataset_class`` 校验自定义类必须继承它
  PreTrainedTokenizer, ProcessorMixin — 纯文本 tokenizer / 多模态 processor 类型注解
"""

import copy
import logging
import os
import re
import traceback
from collections import defaultdict
from io import BytesIO
from typing import Optional

import datasets
import numpy as np
import torch
from omegaconf import DictConfig, ListConfig
from PIL import Image
from torch.utils.data import Dataset
from transformers import PreTrainedTokenizer, ProcessorMixin

from verl.utils.import_utils import load_extern_object
from verl.utils.tokenizer import normalize_token_ids

logger = logging.getLogger(__name__)


def collate_fn(data_list: list[dict]) -> dict:
    """
    将 DataLoader 采样的 **list[单条样本 dict]** 合并成 **一个 batch dict**。

    【为何不用 PyTorch 默认 collate】
    默认 collate 会把「可转为 tensor 的数值」自动 stack，字符串/嵌套 list 等行为与 verl 不一致。
    这里约定：**凡是 ``torch.Tensor`` → 按 key 在 dim=0 stack**；**其余类型 → ``np.ndarray(dtype=object, shape=(B,))``，
    每个元素仍是 Python 对象（如 ``raw_prompt`` list、路径字符串、dict）**。
    这样上层 ``DataProto.from_single_dict`` 可以把 Tensor 放进 ``batch``（TensorDict），
    非 Tensor 放进 ``non_tensor_batch``，与 Ray RPC、rollout 字段约定对齐。

    【注意】
    同一 key 在所有样本中类型应一致；若某条缺 key，应用前需在 Dataset 里补全，否则 stack/fromiter 会错位。

    Args:
        data_list: 长度 = batch_size；每个元素是 ``__getitem__`` 返回的 dict。

    Returns:
        合并后的 dict：tensor 值为 ``(B, *dims)``；非 tensor 值为长度为 B 的 object 数组。
    """
    tensors = defaultdict(list)
    non_tensors = defaultdict(list)

    for data in data_list:
        for key, val in data.items():
            if isinstance(val, torch.Tensor):
                tensors[key].append(val)
            else:
                # list / dict / str / None 等：保持 Python 引用，不做 np.stack（形状不统一）
                non_tensors[key].append(val)

    for key, val in tensors.items():
        # 要求同 key 各样本 tensor 除 batch 维外 shape 一致
        tensors[key] = torch.stack(val, dim=0)

    for key, val in non_tensors.items():
        # fromiter 比先 list 再 array 略省内存；dtype=object 才能存任意 Python 对象
        non_tensors[key] = np.fromiter(val, dtype=object, count=len(val))

    return {**tensors, **non_tensors}


class RLHFDataset(Dataset):
    """
    从 Parquet / JSON / JSONL 加载 RLHF 风格数据，构建 **prompt 侧** 样本供 PPO/GRPO 等使用。

    【生命周期（构造函数里顺序很重要）】
    1. 解析 ``config`` 到实例字段；
    2. ``_download``：远程路径 → 本地缓存（可选 shm）；
    3. ``_read_files_and_tokenize``：``datasets.load_dataset`` 合并多文件 → 可选子采样 → 可选按 token 长度过滤。

    【本类 **不做** 的事】
    - 不在此调用策略网络生成 ``responses``；那是 rollout worker / AgentLoop 的职责。
    - 默认 ``__getitem__`` **不**返回 ``input_ids`` 张量（与部分旧教程不同）；当前实现主要返回 ``raw_prompt`` 等，
      由后续链路（AgentLoop）再 ``apply_chat_template`` + tokenize。若你自定义 Dataset，需与 collate、Trainer 约定一致。

    【多模态】
    当 ``processor is not None`` 时，长度过滤与 ``_build_messages`` 会走图像/视频分支；占位符 ``<image>`` / ``<video>``
    须在 ``prompt_key`` 指向的 message 文本中出现，且与 ``image_key`` / ``video_key`` 列元素个数一致。

    Args:
        data_files: 单个路径或路径列表；支持 ``hdfs://``（经 ``copy_to_local``）、本地路径。
        tokenizer: 文本 tokenizer；无 processor 时长度统计用 ``apply_chat_template(..., tokenize=True)``。
        config: ``data`` 配置节点（DictConfig）。
        processor: 多模态处理器；纯文本训练可为 ``None``。
        max_samples: ``>0`` 时在合并后、过滤前子采样；``<=0`` 表示用全量（在实现里仅 ``>0`` 触发子采样）。
    """

    def __init__(
        self,
        data_files: str | list[str],
        tokenizer: PreTrainedTokenizer,
        config: DictConfig,
        processor: Optional[ProcessorMixin] = None,
        max_samples: int = -1,
    ):
        # Hydra 可能给 ListConfig，与 list 一并视为「多文件列表」
        if not isinstance(data_files, list | ListConfig):
            data_files = [data_files]

        # 深拷贝：避免调用方事后 mutate 列表影响 Dataset；original 专供 resume 时回到「逻辑路径」再下缓存
        self.data_files = copy.deepcopy(data_files)
        self.original_data_files = copy.deepcopy(data_files)
        self.tokenizer = tokenizer
        self.processor = processor
        self.max_samples = max_samples
        self.config = config

        # ---------- 路径与列名（与 parquet 字段对齐）----------
        self.cache_dir = os.path.expanduser(config.get("cache_dir", "~/.cache/verl/rlhf"))
        self.prompt_key = config.get("prompt_key", "prompt")
        # 多模态列：默认 "images" / "videos"，可与数据表字段不一致时用 config 覆盖
        self.image_key = config.get("image_key", "images")
        self.video_key = config.get("video_key", "videos")
        self.image_patch_size = config.get("image_patch_size", 14)

        # ---------- 长度与截断策略 ----------
        self.max_prompt_length = config.get("max_prompt_length", 1024)
        # 以下字段在部分 recipe/子类中使用；本文件默认 __getitem__ 不区分二者，仍以 raw_prompt 为主
        self.return_raw_chat = config.get("return_raw_chat", False)
        self.return_full_prompt = config.get("return_full_prompt", False)
        # truncation 字段保留供扩展；当前过滤主逻辑是「超长整行丢弃」而非截断到固定长
        self.truncation = config.get("truncation", "error")
        self.filter_overlong_prompts = config.get("filter_overlong_prompts", True)
        # 传给 tokenizer/processor.apply_chat_template 的额外关键字（如 chat_template 名）
        self.apply_chat_template_kwargs = config.get("apply_chat_template_kwargs", {})

        # ---------- 工具调用（与 ToolAgentLoop 对齐）----------
        self.tool_config_path = config.get("tool_config_path", None)
        self.tool_schemas = None
        if self.tool_config_path:
            try:
                from verl.tools.utils.tool_registry import initialize_tools_from_config

                tool_list = initialize_tools_from_config(self.tool_config_path)
                # 与 ToolAgentLoop 一致：OpenAI-style tools 以 plain dict 交给 apply_chat_template(..., tools=...)
                self.tool_schemas = [
                    tool.tool_schema.model_dump(exclude_unset=True, exclude_none=True) for tool in tool_list
                ]
            except Exception as e:
                logger.warning("Failed to initialize tools from %s: %s", self.tool_config_path, e)
                self.tool_schemas = None

        # ---------- 过滤并行度与缓存介质 ----------
        self.num_workers = config.get("filter_overlong_prompts_workers", max(1, os.cpu_count() // 4))
        self.num_workers = min(self.num_workers, os.cpu_count()) if self.num_workers is not None else None
        self.use_shm = config.get("use_shm", False)
        # 可注入自定义模板函数（字符串模块路径由上层解析）；本类未直接调用，供子类或外部工具链使用
        self.chat_template_func = config.get("chat_template_func", None)
        self.need_tools_kwargs = config.get("need_tools_kwargs", False)
        # 本文件内未读取；保留与 YAML 兼容，便于子类按行过滤 prompt
        self.filter_prompts = config.get("filter_prompts", True)
        # True 表示 checkpoint 里序列化了完整 dataframe（旧格式）；False 表示只存元数据，resume 时重新读 parquet
        self.serialize_dataset = False
        # 控制是否在样本中带多模态张量等；当前 __getitem__ 未分支使用该标志，多模态主要在 AgentLoop 消费 raw_prompt
        self.return_multi_modal_inputs = config.get("return_multi_modal_inputs", True)
        self.shuffle = config.get("shuffle", False)
        self.seed = config.get("seed")

        self._download()
        self._read_files_and_tokenize()

    def _download(self, use_origin_parquet=False):
        """把 ``data_files`` 中每一条路径变为本地可读路径（原地写入 ``self.data_files``）。

        【参数】``use_origin_parquet=False``：用当前 ``self.data_files``（可能已是上次的本地路径）；
        ``True``：用 ``original_data_files`` 再下一遍缓存，供 **resume** 从「原始逻辑路径」重新拉数。

        【实现】委托 ``verl.utils.fs.copy_to_local``：HDFS/远程会加锁拷贝；本地路径通常原样返回。
        """
        from verl.utils.fs import copy_to_local

        data_files = self.data_files if not use_origin_parquet else self.original_data_files
        for i, parquet_file in enumerate(data_files):
            self.data_files[i] = copy_to_local(src=parquet_file, cache_dir=self.cache_dir, use_shm=self.use_shm)

    def _read_files_and_tokenize(self):
        """合并所有数据文件为单个 ``datasets.Dataset``，子采样，再按配置做超长过滤。

        【注意】函数名叫 tokenize 是历史遗留：此处 **不把整表 token 化存盘**，只在 ``maybe_filter_out_long_prompts``
        里按需算长度。真正 tokenize 常在训练/rollout 阶段。
        """
        dataframes = []
        for parquet_file in self.data_files:
            if parquet_file.endswith(".parquet"):
                # HF datasets 把单个 parquet 当一个 split；默认取 "train" 这一 split 名
                dataframe = datasets.load_dataset("parquet", data_files=parquet_file)["train"]
            elif parquet_file.endswith(".json") or parquet_file.endswith(".jsonl"):
                dataframe = datasets.load_dataset("json", data_files=parquet_file)["train"]
            else:
                raise ValueError(f"Unsupported file format: {parquet_file}")
            dataframes.append(dataframe)
        # 多文件沿样本维拼接；要求 schema 兼容（列名、类型一致）
        self.dataframe: datasets.Dataset = datasets.concatenate_datasets(dataframes)

        total = len(self.dataframe)
        print(f"dataset len: {len(self.dataframe)}")

        if self.max_samples > 0 and self.max_samples < total:
            if self.shuffle:
                # 固定 seed 可使多机/多次运行子采样一致（仍依赖后续 DataLoader shuffle 是否另设 seed）
                rngs_args = (self.seed,) if self.seed is not None else ()
                rng = np.random.default_rng(*rngs_args)
                indices = rng.choice(total, size=self.max_samples, replace=False)
            else:
                # 取前 max_samples 条（顺序与子集可复现）
                indices = np.arange(self.max_samples)
            self.dataframe = self.dataframe.select(indices.tolist())
            print(f"selected {self.max_samples} random samples out of {total}")

        self.dataframe = self.maybe_filter_out_long_prompts(self.dataframe)

    def maybe_filter_out_long_prompts(self, dataframe: datasets.Dataset = None):
        """若开启 ``filter_overlong_prompts``，用 ``datasets.Dataset.filter`` 删除超长样本。

        【长度定义】
        - 有 ``processor``：尽量模拟真实多模态输入（图/视频经 ``vision_utils`` 处理后再走 processor），
          再数 ``input_ids`` 长度；纯文本分支用 ``processor.tokenizer`` 只编文本。
        - 无 ``processor``：对 ``doc[prompt_key]`` 做 ``tokenizer.apply_chat_template(..., tokenize=True)``，
          再用 ``normalize_token_ids`` 统一成 list 算 ``len``。

        【异常样本】单条解析失败时打印栈并返回 ``max_prompt_length + 1``，使该条被 filter **剔除**（保守策略，避免坏行卡死训练）。

        【并行】``num_proc=self.num_workers``：多进程 filter；Windows/部分环境需注意 datasets 对多进程的要求。

        Args:
            dataframe: 默认使用 ``self.dataframe``；参数保留为兼容子类/外部传入。
        """
        if dataframe is None:
            dataframe = self.dataframe

        if self.filter_overlong_prompts:
            tokenizer = self.tokenizer
            processor = self.processor
            prompt_key = self.prompt_key
            image_key = self.image_key
            video_key = self.video_key

            if processor is not None:
                from verl.utils.dataset.vision_utils import process_image, process_video

                def doc2len(doc) -> int:
                    try:
                        # 注意：_build_messages 会 pop 掉 image_key/video_key，filter 过程中会改 doc（datasets 每行通常只算一次）
                        messages = self._build_messages(doc)
                        apply_kwargs = dict(**self.apply_chat_template_kwargs)
                        if self.tool_schemas is not None:
                            apply_kwargs["tools"] = self.tool_schemas

                        # 先得到「含 generation 标记」的纯文本 prompt 字符串，再决定只编文本还是连图视频一起喂 processor
                        raw_prompt = self.processor.apply_chat_template(
                            messages, add_generation_prompt=True, tokenize=False, **apply_kwargs
                        )
                        if image_key in doc and doc[image_key]:
                            images = [
                                process_image(image, image_patch_size=self.image_patch_size) for image in doc[image_key]
                            ]
                        else:
                            images = None

                        if video_key in doc and doc[video_key]:
                            videos, video_metadata = zip(
                                *[
                                    process_video(
                                        video, image_patch_size=self.image_patch_size, return_video_metadata=True
                                    )
                                    for video in doc[video_key]
                                ],
                                strict=True,
                            )
                            videos = list(videos)
                            video_metadata = list(video_metadata)
                            videos_kwargs = {"video_metadata": video_metadata, "do_sample_frames": False}
                        else:
                            videos = None
                            videos_kwargs = {}

                        if images is None and videos is None:
                            # 与多模态分支一致：add_special_tokens=False 避免 tokenizer 再插一遍特殊符导致长度漂移
                            return len(
                                processor.tokenizer(
                                    text=raw_prompt,
                                    add_special_tokens=False,
                                    return_attention_mask=False,
                                )["input_ids"]
                            )
                        else:
                            # batch 维为 1：与推理时 ``text=[raw_prompt]`` 对齐；长度取 [0] 即本条样本 token 数
                            return len(
                                processor(text=[raw_prompt], images=images, videos=videos, videos_kwargs=videos_kwargs)[
                                    "input_ids"
                                ][0]
                            )
                    except Exception:
                        print("Error processing one of the samples, skipping...")
                        traceback.print_exc()
                        return self.max_prompt_length + 1

            else:

                def doc2len(doc) -> int:
                    try:
                        apply_kwargs = dict(**self.apply_chat_template_kwargs)
                        if self.tool_schemas is not None:
                            apply_kwargs["tools"] = self.tool_schemas

                        # 显式 tokenize=True 并剔除会干扰返回类型的 kwargs，避免不同 transformers 版本默认行为变化
                        apply_kwargs.pop("tokenize", None)
                        apply_kwargs.pop("return_dict", None)
                        apply_kwargs.pop("return_tensors", None)

                        tokenized_prompt = tokenizer.apply_chat_template(
                            doc[prompt_key], add_generation_prompt=True, tokenize=True, **apply_kwargs
                        )
                        # HF 可能返回 list / BatchEncoding / 嵌套 list；统一后再 len
                        return len(normalize_token_ids(tokenized_prompt))
                    except Exception:
                        print("Error processing one of the samples, skipping...")
                        traceback.print_exc()
                        return self.max_prompt_length + 1

            # filter 为逐行谓词；多进程时 doc 为普通 dict（子进程反序列化得到的副本）
            dataframe = dataframe.filter(
                lambda doc: doc2len(doc) <= self.max_prompt_length,
                num_proc=self.num_workers,
                desc=f"Filtering prompts longer than {self.max_prompt_length} tokens",
            )

            print(f"filter dataset len: {len(dataframe)}")
        return dataframe

    def resume_dataset_state(self):
        """从 checkpoint 恢复时由 Trainer 调用：决定是否重新下载/扫表。

        【逻辑】``serialize_dataset = not hasattr(self, "original_data_files")``。
        - **有** ``original_data_files``（当前版本 ``__init__`` 总会设置）→ ``serialize_dataset=False`` →
          走 ``_download(use_origin_parquet=True)`` + ``_read_files_and_tokenize()``，与磁盘数据重新对齐。
        - **无** 该属性（极旧 ckpt 反序列化出来可能缺字段）→ ``serialize_dataset=True`` → **不**重建表，
          依赖 pickle 里自带的 ``dataframe``，并打印建议从头训的警告。

        【教学提示】新作业应依赖「路径 + 缓存」而非 pickle 整表，减少 ckpt 体积与版本不兼容。
        """
        self.serialize_dataset = not hasattr(self, "original_data_files")
        if not self.serialize_dataset:
            self._download(use_origin_parquet=True)
            self._read_files_and_tokenize()
        else:
            print(r"old dataloader ckpt file is used, please train from scratch for better ckpt performance")

    def __getstate__(self):
        """pickle 训练状态时：默认 **不** 序列化 ``dataframe``（太大且 Arrow 表 pickle 笨重）。

        当 ``serialize_dataset=True``（旧 resume 路径）时整包 ``__dict__`` 拷贝，包含 dataframe。
        """
        if not self.serialize_dataset:
            state = self.__dict__.copy()

            if "dataframe" in state:
                del state["dataframe"]
            return state

        return self.__dict__.copy()

    def __len__(self):
        """Dataset 标准接口：当前内存中 ``self.dataframe`` 的行数（过滤与子采样之后）。"""
        return len(self.dataframe)

    def _build_messages(self, example: dict):
        """把 ``prompt_key`` 里的 chat messages 从「带占位符的字符串 content」展开成多模态 content 列表。

        【输入约定】
        - ``example[prompt_key]``：OpenAI 风格 message 列表，其中 ``role/user/assistant`` 等照常；
          用户文本里可出现字面量 ``<image>``、``<video>``，顺序与列里媒体条数一一对应。
        - ``example[image_key]`` / ``example[video_key]``：与占位符数量匹配的列表；缺列时用 ``pop(..., None) or []``。

        【输出】**原地修改** ``message["content"]``：由 str 变为 list[dict]，元素含 ``type: text|image|video``。
        HF ``ProcessorMixin.apply_chat_template`` 要求这种结构化 content 才能正确插入视觉 token。

        【图像格式】支持 ``PIL.Image``（转 RGB）或 ``dict``（常见 parquet 嵌套；若含 ``bytes`` 则解码为 PIL）。

        【副作用】``example.pop`` 会移除 ``image_key``/``video_key``，避免把大对象重复留在 row_dict 顶层
        （若后续还要用原列，需在调用方拷贝 example）。

        Args:
            example: 数据集中的一行（mutable dict）。

        Returns:
            展开后的 messages 列表（与 ``example[prompt_key]`` 同一对象，已就地改 content）。
        """
        messages: list = example[self.prompt_key]
        # 图/视频混合数据集中，某一列可能不存在：pop 得 None，用 or [] 统一成可迭代
        images = example.pop(self.image_key, None) or []
        videos = example.pop(self.video_key, None) or []

        image_offset, video_offset = 0, 0
        for message in messages:
            if not images and not videos:
                continue
            assert self.processor is not None, "processor is needed to process image and video"

            content = message["content"]
            if not isinstance(content, str):
                # 已是 list[dict] 等结构则跳过（兼容预处理好的多模态消息）
                continue

            content_list = []
            # 捕获分隔符，保留顺序：例如 "看图<image>再看视频<video>" → 文本段与占位符交替
            segments = re.split("(<image>|<video>)", content)
            segments = [item for item in segments if item != ""]
            for segment in segments:
                if segment == "<image>":
                    assert image_offset < len(images), f"image_offset {image_offset} >= len(images) {len(images)}"
                    image = images[image_offset]
                    if isinstance(image, Image.Image):
                        image = image.convert("RGB")
                        content_list.append({"type": "image", "image": image})
                    elif isinstance(image, dict):
                        if "bytes" in image:
                            image["image"] = Image.open(BytesIO(image["bytes"]))
                        content_list.append({"type": "image", **image})
                    else:
                        raise TypeError(f"image must be dict or PIL.Image, unsupported image type: {type(image)}")
                    image_offset += 1
                elif segment == "<video>":
                    assert video_offset < len(videos), f"video_offset {video_offset} >= len(videos) {len(videos)}"
                    content_list.append({"type": "video", **videos[video_offset]})
                    video_offset += 1
                else:
                    content_list.append({"type": "text", "text": segment})
            message["content"] = content_list

        # 占位符数量必须与媒体列表长度完全一致，否则静默错位更难查
        assert image_offset == len(images), f"image_offset {image_offset} != len(images) {len(images)}"
        assert video_offset == len(videos), f"video_offset {video_offset} != len(videos) {len(videos)}"
        return messages

    def __getitem__(self, item):
        """取第 ``item`` 条样本，返回 **dict**（DataLoader 再 collate）。

        【当前设计（与 AgentLoop 分工）】
        不在 Dataset 里调用 ``apply_chat_template`` 做最终 tokenization；只构造 ``raw_prompt``（messages 列表），
        供 rollout / ``SingleTurnAgentLoop`` 等在与线上推理一致的路径里再模板化与编码。

        【返回字段（核心）】
        - ``raw_prompt``: ``_build_messages`` 结果；多模态时已展开占位符。
        - ``dummy_tensor``: 形状 ``(1,)`` 的 uint8 占位，避免历史上 ``DataProto.batch`` 不能为空；待协议废弃后可删。
        - ``index`` / ``tools_kwargs`` / ``interaction_kwargs``: 从 ``extra_info`` 嵌套 dict 抽出到顶层，
          方便 collate 进 ``non_tensor_batch``；工具调用场景下 ``tools_kwargs`` 可能为空，会打 warning。

        【数据行注意】``self.dataframe[item]`` 返回的是 **视图/拷贝行为取决于 datasets 版本** 的字典;
        我们原地写入键，若需线程安全由 DataLoader ``num_workers`` 配置保证（通常每 worker 独立进程）。

        Args:
            item: 整数下标，0 <= item < len(self)。

        Returns:
            单条样本 dict，键会被 ``collate_fn`` 合并到 batch。
        """
        row_dict: dict = self.dataframe[item]
        row_dict["raw_prompt"] = self._build_messages(row_dict)

        # TODO(wuxibin): We still need a dummy tensor to make sure DataProto.batch is not empty.
        # Remove this after deprecate DataProto by TensorDict.
        row_dict["dummy_tensor"] = torch.tensor([0], dtype=torch.uint8)

        if "extra_info" not in row_dict or row_dict["extra_info"] is None:
            row_dict["extra_info"] = dict()
        index = row_dict.get("extra_info", {}).get("index", 0)
        tools_kwargs = row_dict.get("extra_info", {}).get("tools_kwargs", {})
        interaction_kwargs = row_dict.get("extra_info", {}).get("interaction_kwargs", {})
        need_tools_kwargs = row_dict.get("extra_info", {}).get("need_tools_kwargs", self.need_tools_kwargs)
        if need_tools_kwargs and not tools_kwargs:
            logger.warning("tools_kwargs is empty for index %s, data source: %s", index, row_dict["data_source"])
        row_dict["index"] = index
        row_dict["tools_kwargs"] = tools_kwargs
        row_dict["interaction_kwargs"] = interaction_kwargs
        return row_dict

    @classmethod
    async def process_vision_info(
        cls,
        messages: list[dict],
        image_patch_size,
        config: DictConfig,
    ) -> tuple[list[Image.Image], list[tuple[torch.Tensor, dict]]]:
        """从已展开占位符的 ``messages`` 里抽出 PIL 图列表与 (视频张量, metadata) 列表。

        【调用方】典型为 AgentLoop（如 ``SingleTurnAgentLoop``）：在 ``processor.apply_chat_template`` 之前执行，
        与 Qwen-VL 系列工具函数对齐。若自定义数据格式，可子类化 ``RLHFDataset`` 并 **覆盖** 本方法。

        【依赖】``qwen_vl_utils.process_vision_info``：未安装或消息结构不兼容会在 import/运行时失败，
        需保证环境与数据与 Qwen-VL 工具链一致。

        【注意】方法为 ``async`` 以便将来接异步 IO；当前实现内部可为同步，仍应用 ``await`` 调用。

        Args:
            messages: 即 ``__getitem__`` 得到的 ``raw_prompt``（content 已为 list[dict]）。
            image_patch_size: 与数据集 ``image_patch_size`` 一致，传给底层视觉处理。
            config: 预留；子类扩展时可读 ``data`` 配置。

        Returns:
            images: PIL 图像列表。
            videos: 每项为 ``(tensor, video_metadata)``，供 ``processor(..., videos_kwargs=...)`` 使用。
        """
        from qwen_vl_utils import process_vision_info

        images, videos = process_vision_info(messages, image_patch_size=image_patch_size, return_video_metadata=True)
        return images, videos

    def split(self, num_splits: int):
        """把当前 ``dataframe`` **顺序切分** 为 ``num_splits`` 个子集，每份包装成独立 ``RLHFDataset``。

        【用途】多验证集、按卡划分评测、或实验性数据并行采样时，避免重复执行昂贵下载/过滤。

        【尾部丢弃】若 ``len(dataframe) % num_splits != 0``，会 **丢弃最后余数条** 使每份等长（打 warning）。
        需要「不丢样本」应在构造 ``num_splits`` 或上游子采样时保证整除。

        【实现细节】新 ``RLHFDataset`` 仍会跑 ``__init__``（再次 ``_download`` + ``_read_files_and_tokenize``），
        随后用 ``split_dataset.dataframe = split_dataframe`` **覆盖** 为子区间，并同步 ``serialize_dataset`` /
        ``original_data_files``，避免子集误走全量表。

        Args:
            num_splits: 正整数段数。

        Returns:
            长度为 ``num_splits`` 的 ``RLHFDataset`` 列表。

        Raises:
            ValueError: 参数非法、空表、或 dataframe 为 None。
            AttributeError: 未成功初始化 ``dataframe``。
        """
        if not isinstance(num_splits, int) or num_splits <= 0:
            raise ValueError(f"num_splits must be a positive integer, got {num_splits}")

        if not hasattr(self, "dataframe"):
            raise AttributeError(
                "dataframe not found in RLHFDataset\n"
                "reason: _read_files_and_tokenize() not called or Parquet file loading failed"
            )
        if self.dataframe is None:
            raise ValueError("RLHFDataset dataframe 为 None!")

        total_samples = len(self.dataframe)
        print(f"total_samples: {total_samples}")
        if total_samples == 0:
            raise ValueError("Cannot split an empty dataset")

        if total_samples % num_splits != 0:
            remainder = total_samples % num_splits
            total_samples = total_samples - remainder
            logging.warning(f"Dropping {remainder} samples, effective samples: {total_samples}")

        split_size = total_samples // num_splits
        splits = []

        for i in range(num_splits):
            start_idx = i * split_size
            end_idx = (i + 1) * split_size if i < num_splits - 1 else total_samples

            split_dataframe = self.dataframe.select(range(start_idx, end_idx))

            split_dataset = RLHFDataset(
                data_files=self.data_files,
                tokenizer=self.tokenizer,
                config=self.config,
                processor=self.processor,
                max_samples=self.max_samples,
            )
            split_dataset.dataframe = split_dataframe
            split_dataset.serialize_dataset = self.serialize_dataset
            split_dataset.original_data_files = self.original_data_files

            splits.append(split_dataset)

        return splits


def get_dataset_class(data_config: DictConfig):
    """根据 ``data_config`` 解析要用的 Dataset **类**（未实例化）。

    【自定义】在 YAML 中配置::

        data:
          custom_cls:
            path: python.module.path
            name: ClassName

    ``load_extern_object`` 会按文件路径与类名 import；类 **必须** 继承 ``torch.utils.data.Dataset``，
    且 ``__getitem__`` 返回结构需与当前 Trainer/collate 约定兼容（否则在训练步才爆）。

    【默认】未配置 ``custom_cls.path`` 时返回 ``RLHFDataset``。

    Args:
        data_config: Hydra ``data`` 节点。

    Returns:
        Dataset 子类（type 对象）。
    """

    if "custom_cls" in data_config and data_config.custom_cls.get("path", None) is not None:
        dataset_cls = load_extern_object(data_config.custom_cls.path, data_config.custom_cls.name)
        if not issubclass(dataset_cls, Dataset):
            raise TypeError(
                f"The custom dataset class '{data_config.custom_cls.name}' from "
                f"'{data_config.custom_cls.path}' must inherit from torch.utils.data.Dataset"
            )
    else:
        dataset_cls = RLHFDataset
    print(f"Using dataset class: {dataset_cls.__name__}")

    return dataset_cls
