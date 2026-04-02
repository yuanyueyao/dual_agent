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
"""
================================================================================
【教师导读】rollout/base.py —— 推理侧「生成分支」的抽象与注册表
================================================================================

训练用 FSDP/Megatron 等在 workers/engine；**生成**用 vLLM、SGLang、TensorRT-LLM 等，统一继承 BaseRollout。

数据流（概念）：
  Driver/Trainer 侧组好 prompts（DataProto）→ Worker 里 rollout.generate_sequences(prompts)
  → 返回带 responses、（可选）rollout_log_probs 等的 DataProto → 再算 reward / old_log_prob。

get_rollout_class(name, mode)：按配置从 _ROLLOUT_REGISTRY 动态 import 具体 ServerAdapter 类。
当前 registry 均为 async + server 模式（与 legacy 同步 generate 路径分离）。

阅读具体实现：vllm_rollout/、sglang_rollout/、trtllm_rollout/ 下同名模块。
================================================================================
"""

# 动态导入：避免在 import 本模块时就加载 vllm/sglang 等重依赖
import importlib
from abc import ABC, abstractmethod
from typing import Generator

import torch
from torch.distributed.device_mesh import DeviceMesh

from verl import DataProto
from verl.utils.config import omega_conf_to_dataclass
from verl.workers.config import DiffusionModelConfig, HFModelConfig, RolloutConfig

__all__ = ["BaseRollout"]


class BaseRollout(ABC):
    """
    【抽象基类】所有推理后端的统一接口：权重更新、显存休眠/恢复、同步生成。

    实例化位置：ActorRolloutRefWorker.init_model（新引擎）或 fsdp_workers 里构建 self.rollout。

    并行：device_mesh 描述 rollout 侧的 dp × tensor_parallel × pipeline_parallel，与训练 mesh 独立。
    """

    def __init__(
        self,
        config: RolloutConfig,
        model_config: HFModelConfig | DiffusionModelConfig,
        device_mesh: DeviceMesh,
        *args,
        **kwargs,
    ):
        """
        保存配置与设备 mesh；子类在 __init__ 末尾通常会起 HTTP server 或内嵌引擎。

        Args:
            config: rollout 段 YAML 对应的 RolloutConfig（omega_conf_to_dataclass）。
            model_config: HF 模型配置（路径、精度、LoRA 等）。
            device_mesh: 本 rollout 进程组的 DeviceMesh（与 infer_tp/infer_pp 一致）。
        """
        self.config = omega_conf_to_dataclass(config)
        self.model_config: HFModelConfig | DiffusionModelConfig = omega_conf_to_dataclass(model_config)
        self.device_mesh = device_mesh

    @abstractmethod
    async def resume(self, tags: list[str]):
        """
        【异步】把权重或 KV cache 从「睡眠/释放」状态拉回 GPU（update_weights 前后常配合 sleep/resume）。

        Args:
            tags: 例如 ["weights"]、["kv_cache"]，具体语义由子类实现。
        """
        pass

    @abstractmethod
    async def update_weights(
        self,
        weights: Generator[tuple[str, torch.Tensor], None, None],
        **kwargs,
    ):
        """
        【异步】用训练引擎导出的 (参数名, 张量) 流更新推理引擎权重（含 LoRA 合并等 kwargs）。

        Args:
            weights: 生成器，逐张量推进以降低峰值显存。
            **kwargs: 如 peft_config、base_sync_done、global_steps（各后端不同）。
        """
        pass

    @abstractmethod
    async def release(self):
        """【异步】释放推理占用的权重/KV 等显存（与 free_cache_engine 等配置配合）。"""
        pass

    def generate_sequences(self, prompts: DataProto) -> DataProto:
        """
        【同步入口】批量生成；内部往往阻塞等待异步 server 返回。

        教学要点：legacy fsdp Worker 的 generate_sequences 会切 trainer/rollout 模式；
        此处基类只定义接口，具体在 ServerAdapter 子类实现。

        Args:
            prompts: 含 input_ids/prompts、attention_mask、meta_info（temperature 等）。

        Returns:
            合并 responses 等字段后的 DataProto。
        """
        raise NotImplementedError


# 【注册表】键 = (rollout.name, rollout.mode)；值 = 「模块路径.类名」
# 新增后端：在此加一行，并实现对应模块中的类（需符合 BaseRollout / 工程约定）
_ROLLOUT_REGISTRY = {
    ("vllm", "async"): "verl.workers.rollout.vllm_rollout.ServerAdapter",
    ("vllm_omni", "async"): "verl.workers.rollout.vllm_rollout.ServerAdapter",
    ("sglang", "async"): "verl.workers.rollout.sglang_rollout.sglang_rollout.ServerAdapter",
    ("trtllm", "async"): "verl.workers.rollout.trtllm_rollout.trtllm_rollout.ServerAdapter",
}


def get_rollout_class(rollout_name: str, mode: str = "async") -> type[BaseRollout]:
    """
    【工厂函数】按名称与模式返回 rollout 类（未实例化）。

    Args:
        rollout_name: 配置里 actor_rollout_ref.rollout.name，如 vllm、sglang。
        mode: 当前仓库主要支持 async（server 模式）。

    Returns:
        继承 BaseRollout 的类对象。

    Raises:
        AssertionError：registry 中无对应键时。
    """
    assert (rollout_name, mode) in _ROLLOUT_REGISTRY, f"Rollout {rollout_name} with mode {mode} not found"
    fqdn = _ROLLOUT_REGISTRY[(rollout_name, mode)]
    module_name, class_name = fqdn.rsplit(".", 1)
    rollout_module = importlib.import_module(module_name)
    return getattr(rollout_module, class_name)
