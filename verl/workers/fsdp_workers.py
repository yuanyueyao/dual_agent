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
【教学导读】fsdp_workers.py — Legacy FSDP/FSDP2 路线的 Ray Worker 实现
================================================================================

本文件定位
----------
· 本文件 **不是** 训练入口；入口在 ``verl.trainer.main_ppo``。
· 当 ``config.actor_rollout_ref.actor.strategy`` 为 ``fsdp`` / ``fsdp2`` 且
  ``use_legacy_worker_impl`` 未设为 ``"disable"`` 时，``TaskRunner`` 从这里选取
  ``AsyncActorRolloutRefWorker`` 和 ``CriticWorker``，再通过 ``ray.remote`` 包装成 Ray Actor 类。
· 新引擎路线（``use_legacy_worker_impl="disable"``）改用 ``engine_workers.py``，
  本文件标记为 ``@deprecated``，计划在 v0.8.0 移除。

文件内有哪些类
--------------
┌──────────────────────────────────────────────────────────────────────────────┐
│ ActorRolloutRefWorker（@deprecated）                                         │
│   · 同时承担 actor（训练）/ rollout（推理）/ ref policy（参考策略）三个角色   │
│   · role 参数在构造时传入："actor" / "rollout" / "ref" /                     │
│     "actor_rollout" / "actor_rollout_ref"                                    │
│   · 核心方法（对外 RPC）：                                                   │
│       init_model          → 初始化 FSDP 模型、优化器、rollout 引擎           │
│       generate_sequences  → vLLM/SGLang 推理（rollout）                      │
│       compute_log_prob    → 计算 token log-prob（actor 视角）                │
│       compute_ref_log_prob→ 计算参考策略 log-prob                            │
│       update_actor        → PPO actor 梯度更新                               │
│       save/load_checkpoint→ 断点续训                                         │
├──────────────────────────────────────────────────────────────────────────────┤
│ CriticWorker（@deprecated）                                                  │
│   · 仅承担 critic（价值函数）角色                                            │
│   · 核心方法：init_model / compute_values / update_critic / save/load_ckpt  │
├──────────────────────────────────────────────────────────────────────────────┤
│ AsyncActorRolloutRefWorker（继承 ActorRolloutRefWorker）                     │
│   · 额外提供 async update_weights（异步权重同步给 rollout 引擎）             │
└──────────────────────────────────────────────────────────────────────────────┘

关键设计模式
------------
1. **@register 装饰器**：把方法暴露给 RayWorkerGroup 的 dispatch/collect 系统，
   dispatch_mode 决定 Driver 如何把 DataProto 切分发给各 Worker，
   并把返回值合并回 Driver。详见 single_controller/base/decorator.py。

2. **FSDP device_mesh**：
   · 1D mesh [world_size]             → ZeRO-3（FULL_SHARD），纯 FSDP，参数在所有 rank 间分片
   · 2D mesh [dp_size, fsdp_size]     → HSDP（HYBRID_SHARD），同节点内 ZeRO-3 + 跨节点 DDP

3. **HybridEngine 模式切换**（actor_rollout 角色）：
   · trainer_mode：FSDP 权重聚合后转移给 vLLM/SGLang，推理完毕后切回训练 FSDP 分片
   · rollout_mode：收集 FSDP 全量参数 → update_weights 到推理引擎 → 推理

4. **param_offload / optimizer_offload**：
   · param_offload：模型参数平时在 CPU，推理/训练前搬回 GPU，节省显存但有 PCIe 延迟
   · optimizer_offload：optimizer 状态（Adam m1/m2）平时在 CPU，更新时搬 GPU

5. **Ulysses Sequence Parallel**（ulysses_sequence_parallel_size > 1）：
   · 将 sequence 维度均匀切给多张 GPU，减少 attention 的显存峰值
   · device_mesh 变为 2D [dp, sp]；dispatch 时只有 sp_rank==0 的 Worker 接收/返回数据
"""

import datetime
import json
import logging
import os
import warnings
from dataclasses import asdict

import psutil
import torch
import torch.distributed
import torch.distributed as dist
from codetiming import Timer
from omegaconf import DictConfig, OmegaConf, open_dict
from omegaconf.errors import ConfigAttributeError
from peft import LoraConfig, TaskType, get_peft_model
from safetensors.torch import save_file
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
from torch.distributed.fsdp.api import FullStateDictConfig, ShardedStateDictConfig, StateDictType

from verl.utils.import_utils import deprecated

try:
    # for torch 2.5+
    from torch.distributed.tensor import DTensor
except ImportError:
    from torch.distributed._tensor import DTensor

from verl import DataProto
from verl.models.transformers.monkey_patch import apply_monkey_patch
from verl.single_controller.base import Worker
from verl.single_controller.base.decorator import Dispatch, make_nd_compute_dataproto_dispatch_fn, register
from verl.utils import hf_processor, hf_tokenizer
from verl.utils.activation_offload import enable_activation_offloading
from verl.utils.checkpoint.fsdp_checkpoint_manager import FSDPCheckpointManager
from verl.utils.config import omega_conf_to_dataclass
from verl.utils.device import (
    get_device_id,
    get_device_name,
    get_nccl_backend,
    get_torch_device,
    set_expandable_segments,
)
from verl.utils.flops_counter import FlopsCounter
from verl.utils.fs import copy_to_local
from verl.utils.fsdp_utils import (
    CPUOffloadPolicy,
    MixedPrecisionPolicy,
    apply_fsdp2,
    collect_lora_params,
    collect_merged_lora_params,
    fsdp2_load_full_state_dict,
    fsdp_version,
    get_fsdp_wrap_policy,
    get_init_weight_context_manager,
    get_shard_placement_fn,
    init_fn,
    layered_summon_lora_params,
    load_fsdp_model_to_gpu,
    load_fsdp_optimizer,
    offload_fsdp_model_to_cpu,
    offload_fsdp_optimizer,
    replace_lora_wrapper,
)
from verl.utils.import_utils import import_external_libs
from verl.utils.memory_utils import aggressive_empty_cache
from verl.utils.model import convert_weight_keys
from verl.utils.profiler import DistProfiler, DistProfilerExtension, ProfilerConfig, log_gpu_memory_usage, simple_timer
from verl.utils.profiler.performance import reduce_timing, topk_reduce_ratio_min_max
from verl.utils.py_functional import convert_to_regular_types

# QAT support
from verl.utils.qat import apply_qat, enable_qat_fuse
from verl.utils.ray_utils import get_event_loop
from verl.utils.transformers_compat import get_auto_model_for_vision2seq
from verl.workers.config import FSDPCriticConfig, FSDPEngineConfig, HFModelConfig, RolloutConfig
from verl.workers.config.optimizer import build_optimizer
from verl.workers.rollout import get_rollout_class
from verl.workers.sharding_manager.fsdp_ulysses import FSDPUlyssesShardingManager

logger = logging.getLogger(__file__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))

device_name = get_device_name()


def create_device_mesh(world_size, fsdp_size):
    """
    【辅助函数】根据 fsdp_size 参数决定用 1D 还是 2D device_mesh。

    教学要点 — 两种拓扑的区别：
      fsdp_size < 0 或 >= world_size（默认 -1）:
          mesh_shape = (world_size,)  → 1D，dim_name = ["fsdp"]
          所有 GPU 参与同一个 FSDP 分片组 → ZeRO-3（FULL_SHARD）
          适合：单机多卡，或跨机 NVLink 很快时

      0 < fsdp_size < world_size（如 fsdp_size=8, world_size=32）:
          mesh_shape = (4, 8)  → 2D，dim_names = ["ddp", "fsdp"]
          含义：4 个 DDP 副本，每个副本内 8 GPU 做 ZeRO-3
          这叫 HSDP（Hybrid Sharding）：节点内 ZeRO-3，节点间 all-reduce
          适合：机器数较多时，跨节点带宽有限，减少跨机通信量

    Args:
        world_size: 全局 GPU 数量（torch.distributed.get_world_size()）
        fsdp_size:  每个 FSDP 分片组的大小；-1 表示全局一组

    Returns:
        DeviceMesh: 可直接传给 FSDP 的 mesh 对象
    """
    if fsdp_size < 0 or fsdp_size >= world_size:
        # 1D：所有 GPU 同组，完全 ZeRO-3 切分
        device_mesh = init_device_mesh(device_name, mesh_shape=(world_size,), mesh_dim_names=["fsdp"])
    else:
        # 2D：[ddp组数, 每组大小]，即 HSDP
        device_mesh = init_device_mesh(
            device_name, mesh_shape=(world_size // fsdp_size, fsdp_size), mesh_dim_names=["ddp", "fsdp"]
        )
    return device_mesh


def get_sharding_strategy(device_mesh, zero3_enable=True):
    """
    【辅助函数】把 device_mesh 维度数 + zero3_enable 映射到 FSDP ShardingStrategy 枚举。

    策略矩阵：
      ┌────────────────┬──────────────────────┬────────────────────────┐
      │                │ zero3_enable=True    │ zero3_enable=False     │
      ├────────────────┼──────────────────────┼────────────────────────┤
      │ 1D mesh        │ FULL_SHARD (ZeRO-3)  │ SHARD_GRAD_OP (ZeRO-2) │
      │ 2D mesh (HSDP) │ HYBRID_SHARD         │ _HYBRID_SHARD_ZERO2    │
      └────────────────┴──────────────────────┴────────────────────────┘

    · FULL_SHARD    = ZeRO-3：forward/backward 前 all-gather 参数，之后 reshard；最省显存
    · SHARD_GRAD_OP = ZeRO-2：只切分梯度和优化器状态，参数不切；forward 更快但显存多
    · HYBRID_SHARD  = 节点内 ZeRO-3，节点间只做梯度 all-reduce（ReduceScatter + AllGather）

    Args:
        device_mesh:  由 create_device_mesh 创建的 mesh
        zero3_enable: 是否启用 ZeRO-3 参数分片（config.fsdp_config.reshard_after_forward）

    Returns:
        ShardingStrategy 枚举值，直接传给 FSDP(sharding_strategy=...)
    """
    from torch.distributed.fsdp import ShardingStrategy

    if zero3_enable:
        fsdp_strategy = ShardingStrategy.FULL_SHARD      # 1D ZeRO-3
        hsdp_strategy = ShardingStrategy.HYBRID_SHARD    # 2D HSDP
    else:
        fsdp_strategy = ShardingStrategy.SHARD_GRAD_OP   # 1D ZeRO-2
        hsdp_strategy = ShardingStrategy._HYBRID_SHARD_ZERO2  # 2D HSDP ZeRO-2

    if device_mesh.ndim == 1:
        sharding_strategy = fsdp_strategy
    elif device_mesh.ndim == 2:
        sharding_strategy = hsdp_strategy
    else:
        raise NotImplementedError(f"Get device mesh ndim={device_mesh.ndim}, but only support 1 or 2")
    return sharding_strategy


def get_vl_model_vision_tower(vl_model_instance):
    """
    Util to extract Vision Tower from a VL model instance
    """
    if hasattr(vl_model_instance, "model") and hasattr(vl_model_instance.model, "visual"):
        # transformers >= 4.52.0
        return vl_model_instance.model.visual
    elif hasattr(vl_model_instance, "visual"):
        # transformers < 4.52.0
        return vl_model_instance.visual
    return None


@deprecated("legacy worker implementation is deprecated and will be removed in v0.8.0")
class ActorRolloutRefWorker(Worker, DistProfilerExtension):
    """
    【核心 Worker 类】同时承担 actor / rollout / ref policy 三个角色，或其任意子集。

    教学要点 — 角色 (role) 与职责映射：
      "actor"            → 只做梯度训练（update_actor）
      "rollout"          → 只做 vLLM/SGLang 推理（generate_sequences）
      "ref"              → 只做参考策略 log-prob 计算（compute_ref_log_prob）
      "actor_rollout"    → actor + rollout，HybridEngine 模式：同一套参数，训练与推理交替
      "actor_rollout_ref"→ actor + rollout + ref，最常用；ref 直接在同一进程内
                           通过 CPU offload 省显存

    继承关系：
      Worker              → 提供 self.rank / self.world_size / _register_dispatch_collect_info
      DistProfilerExtension → 提供 self.profiler（nsys / torch profiler 支持）

    主要属性（init_model 后才有值）：
      actor_module_fsdp  → FSDP 包裹后的 actor/rollout 模型
      actor              → DataParallelPPOActor（封装 forward/backward 逻辑）
      rollout            → vLLM / SGLang 推理引擎实例
      ref_module_fsdp    → FSDP 包裹后的 ref 模型（role 含 "ref" 且非 LoRA 时）
      ref_policy         → DataParallelPPOActor（仅做 compute_log_prob，无 optimizer）
      checkpoint_manager → FSDPCheckpointManager（保存/恢复）
    """

    def __init__(self, config: DictConfig, role: str, **kwargs):
        """
        【构造函数】在 Ray Worker 进程中运行；执行分布式初始化与参数预处理。

        注意：此时 **不加载模型**，模型初始化在 init_model() 中；
        这里只做 torch.distributed、device_mesh、角色标志、batch size 归一化。

        Args:
            config: actor_rollout_ref 对应的 OmegaConf DictConfig
            role:   字符串角色，"actor" / "rollout" / "ref" / "actor_rollout" / "actor_rollout_ref"
        """
        Worker.__init__(self)

        self.config = config
        import torch.distributed

        # ── 步骤1：初始化 torch.distributed ──────────────────────────────────────
        # RANK / WORLD_SIZE 由 RayWorkerGroup._create_worker() 通过环境变量注入
        # MASTER_ADDR / MASTER_PORT 也是同样方式注入，保证多机 rendezvous
        if not torch.distributed.is_initialized():
            rank = int(os.environ.get("RANK", 0))
            world_size = int(os.environ.get("WORLD_SIZE", 1))
            torch.distributed.init_process_group(
                # 混合后端：CPU 通信用 gloo（init barrier），GPU 通信用 nccl（梯度同步）
                backend=f"cpu:gloo,{get_device_name()}:{get_nccl_backend()}",
                rank=rank,
                world_size=world_size,
                # nccl_timeout 防止某 rank 挂死导致全组无限等待
                timeout=datetime.timedelta(seconds=self.config.get("nccl_timeout", 600)),
                # 若有 DIST_INIT_METHOD 环境变量（如 tcp://host:port），用它做 rendezvous
                init_method=os.environ.get("DIST_INIT_METHOD", None),
            )

        # 华为 NPU 环境特殊 patch（GPU 环境此函数是空操作）
        from verl.workers.engine.fsdp.utils import apply_npu_fsdp_patches
        apply_npu_fsdp_patches()

        # ── 步骤2：构建 FSDP device_mesh ─────────────────────────────────────────
        world_size = torch.distributed.get_world_size()
        # fsdp_size=-1 → 1D全局分片；fsdp_size=N → 2D HSDP（节点内 ZeRO-3）
        self.device_mesh = create_device_mesh(world_size=world_size, fsdp_size=self.config.actor.fsdp_config.fsdp_size)

        # ── 步骤3：构建 Ulysses Sequence Parallel mesh（可选）───────────────────
        # Ulysses SP：将 sequence 长度切给多卡，减少 attention 显存峰值
        self.ulysses_device_mesh = None
        self.ulysses_sequence_parallel_size = self.config.actor.get("ulysses_sequence_parallel_size", 1)
        dp = world_size // self.ulysses_sequence_parallel_size
        if self.ulysses_sequence_parallel_size > 1:
            # 2D mesh [dp, sp]：sp 维度的 rank 协作处理同一条 sequence 的不同段
            self.ulysses_device_mesh = init_device_mesh(
                device_name, mesh_shape=(dp, self.ulysses_sequence_parallel_size), mesh_dim_names=["dp", "sp"]
            )

        # ── 步骤4：向 WorkerGroup dispatch 系统注册 actor 的 DP rank ─────────────
        # dispatch 时 Driver 按 dp_rank 划分 batch；只有 is_collect=True 的 rank 向 Driver 返数据
        # Ulysses 模式：同一 dp_rank 组内 sp_rank != 0 的卡不需要回传结果给 Driver
        if self.ulysses_device_mesh is not None:
            is_collect = self.ulysses_device_mesh["sp"].get_local_rank() == 0
            self._register_dispatch_collect_info(
                "actor", dp_rank=self.ulysses_device_mesh["dp"].get_local_rank(), is_collect=is_collect
            )
        else:
            # 无 Ulysses SP：每张卡各自是独立 DP rank，均回传结果
            self._register_dispatch_collect_info("actor", dp_rank=self.rank, is_collect=True)

        # Ulysses SP 的 context manager：进入时重排 QKV，退出时还原
        self.ulysses_sharding_manager = FSDPUlyssesShardingManager(self.ulysses_device_mesh)

        # ── 步骤5：LoRA 标志 ──────────────────────────────────────────────────────
        self._lora_rank = self.config.model.get("lora_rank", 0)
        # 有 lora_adapter_path（加载预训练 adapter）或 lora_rank > 0（从零训 LoRA）时为 True
        self._is_lora = self.config.model.get("lora_adapter_path") is not None or self._lora_rank > 0

        # ── 步骤6：角色标志 ───────────────────────────────────────────────────────
        self.role = role
        assert self.role in ["actor", "rollout", "ref", "actor_rollout", "actor_rollout_ref"]

        # 派生三个布尔标志，在 init_model / update_actor 等地方频繁 if 判断
        self._is_actor = self.role in ["actor", "actor_rollout", "actor_rollout_ref"]
        self._is_rollout = self.role in ["rollout", "actor_rollout", "actor_rollout_ref"]
        self._is_ref = self.role in ["ref", "actor_rollout_ref"]
        # use_orig_params=True 时 FSDP 保留原始参数引用，LoRA / 冻结层时需要
        self.use_orig_params = self.config.actor.fsdp_config.get("use_orig_params", False)

        # TODO(haibin.lin):
        # As of now the type of config is DictConfig, if we assign config.profiler with ProfilerConfig,
        # it will actually convert the ProfilerConfig dataclass back to a DictConfig.
        # We can still use ProfilerConfig for testing purpose (tests/utils/test_nvtx_profile.py)
        # as they provides DictConfig-like interface
        # The benefit of creating the dataclass config is to perform validation during __post_init__
        if self._is_actor:
            omega_profiler_config = config.actor.get("profiler", {})
        elif self._is_rollout:
            # NOTE: In colocation mode, rollout config may not take effect (follow the actor config)
            # This is for extendability in AsyncRL cases
            omega_profiler_config = config.rollout.get("profiler", {})
        elif self._is_ref:
            omega_profiler_config = config.ref.get("profiler", {})
        else:
            raise ValueError(
                f"Invalid role {self.role}, should be one of "
                "['actor', 'rollout', 'ref', 'actor_rollout', 'actor_rollout_ref']"
            )
        # omega_profiler_config is DictConfig
        # profiler_config is a ProfilerConfig dataclass
        profiler_config = omega_conf_to_dataclass(omega_profiler_config, dataclass_type=ProfilerConfig)
        if omega_profiler_config.get("tool", None) in ["npu", "nsys", "torch", "torch_memory"]:
            tool_config = omega_conf_to_dataclass(
                omega_profiler_config.get("tool_config", {}).get(omega_profiler_config.get("tool"))
            )
        else:
            tool_config = None
        DistProfilerExtension.__init__(
            self, DistProfiler(rank=self.rank, config=profiler_config, tool_config=tool_config)
        )

        # ── 步骤7：CPU offload 标志 ───────────────────────────────────────────────
        # param_offload：模型参数平时在 CPU，推理/训练前手动搬回 GPU（节省约 model_size 显存）
        # optimizer_offload：Adam m1/m2 等状态平时在 CPU（节省约 2x model_size 显存）
        # 代价：每次 train step 多一次 CPU↔GPU 传输（PCIe，~10-40 GB/s）
        self._is_offload_param = False
        self._is_offload_optimizer = False
        if self._is_actor:
            self._is_offload_param = self.config.actor.fsdp_config.get("param_offload", False)
            self._is_offload_optimizer = self.config.actor.fsdp_config.get("optimizer_offload", False)
        elif self._is_ref:
            # ref 只做推理，不需要 optimizer offload；param offload 仍有意义
            self._is_offload_param = self.config.ref.fsdp_config.get("param_offload", False)

        # ── 步骤8：batch size 归一化 ──────────────────────────────────────────────
        # YAML 里写的是「全局 mini batch size」；每个 GPU 实际看到的是 global / (DP数 * SP数)
        # 归一化在 __init__ 里完成，后续代码直接用 per_gpu 尺寸
        if self._is_actor:
            # ppo_mini_batch_size 语义：Actor 每轮 PPO epoch 处理的 token 数（全局）
            # × rollout.n：每 prompt 采样 n 条，所以实际 seq 数也 ×n
            self.config.actor.ppo_mini_batch_size *= self.config.rollout.n
            # ÷ DP_size：每个 DP rank 各处理其中 1/DP_size；Ulysses SP 不增加 DP 数，故 ÷ DP = total / SP
            self.config.actor.ppo_mini_batch_size //= self.device_mesh.size() // self.ulysses_sequence_parallel_size
            assert self.config.actor.ppo_mini_batch_size > 0, (
                f"ppo_mini_batch_size {self.config.actor.ppo_mini_batch_size} should be larger than 0 after "
                f"normalization"
            )
            # micro_batch_size：梯度累积的每次前向 batch；同样做 per-GPU 归一化
            if self.config.actor.ppo_micro_batch_size is not None:
                self.config.actor.ppo_micro_batch_size //= (
                    self.device_mesh.size() // self.ulysses_sequence_parallel_size
                )
                # 归一化结果写入 _per_gpu 字段，下游代码统一读这个字段
                self.config.actor.ppo_micro_batch_size_per_gpu = self.config.actor.ppo_micro_batch_size

            if self.config.actor.ppo_micro_batch_size_per_gpu is not None:
                assert self.config.actor.ppo_mini_batch_size % self.config.actor.ppo_micro_batch_size_per_gpu == 0, (
                    f"normalized ppo_mini_batch_size {self.config.actor.ppo_mini_batch_size} should be divisible by "
                    f"ppo_micro_batch_size_per_gpu {self.config.actor.ppo_micro_batch_size_per_gpu}"
                )
                assert self.config.actor.ppo_mini_batch_size // self.config.actor.ppo_micro_batch_size_per_gpu > 0, (
                    f"normalized ppo_mini_batch_size {self.config.actor.ppo_mini_batch_size} should be larger than "
                    f"ppo_micro_batch_size_per_gpu {self.config.actor.ppo_micro_batch_size_per_gpu}"
                )

        # rollout log_prob_micro_batch_size：compute_log_prob 时的 micro batch（前向，无梯度）
        if self._is_rollout and self.config.rollout.log_prob_micro_batch_size is not None:
            self.config.rollout.log_prob_micro_batch_size //= (
                self.device_mesh.size() // self.ulysses_sequence_parallel_size
            )
            self.config.rollout.log_prob_micro_batch_size_per_gpu = self.config.rollout.log_prob_micro_batch_size
        # ref 同理
        if self._is_ref and self.config.ref.log_prob_micro_batch_size is not None:
            self.config.ref.log_prob_micro_batch_size //= self.device_mesh.size() // self.ulysses_sequence_parallel_size
            self.config.ref.log_prob_micro_batch_size_per_gpu = self.config.ref.log_prob_micro_batch_size

    def _init_qat_config(self):
        """
        【内部辅助】初始化量化感知训练（QAT）配置。

        QAT（Quantization-Aware Training）：在训练过程中模拟量化误差，使模型部署到
        INT8/INT4 推理时精度损失更小。verl 支持 W4A4（权重/激活均 4bit）等模式。

        不启用 QAT 时此函数只做 self._qat_enabled = False，无副作用。
        """
        try:
            self.qat_config = self.config.actor.qat
            self._qat_enabled = self.qat_config.enable
            if self._qat_enabled:
                logger.info(
                    f"QAT enabled: mode={self.qat_config.mode}, config_path={self.qat_config.quantization_config_path}"
                )
        except (AttributeError, KeyError, ConfigAttributeError):
            # QAT 配置不存在时静默禁用
            self._qat_enabled = False
            self.qat_config = None

    def _restore_w4a4_input_scales(self, model, model_path):
        """
        【内部辅助】W4A4 QAT 模式下，从 checkpoint 恢复每层的 input_global_scale / input_amax。

        W4A4 需要逐层校准激活的量化范围（amax），这些值保存在 safetensors 文件里；
        普通训练流程会在 forward 中自动更新，但从 checkpoint 恢复时需要手动赋值。
        """
        import glob

        from safetensors import safe_open

        safetensor_files = glob.glob(f"{model_path}/model*.safetensors")
        loaded_count = 0

        for sf_path in safetensor_files:
            with safe_open(sf_path, framework="pt") as f:
                for key in f.keys():
                    if "input_global_scale" in key:
                        module_path = key.replace(".input_global_scale", "")
                        amax_key = f"{module_path}.input_amax"

                        module = model
                        for part in module_path.split("."):
                            module = getattr(module, part)

                        scale_val = f.get_tensor(key)
                        val = scale_val.item() if scale_val.numel() == 1 else scale_val.max().item()
                        module.input_global_scale.fill_(val)

                        amax_val = f.get_tensor(amax_key)
                        amax = amax_val.item() if amax_val.numel() == 1 else amax_val.max().item()
                        module.input_amax.fill_(amax)
                        loaded_count += 1

        if self.rank == 0:
            logger.info(f"[W4A4] Loaded {loaded_count} input scales from checkpoint")

    def _build_model_optimizer(
        self,
        model_path,
        fsdp_config: FSDPEngineConfig,
        optim_config,
        override_model_config,
        use_remove_padding=False,
        use_fused_kernels=False,
        enable_gradient_checkpointing=False,
        trust_remote_code=False,
        use_liger=False,
        role="actor",
        enable_activation_offload=False,
        use_prefix_grouper=False,
        use_tiled_mlp=False,
        tiled_mlp_shards=4,
    ):
        """
        【核心私有方法】完整的「HF 加载 → FSDP 包裹 → 优化器」流水线。

        被 init_model() 调用两次：
          1. role="actor"  → 构建 actor（可训练，有 optimizer）
          2. role="ref"    → 构建 ref policy（只推理，无 optimizer，CPU offload）

        流水线步骤（sequential，各步有 log_gpu_memory_usage 打点）：
        ┌─────────────────────────────────────────────────────────────────────┐
        │ 1. from_pretrained  → 在 meta tensor / CPU 上构造 HF 模型结构       │
        │ 2. apply_monkey_patch → 注入 remove_padding、Ulysses SP 等 forward  │
        │ 3. LoRA 处理         → get_peft_model 或 PeftModel.from_pretrained  │
        │ 4. freeze_vision_tower → VL 模型冻结视觉编码器                      │
        │ 5. QAT apply         → W4A4 等量化感知训练准备                      │
        │ 6. FSDP / FSDP2 wrap → 真正把参数分片到各 GPU                       │
        │ 7. activation offload→ 重计算 / offload activation 省显存           │
        │ 8. build optimizer   → AdamW / AdaFactor 等（role=="actor" 时）     │
        │ 9. build lr_scheduler→ constant / cosine warmup                    │
        └─────────────────────────────────────────────────────────────────────┘

        关于 torch_dtype 的选择：
          · actor 默认 fp32 加载（后续 FSDP mixed_precision 自动 cast 到 bf16 计算）
            原因：FSDP 优化器状态需要 fp32 主参数，否则 bf16 精度不够
          · ref   默认 bf16 加载（只推理，不需要 fp32 主参数）

        关于 sync_module_states=True（FSDP v1）：
          · 保证 FSDP 包裹后 rank 0 的参数广播给所有其他 rank
          · 结合 init_context（use_meta_tensor=True）：先在 meta 上构造空壳，FSDP 包裹后再广播真实参数
          · 优点：节省每个 rank 各自加载模型的 CPU 内存峰值

        Args:
            model_path:        HF 模型本地路径
            fsdp_config:       FSDPEngineConfig 数据类（来自 YAML actor.fsdp_config）
            optim_config:      优化器配置；None 表示不建 optimizer（ref 模式）
            override_model_config: 覆盖 HF config 的字段（如 attn_implementation）
            use_remove_padding: 是否移除 padding token（加速变长 sequence 计算）
            use_fused_kernels:  是否用 fused CUDA kernel（如 flash attn、triton）
            enable_gradient_checkpointing: 梯度检查点（省显存换时间，重算 activation）
            trust_remote_code:  允许执行模型自定义代码
            use_liger:          是否用 Liger kernel（Triton 实现，比标准更快）
            role:               "actor" 或 "ref"，控制 dtype / cpu_offload / optimizer
            enable_activation_offload: 是否 offload activation 到 CPU
            use_prefix_grouper: 前缀分组（减少 prefill 重复计算）
            use_tiled_mlp:      TiledMLP（分块 MLP，降低显存峰值，需 FSDP2）
            tiled_mlp_shards:   TiledMLP 切块数

        Returns:
            (actor_module_fsdp, actor_optimizer, actor_lr_scheduler, actor_model_config)
            其中 ref 模式下 optimizer=None, lr_scheduler=None
        """
        from torch.distributed.fsdp import CPUOffload, MixedPrecision
        from transformers import (
            AutoConfig,
            AutoModel,
            AutoModelForCausalLM,
        )

        try:
            from transformers import AutoModelForVision2Seq
        except ImportError:
            AutoModelForVision2Seq = None
        try:
            from transformers import AutoModelForImageTextToText
        except ImportError:
            AutoModelForImageTextToText = AutoModelForVision2Seq

        from verl.utils.model import get_generation_config, print_model_size, update_model_config
        from verl.utils.torch_dtypes import PrecisionType

        AutoModelForVision2Seq = get_auto_model_for_vision2seq()

        assert role in ["actor", "ref"]

        # TiledMLP 依赖 FSDP2 的 fully_shard API（需 torch >= 2.4）
        if use_tiled_mlp and self.config.actor.strategy == "fsdp":
            raise ValueError("TiledMLP requires FSDP2. Set `actor_rollout_ref.actor.strategy=fsdp2`.")

        log_gpu_memory_usage(f"Before init {role} from HF AutoModel", logger=logger)
        local_path = model_path

        # ── 子步骤 1：tokenizer / processor ─────────────────────────────────────
        # actor 与 ref 共用同一 tokenizer（通常 from_pretrained 同路径）
        # 注意：此时模型参数还没有加载
        self.tokenizer = hf_tokenizer(local_path, trust_remote_code=trust_remote_code)
        self.processor = hf_processor(local_path, trust_remote_code=trust_remote_code)

        if self.config.model.get("custom_chat_template", None) is not None:
            if self.processor is not None:
                self.processor.chat_template = self.config.model.custom_chat_template
            else:
                self.tokenizer.chat_template = self.config.model.custom_chat_template

        # ── 子步骤 2：确定加载 dtype ─────────────────────────────────────────────
        # actor  → fp32（FSDP mixed_precision 在 forward 时 cast 到 bf16，optimizer 保持 fp32）
        # ref    → bf16（只推理，不需要 fp32 主参数节省显存）
        # 用户可通过 fsdp_config.model_dtype 覆盖
        torch_dtype = fsdp_config.get("model_dtype", None)
        if torch_dtype is None:
            torch_dtype = torch.float32 if self._is_actor else torch.bfloat16
        else:
            torch_dtype = PrecisionType.to_dtype(torch_dtype)

        # ── 子步骤 3：加载 HF AutoConfig（不加载权重，只读结构）────────────────
        attn_implementation = override_model_config.get("attn_implementation", "flash_attention_2")
        actor_model_config = AutoConfig.from_pretrained(
            local_path, trust_remote_code=trust_remote_code, attn_implementation=attn_implementation
        )
        # Ulysses SP + VL 模型：VisionAttention 目前不支持 Ulysses，退回到 eager attention
        if self.ulysses_sequence_parallel_size > 1 and hasattr(actor_model_config, "vision_config"):
            actor_model_config.vision_config._attn_implementation = "eager"

        # patch for qwen2.5-vl: when using flash_attention_3, set vision tower to use flash_attention_2
        # because the vision tower does not support flash_attention_3
        if (
            getattr(actor_model_config, "model_type", None) == "qwen2_5_vl"
            and attn_implementation == "flash_attention_3"
            and hasattr(actor_model_config, "vision_config")
        ):
            actor_model_config.vision_config._attn_implementation = "flash_attention_2"

        # patch for kimi-vl
        if getattr(actor_model_config, "model_type", None) == "kimi_vl":
            actor_model_config.text_config.topk_method = "greedy"

        self.generation_config = get_generation_config(local_path, trust_remote_code=trust_remote_code)

        override_config_kwargs = {
            "bos_token_id": self.tokenizer.bos_token_id,
            "eos_token_id": self.tokenizer.eos_token_id,
            "pad_token_id": self.tokenizer.pad_token_id,
        }

        if self.config.model.get("mtp", {}).get("enable", False):
            raise NotImplementedError("Right now,  MTP is not supported in FSDP")
        else:
            if hasattr(actor_model_config, "num_nextn_predict_layers"):
                actor_model_config.num_nextn_predict_layers = 0

        override_config_kwargs.update(override_model_config)
        update_model_config(actor_model_config, override_config_kwargs=override_config_kwargs)
        if self.rank == 0:
            print(f"Model config after override: {actor_model_config}")

        # NOTE(fix me): tie_word_embedding causes meta_tensor init to hang
        init_context = get_init_weight_context_manager(
            use_meta_tensor=not actor_model_config.tie_word_embeddings, mesh=self.device_mesh
        )

        # ── 子步骤 4：在 meta/CPU 上构造 HF 模型（不分配 GPU 显存）───────────────
        # init_context()：
        #   tie_word_embeddings=False → use_meta_tensor=True → 参数在 meta 设备上（纯形状，无数据）
        #   tie_word_embeddings=True  → 用普通 CPU 初始化（避免 meta tensor + tie 的 hang 问题）
        # FSDP sync_module_states=True 会在 wrap 后把 rank 0 的真实参数广播给所有 rank
        with init_context(), warnings.catch_warnings():
            warnings.simplefilter("ignore")
            # 根据 auto_map 或 config 类型自动选择正确的 HF Auto 类
            # 优先级：remote_code auto_map > VL model > CausalLM > generic AutoModel
            has_remote_code = hasattr(actor_model_config, "auto_map") and any(
                actor_model_config.architectures[0] in val for val in actor_model_config.auto_map.values()
            )
            if has_remote_code:
                auto_class = next(
                    k for k, v in actor_model_config.auto_map.items() if actor_model_config.architectures[0] in v
                )
                match auto_class:
                    case "AutoModelForVision2Seq":
                        actor_module_class = AutoModelForVision2Seq
                    case "AutoModelForCausalLM":
                        actor_module_class = AutoModelForCausalLM
                    case "AutoModelForImageTextToText":
                        actor_module_class = AutoModelForImageTextToText
                    case _:
                        actor_module_class = AutoModel
            else:
                if type(actor_model_config) in AutoModelForVision2Seq._model_mapping.keys():
                    actor_module_class = AutoModelForVision2Seq
                elif type(actor_model_config) in AutoModelForCausalLM._model_mapping.keys():
                    actor_module_class = AutoModelForCausalLM
                elif type(actor_model_config) in AutoModelForImageTextToText._model_mapping.keys():
                    actor_module_class = AutoModelForImageTextToText
                else:
                    actor_module_class = AutoModel

            # 真正加载权重到 CPU（若 use_meta_tensor=True 则仅 meta，FSDP 包裹后才实体化）
            actor_module = actor_module_class.from_pretrained(
                pretrained_model_name_or_path=local_path,
                torch_dtype=torch_dtype,
                config=actor_model_config,
                trust_remote_code=trust_remote_code,
                attn_implementation=attn_implementation,
            )

            # Liger kernel：用 Triton 实现的 SwiGLU / RMSNorm 等，比 torch 实现快约 20%
            # 注意禁用 fused_linear_cross_entropy，verl 自己有 forward patch 会冲突
            if use_liger:
                from liger_kernel.transformers.monkey_patch import _apply_liger_kernel_to_instance

                _apply_liger_kernel_to_instance(
                    model=actor_module,
                    fused_linear_cross_entropy=False,
                    swiglu=True,
                )

            # apply_monkey_patch：替换 attention / mlp forward，注入：
            #   · remove_padding：去掉 pad token 的计算，减少无效计算量
            #   · ulysses_sp_size：序列并行的 attention 分片逻辑
            #   · use_fused_kernels：flash attn / fused softmax 等
            fused_kernel_options = self.config.model.get("fused_kernel_options", None)
            fused_kernels_backend = (
                fused_kernel_options.get("impl_backend", None) if fused_kernel_options is not None else None
            )
            apply_monkey_patch(
                model=actor_module,
                use_remove_padding=use_remove_padding,
                ulysses_sp_size=self.ulysses_sequence_parallel_size,
                use_fused_kernels=use_fused_kernels,
                fused_kernels_backend=fused_kernels_backend,
                use_prefix_grouper=use_prefix_grouper,
                use_tiled_mlp=use_tiled_mlp,
                tiled_mlp_shards=tiled_mlp_shards,
            )

            # 部分 HF 模型的某些参数（如 embedding）可能不在 torch_dtype，统一转换
            actor_module.to(torch_dtype)

            # 梯度检查点：只保存 layer 边界 activation，backward 时重算其余层，省约 sqrt(L) 倍显存
            if enable_gradient_checkpointing:
                actor_module.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

        if self._is_lora:
            print("Applying LoRA to actor module")
            actor_module.enable_input_require_grads()

            lora_adapter_path = self.config.model.get("lora_adapter_path")
            if lora_adapter_path is not None:
                from peft import PeftModel

                print(f"Loading pre-trained LoRA adapter to {role} from: {lora_adapter_path}")

                # Copy adapter to local if needed
                local_adapter_path = copy_to_local(lora_adapter_path, use_shm=self.config.model.get("use_shm", False))

                actor_module = PeftModel.from_pretrained(actor_module, local_adapter_path, is_trainable=True)
                peft_config = actor_module.peft_config["default"]
                # Ensure task_type is TaskType enum, not string
                if isinstance(peft_config.task_type, str):
                    peft_config.task_type = TaskType.CAUSAL_LM

            else:
                # Convert config to regular Python types before creating PEFT model
                lora_config = {
                    "task_type": TaskType.CAUSAL_LM,
                    "r": self.config.model.lora_rank,
                    "lora_alpha": self.config.model.lora_alpha,
                    "target_modules": convert_to_regular_types(self.config.model.target_modules),
                    "exclude_modules": convert_to_regular_types(self.config.model.exclude_modules),
                    "bias": "none",
                }
                actor_module = get_peft_model(actor_module, LoraConfig(**lora_config))

        self.use_orig_params = fsdp_config.get("use_orig_params", False)
        if self.config.actor.get("freeze_vision_tower", False):
            vision_tower = get_vl_model_vision_tower(actor_module)
            if vision_tower is not None:
                vision_tower.requires_grad_(False)
                self.use_orig_params = True
                if self.rank == 0:
                    print("[actor model] Vision tower is set to not trainable.")
            else:
                if self.rank == 0:
                    print("[actor model] No vision tower found.")

        # Apply QAT before FSDP wrapping (actor only)
        if role == "actor" and self._qat_enabled:
            actor_module = apply_qat(actor_module, self.qat_config)
            enable_qat_fuse(actor_module)
            if self.qat_config.mode == "w4a4":
                self._restore_w4a4_input_scales(actor_module, self.config.model.path)

        torch.distributed.barrier()

        if self.rank == 0:
            print_model_size(actor_module)

        log_gpu_memory_usage(f"After init {role} from HF AutoModel", logger=logger)

        # ── 子步骤 6：FSDP Mixed Precision 配置 ──────────────────────────────────
        # MixedPrecision 控制 FSDP 在 forward/backward 中如何 cast：
        #   param_dtype : forward 时把分片参数 cast 成这个类型（通常 bf16，加速计算）
        #   reduce_dtype: all-reduce / reduce-scatter 时的精度（通常 fp32，保证梯度精度）
        #   buffer_dtype: batch norm 等 buffer 的精度
        # 注意：主参数（optimizer state）仍保持 model_dtype（fp32），只有 forward 时临时 cast
        mixed_precision_config = fsdp_config.get("mixed_precision", None)
        if mixed_precision_config is not None:
            param_dtype = PrecisionType.to_dtype(mixed_precision_config.get("param_dtype", "bf16"))
            reduce_dtype = PrecisionType.to_dtype(mixed_precision_config.get("reduce_dtype", "fp32"))
            buffer_dtype = PrecisionType.to_dtype(mixed_precision_config.get("buffer_dtype", "fp32"))
        else:
            param_dtype = PrecisionType.to_dtype(fsdp_config.dtype)
            reduce_dtype = torch.float32
            buffer_dtype = torch.float32

        mixed_precision = MixedPrecision(param_dtype=param_dtype, reduce_dtype=reduce_dtype, buffer_dtype=buffer_dtype)
        # QAT quantizer 需要知道 param_dtype 来量化权重
        self._param_dtype = param_dtype

        # ── 子步骤 7：auto_wrap_policy — 决定哪些子模块作为独立 FSDP unit ─────
        # 通常按 Transformer block（一层 attention + ffn）为单位 wrap
        # is_lora=True 时特殊处理：LoRA delta 参数和 base 参数需要在同一 FSDP unit 里，
        # 否则 all-gather 时会 key mismatch
        auto_wrap_policy = get_fsdp_wrap_policy(
            module=actor_module,
            config=fsdp_config.get("wrap_policy", None),
            is_lora=self._is_lora,
        )
        if self.rank == 0:
            print(f"wrap_policy: {auto_wrap_policy}")

        fsdp_mesh = self.device_mesh
        # reshard_after_forward=True → ZeRO-3（FULL_SHARD）：forward 后立刻 reshard，最省显存
        # reshard_after_forward=False → ZeRO-2（SHARD_GRAD_OP）：forward 期间保留全参数
        fsdp_enable_zero3 = fsdp_config.reshard_after_forward
        sharding_strategy = get_sharding_strategy(fsdp_mesh, fsdp_enable_zero3)

        # ── 子步骤 8：FSDP 包裹 ───────────────────────────────────────────────
        # ref policy 强制 CPUOffload（offload_params=True）：推理完毕参数自动卸到 CPU
        # actor 关闭 CPUOffload：梯度累积时 CPUOffload 会造成结果错误（all-gather 时序问题）
        cpu_offload = None if role == "actor" else CPUOffload(offload_params=True)
        fsdp_strategy = self.config.actor.strategy
        if fsdp_strategy == "fsdp":
            # FSDP v1（torch < 2.4 兼容）
            actor_module_fsdp = FSDP(
                actor_module,
                cpu_offload=cpu_offload,
                param_init_fn=init_fn,          # meta tensor → 真实 GPU tensor 的实体化函数
                auto_wrap_policy=auto_wrap_policy,
                device_id=get_device_id(),
                sharding_strategy=sharding_strategy,
                mixed_precision=mixed_precision,
                sync_module_states=True,         # rank 0 广播参数给其他 rank
                device_mesh=self.device_mesh,
                use_orig_params=self.use_orig_params,
                forward_prefetch=fsdp_config.get("forward_prefetch", False),
            )
        elif fsdp_strategy == "fsdp2":
            # FSDP v2（torch >= 2.4，fully_shard API，更灵活）
            assert CPUOffloadPolicy is not None, "PyTorch version >= 2.4 is required for using fully_shard API (FSDP2)"
            mp_policy = MixedPrecisionPolicy(
                param_dtype=param_dtype, reduce_dtype=reduce_dtype, cast_forward_inputs=True
            )
            # FSDP2 的 offload_policy 内置到 wrap 里（不像 v1 那样 CPUOffload 包在外面）
            if role == "actor" and fsdp_config.offload_policy:
                # FSDP2 内置 offload 时，不再需要手动 offload_fsdp_model/optimizer
                cpu_offload = CPUOffloadPolicy(pin_memory=True)
                self._is_offload_param = False
                self._is_offload_optimizer = False
            else:
                cpu_offload = None if role == "actor" else CPUOffloadPolicy(pin_memory=True)

            fsdp_kwargs = {
                "mesh": fsdp_mesh,
                "mp_policy": mp_policy,
                "offload_policy": cpu_offload,
                "reshard_after_forward": fsdp_config.reshard_after_forward,
                # shard_placement_fn：控制每层参数的 DTensor placement（Shard vs Replicate）
                "shard_placement_fn": get_shard_placement_fn(fsdp_size=self.device_mesh.shape[-1]),
            }
            # FSDP2：先收集 full_state_dict，apply_fsdp2 递归 wrap，再 load 分片
            full_state = actor_module.state_dict()
            apply_fsdp2(actor_module, fsdp_kwargs, fsdp_config)
            fsdp2_load_full_state_dict(actor_module, full_state, fsdp_mesh, cpu_offload)
            actor_module_fsdp = actor_module
        else:
            raise NotImplementedError(f"not implement {fsdp_strategy}")

        # 激活 offload：把 activation 也卸到 CPU，进一步省显存（比梯度检查点更激进）
        if enable_activation_offload:
            enable_activation_offloading(actor_module_fsdp, fsdp_strategy, enable_gradient_checkpointing)

        log_gpu_memory_usage(f"After {role} FSDP init", logger=logger)

        # ── 子步骤 9：构建 optimizer + lr_scheduler（仅 actor role）────────────
        if role == "actor" and optim_config is not None:
            from verl.utils.torch_functional import get_constant_schedule_with_warmup, get_cosine_schedule_with_warmup

            actor_optimizer = build_optimizer(actor_module_fsdp.parameters(), optim_config)

            total_steps = optim_config.get("total_training_steps", 0)
            num_warmup_steps = int(optim_config.get("lr_warmup_steps", -1))
            lr_scheduler_type = optim_config.get("lr_scheduler_type", "constant")
            min_lr_ratio = optim_config.get("min_lr_ratio", 0.0)
            num_cycles = optim_config.get("num_cycles", 0.5)
            if num_warmup_steps < 0:
                num_warmup_steps_ratio = optim_config.get("lr_warmup_steps_ratio", 0.0)
                num_warmup_steps = int(num_warmup_steps_ratio * total_steps)

            if self.rank == 0:
                print(f"Total steps: {total_steps}, num_warmup_steps: {num_warmup_steps}")

            if lr_scheduler_type == "constant":
                actor_lr_scheduler = get_constant_schedule_with_warmup(
                    optimizer=actor_optimizer, num_warmup_steps=num_warmup_steps
                )
            elif lr_scheduler_type == "cosine":
                actor_lr_scheduler = get_cosine_schedule_with_warmup(
                    optimizer=actor_optimizer,
                    num_warmup_steps=num_warmup_steps,
                    num_training_steps=total_steps,
                    min_lr_ratio=min_lr_ratio,
                    num_cycles=num_cycles,
                )
            else:
                raise NotImplementedError(f"LR scheduler type {lr_scheduler_type} is not supported")

            log_gpu_memory_usage(f"After {role} optimizer init", logger=logger)
        else:
            actor_optimizer = None
            actor_lr_scheduler = None

        return actor_module_fsdp, actor_optimizer, actor_lr_scheduler, actor_model_config

    def _build_rollout(self, trust_remote_code=False):
        """
        【私有方法】构建 vLLM / SGLang 推理引擎（rollout engine），并注册 rollout dispatch 信息。

        只在 _is_rollout=True 时由 init_model() 调用。

        关键设计 — 推理 device_mesh 与训练 device_mesh 是独立的：
          训练 mesh：  [world_size]   或 [dp, fsdp]，控制 FSDP 分片
          推理 mesh：  [dp, infer_tp, infer_pp]，控制 vLLM 的 TP/PP 分组

          例：world_size=32, TP=4, PP=2
            infer_world_size = 4 * 1 * 2 = 8（每个推理实例占 8 GPU）
            dp = 32 / 8 = 4（4 个并行推理实例）
            rollout_device_mesh.shape = (4, 4, 2)

        dispatch 注册：
          vLLM/SGLang 场景：TP 组内只有 infer_tp_rank=0 且 infer_pp_rank=0 的卡返回结果
          HF rollout：每张卡独立返回（通常单卡测试用）
        """
        from torch.distributed.device_mesh import init_device_mesh

        # 解析推理相关 config 到 dataclass（带类型检查）
        rollout_config: RolloutConfig = omega_conf_to_dataclass(self.config.rollout)
        model_config: HFModelConfig = omega_conf_to_dataclass(self.config.model, dataclass_type=HFModelConfig)
        self.model_config = model_config

        # ── 构建推理 device_mesh ──────────────────────────────────────────────
        # tensor_model_parallel_size × data_parallel_size = 单 TP 组内的 GPU 数
        # pipeline_model_parallel_size = PP 层数
        infer_tp = self.config.rollout.tensor_model_parallel_size * self.config.rollout.data_parallel_size
        infer_pp = self.config.rollout.pipeline_model_parallel_size
        infer_world_size = infer_tp * infer_pp     # 一个推理实例占的 GPU 数
        dp = self.world_size // infer_world_size   # 同时运行的推理实例数（数据并行）
        assert self.world_size % infer_world_size == 0, (
            f"rollout world_size: {self.world_size} is not divisible by infer_world_size: {infer_world_size}"
        )
        # 3D mesh：第 0 维区分不同推理实例（dp），第 1 维是 TP 组内序号，第 2 维是 PP 阶段
        rollout_device_mesh = init_device_mesh(
            device_name, mesh_shape=(dp, infer_tp, infer_pp), mesh_dim_names=["dp", "infer_tp", "infer_pp"]
        )
        rollout_name = self.config.rollout.name
        self.rollout_device_mesh = rollout_device_mesh

        # 注册 dispatch：只有 TP rank 0 且 PP rank 0 的卡收/发数据（其他卡只做计算）
        if rollout_name == "hf":
            self._register_dispatch_collect_info("rollout", dp_rank=self.rank, is_collect=True)
        else:
            is_collect = (
                rollout_device_mesh["infer_tp"].get_local_rank() == 0
                and rollout_device_mesh["infer_pp"].get_local_rank() == 0
            )
            self._register_dispatch_collect_info(
                "rollout", dp_rank=rollout_device_mesh["dp"].get_local_rank(), is_collect=is_collect
            )

        # ── 创建推理引擎实例 ──────────────────────────────────────────────────
        # get_rollout_class(name, mode)：
        #   name = "vllm" / "sglang" / "hf"
        #   mode = "async"（生产，ray async actor）/ "sync"（已废弃）
        log_gpu_memory_usage(f"Before building {self.config.rollout.name} rollout", logger=logger)
        self.rollout = get_rollout_class(rollout_config.name, rollout_config.mode)(
            config=rollout_config, model_config=model_config, device_mesh=rollout_device_mesh
        )
        log_gpu_memory_usage(f"After building {self.config.rollout.name} rollout", logger=logger)

        # ── 设置 FSDP state_dict_type，供 rollout_mode 收集全量参数用 ─────────
        # 单卡：FULL_STATE_DICT（参数在 rank 0 聚合，方便直接传给 vLLM）
        # 多卡：SHARDED_STATE_DICT（每 rank 只收集自己的分片，再在 rollout_mode 里逐层聚合）
        if torch.distributed.get_world_size() == 1 and fsdp_version(self.actor_module_fsdp) == 1:
            FSDP.set_state_dict_type(
                self.actor_module_fsdp,
                state_dict_type=StateDictType.FULL_STATE_DICT,
                state_dict_config=FullStateDictConfig(),
            )
        elif fsdp_version(self.actor_module_fsdp) == 1:
            FSDP.set_state_dict_type(
                self.actor_module_fsdp,
                state_dict_type=StateDictType.SHARDED_STATE_DICT,
                state_dict_config=ShardedStateDictConfig(),
            )

        # LoRA 相关：base_sync_done=False 表示 base 参数还没同步给推理引擎（首次需要）
        # load_format="dummy" 时 vLLM 不加载权重，故 base 仍需同步
        self.base_sync_done: bool = "dummy" not in self.config.rollout.load_format
        # layered_summon：逐层 all-gather 参数，避免显存峰值（大模型 LoRA 时常开）
        self.layered_summon = self.config.rollout.get("layered_summon", False)
        # peft_merge=True：LoRA 参数合并到 base 权重后再传给 vLLM（vLLM 不感知 LoRA 结构）
        self.peft_merge: bool = model_config.lora.get("merge", False)

    async def rollout_mode(self):
        """
        【异步方法】HybridEngine 从训练模式切换到推理（rollout）模式。

        这是 verl HybridEngine 最核心的上下文切换，每次 generate_sequences 前调用一次。
        对应的反向切换是 trainer_mode()（在 generate_sequences 结束后调用）。

        切换流程（关键步骤）：
        ┌──────────────────────────────────────────────────────────────────────┐
        │ 1. aggressive_empty_cache → 释放 CUDA cache，让 vLLM 能看到空闲显存 │
        │ 2. load_fsdp_model_to_gpu → 若 param_offload，把模型从 CPU 搬回 GPU │
        │ 3. 收集参数（三种情况）                                              │
        │    · LoRA + peft_merge   → collect_merged_lora_params（合并后全量）  │
        │    · LoRA + no merge     → collect_lora_params（delta 参数）         │
        │    · 普通模型            → actor_module_fsdp.state_dict()            │
        │ 4. convert_weight_keys   → HF 参数名 → vLLM 期望的参数名映射        │
        │ 5. offload_fsdp_model_to_cpu → 训练参数卸到 CPU，腾出显存给 vLLM    │
        │ 6. rollout.resume(tags=["weights"]) → 恢复 vLLM 引擎（sleep_level=2）│
        │ 7. rollout.update_weights → 把收集的参数传给 vLLM/SGLang             │
        │ 8. rollout.resume(tags=["kv_cache"]) → 恢复 KV cache               │
        └──────────────────────────────────────────────────────────────────────┘

        为什么是 async？
          vLLM 的 update_weights / resume 本身是 async 接口；
          Actor Worker 在 Ray async Actor 模式下通过 asyncio event loop 调用。
        """
        aggressive_empty_cache(force_sync=True)

        log_gpu_memory_usage("Before load_fsdp_model_to_gpu", logger=logger)
        if self._is_offload_param:
            load_fsdp_model_to_gpu(self.actor_module_fsdp)
        log_gpu_memory_usage("After load_fsdp_model_to_gpu", logger=logger)

        peft_config = None
        peft_model = getattr(self.actor_module_fsdp, "_fsdp_wrapped_module", self.actor_module_fsdp)
        if hasattr(peft_model, "peft_config"):  # LoRA
            peft_config = peft_model.peft_config.get("default", None)
            if self.peft_merge:
                # Merge LoRA into base weights and extract with HF key names.
                # Required for backends (e.g. SGLang) whose load_weights() expects
                # standard HF param names and can't handle LoRA delta keys.
                params = collect_merged_lora_params(module=self.actor_module_fsdp)
                # Full merged weights, not LoRA deltas — clear peft_config so
                # downstream update_weights treats these as plain HF params.
                peft_config = None
                self.base_sync_done = True
            else:
                params = collect_lora_params(
                    module=self.actor_module_fsdp,
                    layered_summon=self.config.rollout.get("layered_summon", False),
                    base_sync_done=self.base_sync_done,
                )
                if not self.base_sync_done:
                    params = {replace_lora_wrapper(k, peft_config): v for k, v in params.items()}
        else:
            params = self.actor_module_fsdp.state_dict()

        params = convert_weight_keys(
            params, getattr(self.actor_module_fsdp, "_fsdp_wrapped_module", self.actor_module_fsdp)
        )

        # Special handling for LoRA with sleep_level=2:
        # When sleep_level=2, base model weights are destroyed during each sleep cycle.
        # separately collect and update LoRA weights and base model weights through their respective interfaces.
        # Here: params contains LoRA weights, base_model_params contains base model weights.
        # Only needed if the rollout engine actually sleeps/frees weights (free_cache_engine=True).
        # Skip when peft_merge=True: params already contains full merged weights.
        if (
            peft_config is not None
            and getattr(self.rollout, "sleep_level", None) == 2
            and self.config.rollout.free_cache_engine
            and not self.peft_merge
        ):
            base_model_params = collect_lora_params(
                module=self.actor_module_fsdp,
                layered_summon=self.layered_summon,
                base_sync_done=False,
            )
            base_model_params = {replace_lora_wrapper(k, peft_config): v for k, v in base_model_params.items()}
            base_model_params = convert_weight_keys(
                base_model_params, getattr(self.actor_module_fsdp, "_fsdp_wrapped_module", self.actor_module_fsdp)
            )

        log_gpu_memory_usage("Before offload_fsdp_model_to_cpu", logger=logger)
        if self._is_offload_param:
            offload_fsdp_model_to_cpu(self.actor_module_fsdp)
        log_gpu_memory_usage("After offload_fsdp_model_to_cpu", logger=logger)

        set_expandable_segments(False)

        # Ensure all params are on GPU before sending to rollout engine.
        # collect_lora_params returns CPU tensors via .detach().cpu(), so the
        # previous base_sync_done fast-path silently passed CPU tensors through,
        # which could cause errors in backends that expect GPU tensors (e.g.
        # SGLang's CUDA IPC serializer).
        device = get_device_id()
        _items = params.items() if isinstance(params, dict) else params
        per_tensor_param = (
            (
                name,
                param.to(device, non_blocking=True).full_tensor()
                if isinstance(param, DTensor)
                else param.to(device, non_blocking=False),
            )
            for name, param in _items
        )

        # QAT: quantize weights before sending to vLLM
        if self._qat_enabled:
            from verl.utils.qat.quantizer import QATQuantizer

            quantizer = QATQuantizer(
                mode=self.qat_config.mode,
                group_size=self.qat_config.group_size,
                ignore_patterns=self.qat_config.ignore_patterns,
                device=torch.device(get_device_id()),
                param_dtype=self._param_dtype,
            )
            per_tensor_param = quantizer.quantize_with_fusion(
                per_tensor_param,
                target_device=torch.device("cpu"),
            )
            aggressive_empty_cache(force_sync=True)

        if self.config.rollout.free_cache_engine:
            await self.rollout.resume(tags=["weights"])
        log_gpu_memory_usage("After resume weights", logger=logger)

        if (
            peft_config is not None
            and getattr(self.rollout, "sleep_level", None) == 2
            and self.config.rollout.free_cache_engine
            and not self.peft_merge
        ):
            per_tensor_base_params = (
                (name, param.to(device, non_blocking=True).full_tensor() if isinstance(param, DTensor) else param)
                for name, param in base_model_params.items()
            )
            await self.rollout.update_weights(per_tensor_base_params, base_sync_done=False)
            del base_model_params, per_tensor_base_params

        await self.rollout.update_weights(per_tensor_param, peft_config=peft_config, base_sync_done=self.base_sync_done)
        log_gpu_memory_usage("After update_weights", logger=logger)
        del params, per_tensor_param
        aggressive_empty_cache(force_sync=True)
        if self.config.rollout.free_cache_engine:
            await self.rollout.resume(tags=["kv_cache"])
        log_gpu_memory_usage("After resume kv_cache", logger=logger)

        self.base_sync_done = True
        set_expandable_segments(True)

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def init_model(self):
        """
        【RPC 方法 - 对外暴露】真正初始化模型、推理引擎、checkpoint manager。

        dispatch_mode=ONE_TO_ALL：Driver 把同一份（无参数）调用广播给所有 Worker，
        各 Worker 各自在自己的 GPU 上独立执行（无参数传递，每个 Worker 自己从本地路径加载权重）。

        执行顺序：
          1. 外部库导入（custom_module 等）
          2. QAT 配置初始化
          3. _build_model_optimizer → actor FSDP 模型 + optimizer + lr_scheduler
          4. offload_fsdp_model_to_cpu（若开 param_offload）
          5. 构建 DataParallelPPOActor（封装 update_policy / compute_log_prob）
          6. _build_rollout（若 _is_rollout）→ vLLM/SGLang 推理引擎
          7. 单独构建 ref_module_fsdp（若 _is_ref 且非 LoRA）
          8. 构建 FSDPCheckpointManager
          9. aggressive_empty_cache（释放 CUDA cache，让 vLLM 看到空闲显存）

        为什么在 init_model 里才加载模型（而不是 __init__）？
          __init__ 在 Ray Actor 启动时立即执行，但 Ray 可能还没分配 PlacementGroup bundle；
          init_model 是通过 RPC 调用的，此时 PG 已确认，NCCL 已初始化，可以安全分配 GPU 显存。
        """
        from verl.workers.actor import DataParallelPPOActor

        # 加载用户指定的外部库（如自定义 attention 实现）到 HF transformers 注册表
        import_external_libs(self.config.model.get("external_lib", None))

        # Initialize QAT config before _build_model_optimizer
        self._init_qat_config()

        override_model_config = OmegaConf.to_container(OmegaConf.create(self.config.model.get("override_config", {})))
        use_remove_padding = self.config.model.get("use_remove_padding", False)
        use_shm = self.config.model.get("use_shm", False)
        use_fused_kernels = self.config.model.get("use_fused_kernels", False)

        if self._is_actor or self._is_rollout:
            # we need the model for actor and rollout
            if self._is_actor:
                optim_config = self.config.actor.optim
                fsdp_config = omega_conf_to_dataclass(self.config.actor.fsdp_config)
            else:
                optim_config = None
                fsdp_config = FSDPEngineConfig()

            local_path = copy_to_local(self.config.model.path, use_shm=use_shm)
            # TiledMLP configuration for memory-efficient MLP computation
            tiled_mlp_config = self.config.model.get("tiled_mlp", {})
            use_tiled_mlp = tiled_mlp_config.get("enabled", False)
            tiled_mlp_shards = tiled_mlp_config.get("num_shards", 4)

            (
                self.actor_module_fsdp,
                self.actor_optimizer,
                self.actor_lr_scheduler,
                self.actor_model_config,
            ) = self._build_model_optimizer(
                model_path=local_path,
                fsdp_config=fsdp_config,
                optim_config=optim_config,
                override_model_config=override_model_config,
                use_remove_padding=use_remove_padding,
                use_fused_kernels=use_fused_kernels,
                enable_gradient_checkpointing=self.config.model.get("enable_gradient_checkpointing", False),
                trust_remote_code=self.config.model.get("trust_remote_code", False),
                use_liger=self.config.model.get("use_liger", False),
                role="actor",
                enable_activation_offload=self.config.model.get("enable_activation_offload", False),
                use_prefix_grouper=self.config.actor.get("use_prefix_grouper", False),
                use_tiled_mlp=use_tiled_mlp,
                tiled_mlp_shards=tiled_mlp_shards,
            )

            # get the original unwrapped module
            if fsdp_version(self.actor_module_fsdp) == 1:
                self.actor_module = self.actor_module_fsdp._fsdp_wrapped_module

            if self._is_offload_param:
                offload_fsdp_model_to_cpu(self.actor_module_fsdp)
                log_gpu_memory_usage("After offload actor model during init", logger=logger)

            if self._is_offload_optimizer:
                offload_fsdp_optimizer(optimizer=self.actor_optimizer)
                log_gpu_memory_usage("After offload actor optimizer during init", logger=logger)

        if self._is_actor:
            actor_cfg = omega_conf_to_dataclass(self.config.actor)
            self.actor = DataParallelPPOActor(
                config=actor_cfg, actor_module=self.actor_module_fsdp, actor_optimizer=self.actor_optimizer
            )

        if self._is_rollout:
            self._build_rollout(trust_remote_code=self.config.model.get("trust_remote_code", False))

        if self._is_ref:
            # ref policy 路径：默认与 actor 同路径（相同初始权重），也可单独指定（不同初始化）
            ref_model_path = self.config.model.path
            ref_model = self.config.ref.get("model", None)
            if ref_model is not None:
                ref_model_path = ref_model.get("path", self.config.model.path)

            if self.rank == 0:
                print("reference model:", ref_model_path)
            local_path = copy_to_local(ref_model_path, use_shm=use_shm)
            use_prefix_grouper = hasattr(self.config, "actor") and self.config.actor.get("use_prefix_grouper", False)

            # ref TiledMLP：优先用 ref 自己的配置，没有则继承 actor 的配置
            ref_tiled_mlp_config = self.config.ref.get("tiled_mlp", None)
            if ref_tiled_mlp_config is None:
                ref_tiled_mlp_config = self.config.model.get("tiled_mlp", {})
            ref_use_tiled_mlp = ref_tiled_mlp_config.get("enabled", False)
            ref_tiled_mlp_shards = ref_tiled_mlp_config.get("num_shards", 4)

            self.ref_module_fsdp = self._build_model_optimizer(
                model_path=local_path,
                fsdp_config=omega_conf_to_dataclass(self.config.ref.fsdp_config),
                optim_config=None,
                override_model_config=override_model_config,
                use_remove_padding=use_remove_padding,
                use_fused_kernels=use_fused_kernels,
                trust_remote_code=self.config.model.get("trust_remote_code", False),
                use_liger=self.config.model.get("use_liger", False),
                role="ref",
                use_prefix_grouper=use_prefix_grouper,
                use_tiled_mlp=ref_use_tiled_mlp,
                tiled_mlp_shards=ref_tiled_mlp_shards,
            )[0]
            OmegaConf.set_struct(self.config.ref, True)
            with open_dict(self.config.ref):
                self.config.ref.use_remove_padding = use_remove_padding
                self.config.ref.use_fused_kernels = use_fused_kernels
                if use_prefix_grouper:
                    self.config.ref.use_prefix_grouper = use_prefix_grouper
            self.ref_policy = DataParallelPPOActor(config=self.config.ref, actor_module=self.ref_module_fsdp)

        if self._is_actor:
            self.flops_counter = FlopsCounter(self.actor_model_config)
            self.checkpoint_manager = FSDPCheckpointManager(
                model=self.actor_module_fsdp,
                optimizer=self.actor.actor_optimizer,
                lr_scheduler=self.actor_lr_scheduler,
                processing_class=self.processor if self.processor is not None else self.tokenizer,
                checkpoint_config=self.config.actor.checkpoint,
                trust_remote_code=self.config.model.get("trust_remote_code", False),
            )

        if not self._is_actor and self._is_rollout:
            # If ActorRolloutRefWorker is initialized as a standalone rollout,
            # create a checkpoint manager for FSDP model to allow loading FSDP checkpoints for rollout.

            checkpoint_contents = OmegaConf.create({"load_contents": ["model"], "save_contents": []})
            self.checkpoint_manager = FSDPCheckpointManager(
                model=self.actor_module_fsdp,
                optimizer=None,
                lr_scheduler=None,
                processing_class=self.processor if self.processor is not None else self.tokenizer,
                checkpoint_config=checkpoint_contents,
            )

        # Free cached GPU memory so colocated vLLM processes can see it via cudaMemGetInfo
        aggressive_empty_cache(force_sync=True)

    @register(dispatch_mode=make_nd_compute_dataproto_dispatch_fn(mesh_name="actor"))
    @DistProfiler.annotate(color="red", role="actor_update")
    def update_actor(self, data: DataProto):
        """
        【RPC 方法】PPO actor 梯度更新，对应训练循环的 "update policy" 阶段。

        dispatch_mode=make_nd_compute_dataproto_dispatch_fn(mesh_name="actor")：
          按 actor 的 DP 维度切分 DataProto，每个 DP rank 收到自己的 mini-batch 子集。
          collect 时把各 rank 返回的 metrics 合并（通常取均值）。

        执行流程：
          1. 若 param_offload → load_fsdp_model_to_gpu（把 CPU 参数搬回 GPU）
          2. 若 optimizer_offload → load_fsdp_optimizer
          3. with ulysses_sharding_manager：进入 SP 上下文（非 SP 时 no-op）
          4. actor.update_policy(data) → 多个 PPO epoch × micro batch 的 forward-backward-step
          5. 计算 MFU（Model FLOPs Utilization）= 实际 flops / 峰值 flops
          6. lr_scheduler.step()
          7. 若有 offload → 再次卸回 CPU

        Args:
            data: DataProto，包含 input_ids / attention_mask / old_log_probs / advantages / returns 等

        Returns:
            DataProto(meta_info={"metrics": {...}})，含 actor/loss、mfu 等训练指标
        """
        assert self._is_actor
        if self._is_offload_param:
            # 训练前把 FSDP 分片参数从 CPU 搬回 GPU
            load_fsdp_model_to_gpu(self.actor_module_fsdp)
        if self._is_offload_optimizer:
            # 优化器状态（Adam m/v）从 CPU 搬回 GPU
            load_fsdp_optimizer(optimizer=self.actor_optimizer, device_id=get_device_id())

        with self.ulysses_sharding_manager:
            # data 先 to("cpu")：DataParallelPPOActor 内部按 micro_batch 逐块 to(device)，
            # 避免一次性把整个 mini_batch 搬到 GPU 导致显存峰值过高
            data = data.to("cpu")
            data.meta_info.setdefault("pad_token_id", self.tokenizer.pad_token_id)
            with Timer(name="update_policy", logger=None) as timer:
                # update_policy 内部：多轮 PPO epoch × 梯度累积，包含 loss / clip / entropy
                metrics = self.actor.update_policy(data=data)
            delta_time = timer.last
            global_num_tokens = data.meta_info["global_token_num"]
            images_seqlens = data.meta_info.get("images_seqlens", None)
            # MFU 计算：理论 FLOPS / (GPU 峰值 TFLOPS × 时间 × world_size)
            estimated_flops, promised_flops = self.flops_counter.estimate_flops(
                global_num_tokens, delta_time, images_seqlens=images_seqlens
            )
            metrics["perf/mfu/actor"] = (
                estimated_flops * self.config.actor.ppo_epochs / promised_flops / self.world_size
            )
            metrics["perf/max_memory_allocated_gb"] = get_torch_device().max_memory_allocated() / (1024**3)
            metrics["perf/max_memory_reserved_gb"] = get_torch_device().max_memory_reserved() / (1024**3)
            metrics["perf/cpu_memory_used_gb"] = psutil.virtual_memory().used / (1024**3)

            lr = self.actor_lr_scheduler.get_last_lr()[0]
            metrics["actor/lr"] = lr.item() if torch.is_tensor(lr) else lr
            self.actor_lr_scheduler.step()

            output = DataProto(meta_info={"metrics": metrics})
            output = output.to("cpu")

        if self._is_offload_param:
            offload_fsdp_model_to_cpu(self.actor_module_fsdp)
            log_gpu_memory_usage("After offload actor model during update_actor", logger=logger)
        if self._is_offload_optimizer:
            offload_fsdp_optimizer(optimizer=self.actor_optimizer)
            log_gpu_memory_usage("After offload actor optimizer during update_actor", logger=logger)

        return output

    @register(dispatch_mode=make_nd_compute_dataproto_dispatch_fn(mesh_name="rollout"))
    @DistProfiler.annotate(color="red", role="rollout_generate")
    def generate_sequences(self, prompts: DataProto):
        """
        【RPC 方法】vLLM/SGLang 推理生成，对应训练循环的 "rollout" 阶段。

        dispatch_mode=make_nd_compute_dataproto_dispatch_fn(mesh_name="rollout")：
          按 rollout 的 DP 维度切分 prompts，每个推理实例（dp_rank）处理其子集。
          collect 时把各实例产生的 sequences 合并（cat 在 batch 维度）。

        执行流程（HybridEngine 模式，_is_actor=True）：
          1. rollout_mode()   → FSDP 参数收集 → 卸到 CPU → 传给 vLLM → 等待 vLLM ready
          2. rollout.generate_sequences(prompts) → vLLM/SGLang 产生 tokens + log_probs
          3. trainer_mode()   → vLLM 参数释放 / sleep → FSDP 模型从 CPU 搬回 GPU

        纯 rollout 模式（_is_actor=False）：
          跳过 rollout_mode/trainer_mode 切换，直接推理（vLLM 持续占 GPU）

        Args:
            prompts: DataProto，包含 input_ids / attention_mask / position_ids 等

        Returns:
            DataProto，在原 prompts 基础上追加 responses / response_length /
            old_log_probs（从推理引擎读回的 token-level log-prob）等字段
        """
        assert self._is_rollout
        prompts = prompts.to(get_device_id())

        meta_info = {
            "eos_token_id": self.generation_config.eos_token_id
            if self.generation_config is not None
            else self.tokenizer.eos_token_id,
            "pad_token_id": self.generation_config.pad_token_id
            if self.generation_config is not None
            else self.tokenizer.pad_token_id,
        }
        prompts.meta_info.update(meta_info)

        timing_generate = {}
        if self._is_actor:  # For rollout only, we do not switch context.
            loop = get_event_loop()
            loop.run_until_complete(self.rollout_mode())
            log_gpu_memory_usage("After switch to rollout mode", logger=logger)

        with simple_timer("generate_sequences", timing_generate):
            output = self.rollout.generate_sequences(prompts=prompts)

        if self._is_actor:
            loop.run_until_complete(self.trainer_mode())
            log_gpu_memory_usage("After switch to trainer mode", logger=logger)

        # We calculate the average timing across all ranks
        # to make sure meta_info["timing"] is the same
        timing_generate_topk_ratio, timing_generate_min, timing_generate_max = topk_reduce_ratio_min_max(
            timing_generate["generate_sequences"]
        )
        timing_generate = reduce_timing(timing_generate)
        timing_generate.update(
            {
                "generation_timing/max": timing_generate_max,
                "generation_timing/min": timing_generate_min,
                "generation_timing/topk_ratio": timing_generate_topk_ratio,
            }
        )
        output.meta_info["timing"] = timing_generate
        output = output.to("cpu")

        # clear kv cache
        get_torch_device().empty_cache()
        return output

    @register(dispatch_mode=make_nd_compute_dataproto_dispatch_fn(mesh_name="actor"))
    @DistProfiler.annotate(color="blue", role="actor_compute_log_prob")
    def compute_log_prob(self, data: DataProto):
        """
        【RPC 方法】用 actor FSDP 模型计算 token-level log-prob。

        有两种调用方：
          1. 来自 RayPPOTrainer.compute_log_prob：计算 actor 当前策略的 old_log_probs
             （rollout 后立即调用，用于后续 PPO ratio 计算）
          2. 来自 compute_ref_log_prob（LoRA 模式）：关闭 LoRA adapter，
             用"裸 base 模型"计算 ref log_prob

        dispatch_mode=make_nd_compute_dataproto_dispatch_fn(mesh_name="actor")：
          按 actor DP rank 切分 data，各自计算后 collect 合并。

        LoRA 逻辑（is_lora=True 时）：
          · data.meta_info["is_lora"] = True → 用 adapter_ctx 关闭 LoRA → 计算 ref log_prob
          · 返回字段 "ref_log_prob" 而非 "old_log_probs"

        Returns:
            DataProto，含以下字段之一：
              · old_log_probs + entropys（正常 actor log_prob）
              · ref_log_prob（LoRA ref 路径）
        """
        assert self._is_actor
        if self._is_offload_param:
            load_fsdp_model_to_gpu(self.actor_module_fsdp)

        # Support all hardwares
        from contextlib import nullcontext

        is_lora = data.meta_info.pop("is_lora", False)
        adapter_ctx = self.actor.actor_module.disable_adapter() if is_lora else nullcontext()
        # we should always recompute old_log_probs when it is HybridEngine
        config_source = self.config.ref if is_lora else self.config.rollout
        data.meta_info["micro_batch_size"] = config_source.log_prob_micro_batch_size_per_gpu
        data.meta_info["max_token_len"] = config_source.log_prob_max_token_len_per_gpu
        data.meta_info["use_dynamic_bsz"] = config_source.log_prob_use_dynamic_bsz
        data.meta_info["temperature"] = self.config.rollout.temperature
        data.meta_info.setdefault("pad_token_id", self.tokenizer.pad_token_id)
        # perform recompute log_prob
        calculate_entropy = not is_lora
        with self.ulysses_sharding_manager:
            with adapter_ctx:
                outputs = self.actor.compute_log_prob(data=data, calculate_entropy=calculate_entropy)
            if not is_lora:
                tensors = {"old_log_probs": outputs["log_probs"]}
            else:
                tensors = {"ref_log_prob": outputs["log_probs"]}
            if calculate_entropy:
                tensors["entropys"] = outputs["entropys"]
            if "sum_pi_squared" in outputs:
                tensors["sum_pi_squared"] = outputs["sum_pi_squared"]
            output = DataProto.from_dict(
                tensors=tensors,
                meta_info={"temperature": self.config.rollout.temperature},
            )

        output = output.to("cpu")

        # https://pytorch.org/docs/stable/notes/fsdp.html#fsdp-notes
        # unshard the root FSDP module
        if self.world_size > 1 and fsdp_version(self.actor.actor_module) == 1:
            self.actor.actor_module._handle.reshard(True)

        if self._is_offload_param:
            offload_fsdp_model_to_cpu(self.actor_module_fsdp)
            log_gpu_memory_usage("After offload actor model during compute_log_prob", logger=logger)

        return output

    @register(dispatch_mode=make_nd_compute_dataproto_dispatch_fn(mesh_name="actor"))
    @DistProfiler.annotate(color="olive", role="ref_compute_log_prob")
    def compute_ref_log_prob(self, data: DataProto):
        """
        【RPC 方法】计算参考策略（ref policy）的 token-level log-prob，用于 KL 散度约束。

        两种实现路径（互斥）：

        路径 A：LoRA 模式（_is_lora=True）
          · 参考策略 = 去掉 LoRA adapter 的 base 模型（无需单独 ref_module）
          · 设置 data.meta_info["is_lora"] = True 后复用 compute_log_prob()
          · 节省显存：不需要额外一份 ref 参数

        路径 B：独立 ref 模型（_is_ref=True 且非 LoRA）
          · 使用 self.ref_policy（FSDP 包裹，CPUOffload=True）
          · 推理后手动 reshard FSDP root module（避免参数残留在 GPU 上）

        为什么 compute_ref_log_prob 在 actor mesh 上 dispatch？
          · 在 actor_rollout_ref 角色下 actor 和 ref 在同一进程；
          · 用 actor 的 DP 划分方式切分 data，与 actor 保持一致

        Returns:
            DataProto，含 "ref_log_prob" 字段（同位置 token 的 ref policy log-prob）
        """
        if self._is_lora:
            # LoRA 路径：base 模型 = ref policy，设标记后复用 compute_log_prob
            data.meta_info["is_lora"] = True
            return self.compute_log_prob(data)
        assert self._is_ref
        # 独立 ref 模型路径

        micro_batch_size = self.config.ref.log_prob_micro_batch_size_per_gpu
        data.meta_info["micro_batch_size"] = micro_batch_size
        data.meta_info["temperature"] = self.config.rollout.temperature
        data.meta_info["max_token_len"] = self.config.ref.log_prob_max_token_len_per_gpu
        data.meta_info["use_dynamic_bsz"] = self.config.ref.log_prob_use_dynamic_bsz
        data.meta_info.setdefault("pad_token_id", self.tokenizer.pad_token_id)
        with self.ulysses_sharding_manager:
            data = data.to("cpu")  # data will to device with each micro batch on ref.compute_log_prob
            outputs = self.ref_policy.compute_log_prob(data=data, calculate_entropy=False)
            output = DataProto.from_dict(tensors={"ref_log_prob": outputs["log_probs"]})

        output = output.to("cpu")

        # https://pytorch.org/docs/stable/notes/fsdp.html#fsdp-notes
        # unshard the root FSDP module
        if self.world_size > 1:
            if fsdp_version(self.ref_policy.actor_module) == 1:
                self.ref_policy.actor_module._handle.reshard(True)
            elif fsdp_version(self.ref_policy.actor_module) == 2:
                self.ref_policy.actor_module.reshard()

        return output

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def save_checkpoint(self, local_path, hdfs_path=None, global_step=0, max_ckpt_to_keep=None):
        """
        【RPC 方法】保存 actor checkpoint（模型 + optimizer + lr_scheduler + tokenizer）。

        dispatch_mode=ONE_TO_ALL：Driver 把同一份调用广播给所有 Worker，
        各 Worker 各自负责保存自己的分片（SHARDED_STATE_DICT 模式）或 rank 0 汇总（FULL_STATE_DICT）。

        LoRA 额外保存：
          · adapter 参数单独保存到 {local_path}/lora_adapter/ 目录
          · layered_summon_lora_params：逐层 all-gather LoRA 参数，peak 显存更低

        offload 注意事项：
          · 保存前 load 回 GPU，保存后重新 offload 到 CPU
        """
        from verl.utils.logger import log_with_rank

        # 只有 actor 角色需要保存（rollout/ref 只读，不更新参数）
        assert self._is_actor

        if self._is_offload_param:
            load_fsdp_model_to_gpu(self.actor_module_fsdp)

        self.checkpoint_manager.save_checkpoint(
            local_path=local_path, hdfs_path=hdfs_path, global_step=global_step, max_ckpt_to_keep=max_ckpt_to_keep
        )
        dist.barrier()

        if self._is_lora and hasattr(getattr(self, "actor_module", self.actor_module_fsdp), "peft_config"):
            lora_save_path = os.path.join(local_path, "lora_adapter")
            peft_model = getattr(self, "actor_module", self.actor_module_fsdp)
            peft_config = {}
            if dist.get_rank() == 0:
                os.makedirs(lora_save_path, exist_ok=True)
                peft_config = asdict(peft_model.peft_config.get("default", {}))
                peft_config["task_type"] = peft_config["task_type"].value
                peft_config["peft_type"] = peft_config["peft_type"].value
                peft_config["target_modules"] = list(peft_config["target_modules"])
            try:
                if fsdp_version(self.actor_module_fsdp) > 0:
                    self.actor_module_fsdp = self.actor_module_fsdp.to(get_device_name())
                    lora_params = layered_summon_lora_params(self.actor_module_fsdp)
                    if dist.get_rank() == 0:
                        save_file(lora_params, os.path.join(lora_save_path, "adapter_model.safetensors"))
                        with open(os.path.join(lora_save_path, "adapter_config.json"), "w", encoding="utf-8") as f:
                            json.dump(peft_config, f, ensure_ascii=False, indent=4)
            except Exception as e:
                log_with_rank(
                    f"Save LoRA Adapter Error ({e})", rank=dist.get_rank(), logger=logger, log_only_rank_0=True
                )

            dist.barrier()
            log_with_rank(
                f"[rank-{self.rank}]: Saved LoRA adapter to: {lora_save_path}",
                rank=dist.get_rank(),
                logger=logger,
                log_only_rank_0=True,
            )

        if self._is_offload_param:
            offload_fsdp_model_to_cpu(self.actor_module_fsdp)

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def load_checkpoint(self, local_path, hdfs_path=None, del_local_after_load=False):
        """
        【RPC 方法】从 local_path 加载 actor / rollout checkpoint，支持断点续训。

        local_path=None 的语义：
          · 说明没有历史 checkpoint（首次启动），直接执行 offload（若有）后返回。
          · 不是 error，是正常的"从头训练"路径。

        del_local_after_load=True：
          · 加载后删除本地文件（减少磁盘占用），通常在 HDFS 场景下用。
        """
        assert self._is_actor or (not self._is_actor and self._is_rollout), (
            f"Checkpoint loading is only supported for Actor or standalone Rollout Workers, but got "
            f"{self._is_actor} and {self._is_rollout}"
        )

        # local_path=None 表示从头训练，无需加载；仍需执行 offload 以与训练流程状态一致
        if local_path is None:
            if self._is_offload_param:
                offload_fsdp_model_to_cpu(self.actor_module_fsdp)
            if self._is_offload_optimizer:
                offload_fsdp_optimizer(self.actor_optimizer)
            return

        if self._is_offload_param:
            load_fsdp_model_to_gpu(self.actor_module_fsdp)

        self.checkpoint_manager.load_checkpoint(
            local_path=local_path, hdfs_path=hdfs_path, del_local_after_load=del_local_after_load
        )

        if self._is_offload_param:
            offload_fsdp_model_to_cpu(self.actor_module_fsdp)

        if self._is_offload_optimizer:
            offload_fsdp_optimizer(self.actor_optimizer)

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def start_profile(self, **kwargs) -> None:
        """Start profiling for the current rank in the current training step."""
        self.profiler.start(**kwargs)

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def stop_profile(self) -> None:
        """Stop profiling for the current rank in the current training step."""
        self.profiler.stop()

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def dump_memory_snapshot(self, tag: str = "manual", sub_dir: str = None) -> None:
        """Manually trigger a CUDA memory snapshot dump on all ranks."""
        # Memory snapshot is now handled by the profiler system
        # This method is kept for backward compatibility but delegates to profiler
        if hasattr(self, "profiler") and hasattr(self.profiler, "_impl"):
            try:
                # Try to use the profiler's memory snapshot functionality
                if hasattr(self.profiler._impl, "sampler"):
                    out_dir = OmegaConf.select(self.config, "actor.profiler.save_path") or "."
                    self.profiler._impl.sampler.dump_memory_snapshot(out_dir=out_dir, tag=tag, sub_dir=sub_dir)
            except Exception:
                # silently ignore if profiler doesn't support memory snapshots
                pass


@deprecated("legacy worker implementation is deprecated and will be removed in v0.8.0")
class CriticWorker(Worker, DistProfilerExtension):
    """
    【Critic Worker 类】专门负责价值函数（V(s)）的前向推理和梯度更新。

    与 ActorRolloutRefWorker 的区别：
      · Critic 不做 rollout（无 vLLM），没有 HybridEngine 模式切换逻辑
      · Critic 模型是 AutoModelForTokenClassification 变体（每个 token 输出一个 scalar value）
        通过 load_valuehead_model 加载，在模型头部加 1 维线性层
      · config 类型是 FSDPCriticConfig（与 actor 的 DictConfig 不同，已 dataclass 化）

    主要方法：
      init_model       → 加载 Critic FSDP 模型 + optimizer + CheckpointManager
      compute_values   → 前向计算 V(s_t)（无梯度，用于 GAE advantage 计算）
      update_critic    → PPO critic 梯度更新（最小化 value loss）
      save/load_checkpoint
    """

    def __init__(self, config: FSDPCriticConfig):
        """
        【构造函数】与 ActorRolloutRefWorker.__init__ 结构相同，但配置来源不同。

        注意事项：
          · 仅初始化 torch.distributed、device_mesh、batch size 归一化
          · 模型加载在 init_model() 中（RPC 调用时）
          · 与 Actor colocate 时，若 Actor 已调用 init_process_group，这里会跳过（已初始化判断缺失）
            → 实际上 colocate 场景下是同一 Ray Actor 进程，共享 process_group
        """
        Worker.__init__(self)
        omega_profiler_config = config.get("profiler", {})
        profiler_config = omega_conf_to_dataclass(omega_profiler_config, dataclass_type=ProfilerConfig)
        if omega_profiler_config.get("tool", None) in ["npu", "nsys", "torch", "torch_memory"]:
            tool_config = omega_conf_to_dataclass(
                omega_profiler_config.get("tool_config", {}).get(omega_profiler_config.get("tool"))
            )
        else:
            tool_config = None
        DistProfilerExtension.__init__(
            self, DistProfiler(rank=self.rank, config=profiler_config, tool_config=tool_config)
        )
        import torch.distributed

        self.config = config
        if not torch.distributed.is_initialized():
            # Critic 单独部署时自己初始化 process_group
            torch.distributed.init_process_group(
                backend=get_nccl_backend(),
                timeout=datetime.timedelta(seconds=self.config.get("nccl_timeout", 600)),
                init_method=os.environ.get("DIST_INIT_METHOD", None),
            )
        self.config: FSDPCriticConfig = config

        # ── device_mesh（与 Actor 逻辑相同）─────────────────────────────────────
        world_size = torch.distributed.get_world_size()
        from torch.distributed.device_mesh import init_device_mesh

        fsdp_size = self.config.model.fsdp_config.fsdp_size
        self.device_mesh = create_device_mesh(world_size=world_size, fsdp_size=fsdp_size)

        self.ulysses_device_mesh = None
        self.ulysses_sequence_parallel_size = self.config.get("ulysses_sequence_parallel_size", 1)
        dp = world_size // self.ulysses_sequence_parallel_size
        if self.ulysses_sequence_parallel_size > 1:
            self.ulysses_device_mesh = init_device_mesh(
                device_name, mesh_shape=(dp, self.ulysses_sequence_parallel_size), mesh_dim_names=["dp", "sp"]
            )

        # create training dispatch
        if self.ulysses_device_mesh is not None:
            is_collect = self.ulysses_device_mesh["sp"].get_local_rank() == 0
            self._register_dispatch_collect_info(
                "critic", dp_rank=self.ulysses_device_mesh["dp"].get_local_rank(), is_collect=is_collect
            )
        else:
            self._register_dispatch_collect_info("critic", dp_rank=self.rank, is_collect=True)

        self.ulysses_sharding_manager = FSDPUlyssesShardingManager(self.ulysses_device_mesh)

        # set FSDP offload params
        self._is_offload_param = self.config.model.fsdp_config.param_offload
        self._is_offload_optimizer = self.config.model.fsdp_config.optimizer_offload

        # normalize config
        self.config.ppo_mini_batch_size *= self.config.rollout_n
        self.config.ppo_mini_batch_size //= torch.distributed.get_world_size() // self.ulysses_sequence_parallel_size
        if self.config.ppo_micro_batch_size is not None:
            self.config.ppo_micro_batch_size //= (
                torch.distributed.get_world_size() // self.ulysses_sequence_parallel_size
            )
            self.config.forward_micro_batch_size //= (
                torch.distributed.get_world_size() // self.ulysses_sequence_parallel_size
            )
            self.config.ppo_micro_batch_size_per_gpu = self.config.ppo_micro_batch_size
            self.config.forward_micro_batch_size_per_gpu = self.config.forward_micro_batch_size

        if self.config.ppo_micro_batch_size_per_gpu is not None:
            assert self.config.ppo_mini_batch_size % self.config.ppo_micro_batch_size_per_gpu == 0, (
                f"normalized ppo_mini_batch_size {self.config.ppo_mini_batch_size} should be divisible by "
                f"ppo_micro_batch_size_per_gpu {self.config.ppo_micro_batch_size_per_gpu}"
            )
            assert self.config.ppo_mini_batch_size // self.config.ppo_micro_batch_size_per_gpu > 0, (
                f"normalized ppo_mini_batch_size {self.config.ppo_mini_batch_size} should be larger than "
                f"ppo_micro_batch_size_per_gpu {self.config.ppo_micro_batch_size_per_gpu}"
            )
        self._is_lora = (
            self.config.model.get("lora_adapter_path") is not None or self.config.model.get("lora_rank", 0) > 0
        )
        self.use_orig_params = self.config.model.fsdp_config.get("use_orig_params", False)

    def _build_critic_model_optimizer(self, config: FSDPCriticConfig):
        """
        【私有方法】构建 Critic 模型（value head）+ FSDP 包裹 + optimizer + lr_scheduler。

        与 ActorRolloutRefWorker._build_model_optimizer 的主要区别：
          1. 使用 load_valuehead_model 而非 AutoModelForCausalLM.from_pretrained
             → 加载后在模型顶部添加 1 个线性层（num_labels=1），输出 scalar value
          2. Critic 的 tokenizer 路径是 config.model.tokenizer_path，可与 actor 不同
             （例如 Critic 用不同 tokenizer 的模型，但实际训练常与 Actor 一致）
          3. Critic 不需要 rollout 引擎，无 HybridEngine 逻辑
          4. forward_micro_batch_size：Critic 的前向推理 batch size（compute_values 用）
             与 ppo_micro_batch_size（反向 update 用）分开控制

        Returns:
            (critic_module_fsdp, critic_optimizer, critic_lr_scheduler)
        """
        from torch.distributed.fsdp import MixedPrecision

        from verl.utils.model import load_valuehead_model, print_model_size
        from verl.utils.torch_dtypes import PrecisionType

        use_shm = config.model.get("use_shm", False)
        local_path = copy_to_local(config.model.path, use_shm=use_shm)
        # Critic tokenizer 路径独立配置：通常与 Actor 一致，但允许使用不同 tokenizer 的 Critic 模型
        # tokenizer 用于 pad_token_id 等，不影响 value 计算本身
        tokenizer_path = copy_to_local(config.model.tokenizer_path, use_shm=use_shm)
        self.tokenizer = hf_tokenizer(tokenizer_path, trust_remote_code=config.model.get("trust_remote_code", False))
        self.processor = hf_processor(tokenizer_path, trust_remote_code=config.model.get("trust_remote_code", False))

        if self.config.model.get("custom_chat_template", None) is not None:
            if self.processor is not None:
                self.processor.chat_template = self.config.model.custom_chat_template
            else:
                self.tokenizer.chat_template = self.config.model.custom_chat_template
        override_config = OmegaConf.to_container(OmegaConf.create(self.config.model.get("override_config", {})))
        override_config_kwargs = {
            "bos_token_id": self.tokenizer.bos_token_id,
            "eos_token_id": self.tokenizer.eos_token_id,
            "pad_token_id": self.tokenizer.pad_token_id,
        }
        override_config_kwargs.update(override_config)
        if self.rank == 0:
            print(f"Critic overriding config {override_config_kwargs}")

        torch_dtype = self.config.model.fsdp_config.get("model_dtype", "fp32")
        torch_dtype = PrecisionType.to_dtype(torch_dtype)

        from transformers import AutoConfig

        # override model kwargs
        attn_implementation = override_config.get("attn_implementation", "flash_attention_2")
        critic_model_config = AutoConfig.from_pretrained(
            local_path,
            attn_implementation=attn_implementation,
            trust_remote_code=config.model.get("trust_remote_code", False),
        )
        # TODO: VL models use VisionAttention, which directly uses flash_attention in transformers>=4.53
        # which will be patched by _ulysses_flash_attention_forward, but errorly misses position_ids
        # Maybe support Ulysses in VisionAttention in the future and remove this patch
        if self.ulysses_sequence_parallel_size > 1 and hasattr(critic_model_config, "vision_config"):
            critic_model_config.vision_config._attn_implementation = "eager"

        critic_model_config.num_labels = 1
        # patch for kimi-vl
        if getattr(critic_model_config, "model_type", None) == "kimi_vl":
            critic_model_config.text_config.topk_method = "greedy"

        init_context = get_init_weight_context_manager(
            use_meta_tensor=not critic_model_config.tie_word_embeddings, mesh=self.device_mesh
        )

        # TiledMLP configuration for memory-efficient MLP computation
        tiled_mlp_config = config.model.get("tiled_mlp", {})
        use_tiled_mlp = tiled_mlp_config.get("enabled", False)
        tiled_mlp_shards = tiled_mlp_config.get("num_shards", 4)

        # TiledMLP requires FSDP2 for correct gradient computation
        if use_tiled_mlp and config.strategy == "fsdp":
            raise ValueError("TiledMLP requires FSDP2. Set `critic.strategy=fsdp2`.")

        with init_context(), warnings.catch_warnings():
            warnings.simplefilter("ignore")
            critic_model_config.classifier_dropout = 0.0
            critic_model_config.hidden_dropout = "0"
            critic_model_config.summary_dropout_prob = 0.0

            critic_module = load_valuehead_model(
                local_path,
                torch_dtype,
                critic_model_config,
                config.model.get("trust_remote_code", False),
            )

            use_remove_padding = config.model.get("use_remove_padding", False)

            apply_monkey_patch(
                model=critic_module,
                use_remove_padding=use_remove_padding,
                ulysses_sp_size=self.ulysses_sequence_parallel_size,
                use_tiled_mlp=use_tiled_mlp,
                tiled_mlp_shards=tiled_mlp_shards,
            )

            # some parameters may not in torch_dtype
            critic_module.to(torch_dtype)

            if config.model.get("enable_gradient_checkpointing", False):
                critic_module.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

        if self._is_lora:
            print("Applying LoRA to critic module")
            critic_module.enable_input_require_grads()

            # Check if we should load a pre-trained LoRA adapter
            lora_adapter_path = self.config.model.get("lora_adapter_path")
            if lora_adapter_path is not None:
                from peft import PeftModel

                print(f"Loading pre-trained LoRA adapter to critic from: {lora_adapter_path}")

                # Copy adapter to local if needed
                local_adapter_path = copy_to_local(lora_adapter_path, use_shm=self.config.model.get("use_shm", False))

                critic_module = PeftModel.from_pretrained(critic_module, local_adapter_path, is_trainable=True)
                peft_config = critic_module.peft_config["default"]
                # Ensure task_type is TaskType enum, not string
                # Use TOKEN_CLS for Critic since it's loaded as AutoModelForTokenClassification
                if isinstance(peft_config.task_type, str):
                    peft_config.task_type = TaskType.TOKEN_CLS

            else:
                # Convert config to regular Python types before creating PEFT model
                # Use TOKEN_CLS for Critic since it's loaded as AutoModelForTokenClassification
                lora_config = {
                    "task_type": TaskType.TOKEN_CLS,
                    "r": self.config.model.lora_rank,
                    "lora_alpha": self.config.model.lora_alpha,
                    "target_modules": convert_to_regular_types(self.config.model.target_modules),
                    "bias": "none",
                }
                critic_module = get_peft_model(critic_module, LoraConfig(**lora_config))

        if self.rank == 0:
            print_model_size(critic_module)

        self.critic_model_config = critic_model_config

        fsdp_config = self.config.model.fsdp_config
        mixed_precision_config = fsdp_config.get("mixed_precision", None)
        if mixed_precision_config is not None:
            param_dtype = PrecisionType.to_dtype(mixed_precision_config.get("param_dtype", "bf16"))
            reduce_dtype = PrecisionType.to_dtype(mixed_precision_config.get("reduce_dtype", "fp32"))
            buffer_dtype = PrecisionType.to_dtype(mixed_precision_config.get("buffer_dtype", "fp32"))
        else:
            param_dtype = torch.bfloat16
            reduce_dtype = torch.float32
            buffer_dtype = torch.float32

        mixed_precision = MixedPrecision(param_dtype=param_dtype, reduce_dtype=reduce_dtype, buffer_dtype=buffer_dtype)

        auto_wrap_policy = get_fsdp_wrap_policy(
            module=critic_module,
            config=self.config.model.fsdp_config.wrap_policy,
            is_lora=self._is_lora,
        )

        log_gpu_memory_usage("Before critic FSDP", logger=None)

        fsdp_mesh = self.device_mesh
        sharding_strategy = get_sharding_strategy(fsdp_mesh)

        self.use_orig_params = fsdp_config.get("use_orig_params", False)
        if self.config.model.get("freeze_vision_tower", False):
            vision_tower = get_vl_model_vision_tower(critic_module)
            if vision_tower is not None:
                vision_tower.requires_grad_(False)
                self.use_orig_params = True
                if self.rank == 0:
                    print("[critic model] Vision tower is set to not trainable.")
            else:
                if self.rank == 0:
                    print("[critic model] No vision tower found.")

        # Note: We force turn off CPUOffload for critic because it causes incorrect results when using grad accumulation
        if config.strategy == "fsdp":
            critic_module = FSDP(
                critic_module,
                param_init_fn=init_fn,
                use_orig_params=self.use_orig_params,
                auto_wrap_policy=auto_wrap_policy,
                device_id=get_device_id(),
                sharding_strategy=sharding_strategy,
                mixed_precision=mixed_precision,
                sync_module_states=True,
                forward_prefetch=self.config.model.fsdp_config.forward_prefetch,
                device_mesh=self.device_mesh,
                cpu_offload=None,
            )
        elif config.strategy == "fsdp2":
            assert CPUOffloadPolicy is not None, "PyTorch version >= 2.4 is required for using fully_shard API (FSDP2)"
            mp_policy = MixedPrecisionPolicy(
                param_dtype=param_dtype, reduce_dtype=reduce_dtype, cast_forward_inputs=True
            )
            offload_policy = None
            if fsdp_config.offload_policy:
                self._is_offload_param = False
                self._is_offload_optimizer = False
                offload_policy = CPUOffloadPolicy(pin_memory=True)

            fsdp_kwargs = {
                "mesh": fsdp_mesh,
                "mp_policy": mp_policy,
                "offload_policy": offload_policy,
                "reshard_after_forward": fsdp_config.reshard_after_forward,
                "shard_placement_fn": get_shard_placement_fn(fsdp_size=self.device_mesh.shape[-1]),
            }
            full_state = critic_module.state_dict()
            apply_fsdp2(critic_module, fsdp_kwargs, fsdp_config)
            fsdp2_load_full_state_dict(critic_module, full_state, fsdp_mesh, offload_policy)
        else:
            raise NotImplementedError(f"Unknown strategy {config.strategy}")

        if config.model.get("enable_activation_offload", False):
            enable_gradient_checkpointing = config.model.get("enable_gradient_checkpointing", False)
            enable_activation_offloading(critic_module, config.strategy, enable_gradient_checkpointing)

        log_gpu_memory_usage("After critic FSDP", logger=None)

        critic_optimizer = build_optimizer(critic_module.parameters(), config.optim)

        total_steps = config.optim.get("total_training_steps", 0)
        num_warmup_steps = int(config.optim.get("lr_warmup_steps", -1))

        lr_scheduler_type = config.optim.get("lr_scheduler_type", "constant")
        if num_warmup_steps < 0:
            num_warmup_steps_ratio = config.optim.get("lr_warmup_steps_ratio", 0.0)
            num_warmup_steps = int(num_warmup_steps_ratio * total_steps)

        if self.rank == 0:
            print(f"Total steps: {total_steps}, num_warmup_steps: {num_warmup_steps}")

        from verl.utils.torch_functional import get_constant_schedule_with_warmup, get_cosine_schedule_with_warmup

        if lr_scheduler_type == "constant":
            critic_lr_scheduler = get_constant_schedule_with_warmup(
                optimizer=critic_optimizer, num_warmup_steps=num_warmup_steps
            )
        elif lr_scheduler_type == "cosine":
            min_lr_ratio = config.optim.get("min_lr_ratio", 0.0)
            num_cycles = config.optim.get("num_cycles", 0.5)
            critic_lr_scheduler = get_cosine_schedule_with_warmup(
                optimizer=critic_optimizer,
                num_warmup_steps=num_warmup_steps,
                num_training_steps=total_steps,
                min_lr_ratio=min_lr_ratio,
                num_cycles=num_cycles,
            )
        else:
            raise NotImplementedError(f"LR scheduler type {lr_scheduler_type} is not supported")

        return critic_module, critic_optimizer, critic_lr_scheduler

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def init_model(self):
        """
        【RPC 方法】初始化 Critic 模型 + DataParallelPPOCritic + CheckpointManager。

        ONE_TO_ALL：广播给所有 Critic Worker，各自加载权重并初始化 FSDP。
        """
        import_external_libs(self.config.model.get("external_lib", None))

        from verl.workers.critic import DataParallelPPOCritic

        self.critic_module, self.critic_optimizer, self.critic_lr_scheduler = self._build_critic_model_optimizer(
            self.config
        )

        if self._is_offload_param:
            offload_fsdp_model_to_cpu(self.critic_module)
            log_gpu_memory_usage("After offload critic model during init", logger=logger)
        if self._is_offload_optimizer:
            offload_fsdp_optimizer(optimizer=self.critic_optimizer)
            log_gpu_memory_usage("After offload critic optimizer during init", logger=logger)

        # DataParallelPPOCritic：封装 compute_values / update_critic 逻辑（micro batch 循环）
        self.critic = DataParallelPPOCritic(
            config=self.config, critic_module=self.critic_module, critic_optimizer=self.critic_optimizer
        )

        self.flops_counter = FlopsCounter(self.critic_model_config)
        self.checkpoint_manager = FSDPCheckpointManager(
            model=self.critic_module,
            optimizer=self.critic_optimizer,
            lr_scheduler=self.critic_lr_scheduler,
            processing_class=self.processor if self.processor is not None else self.tokenizer,
            checkpoint_config=self.config.checkpoint,
            trust_remote_code=self.config.model.get("trust_remote_code", False),
        )

    @register(dispatch_mode=make_nd_compute_dataproto_dispatch_fn(mesh_name="critic"))
    @DistProfiler.annotate(color="cyan", role="compute_values")
    def compute_values(self, data: DataProto):
        """
        【RPC 方法】用 Critic 模型前向计算 token-level value V(s_t)。

        在训练循环中的位置：
          rollout → compute_reward → compute_ref_log_prob → **compute_values** → compute_advantage → update_actor/critic

        dispatch_mode=make_nd_compute_dataproto_dispatch_fn(mesh_name="critic")：
          按 critic DP rank 切分 data。

        注意：此函数仅做前向，不计算梯度（torch.no_grad() 在 DataParallelPPOCritic 内部）。
        forward_micro_batch_size 与 ppo_micro_batch_size 分开，允许前向用更大 batch（无梯度时显存更省）。

        Returns:
            DataProto，含 "values" 字段（shape: [batch, seq_len]）
        """
        if self._is_offload_param:
            load_fsdp_model_to_gpu(self.critic_module)
        # forward_micro_batch_size_per_gpu：无梯度的前向推理 micro batch（可比 ppo_micro 更大）
        micro_batch_size = self.config.forward_micro_batch_size_per_gpu
        data.meta_info["micro_batch_size"] = micro_batch_size
        data.meta_info["max_token_len"] = self.config.forward_max_token_len_per_gpu
        data.meta_info["use_dynamic_bsz"] = self.config.use_dynamic_bsz
        with self.ulysses_sharding_manager:
            data = data.to("cpu")  # 逐 micro batch 搬到 GPU
            values = self.critic.compute_values(data=data)
            output = DataProto.from_dict(tensors={"values": values})

        output = output.to("cpu")
        if self._is_offload_param:
            offload_fsdp_model_to_cpu(self.critic_module)
        return output

    @register(dispatch_mode=make_nd_compute_dataproto_dispatch_fn(mesh_name="critic"))
    @DistProfiler.annotate(color="pink", role="critic_update")
    def update_critic(self, data: DataProto):
        """
        【RPC 方法】PPO Critic 梯度更新，最小化 value loss（clipped value loss）。

        dispatch_mode 同 compute_values，按 critic DP rank 切分。

        Returns:
            DataProto(meta_info={"metrics": {...}})，含 critic/loss、mfu 等指标
        """
        if self._is_offload_param:
            load_fsdp_model_to_gpu(self.critic_module)
        if self._is_offload_optimizer:
            load_fsdp_optimizer(optimizer=self.critic_optimizer, device_id=get_device_id())

        with self.ulysses_sharding_manager:
            data = data.to("cpu")  # 逐 micro batch 搬到 GPU
            with Timer(name="update_critic", logger=None) as timer:
                metrics = self.critic.update_critic(data=data)
            delta_time = timer.last

            global_num_tokens = data.meta_info["global_token_num"]
            estimated_flops, promised_flops = self.flops_counter.estimate_flops(global_num_tokens, delta_time)
            metrics["perf/mfu/critic"] = estimated_flops * self.config.ppo_epochs / promised_flops / self.world_size

            lr = self.critic_lr_scheduler.get_last_lr()[0]
            metrics["critic/lr"] = lr
            self.critic_lr_scheduler.step()

            output = DataProto(batch=None, meta_info={"metrics": metrics})

        if self._is_offload_param:
            offload_fsdp_model_to_cpu(self.critic_module)
        if self._is_offload_optimizer:
            offload_fsdp_optimizer(optimizer=self.critic_optimizer)

        output = output.to("cpu")
        return output

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def save_checkpoint(self, local_path, hdfs_path=None, global_step=0, max_ckpt_to_keep=None):
        """【RPC 方法】保存 Critic checkpoint，同 ActorRolloutRefWorker.save_checkpoint 逻辑。"""
        import torch

        if self._is_offload_param:
            load_fsdp_model_to_gpu(self.critic_module)

        self.checkpoint_manager.save_checkpoint(
            local_path=local_path, hdfs_path=hdfs_path, global_step=global_step, max_ckpt_to_keep=max_ckpt_to_keep
        )

        torch.distributed.barrier()
        if self._is_offload_param:
            offload_fsdp_model_to_cpu(self.critic_module)

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def load_checkpoint(self, local_path, hdfs_path=None, del_local_after_load=True):
        """【RPC 方法】加载 Critic checkpoint，del_local_after_load 默认 True（HDFS 场景）。"""
        import torch

        if self._is_offload_param:
            load_fsdp_model_to_gpu(self.critic_module)

        self.checkpoint_manager.load_checkpoint(
            local_path=local_path, hdfs_path=hdfs_path, del_local_after_load=del_local_after_load
        )

        torch.distributed.barrier()
        if self._is_offload_param:
            offload_fsdp_model_to_cpu(self.critic_module)

        if self._is_offload_optimizer:
            offload_fsdp_optimizer(self.critic_optimizer)


# ================================= Async related workers =================================
class AsyncActorRolloutRefWorker(ActorRolloutRefWorker):
    """
    【异步 Actor Worker 类】在 ActorRolloutRefWorker 基础上新增 async update_weights 方法。

    为什么需要 Async 版本？
      · 标准 PPO 中，rollout → update_actor 是串行的（rollout 结束后才能更新 actor）
      · Async RL（如 RLVR / 在线 DPO）中，rollout 与 actor 更新可以部分重叠（overlap）：
          · Actor 在更新参数的同时，vLLM 引擎仍可以用旧参数跑下一批 rollout
          · update_weights 完成后 vLLM 切换到新参数
      · blocking=False：这个 RPC 调用是非阻塞的；Driver 发出调用后立刻收到 ObjectRef，
        不等待真正完成，允许 Driver 继续调度其他任务（如下一批 compute_reward）

    调用链：
      RayPPOTrainer.fit() 在异步模式下调用 actor_rollout_wg.update_weights.remote()
        → AsyncActorRolloutRefWorker.update_weights()
          → await self.rollout_mode()     （收集 FSDP 参数 → 传给 vLLM）
      在此 await 期间，Driver 的 event loop 可以继续处理其他 RPC
    """

    @register(dispatch_mode=Dispatch.ONE_TO_ALL, blocking=False)
    async def update_weights(self, global_steps: int = None):
        """
        【异步 RPC 方法】执行 rollout_mode 权重同步：FSDP 参数 → vLLM 引擎。

        blocking=False：Driver 侧不会阻塞等待此方法完成，而是收到 ObjectRef 后继续执行。
        调用方通过 ray.get(ref) 在需要时才同步等待（例如下一次 generate_sequences 前）。

        Args:
            global_steps: 当前训练步数（日志用，不影响权重同步逻辑）

        Returns:
            True（表示权重同步完成，ray.get() 后可验证）
        """
        await self.rollout_mode()
        return True
