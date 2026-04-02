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
#
# =============================================================================
# 【中文】调度（dispatch）与 Worker 上 @register 的关系
#
# Worker 类里的方法若写上 @register(dispatch_mode=..., execute_mode=...)，WorkerGroup 在 _bind_worker_method
# 时会为 **Driver 侧**动态挂一个同名方法。你调用 wg.update_actor(batch) 时实际发生：
#   1) dispatch_fn(worker_group, batch)：把 **一个** DataProto 切成 world_size 份（或复制给每 rank）
#   2) execute_fn：通常是 execute_all_async → 对每个 Ray worker 调 method.remote(该 rank 的那一份)
#   3) 若 blocking：ray.get 等全部完成
#   4) collect_fn：把各 rank 返回的 DataProto **沿 batch 维拼回**一个（或只取需要收集的 rank）
#
# 常见 dispatch_mode（见下方 DISPATCH_MODE_FN_REGISTRY）：
#   - ONE_TO_ALL：每个 rank 收到 **相同** 参数（如 init_model、save_checkpoint）。
#   - DP_COMPUTE_PROTO：DataProto 按 **数据并行** 切 chunk；若 batch 不能整除 world_size 会自动 padding。
#   - make_nd_compute_dataproto_dispatch_fn("actor")：切分方式依赖各 rank 注册的 mesh（含 TP/SP 时
#     同一 DP 组多 rank 可能拿同一份数据，由 dp_rank_mapping / collect_mask 描述）。
# =============================================================================
import inspect
from functools import partial, wraps
from types import FunctionType

from verl.protocol import DataProtoFuture, _padding_size_key
from verl.utils.py_functional import DynamicEnum

# Worker 侧被 @register 包装后的函数上会 setattr(MAGIC_ATTR, {...})，WorkerGroup 靠此识别「需 RPC 的方法」
MAGIC_ATTR = "attrs_3141562937"


class Dispatch(DynamicEnum):
    """Enum class defining different dispatch modes for distributed computation.

    Each mode represents a specific strategy for distributing data across
    different ranks in a distributed system. The modes are used to control
    how data is partitioned and processed across different worker groups.

    【中文】枚举值只是 key；真正实现是 DISPATCH_MODE_FN_REGISTRY 里成对的 dispatch_fn / collect_fn。
    """

    _registry = {}
    _next_value = 0


def init_predefined_dispatch_mode():
    """注册内置 Dispatch 枚举名；与 DISPATCH_MODE_FN_REGISTRY 一一对应（RANK_ZERO 等可扩展）。"""
    Dispatch.register("RANK_ZERO")  # 仅 rank0 参与数据分发（少用）
    Dispatch.register("ONE_TO_ALL")  # 每 rank 相同参数
    Dispatch.register("ALL_TO_ALL")  # 调用方已按 rank 准备好参数，不再改形状
    Dispatch.register("DP_COMPUTE")  # args 已是长度为 world_size 的 list/tuple
    Dispatch.register("DP_COMPUTE_PROTO")  # DataProto 自动切分 + 可选 padding
    Dispatch.register("DP_COMPUTE_PROTO_WITH_FUNC")  # 第一个参数为 Python 函数，其余为 DataProto
    Dispatch.register("DP_COMPUTE_METRIC")  # 与 PROTO 相同分发，收集时不 concat（只返回 list）
    Dispatch.register("DIRECT_ROLLOUT_METHOD")  # vLLM 外部执行器专用；禁止走通用 dispatch


class Execute(DynamicEnum):
    """执行范围：ALL=每个 Worker 都调；RANK_ZERO=只调 rank0 对应的那一个 Ray Actor。"""

    _registry = {}
    _next_value = 0


def init_predefined_execute_mode():
    """与 WorkerGroup.execute_all_async / execute_rank_zero_async 名称绑定。"""
    Execute.register("ALL")
    Execute.register("RANK_ZERO")


# Initialize the two Dynamic Enum Classes
init_predefined_dispatch_mode()
init_predefined_execute_mode()


def _split_args_kwargs_data_proto(chunks, *args, **kwargs):
    """
    【内部】把每个 DataProto（等 BatchData）沿 batch 维切成 chunks 份，**不**自动 padding。
    要求 batch 大小能整除 chunks。
    """
    from verl.protocol import BatchData

    splitted_args = []
    for arg in args:
        assert BatchData(arg).is_chunkable(), f"arg of type {type(arg)} is not chunkable"
        chunked_arg = BatchData(arg).chunk(chunks=chunks)
        assert len(chunked_arg) == chunks
        splitted_args.append(chunked_arg)

    splitted_kwargs = {}
    for key, val in kwargs.items():
        assert BatchData(val).is_chunkable(), f"kwarg '{key}' of type {type(val)} is not chunkable"
        chunked_kwarg = BatchData(val).chunk(chunks=chunks)
        assert len(chunked_kwarg) == chunks
        splitted_kwargs[key] = chunked_kwarg

    return splitted_args, splitted_kwargs


def _split_args_kwargs_data_proto_with_auto_padding(chunks, *args, **kwargs):
    """
    【内部】与上一函数类似，但若开启 DataProto 自动 padding，则先垫到能整除 chunks，
    并在 kwargs 里写入 _padding_size_key，供 func_generator collect 后裁掉假样本。
    """
    from verl.protocol import DataProto, DataProtoFuture

    data_proto_len = None
    padding_size = None

    def _padding_and_split_data(obj, chunks):
        nonlocal data_proto_len, padding_size
        assert isinstance(obj, DataProto | DataProtoFuture)
        if isinstance(obj, DataProto) and obj.is_padding_enabled():
            # 所有参与切分的 DataProto 必须同长度
            if data_proto_len is None:
                data_proto_len = len(obj)
                padding_size = (chunks - (data_proto_len % chunks)) if (data_proto_len % chunks > 0) else 0
            else:
                assert data_proto_len == len(obj), (
                    f"expecting all arg share same length of {data_proto_len}, but got {len(obj)}"
                )
            obj.padding(padding_size=padding_size)
        return obj.chunk(chunks=chunks)

    splitted_args = [_padding_and_split_data(arg, chunks) for arg in args]
    splitted_kwargs = {key: _padding_and_split_data(val, chunks) for key, val in kwargs.items()}
    if padding_size is not None:
        splitted_kwargs[_padding_size_key] = padding_size

    return splitted_args, splitted_kwargs


def dispatch_one_to_all(worker_group, *args, **kwargs):
    # 【中文】把每个参数复制 world_size 份 → execute_all_async 里每个 worker 拿到同一份引用/值
    args = tuple([arg] * worker_group.world_size for arg in args)
    kwargs = {k: [v] * worker_group.world_size for k, v in kwargs.items()}
    return args, kwargs


def dummy_direct_rollout_call(worker_group, *args, **kwargs):
    """占位：DIRECT_ROLLOUT_METHOD 不应走 WorkerGroup 通用路径，触发即说明配置错误。"""
    raise NotImplementedError("Direct rollout call is forbidden.")


def dispatch_all_to_all(worker_group, *args, **kwargs):
    """【中文】调用方已为每个 rank 准备好正确参数时不做变换；与 ALL_TO_ALL 成对。"""
    return args, kwargs


def collect_all_to_all(worker_group, output):
    """【中文】原样返回各 rank 的输出列表（可以是 ObjectRef 列表，由 blocking 决定是否已 get）。"""
    return output


def _concat_data_proto_or_future(output: list):
    """【内部】把同构 DataProto/DataProtoFuture 列表沿 batch 维拼接。"""
    from verl.protocol import BatchData

    # 类型必须一致，否则 concat 语义不明确
    for o in output:
        assert type(o) is type(output[0])

    return BatchData(output).concat()


def dispatch_dp_compute(worker_group, *args, **kwargs):
    """
    【中文】校验每个位置参数、关键字参数都是「长度为 world_size 的序列」，
    第 i 个元素发给第 i 个 Worker；**不**做自动切分。
    """
    from verl.single_controller.base.worker_group import WorkerGroup

    assert isinstance(worker_group, WorkerGroup)
    for arg in args:
        assert isinstance(arg, tuple | list) and len(arg) == worker_group.world_size
    for k, v in kwargs.items():
        assert isinstance(v, tuple | list) and len(v) == worker_group.world_size
    return args, kwargs


def collect_dp_compute(worker_group, output):
    """【中文】METRIC 模式：返回 list，长度 world_size，不做 concat。"""
    from verl.single_controller.base.worker_group import WorkerGroup

    assert isinstance(worker_group, WorkerGroup)
    assert len(output) == worker_group.world_size
    return output


def dispatch_dp_compute_data_proto(worker_group, *args, **kwargs):
    from verl.single_controller.base.worker_group import WorkerGroup

    assert isinstance(worker_group, WorkerGroup)
    # 【中文】把 DataProto 沿 batch 维切成 world_size 块；不能整除则先 padding 再在 collect 后去掉假样本
    splitted_args, splitted_kwargs = _split_args_kwargs_data_proto_with_auto_padding(
        worker_group.world_size,
        *args,
        **kwargs,
    )
    return splitted_args, splitted_kwargs


def dispatch_dp_compute_data_proto_with_func(worker_group, *args, **kwargs):
    """
    【中文】第一个参数为要在各 rank 执行的 Python 函数；其余 DataProto 按 DP 切分；
    每个 rank 收到 (func, shard_i, ...)。
    """
    from verl.single_controller.base.worker_group import WorkerGroup

    assert isinstance(worker_group, WorkerGroup)
    assert isinstance(args[0], FunctionType)

    splitted_args, splitted_kwargs = _split_args_kwargs_data_proto(worker_group.world_size, *args[1:], **kwargs)
    splitted_args_with_func = [[args[0]] * worker_group.world_size] + splitted_args
    return splitted_args_with_func, splitted_kwargs


def collect_dp_compute_data_proto(worker_group, output):
    """先 collect_dp_compute 再沿 batch 维 concat 成一个 DataProto。"""
    from verl.protocol import BatchData

    assert BatchData(output).is_concatable(), (
        f"expecting concatable output, but got element type {type(output[0]) if output else 'empty'}"
    )

    output = collect_dp_compute(worker_group, output)
    return _concat_data_proto_or_future(output)


def dispatch_nd_compute(dp_rank_mapping: list[int], dp_size, worker_group, *args, **kwargs):
    """
    【多维并行核心】args 中每项先是长度为 dp_size 的列表（每 DP rank 一份），
    再通过 dp_rank_mapping[global_rank] 映射到 **每个全局 rank** 应拿哪一份。

    parallel_put：大对象可先放 Ray object store，避免 Driver 复制过多。
    """
    import os

    from verl.single_controller.base.worker_group import WorkerGroup
    from verl.utils.ray_utils import parallel_put

    assert isinstance(worker_group, WorkerGroup)

    max_workers = max(1, min(len(args[0]), os.cpu_count()))

    args = [parallel_put(arg, max_workers=max_workers) for arg in args]
    kwargs = {k: parallel_put(v, max_workers=max_workers) for k, v in kwargs.items()}

    all_args = []
    for arg in args:
        assert isinstance(arg, tuple | list) and len(arg) == dp_size
        transformed_args = []
        for i in range(worker_group.world_size):
            local_dp_rank = dp_rank_mapping[i]
            transformed_args.append(arg[local_dp_rank])
        all_args.append(transformed_args)
    all_args = tuple(all_args)

    all_kwargs = {}
    for k, v in kwargs.items():
        assert isinstance(v, tuple | list) and len(v) == dp_size
        transformed_v = []
        for i in range(worker_group.world_size):
            local_dp_rank = dp_rank_mapping[i]
            transformed_v.append(v[local_dp_rank])
        all_kwargs[k] = transformed_v
    return all_args, all_kwargs


def collect_nd_compute(collect_mask: list[bool], worker_group, output):
    """
    【中文】按 collect_mask 过滤各 rank 输出；同一 DP 组内可能只有部分 rank 需要把结果送回 Driver。
    """
    from verl.single_controller.base.worker_group import WorkerGroup

    assert isinstance(worker_group, WorkerGroup)
    assert len(output) == worker_group.world_size

    output_in_dp = []
    for global_rank in range(worker_group.world_size):
        collect_dp_rank = collect_mask[global_rank]
        if collect_dp_rank:
            output_in_dp.append(output[global_rank])
    return output_in_dp


def dispatch_nd_compute_dataproto(dp_rank_mapping: list[int], dp_size, worker_group, *args, **kwargs):
    """先 _split_args_kwargs_data_proto 切成 dp_size 份，再 dispatch_nd_compute 广播到各全局 rank。"""
    splitted_args, splitted_kwargs = _split_args_kwargs_data_proto(dp_size, *args, **kwargs)
    return dispatch_nd_compute(dp_rank_mapping, dp_size, worker_group, *splitted_args, **splitted_kwargs)


def collect_nd_compute_dataproto(collect_mask: list[bool], worker_group, output):
    # 【中文】只保留 collect_mask 为 True 的 rank 的输出（如 Ulysses 下仅 sp=0 参与拼 batch），再 concat 成完整 DataProto
    output = collect_nd_compute(collect_mask, worker_group, output)

    from verl.protocol import BatchData

    assert BatchData(output).is_concatable(), (
        f"expecting concatable output, but got element type {type(output[0]) if output else 'empty'}"
    )
    return _concat_data_proto_or_future(output)


def dispatch_lazy_compute_data_proto(mesh_name, worker_group, *args, **kwargs):
    from verl.single_controller.base.worker_group import WorkerGroup

    assert isinstance(worker_group, WorkerGroup)

    # 【中文】mesh_name（如 "actor"/"critic"）对应 Worker 里 _register_dispatch_collect_info 注册的并行拓扑；
    # dp_rank_mapping[i] = 全局 rank i 在 **数据并行维**上的 dp rank，用于把「DP 份数」与「world_size」对齐
    if mesh_name not in worker_group._dispatch_info:
        worker_group._dispatch_info[mesh_name] = worker_group._query_dispatch_info(mesh_name)
        assert len(worker_group._dispatch_info[mesh_name]) == worker_group.world_size

    dp_rank_mapping = worker_group._dispatch_info[mesh_name]
    # perform dispatch
    dp_size = max(dp_rank_mapping) + 1
    return dispatch_nd_compute_dataproto(dp_rank_mapping, dp_size, worker_group, *args, **kwargs)


def collect_lazy_compute_data_proto(mesh_name, worker_group, *args, **kwargs):
    """懒查询 collect_mask（各 rank 是否参与结果拼接），再 concat。"""
    from verl.single_controller.base.worker_group import WorkerGroup

    assert isinstance(worker_group, WorkerGroup)

    assert mesh_name in worker_group._dispatch_info

    if mesh_name not in worker_group._collect_info:
        worker_group._collect_info[mesh_name] = worker_group._query_collect_info(mesh_name)
        assert len(worker_group._collect_info[mesh_name]) == worker_group.world_size

    collect_mask = worker_group._collect_info[mesh_name]
    return collect_nd_compute_dataproto(collect_mask, worker_group, *args, **kwargs)


def make_nd_compute_dataproto_dispatch_fn(mesh_name):
    # 【中文】FSDP+Ulysses 等场景：world_size 含 SP rank，但只有部分 rank 需要独立一份数据/需要参与 allgather
    return {
        "dispatch_fn": partial(dispatch_lazy_compute_data_proto, mesh_name),
        "collect_fn": partial(collect_lazy_compute_data_proto, mesh_name),
    }


# 【注册表】键为 Dispatch 枚举；值为 {dispatch_fn, collect_fn}，由 func_generator 调用
DISPATCH_MODE_FN_REGISTRY = {
    Dispatch.ONE_TO_ALL: {
        "dispatch_fn": dispatch_one_to_all,
        "collect_fn": collect_all_to_all,
    },
    Dispatch.ALL_TO_ALL: {
        "dispatch_fn": dispatch_all_to_all,
        "collect_fn": collect_all_to_all,
    },
    Dispatch.DP_COMPUTE: {"dispatch_fn": dispatch_dp_compute, "collect_fn": collect_dp_compute},
    Dispatch.DP_COMPUTE_PROTO: {
        "dispatch_fn": dispatch_dp_compute_data_proto,
        "collect_fn": collect_dp_compute_data_proto,
    },
    Dispatch.DP_COMPUTE_PROTO_WITH_FUNC: {
        "dispatch_fn": dispatch_dp_compute_data_proto_with_func,
        "collect_fn": collect_dp_compute_data_proto,
    },
    Dispatch.DP_COMPUTE_METRIC: {"dispatch_fn": dispatch_dp_compute_data_proto, "collect_fn": collect_dp_compute},
    Dispatch.DIRECT_ROLLOUT_METHOD: {
        "dispatch_fn": dummy_direct_rollout_call,
        "collect_fn": dummy_direct_rollout_call,
    },
}


def get_predefined_dispatch_fn(dispatch_mode):
    """根据枚举取 dispatch/collect 函数对；自定义模式需先 register_dispatch_mode。"""
    return DISPATCH_MODE_FN_REGISTRY[dispatch_mode]


def register_dispatch_mode(dispatch_mode_name, dispatch_fn, collect_fn):
    """
    【扩展点】运行时注册新的 Dispatch 名称与函数对，便于插件式算法而不改核心枚举文件。
    """
    dispatch_mode = Dispatch.register(dispatch_mode_name)
    _check_dispatch_mode(dispatch_mode)
    assert dispatch_mode not in DISPATCH_MODE_FN_REGISTRY, f"dispatch_mode_name {dispatch_mode_name} already exists"
    DISPATCH_MODE_FN_REGISTRY[dispatch_mode] = {"dispatch_fn": dispatch_fn, "collect_fn": collect_fn}


def update_dispatch_mode(dispatch_mode, dispatch_fn, collect_fn):
    """覆盖已有 dispatch_mode 的函数实现（高级用法，注意多进程一致性）。"""
    _check_dispatch_mode(dispatch_mode)
    assert dispatch_mode in DISPATCH_MODE_FN_REGISTRY, f"dispatch_mode {dispatch_mode} not found"
    DISPATCH_MODE_FN_REGISTRY[dispatch_mode] = {"dispatch_fn": dispatch_fn, "collect_fn": collect_fn}


def get_predefined_execute_fn(execute_mode):
    """
    将 Execute 枚举映射到 WorkerGroup 上的方法名字符串；
    RayWorkerGroup 必须实现 execute_all_async / execute_rank_zero_async。
    """
    predefined_execute_mode_fn = {
        Execute.ALL: {"execute_fn_name": "execute_all"},
        Execute.RANK_ZERO: {"execute_fn_name": "execute_rank_zero"},
    }
    return predefined_execute_mode_fn[execute_mode]


def _check_dispatch_mode(dispatch_mode):
    assert isinstance(dispatch_mode, Dispatch | dict), (
        f"dispatch_mode must be a Dispatch or a Dict. Got {dispatch_mode}"
    )
    if isinstance(dispatch_mode, dict):
        necessary_keys = ["dispatch_fn", "collect_fn"]
        for key in necessary_keys:
            assert key in dispatch_mode, f"key {key} should be in dispatch_mode if it is a dictionary"


def _check_execute_mode(execute_mode):
    assert isinstance(execute_mode, Execute), f"execute_mode must be a Execute. Got {execute_mode}"


def _materialize_futures(*args, **kwargs):
    """在 dispatch 前把 DataProtoFuture.get() 成实值，避免把 Future 直接发给 Ray。"""
    new_args = []
    for arg in args:
        if isinstance(arg, DataProtoFuture):
            arg = arg.get()
        # add more type to materialize
        new_args.append(arg)
    for k, v in kwargs.items():
        if isinstance(v, DataProtoFuture):
            kwargs[k] = v.get()

    new_args = tuple(new_args)
    return new_args, kwargs


def register(dispatch_mode=Dispatch.ALL_TO_ALL, execute_mode=Execute.ALL, blocking=True, materialize_futures=True):
    """Register a function with distributed execution configuration.

    This decorator registers a function with specific dispatch and execution modes
    for distributed computation. It handles both synchronous and asynchronous
    functions, and optionally materializes futures before execution.

    Args:
        dispatch_mode:
            Dispatch mode for computation distribution. Default: Dispatch.ALL_TO_ALL.
        execute_mode:
            Execute mode for computation distribution. Default: Execute.ALL.
        blocking:
            Whether the execution should be blocking. Defaults to True.
        materialize_futures:
            Whether to materialize the data before dispatching. Defaults to True.

    Returns:
        A decorator that wraps the original function with distributed execution
        configuration.

    【中文补充】
        - execute_mode=ALL → WorkerGroup.execute_all_async（每个 Ray Actor 都调）。
        - execute_mode=RANK_ZERO → 只在 rank0 执行（少见，用于仅单卡做的事）。
        - blocking=False 时 func_generator 不 ray.get，返回 ObjectRef 列表（异步流水线用）。
        - MAGIC_ATTR：把 dispatch/execute/blocking 元数据挂在包装后的函数上，供 _bind_worker_method 读取。
    """

    _check_dispatch_mode(dispatch_mode=dispatch_mode)
    _check_execute_mode(execute_mode=execute_mode)

    def decorator(func):
        @wraps(func)
        def inner(*args, **kwargs):
            if materialize_futures:
                args, kwargs = _materialize_futures(*args, **kwargs)
            return func(*args, **kwargs)

        @wraps(func)
        async def async_inner(*args, **kwargs):
            if materialize_futures:
                args, kwargs = _materialize_futures(*args, **kwargs)
            return await func(*args, **kwargs)

        wrapper = async_inner if inspect.iscoroutinefunction(func) else inner
        attrs = {"dispatch_mode": dispatch_mode, "execute_mode": execute_mode, "blocking": blocking}
        setattr(wrapper, MAGIC_ATTR, attrs)
        return wrapper

    return decorator
