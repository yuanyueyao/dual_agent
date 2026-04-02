# verl 源码全注释教学文档

> 面向希望深入理解 verl / HybridFlow 框架的开发者。每个核心文件均给出**函数级**与**行级**中文注释，按「数据从哪来 → 怎么流动 → 最终去哪」的逻辑串联。

---

## 0. 整体架构一图流

```
python main_ppo.py          ← Hydra 解析 YAML，Driver 进程
      │
      ▼
  ray.init(runtime_env)     ← 启动/接入 Ray 集群
      │
      ▼
  TaskRunner.remote()       ← 1 个 CPU Actor，编排用；不占 GPU
      │
      ▼
  TaskRunner.run(config)
    ├─ add_actor_rollout_worker   # 登记 ActorRolloutRef Worker 类
    ├─ add_critic_worker          # 登记 Critic Worker 类
    ├─ add_reward/ref/teacher     # 登记资源池映射
    ├─ validate_config            # 静态校验配置自洽性
    ├─ copy_to_local / tokenizer  # 把模型目录拉到本地
    ├─ create_rl_dataset          # CPU Dataset（还没 GPU Actor）
    └─ RayPPOTrainer(...)
         ├─ init_workers()        # 申请 PlacementGroup，起 GPU Actor
         └─ fit()                 # 主训练循环
              ├─ generate_sequences   RPC → ActorRollout Worker
              ├─ compute_reward       RPC → RewardModel Worker
              ├─ compute_ref_log_prob RPC → RefPolicy Worker
              ├─ compute_values       RPC → Critic Worker
              ├─ compute_advantage    Driver 本地计算（无 RPC）
              └─ update_actor/critic  RPC → 各 Worker 反向传播
```

---

## 1. 数据协议层：`verl/protocol.py`

### 1.1 为什么需要 DataProto

verl 的 Driver 与 Worker 之间通过 **Ray RPC** 传参，需要一种能跨进程序列化、能整体切片/合并的"批次容器"。

DataProto 把三类数据统一封装：


| 字段                 | 类型                              | 存放内容                                                                    |
| ------------------ | ------------------------------- | ----------------------------------------------------------------------- |
| `batch`            | `TensorDict`                    | 模型张量：`input_ids`、`attention_mask`、`responses`、`old_log_probs`、`values`… |
| `non_tensor_batch` | `dict[str, np.ndarray(object)]` | 非张量序列：`uid`（分组 id）、`raw_prompt`、多模态路径…                                  |
| `meta_info`        | `dict`                          | 标量/小对象：`temperature`、`global_steps`、`timing`…                           |


### 1.2 关键工具函数（带行级注释）

```python
# ─────────────────────────────────────────────────────────────────
# pad_dataproto_to_divisor
# 场景：DP world_size=8 时 batch=13，13 % 8 ≠ 0，需要补 3 条假样本
# ─────────────────────────────────────────────────────────────────
def pad_dataproto_to_divisor(data: "DataProto", size_divisor: int):
    if len(data) % size_divisor != 0:
        # 计算需要补多少条
        pad_size = size_divisor - len(data) % size_divisor
        padding_protos = []
        remaining_pad = pad_size
        while remaining_pad > 0:
            # 避免 pad_size > len(data)：循环截取，直到凑够
            take_size = min(remaining_pad, len(data))
            padding_protos.append(data[:take_size])   # 复制头部若干条当填充
            remaining_pad -= take_size
        # concat([原始] + [填充块])，沿 batch 维拼接
        data_padded = DataProto.concat([data] + padding_protos)
    else:
        pad_size = 0
        data_padded = data
    # 返回 (填充后数据, 填充条数)，后者传给 unpad_dataproto 删除假样本
    return data_padded, pad_size


# ─────────────────────────────────────────────────────────────────
# unpad_dataproto
# 场景：Worker 完成 update_actor 后，Driver 把 output 裁回真实条数
# ─────────────────────────────────────────────────────────────────
def unpad_dataproto(data: "DataProto", pad_size):
    if pad_size != 0:
        data = data[:-pad_size]   # 切掉末尾 pad_size 条假样本
    return data


# ─────────────────────────────────────────────────────────────────
# union_tensor_dict
# 场景：把 rollout 产出的新字段（如 old_log_probs）合并进已有 TensorDict
# ─────────────────────────────────────────────────────────────────
def union_tensor_dict(tensor_dict1, tensor_dict2):
    # batch_size 必须一致，否则拼接无意义
    assert tensor_dict1.batch_size == tensor_dict2.batch_size
    for key in tensor_dict2.keys():
        if key not in tensor_dict1.keys():
            tensor_dict1[key] = tensor_dict2[key]   # 新 key 直接写入
        else:
            # 同名 key 要求完全一致，防止意外覆盖
            assert tensor_dict1[key].equal(tensor_dict2[key])
    return tensor_dict1
```

### 1.3 DataProtoConfig 全局开关

```python
class _DataProtoConfigMeta(type):
    _config = {}
    auto_padding_key = "_verl_auto_padding"

    @property
    def auto_padding(cls):
        # 优先读环境变量 VERL_AUTO_PADDING，再读 _config 字典
        # 这样 CI 里可以不改代码直接通过环境变量开关功能
        enabled_by_env = os.getenv("VERL_AUTO_PADDING", "FALSE").upper() in ["TRUE", "1"]
        return enabled_by_env or cls._config.get(cls.auto_padding_key, False)

    @auto_padding.setter
    def auto_padding(cls, enabled: bool):
        # 类型校验：必须是 bool，防止 "true" 字符串被当 True
        assert isinstance(enabled, bool)
        cls._config[cls.auto_padding_key] = enabled

# 使用：DataProtoConfig.auto_padding = True
# 效果：所有 DP_COMPUTE_PROTO dispatch 在切片前自动 padding
```

---

## 2. 调度装饰器系统：`verl/single_controller/base/decorator.py`

### 2.1 整体设计思路

verl 的分布式 RPC 不让用户手写 `ray.get([w.method.remote(shard_i) for i, w in ...])` 这类样板代码，而是用一套 **装饰器 + 注册表** 把这件事自动化：

```
Worker 类的方法上写 @register(dispatch_mode=..., execute_mode=...)
                                    │
        WorkerGroup._bind_worker_method 扫描类，对每个带 MAGIC_ATTR 的方法
                                    │
                            func_generator 生成一个 Functor
                                    │
                   setattr(worker_group, method_name, functor)
                                    │
    之后 trainer 调用 wg.update_actor(batch) 实际等价于：
      1. dispatch_fn(wg, batch)  →  batch 切成 world_size 份
      2. execute_fn(method_name, shard_0, shard_1, …)  →  各 Actor.method.remote(shard_i)
      3. ray.get([ref_0, ref_1, …])  →  blocking 等待
      4. collect_fn(wg, [out_0, out_1, …])  →  合并成一个完整 DataProto
```

### 2.2 Dispatch 枚举与注册表（行级注释）

```python
class Dispatch(DynamicEnum):
    """
    枚举值只是 key；真正的切分/合并逻辑在 DISPATCH_MODE_FN_REGISTRY 里。
    DynamicEnum 支持运行时 register() 扩展，插件算法可添加新分发策略。
    """
    _registry = {}
    _next_value = 0

def init_predefined_dispatch_mode():
    # ONE_TO_ALL：每个 rank 收到完全相同的参数（常用于 init_model、save_checkpoint）
    Dispatch.register("ONE_TO_ALL")
    # ALL_TO_ALL：调用方已按 rank 准备好参数列表，WorkerGroup 不再改形
    Dispatch.register("ALL_TO_ALL")
    # DP_COMPUTE：位置参数已是 list[world_size]，直接分发
    Dispatch.register("DP_COMPUTE")
    # DP_COMPUTE_PROTO：DataProto 自动沿 batch 维切成 world_size 份
    Dispatch.register("DP_COMPUTE_PROTO")
    # DP_COMPUTE_PROTO_WITH_FUNC：第一个参数是函数，其余是 DataProto
    Dispatch.register("DP_COMPUTE_PROTO_WITH_FUNC")
    # DP_COMPUTE_METRIC：切分同 PROTO，但 collect 时返回 list 而不 concat
    Dispatch.register("DP_COMPUTE_METRIC")
    # DIRECT_ROLLOUT_METHOD：禁止走通用 dispatch（vLLM 外部执行器专用）
    Dispatch.register("DIRECT_ROLLOUT_METHOD")
```

### 2.3 核心 dispatch 函数（行级注释）

```python
# ─── ONE_TO_ALL ───────────────────────────────────────────────────
def dispatch_one_to_all(worker_group, *args, **kwargs):
    # 把每个参数复制成长度 world_size 的列表
    # 例：batch → [batch, batch, batch, batch]（4 个 rank 各拿一份引用）
    args   = tuple([arg] * worker_group.world_size for arg in args)
    kwargs = {k: [v] * worker_group.world_size for k, v in kwargs.items()}
    return args, kwargs


# ─── DP_COMPUTE_PROTO（最常用）────────────────────────────────────
def dispatch_dp_compute_data_proto(worker_group, *args, **kwargs):
    # 委托给带 auto-padding 的切分函数
    # 若开启 DataProtoConfig.auto_padding，则先 padding 再切，并记录 pad_size
    splitted_args, splitted_kwargs = _split_args_kwargs_data_proto_with_auto_padding(
        worker_group.world_size, *args, **kwargs
    )
    return splitted_args, splitted_kwargs


def _split_args_kwargs_data_proto_with_auto_padding(chunks, *args, **kwargs):
    data_proto_len = None
    padding_size   = None

    def _padding_and_split_data(obj, chunks):
        nonlocal data_proto_len, padding_size

        if isinstance(obj, DataProto) and obj.is_padding_enabled():
            if data_proto_len is None:
                data_proto_len = len(obj)
                # 计算需要补多少才能整除 chunks
                padding_size = (chunks - (data_proto_len % chunks)) if (data_proto_len % chunks > 0) else 0
            else:
                # 多个参数必须 batch 维一致，否则切分对不上
                assert data_proto_len == len(obj)
            obj.padding(padding_size=padding_size)   # 原地在尾部复制假样本

        return obj.chunk(chunks=chunks)   # 返回长度为 chunks 的列表

    splitted_args   = [_padding_and_split_data(arg, chunks) for arg in args]
    splitted_kwargs = {key: _padding_and_split_data(val, chunks) for key, val in kwargs.items()}

    if padding_size is not None:
        # 把 pad_size 随数据一起传给 Worker；collect 后 Driver 靠这个值删掉假样本
        splitted_kwargs[_padding_size_key] = padding_size

    return splitted_args, splitted_kwargs


# ─── ND_COMPUTE（含 TP/SP 等多维并行）────────────────────────────
def dispatch_nd_compute(dp_rank_mapping, dp_size, worker_group, *args, **kwargs):
    """
    dp_rank_mapping[global_rank] = 该 global rank 在数据并行维上的 dp_rank。
    例如 world_size=8，TP=2 时：
      rank 0,1 → dp_rank 0
      rank 2,3 → dp_rank 1
      rank 4,5 → dp_rank 2
      rank 6,7 → dp_rank 3
    dp_size = 4；args 里每项长度也是 4（已按 dp 切好）。
    此函数把「DP 份数 → global_rank 份数」的映射做出来。
    """
    # parallel_put：大 DataProto 先放 Ray object store，减少 Driver 复制压力
    args   = [parallel_put(arg, max_workers=max_workers) for arg in args]
    kwargs = {k: parallel_put(v, max_workers=max_workers) for k, v in kwargs.items()}

    all_args = []
    for arg in args:
        assert len(arg) == dp_size
        transformed_args = []
        for i in range(worker_group.world_size):
            local_dp_rank = dp_rank_mapping[i]       # 查这个全局 rank 的 dp_rank
            transformed_args.append(arg[local_dp_rank])   # 取对应 DP 数据分片
        all_args.append(transformed_args)
    # 结果：transformed_args[i] = global_rank_i 应拿到的那份数据
    return tuple(all_args), all_kwargs
```

### 2.4 @register 装饰器（行级注释）

```python
def register(
    dispatch_mode=Dispatch.ALL_TO_ALL,
    execute_mode=Execute.ALL,
    blocking=True,
    materialize_futures=True,
):
    """
    装饰 Worker 类的方法，让 WorkerGroup 知道如何分发/收集。

    参数：
      dispatch_mode  → 决定切片方式（常用 ONE_TO_ALL / DP_COMPUTE_PROTO）
      execute_mode   → ALL=每 rank 都调；RANK_ZERO=只调 rank0
      blocking       → True=调用方阻塞等所有 rank；False=返回 ObjectRef（异步流水线）
      materialize_futures → True=先把 DataProtoFuture.get() 成实值再发给 Worker
    """
    def decorator(func):
        @wraps(func)
        def inner(*args, **kwargs):
            if materialize_futures:
                # 把 DataProtoFuture（懒求值容器）提前 resolve 成真实 DataProto
                args, kwargs = _materialize_futures(*args, **kwargs)
            return func(*args, **kwargs)

        # 异步函数（async def）保持 async，同步函数保持同步
        wrapper = async_inner if inspect.iscoroutinefunction(func) else inner

        # MAGIC_ATTR = "attrs_3141562937"（奇怪的名字是为了防止与用户属性冲突）
        # WorkerGroup._bind_worker_method 靠检测这个属性来识别"需要 RPC 的方法"
        setattr(wrapper, MAGIC_ATTR, {
            "dispatch_mode": dispatch_mode,
            "execute_mode":  execute_mode,
            "blocking":      blocking,
        })
        return wrapper

    return decorator
```

### 2.5 make_nd_compute_dataproto_dispatch_fn（FSDP+Ulysses 场景）

```python
def make_nd_compute_dataproto_dispatch_fn(mesh_name):
    """
    返回一个 {dispatch_fn, collect_fn} 字典，可直接传给 @register(dispatch_mode=...)。

    懒查询：第一次 dispatch 时才 RPC 问各 Worker「你的 dp_rank 是多少」，
    结果缓存在 worker_group._dispatch_info[mesh_name]，后续步骤直接用。

    使用场景：
      - mesh_name="actor"  → Actor 的 TP/SP 并行拓扑
      - mesh_name="train"  → TrainingWorker（新引擎路径）
      - mesh_name="critic" → Critic 的并行拓扑
    """
    return {
        "dispatch_fn": partial(dispatch_lazy_compute_data_proto, mesh_name),
        "collect_fn":  partial(collect_lazy_compute_data_proto, mesh_name),
    }

# Worker 侧对应的注册调用（在 TrainingWorker.__init__ 里）：
# self._register_dispatch_collect_info(
#     mesh_name="train",
#     dp_rank=self.engine.get_data_parallel_rank(),   # 本 rank 的 DP 编号
#     is_collect=self.engine.is_mp_src_rank_with_outputs(),  # 是否负责把结果送回 Driver
# )
```

---

## 3. WorkerGroup 基类：`verl/single_controller/base/worker_group.py`

### 3.1 ResourcePool（纯 Python 描述，无 Ray 依赖）

```python
class ResourcePool:
    """
    描述「一组 GPU 进程的拓扑」：每个节点上有几个进程。

    例：process_on_nodes=[8, 8] 表示 2 节点各 8 个进程，world_size=16。
    这里只是数据描述，真正向 Ray 申请资源在子类 RayResourcePool 里。
    """
    def __init__(self, process_on_nodes=None, max_colocate_count=10, n_gpus_per_node=8):
        # _store：列表每项 = 一个节点上的进程数
        self._store = process_on_nodes or []
        # max_colocate_count：同一 GPU bundle 上允许叠几个逻辑角色（actor+critic+ref）
        self.max_colocate_count = max_colocate_count

    @property
    def world_size(self):
        return sum(self._store)    # 所有节点进程数之和

    def local_world_size_list(self):
        # 展开为 [进程数, 进程数, …]：每个进程看到同节点共有几人
        # 例 [4, 4] → [4,4,4,4, 4,4,4,4]
        nested = [[local for _ in range(local)] for local in self._store]
        return [item for row in nested for item in row]

    def local_rank_list(self):
        # 展开为 [0,1,2,…, 0,1,2,…]：每个进程的本节点编号
        nested = [[i for i in range(local)] for local in self._store]
        return [item for row in nested for item in row]
```

### 3.2 WorkerGroup._bind_worker_method（核心胶水）

```python
def _bind_worker_method(self, user_defined_cls, func_generator):
    """
    扫描 user_defined_cls 上所有带 MAGIC_ATTR 的方法，
    为每个方法生成一个"调度 Functor"并绑到 self 上。

    执行后效果（以 ActorRolloutRefWorker 为例）：
      self.update_actor       → Functor（切 batch + 多 Actor RPC + 聚合）
      self.generate_sequences → Functor（…）
      self.init_model         → Functor（…）
    """
    method_names = []
    for method_name in dir(user_defined_cls):
        try:
            method = getattr(user_defined_cls, method_name)
        except Exception:
            continue   # 跳过 property 等访问失败的情况

        if hasattr(method, MAGIC_ATTR):
            # 读取 @register 写入的元数据
            attr = getattr(method, MAGIC_ATTR)
            dispatch_mode = attr["dispatch_mode"]
            execute_mode  = attr["execute_mode"]
            blocking      = attr["blocking"]

            # 取 dispatch_fn + collect_fn
            if isinstance(dispatch_mode, Dispatch):
                # 从注册表取内置实现
                fn = get_predefined_dispatch_fn(dispatch_mode)
                dispatch_fn = fn["dispatch_fn"]
                collect_fn  = fn["collect_fn"]
            else:
                # dict 形式：自定义 dispatch/collect（如 make_nd_compute_dataproto_dispatch_fn 返回的）
                dispatch_fn = dispatch_mode["dispatch_fn"]
                collect_fn  = dispatch_mode["collect_fn"]

            # 取 execute_fn（字符串 "execute_all" 或 "execute_rank_zero"）
            execute_mode_info = get_predefined_execute_fn(execute_mode)
            wg_execute_fn_name = execute_mode_info["execute_fn_name"]
            execute_fn = getattr(self, wg_execute_fn_name)   # 绑到本 WorkerGroup 实例

            # 生成 Functor 并挂到 self
            func = func_generator(
                self, method_name,
                dispatch_fn=dispatch_fn,
                collect_fn=collect_fn,
                execute_fn=execute_fn,
                blocking=blocking,
            )
            setattr(self, method_name, func)
            method_names.append(method_name)

    return method_names
```

---

## 4. Ray 资源池与 RayWorkerGroup：`verl/single_controller/ray/base.py`

### 4.1 RayResourcePool（向 Ray 真正申请资源）

```python
class RayResourcePool(ResourcePool):
    """
    继承 ResourcePool，在 get_placement_groups() 时才向 Ray 集群申请 PlacementGroup。
    延迟申请的好处：构造期不会卡住，只有真正 init_workers 时才占 GPU 资源。
    """

    def get_placement_groups(self, strategy="STRICT_PACK", ...):
        if self.pgs is not None:
            return self.pgs   # 已申请过，直接返回缓存

        # 每个节点的进程数 → 对应这个节点上若干 bundle
        # bundle = {CPU: max_colocate_count, GPU: 1}
        # STRICT_PACK：同一节点的 bundle 尽量打包在同一物理机，减少跨机通信
        pg_scheme = [
            [{"CPU": self.max_colocate_count, "GPU": 1} for _ in range(proc_count)]
            for proc_count in self._store
        ]

        # 每个节点对应一个 PlacementGroup（PG）
        pgs = [
            placement_group(bundles=bundles, strategy=strategy, name=pg_name_prefix + str(idx))
            for idx, bundles in enumerate(pg_scheme)
        ]

        # 阻塞等待集群真正留好这些 GPU（ray.get 会抛异常如果集群资源不足）
        ray.get([pg.ready() for pg in pgs])

        # 按节点 IP 排序：保证多次启动时 rank → 节点的映射稳定（对 FSDP checkpoint 分片很重要）
        self.pgs = sort_placement_group_by_node_ip(pgs)
        return self.pgs
```

### 4.2 func_generator（RPC 胶水的心脏）

```python
def func_generator(self, method_name, dispatch_fn, collect_fn, execute_fn, blocking):
    """
    生成一个 Functor，让 trainer 侧的 wg.update_actor(batch) 等价于：
      1. dispatch_fn(wg, batch)   把 DataProto 切成 world_size 份
      2. execute_fn(method_name, …)  对每个 Actor 异步调用
      3. ray.get(output)  阻塞等所有 rank 完成（若 blocking=True）
      4. collect_fn(wg, output)  合并成完整 DataProto
      5. 若有 padding：删掉末尾假样本
    """
    class Functor:
        def __call__(this, *args, **kwargs):
            # ① dispatch：切分数据
            args, kwargs = dispatch_fn(self, *args, **kwargs)
            # ② 取出 padding 数量（若有）；pop 防止传给 Worker
            padding_count = kwargs.pop(_padding_size_key, 0)
            # ③ 执行：对每个 Worker 的对应方法发 RPC
            output = execute_fn(method_name, *args, **kwargs)
            # ④ blocking：等待所有异步调用完成
            if blocking:
                output = ray.get(output)
            # ⑤ collect：把各 rank 输出合并
            output = collect_fn(self, output)
            # ⑥ 去掉因 padding 多出的假样本
            if padding_count > 0:
                if isinstance(output, DataProto):
                    indices = list(range(len(output)))[:-padding_count]
                    output = output.select_idxs(indices)
                elif isinstance(output, list):
                    output = output[:-padding_count]
            return output

    # 用 method_name 作类名，方便在 Ray dashboard 上追踪调用栈
    return type(method_name, (Functor,), {})()
```

### 4.3 ResourcePoolManager（统管多个池）

```python
@dataclass
class ResourcePoolManager:
    """
    管理一到多个 RayResourcePool，并维护 Role → 池名 的映射。

    resource_pool_spec = {
        "global_pool": [8, 8],     # 2 节点各 8 卡，共 16 GPU
        "reward_pool": [4],        # 独立 4 卡做 RewardModel
    }
    mapping = {
        Role.ActorRollout: "global_pool",
        Role.Critic:       "global_pool",
        Role.RewardModel:  "reward_pool",
    }
    """
    resource_pool_spec: dict[str, list[int]]
    mapping: dict[int, str]
    resource_pool_dict: dict[str, RayResourcePool] = field(default_factory=dict)

    def create_resource_pool(self):
        """
        把 resource_pool_spec 里每个条目实例化为 RayResourcePool。
        此时尚未申请 PlacementGroup（get_placement_groups 才真正占 GPU）。
        还会调 _check_resource_available 粗检集群 GPU 是否够用。
        """
        for name, process_on_nodes in self.resource_pool_spec.items():
            # max_colocate_count=3：允许 actor/critic/ref 三者 colocate 在同一 bundle
            rp = RayResourcePool(process_on_nodes=process_on_nodes,
                                 use_gpu=True, max_colocate_count=3, name_prefix=name)
            self.resource_pool_dict[name] = rp
        self._check_resource_available()

    def get_resource_pool(self, role) -> RayResourcePool:
        # mapping[role] 返回池名字符串，如 "global_pool"
        return self.resource_pool_dict[self.mapping[role]]
```

### 4.4 split_resource_pool（多 rollout 副本）

```python
def split_resource_pool(resource_pool, split_size):
    """
    把一个大池按进程数切成多段，每段是一个 SubRayResourcePool。

    使用场景：
      global_pool 有 16 个 rank，rollout 需要 2 个副本各 8 rank：
      sub_pools = split_resource_pool(global_pool, split_size=8)
      # sub_pools[0]：rank 0~7，sub_pools[1]：rank 8~15
    SubRayResourcePool 共享同一组 PG，只是 start_bundle_index 不同。
    """
    if isinstance(split_size, int):
        # 整数：等分
        num_replica = resource_pool.world_size // split_size
        split_size_list = [split_size] * num_replica
    else:
        split_size_list = split_size   # 列表：自定义每段大小

    # cumsum 得到各段起始 bundle 索引
    start_bundle_idx_list = np.cumsum([0] + split_size_list[:-1])

    placement_groups = resource_pool.get_placement_groups()   # 确保 PG 已申请

    return [
        SubRayResourcePool(
            placement_groups=placement_groups,
            start_bundle_index=start_bundle_idx_list[i],
            subgroup_world_size=split_size_list[i],
            ...
        )
        for i in range(len(split_size_list))
    ]
```

---

## 5. 训练入口：`verl/trainer/constants_ppo.py` + `verl/trainer/main_ppo.py`

### 5.1 constants_ppo.py：Ray runtime_env

```python
# 下发到所有 Worker Actor 子进程的环境变量
PPO_RAY_RUNTIME_ENV = {
    "env_vars": {
        "TOKENIZERS_PARALLELISM": "true",    # HuggingFace tokenizer 多线程
        "NCCL_DEBUG":             "WARN",    # 减少 NCCL 日志噪音
        "VLLM_LOGGING_LEVEL":     "WARN",    # vLLM 日志静默
        "VLLM_ALLOW_RUNTIME_LORA_UPDATING": "true",   # LoRA 动态更新
        "CUDA_DEVICE_MAX_CONNECTIONS":       "1",      # 单连接，减少 NCCL 争用
        "VLLM_DISABLE_COMPILE_CACHE":        "1",      # 规避 vLLM 编译缓存损坏问题
        # 华为昇腾 NPU：多进程共用同一设备时需要端口范围配置
        "HCCL_HOST_SOCKET_PORT_RANGE": "auto",
        "HCCL_NPU_SOCKET_PORT_RANGE":  "auto",
    },
}

def get_ppo_ray_runtime_env():
    """
    过滤掉当前 shell 环境里已设置的变量，避免覆盖用户的显式配置。

    例：用户已设 NCCL_DEBUG=INFO，则不再写 WARN，尊重用户配置。
    """
    runtime_env = {"env_vars": PPO_RAY_RUNTIME_ENV["env_vars"].copy()}

    for key in list(runtime_env["env_vars"].keys()):
        if os.environ.get(key) is not None:
            # shell 里已有这个变量，从 runtime_env 里删掉，避免 Ray 再写一遍
            runtime_env["env_vars"].pop(key, None)

    return runtime_env
```

### 5.2 main_ppo.py：入口与 Ray 生命周期

```python
@hydra.main(config_path="config", config_name="ppo_trainer", version_base=None)
def main(config):
    """
    Hydra 自动调用此函数，config 已是合并后的 DictConfig（YAML + 命令行覆盖）。

    执行上下文：Driver 进程（你直接 python main_ppo.py 的那个进程）。
    此时 Ray 尚未 init，GPU Actor 还不存在。
    """
    auto_set_device(config)              # NPU 环境自动把 device 改成 npu
    config = migrate_legacy_reward_impl(config)  # 兼容旧版 reward 配置字段
    run_ppo(config)


def run_ppo(config, task_runner_class=None):
    """
    Ray 生命周期管理：init 集群 → 起 TaskRunner Actor → 阻塞等待训练完成。

    task_runner_class 参数：让 recipe 传入 TaskRunner 的子类，实现自定义编排逻辑。
    """
    if not ray.is_initialized():
        # ── 合并 runtime_env ──────────────────────────────────────
        default_runtime_env = get_ppo_ray_runtime_env()
        ray_init_kwargs     = config.ray_kwargs.get("ray_init", {})
        runtime_env_kwargs  = ray_init_kwargs.get("runtime_env", {})

        if config.transfer_queue.enable:
            # 实验特性：打开传输队列时，所有 Worker 需要知道这个开关
            runtime_env_kwargs.setdefault("env_vars", {})["TRANSFER_QUEUE_ENABLE"] = "1"

        # OmegaConf.merge：后者（用户配置）覆盖前者（默认值）
        runtime_env = OmegaConf.merge(default_runtime_env, runtime_env_kwargs)
        ray_init_kwargs = OmegaConf.create({**ray_init_kwargs, "runtime_env": runtime_env})

        ray.init(**OmegaConf.to_container(ray_init_kwargs))
        # ─────────────────────────────────────────────────────────

    if task_runner_class is None:
        # num_cpus=1：向 Ray 调度器声明只需 1 个 CPU，不占训练 GPU
        task_runner_class = ray.remote(num_cpus=1)(TaskRunner)

    # Nsight GPU 时间线分析：给 TaskRunner 包一层特殊 runtime_env
    if config.global_profiler.tool == "nsys" and ...:
        runner = task_runner_class.options(runtime_env={"nsight": nsight_options}).remote()
    else:
        runner = task_runner_class.remote()   # 在集群某节点上创建 TaskRunner Actor

    # ray.get 阻塞：整个训练跑完（或报错）之前 Driver 进程不会退出
    ray.get(runner.run.remote(config))

    # 可选：导出 Ray 事件时间线（Chrome tracing 格式）
    if config.ray_kwargs.get("timeline_json_file"):
        ray.timeline(filename=config.ray_kwargs.timeline_json_file)
```

### 5.3 TaskRunner：编排器

```python
class TaskRunner:
    """
    在 Ray Actor 进程里运行的编排器（不占 GPU，只占 1 CPU）。
    作用：把"登记 Worker 类"和"创建 Trainer"两件事在 Ray 内部做，
    避免大型模型路径、tokenizer 等在 Driver 侧（head 节点）重复加载。

    生命周期：
      __init__ → add_*_worker × N → run(config)
                                      ├─ validate_config
                                      ├─ copy_to_local + tokenizer
                                      ├─ create_rl_dataset
                                      ├─ RayPPOTrainer(...)
                                      ├─ trainer.init_workers()
                                      └─ trainer.fit()
    """

    def __init__(self):
        # role_worker_mapping：Role → ray.remote(WorkerClass)（还不是实例）
        self.role_worker_mapping = {}
        # mapping：Role → 资源池名字符串（"global_pool" / "reward_pool" …）
        self.mapping = {}

    def add_actor_rollout_worker(self, config):
        """
        根据配置选择合适的 Worker 类，填入 role_worker_mapping。
        注意：此时只是登记类，不创建 GPU 进程（创建在 init_workers 里）。

        分支逻辑：
          use_legacy_worker_impl == "disable"
            → engine_workers.ActorRolloutRefWorker（新引擎路径）
          else（legacy）
            → fsdp_workers.AsyncActorRolloutRefWorker（FSDP）
            → megatron_workers.AsyncActorRolloutRefWorker（Megatron）

        LoRA 判断：
          lora_rank > 0 或指定了 lora_adapter_path
            → ref logprob 可以从「去掉 adapter 的 actor」直接算
            → role = Role.ActorRollout（不含独立 Ref）
          否则
            → role = Role.ActorRolloutRef（含 Ref）
        """
        use_legacy = config.trainer.get("use_legacy_worker_impl", "auto")

        if use_legacy == "disable":
            from verl.workers.engine_workers import ActorRolloutRefWorker
            actor_rollout_cls = ActorRolloutRefWorker

            lora_rank = config.actor_rollout_ref.model.get("lora", {}).get("rank", 0)
            ref_in_actor = lora_rank > 0 or config.actor_rollout_ref.model.get("lora_adapter_path")

            role = Role.ActorRollout if (not need_reference_policy(config) or ref_in_actor) \
                   else Role.ActorRolloutRef
            # ray.remote(cls)：把普通类变成可在集群上实例化的 Actor 类
            self.role_worker_mapping[role] = ray.remote(actor_rollout_cls)
            self.mapping[role] = "global_pool"
            return actor_rollout_cls, RayWorkerGroup

        # legacy FSDP 路径
        if config.actor_rollout_ref.actor.strategy in {"fsdp", "fsdp2"}:
            from verl.workers.fsdp_workers import AsyncActorRolloutRefWorker
            actor_rollout_cls = AsyncActorRolloutRefWorker
        elif config.actor_rollout_ref.actor.strategy == "megatron":
            from verl.workers.megatron_workers import AsyncActorRolloutRefWorker
            actor_rollout_cls = AsyncActorRolloutRefWorker
        else:
            raise NotImplementedError

        self.role_worker_mapping[Role.ActorRollout] = ray.remote(actor_rollout_cls)
        self.mapping[Role.ActorRollout] = "global_pool"
        return actor_rollout_cls, RayWorkerGroup

    def init_resource_pool_mgr(self, config):
        """
        构建 ResourcePoolManager：
          1. 把 trainer 级别的节点/GPU 数转成 resource_pool_spec
          2. 若 RewardModel 用独立节点，加一个 "reward_pool"
          3. 若蒸馏 Teacher 用独立节点，加一个 "teacher_pool"
        """
        resource_pool_spec = {
            "global_pool": [config.trainer.n_gpus_per_node] * config.trainer.nnodes,
        }

        if config.reward.reward_model.enable_resource_pool:
            # RM 独立资源池：n_gpus_per_node × nnodes
            reward_pool = [config.reward.reward_model.n_gpus_per_node] \
                          * config.reward.reward_model.nnodes
            resource_pool_spec["reward_pool"] = reward_pool
        else:
            # 与主训练共池：把 RM 的节点/卡数同步为 trainer 的配置
            config.reward.reward_model.nnodes       = config.trainer.nnodes
            config.reward.reward_model.n_gpus_per_node = config.trainer.n_gpus_per_node

        # …蒸馏 teacher 逻辑类似，略…
        return ResourcePoolManager(resource_pool_spec=resource_pool_spec, mapping=self.mapping)

    def run(self, config):
        """TaskRunner 主流程（在 Ray Actor 进程内执行）。"""
        OmegaConf.resolve(config)   # 把 ${...} 插值全部算出来

        # ── 阶段 A：登记 Worker 类（无 GPU 消耗）──────────────────
        actor_rollout_cls, ray_worker_group_cls = self.add_actor_rollout_worker(config)
        self.add_critic_worker(config)
        self.add_reward_model_resource_pool(config)
        self.add_teacher_model_resource_pool(config)
        self.add_ref_policy_worker(config, actor_rollout_cls)

        # ── 阶段 B：静态校验（快速失败）──────────────────────────
        validate_config(config,
                        use_reference_policy=need_reference_policy(config),
                        use_critic=need_critic(config))

        # ── 阶段 C：把模型目录拉到本地（或 /dev/shm）──────────────
        local_path = copy_to_local(
            config.actor_rollout_ref.model.path,
            use_shm=config.actor_rollout_ref.model.get("use_shm", False)
        )
        tokenizer = hf_tokenizer(local_path, trust_remote_code=...)
        processor = hf_processor(local_path, ...)   # 多模态才有实质内容

        resource_pool_manager = self.init_resource_pool_mgr(config)

        # ── 阶段 D：构建 CPU Dataset（与 Ray GPU 无关）────────────
        train_dataset = create_rl_dataset(config.data.train_files, ...)
        val_dataset   = create_rl_dataset(config.data.val_files,   ...)
        train_sampler = create_rl_sampler(config.data, train_dataset)

        # ── 阶段 E：Trainer 构造（仍无 GPU Actor）────────────────
        trainer = RayPPOTrainer(
            config=config,
            tokenizer=tokenizer,
            role_worker_mapping=self.role_worker_mapping,
            resource_pool_manager=resource_pool_manager,
            ray_worker_group_cls=ray_worker_group_cls,
            train_dataset=train_dataset, val_dataset=val_dataset,
            collate_fn=collate_fn, train_sampler=train_sampler,
        )

        # ── 阶段 F：申请 PG + 起 GPU Actor（最耗时）──────────────
        trainer.init_workers()

        # ── 阶段 G：主训练循环 ────────────────────────────────────
        trainer.fit()
```

### 5.4 create_rl_dataset 与 create_rl_sampler

```python
def create_rl_dataset(data_paths, data_config, tokenizer, processor, is_train, max_samples=-1):
    """
    工厂函数：根据 data_config 选择 Dataset 实现类并实例化。

    用户可通过 data.custom_cls.class_path + class_name 指定自己的 Dataset 子类，
    否则默认用 RLHFDataset（支持 parquet/json、chat 模板、多模态）。
    """
    from verl.utils.dataset.rl_dataset import get_dataset_class
    dataset_cls = get_dataset_class(data_config)   # 内部检查自定义类是否继承 Dataset
    return dataset_cls(
        data_files=data_paths, tokenizer=tokenizer, processor=processor,
        config=data_config, max_samples=max_samples,
    )


def create_rl_sampler(data_config, dataset):
    """
    工厂函数：根据配置选择 Sampler。

    三种情况：
      1. data_config.sampler.class_path 非空
         → 加载用户自定义采样器（课程学习），要求 dataloader_num_workers=0
           （DataLoader 缓存会破坏课程学习的顺序控制）
      2. data_config.shuffle = True
         → torchdata.stateful_dataloader.sampler.RandomSampler
           （支持 checkpoint 恢复时精确续接）
      3. 其他
         → SequentialSampler（顺序遍历，用于固定顺序调试）
    """
    if data_config.sampler is not None and data_config.sampler.get("class_path"):
        curriculum_class = load_extern_object(
            data_config.sampler.class_path, data_config.sampler.class_name
        )
        sampler = curriculum_class(data_source=dataset, data_config=data_config)
        assert isinstance(sampler, AbstractSampler)
        # 强制 num_workers=0，否则 DataLoader 预取会乱序
        assert data_config.get("dataloader_num_workers", 8) == 0
    elif data_config.shuffle:
        gen = torch.Generator()
        if data_config.get("seed"):
            gen.manual_seed(data_config.seed)
        sampler = RandomSampler(data_source=dataset, generator=gen)
    else:
        sampler = SequentialSampler(data_source=dataset)

    return sampler
```

---

## 6. 数据集：`verl/utils/dataset/rl_dataset.py`

### 6.1 collate_fn（DataLoader 回调）

```python
def collate_fn(data_list: list[dict]) -> dict:
    """
    把 DataLoader 采样的 list[单条样本 dict] 合并成一个 batch dict。

    约定（与 DataProto.from_single_dict 对齐）：
      - torch.Tensor 类型的值 → 在 dim=0 stack → 放进 DataProto.batch（TensorDict）
      - 其他类型（str/list/dict/…） → 放进 np.ndarray(dtype=object) → 放进 non_tensor_batch

    这种两段式设计让上层代码能区分"可参与模型计算的张量"和"元数据"，
    RPC 传输时也可以分别序列化（大张量走共享内存，小 object 走 pickle）。
    """
    tensors     = defaultdict(list)   # key → [Tensor_0, Tensor_1, …]
    non_tensors = defaultdict(list)   # key → [obj_0, obj_1, …]

    for data in data_list:
        for key, val in data.items():
            if isinstance(val, torch.Tensor):
                tensors[key].append(val)
            else:
                non_tensors[key].append(val)

    # stack 张量：要求同 key 的所有 Tensor 形状一致（Dataset 里应已 pad/truncate）
    batch = {k: torch.stack(v, dim=0) for k, v in tensors.items()}
    # fromiter 创建 object 数组：保留每个元素的原始 Python 类型
    batch.update({
        k: np.array(v, dtype=object)
        for k, v in non_tensors.items()
    })
    return batch
```

### 6.2 RLHFDataset.**getitem**

```python
# RLHFDataset 每条样本的输出 dict（关键字段）：
# {
#   "input_ids":     Tensor[seq_len]     ← prompt 的 token 序列（已 tokenize）
#   "attention_mask":Tensor[seq_len]     ← 对应的 mask（pad 位置为 0）
#   "position_ids":  Tensor[seq_len]     ← 可选；多文档对话时每段独立计数
#   "raw_prompt":    list[dict]          ← 原始 messages 结构（供 rollout 后 decode）
#   "uid":           str                 ← 同一 prompt 多次采样的分组 id
#   "data_source":   str                 ← 数据集名，用于分 source 统计指标
#   "reward_model":  dict                ← RM 需要的额外信息（ground truth 等）
#   "extra_info":    dict                ← 透传到 reward 函数的任意字段
#   "dummy_tensor":  Tensor[1]           ← 占位用（保证 batch 非空 TensorDict）
# }
```

---

## 7. RayPPOTrainer：`verl/trainer/ppo/ray_trainer.py`

### 7.1 模块级工具函数

```python
# ─── apply_kl_penalty ─────────────────────────────────────────────
def apply_kl_penalty(data: DataProto, kl_ctrl, kl_penalty="kl"):
    """
    在 token 级奖励上减去 KL 惩罚项，得到最终 token_level_rewards。

    公式：token_level_rewards = token_level_scores - beta * KL(current || ref)

    执行位置：Driver（CPU），无 RPC。
    调用时机：fit() 里，advantage 计算之前。
    前提：algorithm.use_kl_in_reward=True，且 ref_log_prob 已由 Worker 算好写入 data.batch。
    """
    response_mask   = data.batch["response_mask"]
    token_level_scores = data.batch["token_level_scores"]
    batch_size      = data.batch.batch_size[0]

    # core_algos.kl_penalty 支持多种变体：
    #   "kl"  → old_log_probs - ref_log_prob（第一类 KL 近似）
    #   "abs" → |old - ref|
    #   "mse" → (old - ref)^2 / 2
    #   "full"→ 真实 KL（需要完整分布，开销大）
    kld = core_algos.kl_penalty(
        data.batch["old_log_probs"],
        data.batch["ref_log_prob"],
        kl_penalty=kl_penalty,
    )  # shape: (batch, response_length)

    kld = kld * response_mask    # prompt 位置的 KL 不计入惩罚

    beta = kl_ctrl.value         # 当前自适应系数
    token_level_rewards = token_level_scores - beta * kld

    # 计算本 batch 平均 KL，用于更新 beta（自适应 KL 控制）
    current_kl = masked_mean(kld, mask=response_mask, axis=-1)  # (batch,)
    current_kl = torch.mean(current_kl).item()
    kl_ctrl.update(current_kl=current_kl, n_steps=batch_size)

    data.batch["token_level_rewards"] = token_level_rewards
    return data, {"actor/reward_kl_penalty": current_kl, "actor/reward_kl_penalty_coeff": beta}


# ─── compute_response_mask ────────────────────────────────────────
def compute_response_mask(data: DataProto):
    """
    从 attention_mask（覆盖整条 prompt+response）中切出仅 response 段的 mask。

    假设序列格式：[prompt tokens][response tokens]
    attention_mask[:, -response_length:] 即 response 部分的 mask。

    这个 mask 用于：
      · loss：只在 response token 上求平均，不惩罚 prompt 部分
      · KL 计算：只看 response 位置的分布差异
      · advantage：只把奖励分配到 response token
    """
    response_length = data.batch["responses"].size(1)
    attention_mask  = data.batch["attention_mask"]
    return attention_mask[:, -response_length:]


# ─── compute_advantage ────────────────────────────────────────────
def compute_advantage(data, adv_estimator, gamma=1.0, lam=1.0, ...):
    """
    优势估计（Driver 侧执行，无 GPU RPC）。写入 data.batch["advantages"] 和 ["returns"]。

    支持的估计器：
      GAE（Generalized Advantage Estimation）
        → 需要 Critic 算出的 values
        → gamma/lam 控制时序折扣与 bias-variance tradeoff
        → 可选 PF-PPO 重加权
      GRPO（Group Relative Policy Optimization）
        → 不需要 Critic（通过 outcome reward 的组内相对差来估优势）
        → 按 uid 分组，同组内标准化
      其他（通过 core_algos.get_adv_estimator_fn 注册表动态分发）
        → GDPO / REMAX / Optimal Token Baseline 等
    """
    if "response_mask" not in data.batch.keys():
        data.batch["response_mask"] = compute_response_mask(data)

    if adv_estimator == AdvantageEstimator.GAE:
        advantages, returns = core_algos.compute_gae_advantage_return(
            token_level_rewards=data.batch["token_level_rewards"],
            values=data.batch["values"],
            response_mask=data.batch["response_mask"],
            gamma=gamma, lam=lam,
        )
    elif adv_estimator == AdvantageEstimator.GRPO:
        advantages, returns = core_algos.compute_grpo_outcome_advantage(
            token_level_rewards=data.batch["token_level_rewards"],
            response_mask=data.batch["response_mask"],
            index=data.non_tensor_batch["uid"],       # 按 uid 分组
            norm_adv_by_std_in_grpo=norm_adv_by_std_in_grpo,
        )
    else:
        # 注册表查找：允许算法插件注册新的优势估计函数
        adv_estimator_fn = core_algos.get_adv_estimator_fn(adv_estimator)
        advantages, returns = adv_estimator_fn(**adv_kwargs)

    data.batch["advantages"] = advantages
    data.batch["returns"]    = returns
    return data
```

### 7.2 RayPPOTrainer.init_workers 逐步解析

```python
def init_workers(self):
    """
    申请 PlacementGroup + 创建所有 GPU Actor（最耗时阶段）。

    执行顺序（简化）：
    ① create_resource_pool   → 向 Ray 集群申请 PG（阻塞直到 GPU ready）
    ② 填充 resource_pool_to_cls：
         Role.ActorRolloutRef/ActorRollout → RayClassWithInitArgs(ActorRolloutRefWorker, ...)
         Role.Critic                       → RayClassWithInitArgs(CriticWorker/TrainingWorker, ...)
         Role.RefPolicy                    → RayClassWithInitArgs(同 Actor 类, role="ref", ...)
    ③ create_colocated_worker_cls + RayWorkerGroup.spawn
         → 同一 ResourcePool 上的多个角色可以 colocate（共享同一组 GPU 进程）
         → spawn 完成后 actor_rollout_wg、critic_wg 等 WorkerGroup 已就绪
    ④ critic_wg.reset() / set_loss_fn(value_loss)
         → 在 Critic Worker 里加载权重、建优化器、注入损失函数
    ⑤ ref_policy_wg.init_model() 或 actor_rollout_wg（ref_in_actor 模式）
    ⑥ actor_rollout_wg.init_model()
         → 注释：放最后是为了让 vLLM 能正确估计 KV cache 大小
    ⑦ RewardLoopManager、TeacherModelManager（若启用）
    ⑧ AgentLoopManager.create(...)  → self.async_rollout_manager
         → 管理 generate_sequences 的异步流水线
    ⑨ CheckpointEngineManager       → 管理 actor ckpt 与 rollout 权重同步
    ⑩ checkpoint_manager.sleep_replicas()
         → 让 rollout 副本进入"待命"状态，等 update_weights 唤醒
    """
    # ① 申请 GPU 资源
    self.resource_pool_manager.create_resource_pool()

    # ② 填充 resource_pool_to_cls（伪代码，实际含多分支判断）
    resource_pool = self.resource_pool_manager.get_resource_pool(Role.ActorRollout)
    resource_pool_to_cls = {
        resource_pool: RayClassWithInitArgs(
            cls=self.role_worker_mapping[Role.ActorRollout],
            config=self.config.actor_rollout_ref,
            role="actor_rollout",
        )
    }
    if self.use_critic:
        critic_pool = self.resource_pool_manager.get_resource_pool(Role.Critic)
        resource_pool_to_cls[critic_pool] = RayClassWithInitArgs(
            cls=self.role_worker_mapping[Role.Critic],
            config=critic_training_worker_config,
        )

    # ③ spawn：colocate 时把同一池上的多个类合并成一个进程再拆 WorkerGroup 视图
    all_wg = spawn_worker_groups(resource_pool_to_cls, self.ray_worker_group_cls)
    self.actor_rollout_wg = all_wg[Role.ActorRollout]
    self.critic_wg        = all_wg.get(Role.Critic)
    ...

    # ⑥ Actor 最后 init（便于 vLLM 估 KV cache）
    self.actor_rollout_wg.init_model()
```

### 7.3 fit() 主训练循环（逐步）

```python
def fit(self):
    """
    主训练循环：每次迭代 = 一个「经验收集 + 多步更新」周期。

    数据流：
      DataLoader → DataProto → rollout → RM → ref/old_logp/values
                 → advantage → update_actor/critic → metrics → log/ckpt
    """
    for batch_dict in self.train_dataloader:
        # ── Step 1：把 collate_fn 输出的 dict 包成 DataProto ──────
        batch = DataProto.from_single_dict(batch_dict)
        # temperature / global_steps 等放 meta_info 而非 batch，
        # 因为它们是整批的标量，不需要按 DP 切分
        batch.meta_info["temperature"] = self.config.rollout.temperature
        batch.meta_info["global_steps"] = self.global_steps

        # ── Step 2：准备生成 batch（pop 掉推理不需要的字段）────────
        gen_batch = self._get_gen_batch(batch)
        # rollout.n：每个 prompt 采样 n 条 response（用于 GRPO 等需要多样本的算法）
        gen_batch = gen_batch.repeat(self.config.rollout.n, interleave=True)

        # ── Step 3：异步 rollout（generate_sequences RPC）──────────
        # async_rollout_manager 管理 vLLM/SGLang 等推理引擎的异步生成
        # 返回含 responses、attention_mask、old_log_probs 等的 DataProto
        with marked_timer("gen", timing_raw):
            gen_output = self.async_rollout_manager.generate_sequences(gen_batch)

        # ── Step 4：把生成结果合并回训练 batch ──────────────────────
        batch = batch.repeat(self.config.rollout.n, interleave=True).union(gen_output)

        # ── Step 5：（可选）序列长度均衡 ─────────────────────────────
        # 把长序列多的 sample 分给计算量少的 rank，减少 stragglers
        if self.config.trainer.balance_batch:
            self._balance_batch(batch, metrics=metrics)

        # ── Step 6：RM 打分 ──────────────────────────────────────────
        if self.use_rm:
            batch = self._compute_reward_colocate(batch)
        # extract_reward：把 RM 输出 + 规则 reward 合并成 token_level_scores
        batch, non_score_reward_metrics = extract_reward(batch, self.config)

        # ── Step 7：old_log_prob（当前策略的 token 对数概率）────────
        # 这是 PPO ratio = exp(new_log_prob - old_log_prob) 的分母
        with marked_timer("old_log_prob", timing_raw):
            batch = self._compute_old_log_prob(batch)

        # ── Step 8：ref_log_prob（参考策略的 token 对数概率）────────
        if self.use_reference_policy:
            with marked_timer("ref", timing_raw):
                batch = self._compute_ref_log_prob(batch)

        # ── Step 9：Critic 估计状态价值 ─────────────────────────────
        if self.use_critic:
            with marked_timer("values", timing_raw):
                batch = self._compute_values(batch)

        # ── Step 10：KL 惩罚（可选）────────────────────────────────
        if self.config.algorithm.use_kl_in_reward:
            batch, kl_metrics = apply_kl_penalty(batch, self.kl_ctrl_in_reward, ...)
        else:
            batch.batch["token_level_rewards"] = batch.batch["token_level_scores"]

        # ── Step 11：优势估计（Driver 侧，无 RPC）──────────────────
        batch = compute_advantage(
            batch,
            adv_estimator=self.config.algorithm.adv_estimator,
            gamma=self.config.algorithm.gamma,
            lam=self.config.algorithm.lam,
        )

        # ── Step 12：更新 Critic（若有）────────────────────────────
        if self.use_critic:
            with marked_timer("update_critic", timing_raw):
                critic_output = self._update_critic(batch)

        # ── Step 13：更新 Actor（超过 critic_warmup 步后开始）────────
        if self.global_steps >= self.config.trainer.get("critic_warmup", 0):
            with marked_timer("update_actor", timing_raw):
                actor_output = self._update_actor(batch)

            # 同步权重到 rollout 引擎（vLLM 等需要最新参数才能生成）
            self.checkpoint_manager.update_weights()

        # ── Step 14：保存 checkpoint ─────────────────────────────────
        if should_save_ckpt(self.global_steps, ...):
            self._save_checkpoint()

        # ── Step 15：记录指标 ────────────────────────────────────────
        metrics = {**data_metrics, **timing_metrics, **throughput_metrics, ...}
        self.logger.log(metrics, step=self.global_steps)

        self.global_steps += 1
```

---

## 8. 新引擎 Worker：`verl/workers/engine_workers.py`

### 8.1 TrainingWorker（训练侧通用 Worker）

```python
class TrainingWorker(Worker, DistProfilerExtension):
    """
    GPU Actor 进程里的训练执行器，封装具体后端（FSDP2/Megatron/…）。

    与 legacy fsdp_workers 的区别：
      · 通过 EngineRegistry.new() 按配置选后端，而非 import 特定类
      · 数据用 TensorDict（remove_padding 格式），而非 DataProto 带 padding
      · loss_fn 外部注入（Dependency Injection），不硬编码 ppo_loss

    init 流程：
      initialize_global_process_group_ray  → 建 torch.distributed 进程组
      set_numa_affinity                    → NUMA 绑核（减少跨 socket 访存）
      EngineRegistry.new(...)              → 实例化具体 Engine
      _register_dispatch_collect_info      → 告诉 WorkerGroup 本 rank 的 dp_rank
    """

    def __init__(self, config: TrainingWorkerConfig):
        Worker.__init__(self)

        # 建 torch.distributed 进程组（MASTER_ADDR/PORT 由 RayWorkerGroup 写入 env）
        initialize_global_process_group_ray(timeout_second=None)
        set_numa_affinity()

        self.config      = config
        self.device_name = get_device_name()

        if self.config.engine_config is None:
            # 没有显式 engine_config 时：由 auto_select_engine_optim_fn 回调决定后端
            # 例：根据模型大小自动在 fsdp2 / megatron 之间选择
            self.engine_config, self.optimizer_config = \
                self.config.auto_select_engine_optim_fn(self.model_config, self.device_name)

        # 工厂模式：按 model_type + backend 创建具体 Engine
        # model_type 决定「用哪个模型架构」，backend 决定「用哪个训练框架」
        self.engine = EngineRegistry.new(
            model_type=self.config.model_type,
            backend=self.engine_config.strategy,   # "fsdp2" / "megatron" / …
            model_config=self.model_config,
            engine_config=self.engine_config,
            optimizer_config=self.optimizer_config,
            checkpoint_config=self.checkpoint_config,
        )

        # 向 WorkerGroup 注册：本 rank 在 "train" mesh 上的 dp_rank
        # dispatch 时 WorkerGroup 靠这个决定给本 rank 发哪一份数据
        self._register_dispatch_collect_info(
            mesh_name="train",
            dp_rank=self.engine.get_data_parallel_rank(),
            is_collect=self.engine.is_mp_src_rank_with_outputs(),
        )

        self.loss_fn = None

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def set_loss_fn(self, loss_fn):
        """注入损失函数（Dependency Injection）。
        Critic 注入 value_loss，Actor 注入 ppo_loss，Distillation 注入 distillation_ppo_loss。
        blocking=True（默认），确保所有 rank 设置完成再返回。
        """
        self.loss_fn = loss_fn

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def reset(self):
        """加载权重 + 建优化器（engine.initialize）。
        init_workers 里 Critic/Actor 在 spawn 完成后各调一次。
        """
        self.engine.initialize()

    @register(dispatch_mode=make_nd_compute_dataproto_dispatch_fn(mesh_name="train"), blocking=False)
    def train_mini_batch(self, data: TensorDict) -> TensorDict:
        """
        PPO 多 epoch / mini-batch 训练的 Worker 侧入口。

        dispatch_mode=make_nd_compute_dataproto_dispatch_fn("train")：
          → 按 train mesh 的 dp_rank_mapping 把 DataProto 切成 dp_size 份
          → blocking=False：Driver 不等待，可以和下一步 ref/values 计算并行
            （等到 _update_actor 里 ray.get 才真正阻塞）

        数据格式（从 Driver 传来）：
          data.shape[0]       = batch_size_per_dp（本 rank 应处理的 token 数）
          data["input_ids"]   = (B, seq_len)，remove_padding 后可能是 nested tensor
          non_tensor 里含：mini_batch_size / num_mini_batch / epochs / seed / compute_loss
        """
        maybe_fix_3d_position_ids(data)   # 某些模型（如 Qwen）position_ids 是 3D

        batch_size_per_dp = data.shape[0]
        epochs            = tu.pop(data, "epochs", default=1)
        mini_batch_size   = tu.pop(data, "mini_batch_size", default=None)
        num_mini_batch    = tu.pop(data, "num_mini_batch", default=None)
        seed              = tu.pop(data, "seed", default=0)

        # 构造 mini-batch 迭代器（支持按 token 数或按样本数切）
        if mini_batch_size is not None:
            dp_size         = self.engine.get_data_parallel_size()
            mini_batch_size = mini_batch_size // dp_size  # 每 DP rank 的 mini-batch 大小
            iterator = self.engine.make_minibatch_iterator(
                data, mini_batch_size=mini_batch_size, epochs=epochs, seed=seed
            )
        else:
            iterator = self.engine.make_minibatch_iterator(
                data, num_mini_batch=num_mini_batch, epochs=epochs, seed=seed
            )

        # 多 epoch、多 mini-batch 循环训练
        metrics_list = []
        for mini_batch in iterator:
            output = self.engine.train_batch(mini_batch, loss_fn=self.loss_fn)
            # _postprocess_output：all_reduce loss、计算 MFU 等
            output = self._postprocess_output(output, ...)
            metrics_list.append(output)

        # 汇总所有 mini-batch 的 metrics（取均值）
        return aggregate_metrics(metrics_list)

    def _postprocess_output(self, output, *, global_token_num, delta_time, forward_only, images_seqlens):
        """
        对 engine 返回的原始 output 做分布式聚合并计算 MFU。

        loss：各 rank 求和后在 DP 组内 all_reduce AVG
              （sum 是因为 engine 返回的是本 micro-batch 的 loss sum，AVG 换算成全局均值）
        grad_norm：已在 engine 梯度裁剪时 all_reduce，这里直接用
        其他 metrics：DP 组内 allgather（返回所有 rank 的值列表）
        MFU：estimated_flops / promised_flops / world_size
        """
        metrics = output.pop("metrics")

        # loss 的 all_reduce（AVG）
        loss = torch.sum(torch.tensor(output.pop("loss"), device=self.device_name))
        dp_group = self.engine.get_data_parallel_group()
        if dp_group:
            torch.distributed.all_reduce(loss, op=torch.distributed.ReduceOp.AVG, group=dp_group)
        loss = loss.item()

        # 其他 metrics 的 allgather
        if dp_group:
            final_metrics = allgather_dict_into_dict(data=metrics, group=dp_group)
        else:
            final_metrics = metrics

        final_metrics["loss"] = loss

        # MFU 计算（Model FLOPs Utilization）
        if global_token_num is not None:
            est_flops, promised_flops = self.flops_counter.estimate_flops(
                global_token_num, delta_time, images_seqlens=images_seqlens
            )
            final_metrics["mfu"] = est_flops / promised_flops / torch.distributed.get_world_size()
            if forward_only:
                final_metrics["mfu"] /= 3.0   # 仅推理时 FLOPs 约为训练的 1/3

        return tu.get_tensordict(tensor_dict={}, non_tensor_dict={"metrics": final_metrics})
```

### 8.2 ActorRolloutRefWorker

```python
class ActorRolloutRefWorker(Worker):
    """
    新引擎路径下，把 Actor（训练）+ Rollout（推理）+ Ref（参考策略）
    三个角色融合在同一个 GPU Actor 进程里。

    角色分工：
      actor_engine  → TrainingWorker 内核，执行 update_actor（反向传播）
      ref_engine    → 另一个 TrainingWorker 内核（或共享 actor 去掉 LoRA adapter）
      rollout       → BaseRollout（vLLM/SGLang/…），执行 generate_sequences
    """

    def __init__(self, config, role: str):
        """
        role 字符串决定建哪些子模块：
          "actor_rollout"     → actor_engine + rollout
          "actor_rollout_ref" → actor_engine + rollout + ref_engine（独立 Ref）
          "ref"               → 只有 ref_engine
          "critic"            → 只有 critic_engine（TrainingWorker）
        """
        Worker.__init__(self)
        initialize_global_process_group_ray()

        self.role = role
        self.config = config

        # 按 role 决定是否建各个子模块
        need_actor   = "actor" in role
        need_rollout = "rollout" in role
        need_ref     = "ref" in role

        if need_actor:
            # actor_engine：与 TrainingWorker 相同的 Engine，用于 PPO 反向传播
            actor_engine_config = omega_conf_to_dataclass(config.actor, TrainingWorkerConfig)
            self.actor_engine = EngineRegistry.new(
                model_type=actor_engine_config.model_type,
                backend=actor_engine_config.engine_config.strategy,
                ...
            )
            self._register_dispatch_collect_info(
                mesh_name="actor",
                dp_rank=self.actor_engine.get_data_parallel_rank(),
                is_collect=self.actor_engine.is_mp_src_rank_with_outputs(),
            )

        if need_rollout:
            # rollout：推理引擎（vLLM/SGLang/HF/…），由 get_rollout_class 按配置选择
            rollout_cls = get_rollout_class(config.rollout.name)
            self.rollout = rollout_cls(config=config.rollout, model_path=local_model_path)

        if need_ref and not self.ref_in_actor:
            # 独立 Ref Engine（不使用 LoRA 的情况下，Ref 需要单独一份参数）
            self.ref_engine = EngineRegistry.new(...)
            self._register_dispatch_collect_info(
                mesh_name="ref", ...
            )

    @register(dispatch_mode=make_nd_compute_dataproto_dispatch_fn("actor"), blocking=False)
    def update_actor(self, data: TensorDict) -> TensorDict:
        """
        Actor 参数更新（PPO 反向传播）。

        dispatch_mode="actor"：按 actor mesh 的 dp_rank_mapping 切分数据
        blocking=False：Driver 调用后立刻返回 ObjectRef，不等完成
          → 可以和 update_critic、evaluate 等并行（异步流水线）

        data 里含（经 Trainer 的 left_right_2_no_padding 预处理后）：
          input_ids, attention_mask（remove_padding 格式）
          old_log_probs, ref_log_prob, advantages, returns（已算好）
          mini_batch_size, epochs（控制 PPO 内循环）
        """
        return self.actor_engine.train_mini_batch(data, loss_fn=self.loss_fn)

    @register(dispatch_mode=make_nd_compute_dataproto_dispatch_fn("rollout"))
    def generate_sequences(self, prompts: DataProto) -> DataProto:
        """
        序列生成（推理阶段）。

        执行流程：
          1. 切换到推理模式（vLLM/SGLang 接管 GPU 内存）
          2. rollout.generate_sequences(prompts)
             → 返回含 responses / attention_mask / old_log_probs 的 DataProto
          3. 切换回训练模式（FSDP 重建分片）
        """
        with self._rollout_mode_ctx():      # 切换到推理模式
            output = self.rollout.generate_sequences(prompts)
        return output

    @register(dispatch_mode=make_nd_compute_dataproto_dispatch_fn("actor"))
    def compute_log_prob(self, data: DataProto) -> DataProto:
        """
        在当前 actor 参数下计算 token 对数概率（不做梯度）。

        用途：
          · 计算 old_log_probs（PPO 比值的分母）
          · ref_in_actor=True 时，关掉 LoRA adapter 算 ref_log_prob
        """
        with torch.no_grad():
            if data.meta_info.get("no_lora_adapter"):
                # 关闭 LoRA adapter，用基础模型算 ref_log_prob
                with self.actor_engine.disable_lora():
                    log_probs = self.actor_engine.infer_batch(data)
            else:
                log_probs = self.actor_engine.infer_batch(data)
        return log_probs
```

---

## 9. 配置系统：`verl/utils/config.py` 与 `verl/utils/import_utils.py`

### 9.1 omega_conf_to_dataclass

```python
def omega_conf_to_dataclass(config, dataclass_type=None):
    """
    把 Hydra DictConfig 转成 Python dataclass 实例（强类型、IDE 可跳转）。

    两种用法：

    用法 A（有 dataclass_type）：
      config = omega_conf_to_dataclass(config.actor_rollout_ref, TrainingWorkerConfig)
      # 用 OmegaConf.structured(TrainingWorkerConfig) 生成带默认值的结构化 conf，
      # 再 merge 用户 config，最后 to_object() 转成真实 dataclass 实例。
      # 好处：YAML 里没写的字段用 dataclass 默认值；写了的字段覆盖。

    用法 B（无 dataclass_type，config 含 _target_）：
      obj = omega_conf_to_dataclass(config.algorithm)
      # 用 hydra.utils.instantiate(config, _convert_="partial")
      # 适合 "YAML 里写类路径 + 参数" 的插件模式（如 adv_estimator、reward 函数）
    """
    if not config:
        return dataclass_type() if dataclass_type else None

    if dataclass_type is not None:
        # 生成 dataclass 默认配置树，再用用户 config 覆盖
        default_cfg = OmegaConf.structured(dataclass_type)
        merged = OmegaConf.merge(default_cfg, config)
        return OmegaConf.to_object(merged)   # 返回真实 dataclass 实例
    else:
        # hydra instantiate：_target_ 字段指定类路径
        from hydra.utils import instantiate
        return instantiate(config, _convert_="partial")
```

### 9.2 validate_config（启动前静态校验）

```python
def validate_config(config, use_reference_policy, use_critic):
    """
    在 init_workers 之前做配置自洽性检查，避免浪费 GPU 资源后才发现配置错误。

    常见检查项（节选）：
      · train_batch_size 必须能整除 rollout.n × n_gpus_per_node × nnodes
        （否则 DP 切分不均匀）
      · use_kl_in_reward=True 时必须启用 reference policy
        （否则算不了 KL）
      · GRPO 不需要 Critic（若用户同时开 critic 会发 warning）
      · Megatron + remove_padding 的组合检查
      · LoRA rank > 0 时不能再用独立 RefPolicy（会多占一份显存）
    """
    ...
```

### 9.3 import_utils.py：动态加载用户代码

```python
@cache
def is_vllm_available():
    """用 find_spec 检测 vLLM 是否已安装（不 import，避免启动时间膨胀）。"""
    try:
        spec = importlib.util.find_spec("vllm")
    except ModuleNotFoundError:
        spec = None
    return spec is not None

def load_extern_object(class_path: str, class_name: str):
    """
    按路径加载用户自定义类（采样器、Dataset、reward 函数等）。

    支持两种路径格式：
      pkg://verl.experimental.xxx   → 作为 Python 包 import
      file:///home/user/custom.py  → 直接执行磁盘上的 Python 文件

    安全提示：file:// 会执行任意 Python 文件，仅在信任来源下使用。

    返回：class_path 模块里名为 class_name 的对象（通常是类或函数）。
    """
    module = load_module(class_path)
    return getattr(module, class_name)

def load_class_from_fqn(fqn: str):
    """
    从完全限定名（Fully Qualified Name）加载类。

    fqn 格式："module.path.ClassName"
    等价于：from module.path import ClassName

    用于 config 里写 _target_ 之外的场景（如 ray_trainer 里的 adv_estimator_fn）。
    """
    parts  = fqn.rsplit(".", 1)
    module = importlib.import_module(parts[0])
    return getattr(module, parts[1])
```

---

## 10. 总结：一次 PPO 更新的完整数据流

```
CPU (Driver/TaskRunner)
─────────────────────────────────────────────────────────────────────
1. DataLoader.__iter__()
     └─ collate_fn([sample_0, …, sample_B])
          └─ DataProto.from_single_dict(batch_dict)
               batch = TensorDict{input_ids, attention_mask, …}
               non_tensor_batch = {uid, raw_prompt, reward_model, …}

2. _get_gen_batch(batch)           # pop 掉训练专用字段，保留推理需要的
3. gen_batch.repeat(rollout.n)     # 每条 prompt 重复 n 份

GPU Workers (via RayWorkerGroup RPC)
─────────────────────────────────────────────────────────────────────
4. generate_sequences(gen_batch)
     dispatch: DP 切片 → 每 rank 一份 prompt
     Worker: vLLM/SGLang 生成 → responses, old_log_probs
     collect: 拼回完整 DataProto

5. compute_rm_score(batch)         # RewardModel Worker 打分
6. compute_ref_log_prob(batch)     # RefPolicy Worker 算 KL 分母
7. compute_values(batch)           # Critic Worker 估状态价值

CPU (Driver) - 纯 CPU 计算，无 GPU RPC
─────────────────────────────────────────────────────────────────────
8. extract_reward(batch)           # 合并 RM 分数 + 规则奖励 → token_level_scores
9. apply_kl_penalty(batch, kl_ctrl) # token_level_rewards = scores - β × KL
10. compute_advantage(batch, "GRPO" / "GAE" / …)
      → advantages, returns

GPU Workers (via RayWorkerGroup RPC)
─────────────────────────────────────────────────────────────────────
11. update_actor(batch)
      dispatch: ND_COMPUTE（考虑 TP/SP）→ 每 rank 一份
      Worker: ppo_loss(old_log_probs, advantages, …) → 反向传播 → optimizer.step()
      collect: 汇总 metrics（loss, grad_norm, mfu, …）

12. update_critic(batch)           # value_loss → Critic 反向传播

13. update_weights()               # actor 参数 → rollout 引擎（vLLM 热更新）

CPU (Driver)
─────────────────────────────────────────────────────────────────────
14. logger.log(metrics)            # wandb / swanlab / tensorboard
15. _save_checkpoint()             # 按配置间隔保存
```

---

## 11. 基于 verl 做定制化：层次、改哪些文件、双 Actor 对抗怎么做

本节回答：**想改算法 / 改数据流 / 做两个可学习 Actor 互相对抗**，在 verl 里通常从哪里下手、框架有哪些隐含假设。

### 11.1 定制粒度：从「只改 YAML」到「fork 训练器」

建议按成本从低到高选路径；能只用高层钩子时尽量不要复制整份 `fit()`。


| 层次                        | 你主要改什么                                                                                                                                              | 典型场景                             | 与框架的耦合                                |
| ------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------- | ------------------------------------- |
| **A. Hydra 配置**           | `config/` 下 YAML、`python main_ppo.py key=value`                                                                                                     | 换模型、batch、GRPO/GAE、KL、rollout 温度 | 无代码                                   |
| **B. 数据与奖励（extern）**      | `data.sampler.class_path`、`load_extern_object` 能加载的 Dataset/采样器；自定义 reward 函数或 RM 接入方式                                                              | 课程学习、难例挖掘、规则/混合打分                | 低：不碰 Ray WorkerGroup                  |
| **C. Driver 侧算法块**        | 子类 `RayPPOTrainer`，覆写 `fit()` 里**局部**逻辑，或抽出 `_compute_advantage_custom` 等私有方法                                                                       | 改 advantage 公式、每步多次生成、与外部环境交互    | 中：仍用现有 `actor_rollout_wg` RPC         |
| **D. 自定义入口**              | `run_ppo(config, task_runner_class=YourTaskRunner)`，`YourTaskRunner` 继承 `TaskRunner`，改 `role_worker_mapping` / `mapping` / `init_resource_pool_mgr` | 多资源池、多角色登记顺序与默认 `main_ppo` 不一致   | 中–高                                   |
| **E. Worker 内 Loss / 前向** | 继承 `ActorRolloutRefWorker` / `TrainingWorker` 等，改 `update_actor` 里实际调用的 loss                                                                        | 非标准 PPO 目标、额外正则项                 | 高：需熟悉 FSDP/Megatron 路径                |
| **F. 多组 Actor / 新 Role**  | 扩展 `Role`、复制 `init_workers` 中「建 actor 池 + spawn」模式，维护第二套 `RayWorkerGroup` 与 checkpoint                                                              | 双策略对抗训练、多智能体各一套 GPU 池            | 最高：当前主干以**单条** `actor_rollout_wg` 为中心 |


代码里已有提示：`RayPPOTrainer` 构造参数中有 `**ray_worker_group_cls`**，且存在 TODO——**不同 Role 使用不同 `RayWorkerGroup` 子类** 尚未一阶公民化；多 Actor 往往需要你自己在子类里挂第二套 group。

多角色**分池**、不用 `create_colocated_worker_cls` 把多角色熔在一个 Ray Actor 里的做法，官方在 `ray_trainer.init_workers` 注释中指向示例笔记本：[verl examples ray tutorial](https://github.com/volcengine/verl/blob/main/examples/ray/tutorial.ipynb)（不同并行度 / 不同池各起一组 Worker）。

### 11.2 定制时「必碰」的锚点（便于全局搜索）

- **入口与 Role 登记**：`verl/trainer/main_ppo.py` 的 `TaskRunner`（`add_actor_rollout_worker`、`add_critic_worker`、`init_resource_pool_mgr`、`mapping`）。
- **资源池**：`init_resource_pool_mgr` 里 `resource_pool_spec` 的 key（如 `global_pool`、`reward_pool`）必须与 `self.mapping[Role.xxx]` 一致。
- **Worker 创建与 RPC 绑定**：`verl/trainer/ppo/ray_trainer.py` 的 `init_workers()`（`resource_pool_to_cls` → `create_colocated_worker_cls` → `RayWorkerGroup.spawn`）。
- **主循环**：同一文件 `fit()`：生成 → 奖励 → logprob/ref/value → advantage → `update_critic` / `update_actor` → `update_weights`。
- **跨进程数据容器**：`verl/protocol.py` 的 `DataProto`；多 Actor 时可用 `meta_info` / `non_tensor_batch` 里增加 `policy_id`、`player` 等字段区分轨迹归属。
- **动态加载用户模块**：`verl/utils/import_utils.py` 的 `load_extern_object`、`load_class_from_fqn`（配置里常写 `pkg://` 或 `file://`）。

`Role` 枚举在 `verl/trainer/ppo/utils.py`：文档写明可通过**子类化 `Role` 并增加成员**扩展；若新增角色，还要同步 YAML、`mapping`、以及 `init_workers` 里是否为其创建 `RayClassWithInitArgs` 并加入 `resource_pool_to_cls`。

### 11.3 案例：想要「两个 Actor 对抗、互相优化」——三种落地级别

先明确「对抗」在优化目标里的数学形式，再选实现级别；很多论文里的「对手」并不需要第二套可训练 GPU 策略。

#### 级别 1：单 Actor + 对抗式奖励（推荐优先尝试）

- **做法**：仍然只有一套 `actor_rollout_wg`。第二个「对手」是**固定**的：强 RM、冻结的 checkpoint、或规则函数（例如博弈胜负判定）。
- **改哪里**：自定义 reward（配置指向你的打分函数 / RM）；必要时在 `compute_advantage` 前后对 `token_level_scores` 做变换。
- **优点**：不改 `init_workers`、不占第二份训练显存；与现有 checkpoint、`update_weights` 完全一致。
- **局限**：「对手」不随训练更新；若需要对手也学习，见级别 2/3。

#### 级别 2：两个可学习策略、**交替**更新（常见自博弈 / 轮流 best-response）

- **做法**：维护 **两套** 训练+rollout 管线（两套 `config.actor_rollout_ref` 或同一 config 两套路径），对应 **两个** `RayWorkerGroup`（例如 `actor_a_wg`、`actor_b_wg`）。每个 global step（或每 N 步）只更新其中一个，另一个可冻结或慢速 EMA。
- **改哪里**（概念顺序）：
  1. **新 Role**（如子类扩展 `Role`：`ActorA`、`ActorB`），或在自定义 `TaskRunner` 里用两个不同的 `Role` 映射到不同资源池。
  2. `**init_resource_pool_mgr`**：增加第二套池（如 `actor_b_pool`），避免与 A 的 TP/DP 强行挤在同一 colocated Actor 里（除非你很清楚 `create_colocated_worker_cls` 的合并语义）。
  3. **复制 `init_workers` 中「注册 actor_rollout_cls + spawn」逻辑**，得到 `self.actor_a_wg`、`self.actor_b_wg`；`**CheckpointEngineManager` / `update_weights`** 需决定同步到哪条 rollout 副本（可能要各绑一套 replica 或顺序调用）。
  4. **子类 `RayPPOTrainer.fit()`**：一轮里对 A 走半套数据流（gen → reward 依赖 B 的冻结权重 → adv → `update_actor` on A），再对 B 对称；reward 中通过 RPC 调用 B 的 `generate` 或只读 logprob（会涉及**跨组 batch 拼接**，注意 `DataProto` batch 维一致）。
- **风险**：主干代码里 `self.actor_rollout_wg`、`async_rollout_manager`、`checkpoint_manager` 多处写死单组；此路线本质是 **fork 训练器**，升级上游 verl 时要做好合并。

#### 级别 3：同一 batch 内双人零和 / 对抗 advantage（数学上耦合更紧）

- **做法**：一次 rollout 同时产生双方动作序列（或同一 prompt 下两个角色的 completion），在 **Driver** 上把一方 reward 定义为另一方的负值（或 Shapley/博弈论分解），再分别调用两次 `update_actor`（两组参数）或拼接后按 `policy_id` 分流。
- **改哪里**：以 `DataProto` 扩展字段 + 自定义 `compute_advantage` / loss 权重为主；Worker 侧若仍是标准 PPO，则需在 batch 里 mask 出「属于策略 A 的 token」与「属于策略 B 的 token」。
- **与级别 2 的关系**：级别 3 常仍需要**两套参数**（级别 2 的基础设施），区别在 advantage/reward 是否在同一 step 内耦合计算。

### 11.4 实践建议（避免踩坑）

1. **先画数据流**：对抗信号是「只进 reward」还是「要第二套梯度」？只进 reward 走 11.3 级别 1 往往足够。
2. **显存与 colocate**：两 Actor 各要 vLLM/SGLang + FSDP 时，显存几乎翻倍；优先考虑**分池**、减 TP、或一方用较小模型/冻结。
3. **checkpoint**：两套可学习策略需要**两套保存路径**或在同一 ckpt 里分 `prefix`；自行扩展 `_save_checkpoint` / `_load_checkpoint` 逻辑。
4. **验证与日志**：`global_steps` 是单序列；双 Actor 建议 `metrics` 里加前缀 `actor_a/`、`actor_b/`，避免 wandb 曲线混在一起。
5. **最小验证**：先在单卡或小模型上让「第二组 WG 只 `generate` 不 `update`」跑通 RPC，再接入完整 PPO 更新。

### 11.5 与「recipe」的关系

`main()` 注释说明：**recipe 可直接 import `RayPPOTrainer`**，不必走 `hydra.main`。自定义训练同样推荐：**新建包内 `train.py`**，内部 `run_ppo(..., task_runner_class=...)` 或自行 `ray.init` + 子类 Trainer，这样不污染上游 `verl` 安装目录，便于版本升级与代码审阅。

---

## 第 12 章：资源池（Resource Pool）深度解析

### 12.1 为什么需要资源池

verl 同时管理多个角色（Actor、Critic、RefPolicy、RewardModel、TeacherModel），每个角色对应一组 GPU Worker。
"资源池"就是**对一批 GPU 的命名占位**：先向 Ray 声明"我要这些 GPU"，再把具体角色分配到对应的池子里。

核心概念层次：

```
ResourcePoolManager
  ├── resource_pool_spec   # 字典: 池名 → [每节点GPU数, ...] (长度=节点数)
  │       "global_pool":  [8, 8, 8, 8]   ← 4节点 × 8 GPU
  │       "reward_pool":  [8, 8]          ← 2节点 × 8 GPU（可选）
  │       "teacher_pool": [8]             ← 1节点 × 8 GPU（可选）
  └── mapping              # 字典: Role → 池名
          Role.ActorRolloutRef → "global_pool"
          Role.Critic         → "global_pool"
          Role.RewardModel    → "reward_pool"   ← 映射到独立池
          Role.TeacherModel   → "teacher_pool"
```

每个命名池最终变成一个 Ray **PlacementGroup**（PG），PG 里的每个 bundle 对应一个 GPU 进程（Worker Actor）。

---

### 12.2 global_pool：最主要的训练池

**定义位置**：`main_ppo.py → init_resource_pool_mgr()`

```python
    §# main_ppo.py  init_resource_pool_mgr()

global_pool_id = "global_pool"

# 列表每一项 = 该节点上有几个 GPU（训练进程数）
# 列表长度   = 节点数
# 例：4 节点 × 8 GPU → [8, 8, 8, 8]
resource_pool_spec = {
    global_pool_id: [config.trainer.n_gpus_per_node] * config.trainer.nnodes,
}
```

**谁住在 global_pool？**


| Role                                | 映射到哪个池        | 设定位置                                |
| ----------------------------------- | ------------- | ----------------------------------- |
| `ActorRolloutRef`（或 `ActorRollout`） | `global_pool` | `add_actor_rollout_worker()`        |
| `Critic`                            | `global_pool` | `add_critic_worker()`               |
| `RefPolicy`（如果需要）                   | `global_pool` | `add_ref_policy_worker()`           |
| `RewardModel`（未开独立池时）               | `global_pool` | `add_reward_model_resource_pool()`  |
| `TeacherModel`（未开独立池时）              | `global_pool` | `add_teacher_model_resource_pool()` |


**关键点**：Actor、Critic、RefPolicy 默认 **colocate（共住）在同一个 global_pool 里**。这是 verl 最省显存的设计：同一张 GPU 上同时跑 Actor 的 FSDP 分片 + vLLM rollout 推理 + Ref logprob 计算，通过时间切片（不同阶段激活不同组件）共享显存。

---

### 12.3 reward_pool：RewardModel 的独立池（可选）

当 RM 是一个大模型（如 7B reward model）时，与 Actor/Critic 共住会造成 OOM，这时可以给 RM 分配**独立的机器**：

```python
# main_ppo.py  init_resource_pool_mgr()

if config.reward.reward_model.enable_resource_pool:
    # 独立机器：用 reward_model.n_gpus_per_node / nnodes 定义新池
    reward_pool = [config.reward.reward_model.n_gpus_per_node] * config.reward.reward_model.nnodes
    resource_pool_spec["reward_pool"] = reward_pool
else:
    # 共用 global_pool：把 RM 的节点/卡数配成与 trainer 一致
    config.reward.reward_model.nnodes = config.trainer.nnodes
    config.reward.reward_model.n_gpus_per_node = config.trainer.n_gpus_per_node

# add_reward_model_resource_pool() 里：
if config.reward.reward_model.enable_resource_pool:
    self.mapping[Role.RewardModel] = "reward_pool"   # RM 打标去独立池
else:
    self.mapping[Role.RewardModel] = "global_pool"   # RM 与主训练共池
```

**YAML 配置示例（开启独立 RM 池）**：

```yaml
reward:
  reward_model:
    enable: true
    enable_resource_pool: true   # 开这个
    n_gpus_per_node: 8
    nnodes: 2                    # 独占 2 台机器给 RM
    model:
      path: /path/to/reward_model
```

**何时开独立 reward_pool？**

- RM 参数量与 Actor 相当（如都是 7B），显存不够放在同台机器
- RM 推理延迟高，希望与 rollout 并行跑（不同机器同时工作）
- 生产环境中 RM 和 Actor 要独立扩缩容

---

### 12.4 teacher_pool：蒸馏教师模型的独立池（可选）

SFT 蒸馏场景（KL 对标教师模型的 logprob）里会有 TeacherModel：

```python
# main_ppo.py  init_resource_pool_mgr()

distillation_config = config.get("distillation")
if is_distillation_enabled(distillation_config):
    if distillation_config.teacher_model.enable_resource_pool:
        teacher_pool = [
            distillation_config.teacher_model.n_gpus_per_node
        ] * distillation_config.teacher_model.nnodes
        resource_pool_spec["teacher_pool"] = teacher_pool
    else:
        # 教师与主训练共池，节点配置改写为 trainer 的值
        distillation_config.teacher_model.nnodes = config.trainer.nnodes
        distillation_config.teacher_model.n_gpus_per_node = config.trainer.n_gpus_per_node
```

逻辑与 reward_pool 完全对称：`enable_resource_pool=true` → 独立机器，否则 → 共 global_pool。

---

### 12.5 资源池如何变成真正的 PlacementGroup

`ResourcePoolManager` 定义在 `verl/single_controller/ray/base.py`。调用链：

```
RayPPOTrainer.init_workers()
  └── resource_pool_manager.create_resource_pool()
        └── 对每个 (pool_name, gpu_list) 创建 RayResourcePool
              └── RayResourcePool.__init__() 调用 get_placement_groups()
                    └── ray.util.placement_group(bundles, strategy="STRICT_PACK")
```

```python
# single_controller/ray/base.py  RayResourcePool.__init__()

# gpu_list = [8, 8, 8, 8]，表示 4 节点 × 8 GPU
# get_placement_groups 为每个节点建一个 PG
self.pg_group = get_placement_groups(self.process_on_nodes)

# 每个 PG bundle = {"GPU": 1, "CPU": 1}（一个进程一个 bundle）
# STRICT_PACK：同一 PG 的所有 bundle 必须在同一节点
# → 天然保证 RANK 0-7 在节点 0，RANK 8-15 在节点 1，……
```

Worker 创建时，`_create_worker()` 会把 Actor 绑到指定 bundle：

```python
# _create_worker()  关键片段（伪码）

actor = WorkerCls.options(
    scheduling_strategy=PlacementGroupSchedulingStrategy(
        placement_group=pg,
        placement_group_bundle_index=local_rank,  # 绑到第 local_rank 个 bundle
    )
).remote(...)
```

这就保证了**同一资源池内** RANK 与节点/GPU 的确定性对应。

---

### 12.6 Role → 池名 → PlacementGroup 的完整流程图

```
TaskRunner.run()
  │
  ├─ add_actor_rollout_worker → mapping[Role.ActorRolloutRef] = "global_pool"
  ├─ add_critic_worker        → mapping[Role.Critic]          = "global_pool"
  ├─ add_reward_model_...     → mapping[Role.RewardModel]     = "reward_pool"（如独立）
  └─ init_resource_pool_mgr() → ResourcePoolManager(resource_pool_spec, mapping)
                                    │
                                    ▼
RayPPOTrainer.init_workers()
  ├─ create_resource_pool()
  │    ├─ "global_pool"  → RayResourcePool([8,8,8,8]) → PG-A（4节点 × 8 bundles）
  │    └─ "reward_pool"  → RayResourcePool([8,8])     → PG-B（2节点 × 8 bundles）
  │
  ├─ get_resource_pool(Role.ActorRolloutRef) → PG-A → 在 PG-A 的 32 个 bundle 上创建 Worker
  ├─ get_resource_pool(Role.Critic)          → PG-A → 同样在 PG-A（与 Actor colocate）
  └─ get_resource_pool(Role.RewardModel)     → PG-B → 在 PG-B 的 16 个 bundle 上创建 Worker
```

---

### 12.7 自定义资源池：双 Actor 对抗场景

在第 11 章的双 Actor 方案里，可以按同样模式新增池：

```python
# 自定义 TaskRunner（继承原版）

class DualActorTaskRunner(TaskRunner):

    def add_actor_b_worker(self, config):
        """登记第二个 Actor，放入独立的 actor_b_pool"""
        from verl.workers.fsdp_workers import AsyncActorRolloutRefWorker
        from verl.trainer.ppo.ray_trainer import Role

        # 假设你在自定义 Role 枚举里加了 ActorB
        self.role_worker_mapping[MyRole.ActorB] = ray.remote(AsyncActorRolloutRefWorker)
        self.mapping[MyRole.ActorB] = "actor_b_pool"

    def init_resource_pool_mgr(self, config):
        """重写，在 global_pool 基础上追加 actor_b_pool"""
        mgr = super().init_resource_pool_mgr(config)

        # actor_b_pool：独立节点，与 actor_a 不 colocate
        mgr.resource_pool_spec["actor_b_pool"] = (
            [config.actor_b.n_gpus_per_node] * config.actor_b.nnodes
        )
        return mgr
```

**与共池方案的对比**：


| 方案                      | 显存        | 部署复杂度         | 典型场景         |
| ----------------------- | --------- | ------------- | ------------ |
| 共 global_pool（colocate） | 紧张，需 tune | 低（一组 PG）      | 两个小模型对抗      |
| 独立 actor_b_pool         | 充裕，互不干扰   | 高（两组 PG，节点增倍） | 大模型 vs 大模型对抗 |


---

### 12.8 小结：设计思路

1. **池 = 一批机器的占位**：`resource_pool_spec` 里的列表 `[n_gpus, n_gpus, ...]` 告诉 Ray 「我要这么多 GPU，按节点分组」。
2. **Role → 池名 → PG**：`mapping` 是纯字符串字典，解耦了「角色逻辑」和「硬件拓扑」。想换到独立机器，只改 `enable_resource_pool=true`，不碰 Worker 代码。
3. **colocate = 共一个池**：Actor 和 Critic 同在 global_pool，同一节点的 GPU 上会跑两者的 Worker，通过 `create_colocated_worker_cls` + `spawn` 把它们合并成一个 Ray Actor（节省 PG slot），或分别创建但调度在同 bundle（不同 spawn 策略）。
4. **独立池 = 独立机器**：reward_pool / teacher_pool 的 Worker 与主训练 Worker 不在同一 PG，跨机器 RPC 即可（vLLM/SGLang serve 模式天然支持）。

---

## 附录：关键配置字段速查


| YAML 路径                                    | 默认值      | 作用                             |
| ------------------------------------------ | -------- | ------------------------------ |
| `trainer.use_legacy_worker_impl`           | `"auto"` | `"disable"` 切到新引擎路径            |
| `actor_rollout_ref.model.lora.rank`        | `0`      | `>0` 时 ref 融进 actor（节省显存）      |
| `algorithm.adv_estimator`                  | `"grpo"` | `"gae"` 需要 critic；`"grpo"` 不需要 |
| `algorithm.use_kl_in_reward`               | `False`  | `True` 时必须开 reference policy   |
| `rollout.n`                                | `1`      | 每 prompt 采样 n 条（GRPO 常设 8~16）  |
| `trainer.balance_batch`                    | `False`  | 序列长度均衡，减少 stragglers           |
| `data.shuffle`                             | `True`   | 关闭后用 SequentialSampler         |
| `data.sampler.class_path`                  | `None`   | 指定课程学习采样器                      |
| `reward.reward_model.enable_resource_pool` | `False`  | RM 用独立 GPU 节点                  |
| `transfer_queue.enable`                    | `False`  | 权重传输队列（实验特性）                   |


