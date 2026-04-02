# 双智能体 Recipe（A 出题 / B 作答 + GRPO + 交替更新）

本目录实现与 verl 并行的 **recipe**：两套 Actor/Rollout Worker、独立资源池 **`actor_b_pool`**，在 `fit` 内按步 **只更新一方**，对手当前步权重视为 **frozen**，用于生成与判分。优势估计使用 **GRPO**（组内基线依赖 batch 中的 `uid` 与足够的组内样本数）。

## 目录结构

| 文件 | 作用 |
|------|------|
| `main_train.py` | Hydra 入口，`run_ppo` + 自定义 `DualAgentTaskRunner`；为 Ray Worker 注入仓库根 `PYTHONPATH` |
| `task_runner.py` | 扩展资源池与 `DualAgentRole.ActorRolloutB` 映射；按 `dual_agent.enabled` 选择 Trainer |
| `dual_grpo_trainer.py` | `DualAgentGRPORayPPOTrainer`：两阶段 rollout、写 `rm_scores`/`uid`、`compute_advantage`、单步 `update_actor` |
| `dual_trainer.py` | `MinimalDualAgentRayPPOTrainer`：`dual_agent.enabled=false` 时的占位Trainer（继承官方循环） |
| `config_prepare.py` | `prepare_dual_agent_config`：补默认 `dual_agent.*`、`actor_rollout_ref_b` |
| `roles.py` | `DualAgentRole`：在官方 `Role` 上增加 `ActorRolloutB` |
| `batch_utils.py` | 拼 B 侧 `collate_fn` 行、附加 GRPO 所需 `uid` 与末 token `rm_scores` |
| `reward_utils.py` | 规则判分（如 `\boxed{}`、GSM8K 风格答案），供 outcome 奖励 |

## 依赖与环境

- 与 verl 主仓库一致：`ray`、Hydra、以及你选择的推理/训练后端（FSDP、vLLM 等）。
- 在**仓库根目录**安装并运行（保证 `recipe` 包可导入），例如：`pip install -e .`。
- 入口会把仓库根写入 Ray `runtime_env.env_vars.PYTHONPATH`，子进程可 `import recipe.dual_agent`.

## 快速开始

### 仅验证 Recipe 管线（不启用双智能体）

`dual_agent.enabled` 默认为 `false`，会使用 `MinimalDualAgentRayPPOTrainer`（行为接近官方 `RayPPOTrainer`，带少量说明日志）：

```bash
cd /path/to/verl   # 仓库根
python -m recipe.dual_agent.main_train \
  data.train_files=/path/to/train.parquet \
  data.val_files=/path/to/val.parquet
```

### 启用双智能体 + GRPO + 交替更新

在上方命令基础上至少增加：

```bash
python -m recipe.dual_agent.main_train \
  data.train_files=/path/to/train.parquet \
  data.val_files=/path/to/val.parquet \
  dual_agent.enabled=true \
  algorithm.adv_estimator=grpo \
  critic.enable=false \
  actor_rollout_ref.rollout.n=1 \
  dual_agent.rollout_n_a=4 \
  dual_agent.rollout_n_b=4 \
  dual_agent.start_with_player_b=true
```

按显存调整 `data.train_batch_size` 等超参。

- **B 步**：frozen A 每 seed 生成 1 道题 → B 对每题采样 `rollout_n_b` 次（同题共享 `uid`）→ 判分 → 仅 `update_actor` B。
- **A 步**：A 每 seed 采样 `rollout_n_a` 道题（同 seed 共享 `uid`）→ frozen B 每题生成 1 次答案 → `r_A = 1 - score(B)` → 仅 `update_actor` A。
- GRPO 要求被更新方组内至少有 **2** 条样本：请保持 `rollout_n_a`、`rollout_n_b` ≥ 2（或自行改 batch 逻辑）。

### 可选配置

| 配置项 | 含义 |
|--------|------|
| `actor_rollout_ref_b.model.path` | B（解题）模型；未设则启动时复制 `actor_rollout_ref` |
| `dual_agent.solver_prompt_template` | 拼给 B 的题干模板，`{problem}` 为 A 的生成文本 |
| `dual_agent.actor_b_n_gpus_per_node` / `actor_b_nnodes` | **B** 独占池 `actor_b_pool` 规模；默认与 `trainer` 一致 |
| `dual_agent.start_with_player_b` | `true`：奇数 `global_steps` 先训 B；`false` 则先训 A |

数据行需含 **`reward_model.ground_truth`**（或 `reward_utils.score_answer` 能解析的字段），否则判分可能恒为 0。

## Checkpoint

保存目录在同一 `global_step_*` 下包含 **`actor`**（A）与 **`actor_b`**（B）。恢复时需在启用双智能体的 Trainer 下加载；resume 逻辑会尝试加载 `actor_b` 子目录（若存在）。

## 与官方入口的差异

- 官方：`python -m verl.trainer.main_ppo`，默认 `TaskRunner`。
- 本 Recipe：`python -m recipe.dual_agent.main_train`，使用 `DualAgentTaskRunner`，并在启用双智能体时构造 `DualAgentGRPORayPPOTrainer`。

## 许可

与仓库内 verl / recipe 文件头一致（Apache-2.0）。
