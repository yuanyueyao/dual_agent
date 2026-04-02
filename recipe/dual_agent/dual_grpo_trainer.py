# SPDX-License-Identifier: Apache-2.0
"""
双智能体 GRPO + 交替更新：两套 ``RayWorkerGroup``、两阶段出题/解题 rollout、仅更新一方 actor。

依赖：
  - ``algorithm.adv_estimator=grpo``（或等价枚举），且 ``critic.enable=false``（GRPO 不用 value）。
  - ``dual_agent.enabled=true``，且 TaskRunner 已注册 ``DualAgentRole.ActorRolloutB`` + ``actor_b_pool``。
  - 数据行含 ``reward_model.ground_truth`` 供规则判分（见 ``reward_utils.score_answer``）。

说明：
  - 与 KL-in-ref / 独立 RefPolicy 组合时请在两边 ``actor_rollout_ref*`` 保持一致；本实现通过临时替换
    ``self.actor_rollout_wg`` / ``self.ref_policy_wg`` 调用父类 RPC。
"""
from __future__ import annotations

import copy
import os
import uuid
from pprint import pprint

import numpy as np
import torch
from omegaconf import OmegaConf, open_dict
from tqdm import tqdm

from verl import DataProto
from verl.checkpoint_engine import CheckpointEngineManager
from verl.experimental.agent_loop import AgentLoopManager
from verl.single_controller.ray.base import RayClassWithInitArgs, create_colocated_worker_cls
from verl.trainer.ppo.core_algos import AdvantageEstimator, agg_loss
from verl.trainer.ppo.metric_utils import (
    compute_data_metrics,
    compute_throughout_metrics,
    compute_timing_metrics,
    compute_variance_proxy_metrics,
)
from verl.trainer.ppo.ray_trainer import RayPPOTrainer, Role, apply_kl_penalty, compute_advantage, compute_response_mask
from verl.trainer.ppo.reward import extract_reward
from verl.trainer.ppo.utils import need_critic
from verl.utils.checkpoint.checkpoint_manager import should_save_ckpt_esi
from verl.utils.config import omega_conf_to_dataclass
from verl.utils.debug import marked_timer
from verl.utils.import_utils import load_class_from_fqn
from verl.utils.metric import reduce_metrics
from verl.utils.py_functional import rename_dict
from verl.utils.rollout_skip import RolloutSkip
from verl.workers.config import FSDPEngineConfig, McoreEngineConfig

from recipe.dual_agent.batch_utils import attach_grpo_uid_and_rm_scores, build_solver_rows_for_b
from recipe.dual_agent.reward_utils import score_answer
from recipe.dual_agent.roles import DualAgentRole


class DualAgentGRPORayPPOTrainer(RayPPOTrainer):
    """双池双 Actor + GRPO 交替更新（A 出题 / B 作答 循环）。"""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        assert self.config.dual_agent.get("enabled", False), "dual_agent.enabled 必须为 True"
        assert self.config.algorithm.adv_estimator in (
            AdvantageEstimator.GRPO,
            "grpo",
            AdvantageEstimator.GRPO_VECTORIZED,
            "grpo_vectorized",
        ), "本 Recipe 当前仅针对 GRPO advantage"
        self._dual_active_player: str | None = None
        self.actor_rollout_wg_a = None
        self.actor_rollout_wg_b = None
        self.async_rollout_manager_a = None
        self.async_rollout_manager_b = None
        self.checkpoint_manager_a = None
        self.checkpoint_manager_b = None
        lora_rank = self.config.actor_rollout_ref_b.model.get("lora", {}).get("rank", 0)
        if lora_rank <= 0:
            lora_rank = self.config.actor_rollout_ref_b.model.get("lora_rank", 0)
        self.ref_in_actor_b = lora_rank > 0 or self.config.actor_rollout_ref_b.model.get("lora_adapter_path") is not None

    def init_workers(self):
        """复制 ``RayPPOTrainer.init_workers``，并在 **独立池** 上注册 ``ActorRolloutB``。"""
        self.resource_pool_manager.create_resource_pool()
        self.resource_pool_to_cls = {pool: {} for pool in self.resource_pool_manager.resource_pool_dict.values()}

        actor_role = Role.ActorRolloutRef if Role.ActorRolloutRef in self.role_worker_mapping else Role.ActorRollout
        if not self.hybrid_engine:
            raise NotImplementedError("dual agent recipe 仅支持 hybrid_engine")
        actor_rollout_resource_pool = self.resource_pool_manager.get_resource_pool(actor_role)
        actor_rollout_cls = RayClassWithInitArgs(
            cls=self.role_worker_mapping[actor_role],
            config=self.config.actor_rollout_ref,
            distillation_config=self.config.get("distillation"),
            role=str(actor_role),
        )
        self.resource_pool_to_cls[actor_rollout_resource_pool][str(actor_role)] = actor_rollout_cls

        actor_rollout_resource_pool_b = self.resource_pool_manager.get_resource_pool(DualAgentRole.ActorRolloutB)
        actor_rollout_cls_b = RayClassWithInitArgs(
            cls=self.role_worker_mapping[DualAgentRole.ActorRolloutB],
            config=self.config.actor_rollout_ref_b,
            distillation_config=self.config.get("distillation"),
            role=str(DualAgentRole.ActorRolloutB),
        )
        self.resource_pool_to_cls[actor_rollout_resource_pool_b][str(DualAgentRole.ActorRolloutB)] = actor_rollout_cls_b

        self._dual_orig_critic_cfg = None
        if self.use_critic:
            resource_pool = self.resource_pool_manager.get_resource_pool(Role.Critic)

            from verl.workers.config import CriticConfig

            critic_cfg: CriticConfig = omega_conf_to_dataclass(self.config.critic)

            if self.use_legacy_worker_impl == "disable":
                from verl.workers.engine_workers import TrainingWorkerConfig

                orig_critic_cfg = critic_cfg
                if orig_critic_cfg.strategy == "fsdp":
                    engine_config: FSDPEngineConfig = orig_critic_cfg.model.fsdp_config
                else:
                    engine_config: McoreEngineConfig = orig_critic_cfg.megatron
                engine_config.infer_max_token_len_per_gpu = critic_cfg.ppo_infer_max_token_len_per_gpu
                engine_config.max_token_len_per_gpu = critic_cfg.ppo_max_token_len_per_gpu

                critic_cfg = TrainingWorkerConfig(
                    model_type="value_model",
                    model_config=orig_critic_cfg.model_config,
                    engine_config=engine_config,
                    optimizer_config=orig_critic_cfg.optim,
                    checkpoint_config=orig_critic_cfg.checkpoint,
                )
                self._dual_orig_critic_cfg = orig_critic_cfg

            critic_cls = RayClassWithInitArgs(cls=self.role_worker_mapping[Role.Critic], config=critic_cfg)
            self.resource_pool_to_cls[resource_pool][str(Role.Critic)] = critic_cls

        if self.use_reference_policy and Role.RefPolicy in self.role_worker_mapping:
            resource_pool = self.resource_pool_manager.get_resource_pool(Role.RefPolicy)
            ref_policy_cls = RayClassWithInitArgs(
                self.role_worker_mapping[Role.RefPolicy],
                config=self.config.actor_rollout_ref,
                role=str(Role.RefPolicy),
            )
            self.resource_pool_to_cls[resource_pool][str(Role.RefPolicy)] = ref_policy_cls

        all_wg = {}
        wg_kwargs = {}
        if OmegaConf.select(self.config.trainer, "ray_wait_register_center_timeout") is not None:
            wg_kwargs["ray_wait_register_center_timeout"] = self.config.trainer.ray_wait_register_center_timeout
        if OmegaConf.select(self.config.global_profiler, "steps") is not None:
            wg_kwargs["profile_steps"] = OmegaConf.select(self.config.global_profiler, "steps")
            if OmegaConf.select(self.config.global_profiler, "tool") == "nsys":
                assert (
                    OmegaConf.select(self.config.global_profiler.global_tool_config.nsys, "worker_nsight_options")
                    is not None
                )
                wg_kwargs["worker_nsight_options"] = OmegaConf.to_container(
                    OmegaConf.select(self.config.global_profiler.global_tool_config.nsys, "worker_nsight_options")
                )
        wg_kwargs["device_name"] = self.device_name

        for resource_pool, class_dict in self.resource_pool_to_cls.items():
            if not class_dict:
                continue
            worker_dict_cls = create_colocated_worker_cls(class_dict=class_dict)
            wg_dict = self.ray_worker_group_cls(
                resource_pool=resource_pool,
                ray_cls_with_init=worker_dict_cls,
                **wg_kwargs,
            )
            all_wg.update(wg_dict.spawn(prefix_set=class_dict.keys()))

        if self.use_critic:
            self.critic_wg = all_wg[str(Role.Critic)]
            if self.use_legacy_worker_impl == "disable":
                self.critic_wg.reset()
                from functools import partial

                from verl.workers.utils.losses import value_loss

                assert self._dual_orig_critic_cfg is not None
                value_loss_ = partial(value_loss, config=self._dual_orig_critic_cfg)
                self.critic_wg.set_loss_fn(value_loss_)
            else:
                self.critic_wg.init_model()

        if self.use_reference_policy and not self.ref_in_actor:
            if str(Role.RefPolicy) in all_wg:
                self.ref_policy_wg = all_wg[str(Role.RefPolicy)]
                self.ref_policy_wg.init_model()
            else:
                assert str(Role.ActorRolloutRef) in all_wg, f"{all_wg.keys()=}"
                self.ref_policy_wg = all_wg[str(Role.ActorRolloutRef)]

        self.actor_rollout_wg_a = all_wg[str(actor_role)]
        self.actor_rollout_wg_b = all_wg[str(DualAgentRole.ActorRolloutB)]
        self.actor_rollout_wg_a.init_model()
        self.actor_rollout_wg_b.init_model()
        self.actor_rollout_wg = self.actor_rollout_wg_a

        if self.ref_in_actor:
            self.ref_policy_wg = self.actor_rollout_wg_a
        self.ref_policy_wg_a = self.ref_policy_wg
        self.ref_policy_wg_b = self.actor_rollout_wg_b if self.ref_in_actor_b else self.ref_policy_wg

        from verl.experimental.reward_loop import RewardLoopManager

        resource_pool_rm = self.resource_pool_manager.get_resource_pool(Role.RewardModel) if self.use_rm else None
        self.reward_loop_manager = RewardLoopManager(config=self.config, rm_resource_pool=resource_pool_rm)
        self.async_rollout_mode = True

        if self.use_teacher_policy:
            from verl.experimental.teacher_loop import TeacherModelManager

            teacher_resource_pool = self.resource_pool_manager.get_resource_pool(Role.TeacherModel)
            self.teacher_model_manager = TeacherModelManager(
                config=self.config.distillation,
                resource_pool=teacher_resource_pool,
            )
            self.distillation_config = omega_conf_to_dataclass(self.config.distillation)
        else:
            self.teacher_model_manager = None
            self.distillation_config = None

        manager_class_fqn = self.config.actor_rollout_ref.rollout.get("agent", {}).get("agent_loop_manager_class")
        if manager_class_fqn:
            AgentLoopManagerCls = load_class_from_fqn(manager_class_fqn, "AgentLoopManager")
        else:
            AgentLoopManagerCls = AgentLoopManager

        enable_agent_reward_loop = not self.use_rm or self.config.reward.reward_model.enable_resource_pool
        reward_loop_worker_handles = self.reward_loop_manager.reward_loop_workers if enable_agent_reward_loop else None

        self.async_rollout_manager_a = AgentLoopManagerCls.create(
            config=self.config,
            worker_group=self.actor_rollout_wg_a,
            rollout_resource_pool=actor_rollout_resource_pool,
            reward_loop_worker_handles=reward_loop_worker_handles,
            teacher_model_manager=self.teacher_model_manager,
        )
        with open_dict(self.config):
            saved_ar = self.config.actor_rollout_ref
            self.config.actor_rollout_ref = self.config.actor_rollout_ref_b
            try:
                self.async_rollout_manager_b = AgentLoopManagerCls.create(
                    config=self.config,
                    worker_group=self.actor_rollout_wg_b,
                    rollout_resource_pool=actor_rollout_resource_pool_b,
                    reward_loop_worker_handles=reward_loop_worker_handles,
                    teacher_model_manager=self.teacher_model_manager,
                )
            finally:
                self.config.actor_rollout_ref = saved_ar

        self.async_rollout_manager = self.async_rollout_manager_a
        ckpt_a = omega_conf_to_dataclass(self.config.actor_rollout_ref.rollout.checkpoint_engine)
        self.checkpoint_manager_a = CheckpointEngineManager(
            config=ckpt_a,
            trainer=self.actor_rollout_wg_a,
            replicas=self.async_rollout_manager_a.rollout_replicas,
        )
        ckpt_b = omega_conf_to_dataclass(self.config.actor_rollout_ref_b.rollout.checkpoint_engine)
        self.checkpoint_manager_b = CheckpointEngineManager(
            config=ckpt_b,
            trainer=self.actor_rollout_wg_b,
            replicas=self.async_rollout_manager_b.rollout_replicas,
        )
        self.checkpoint_manager = self.checkpoint_manager_a
        self.checkpoint_manager_a.sleep_replicas()
        self.checkpoint_manager_b.sleep_replicas()

    # --- RPC 调度：按当前训练角色临时指向 A 或 B 的 WorkerGroup ---
    def _swap_actor_training_context(self, player: str):
        if player == "B":
            self.actor_rollout_wg = self.actor_rollout_wg_b
            self.async_rollout_manager = self.async_rollout_manager_b
            self.checkpoint_manager = self.checkpoint_manager_b
            self.ref_policy_wg = self.ref_policy_wg_b
        else:
            self.actor_rollout_wg = self.actor_rollout_wg_a
            self.async_rollout_manager = self.async_rollout_manager_a
            self.checkpoint_manager = self.checkpoint_manager_a
            self.ref_policy_wg = self.ref_policy_wg_a

    def _compute_old_log_prob(self, batch: DataProto):
        """上下文由 ``_ppo_post_rollout_updates`` 在步末统一恢复，此处不再 ``swap`` 回 A。"""
        self._swap_actor_training_context(self._dual_active_player)
        with open_dict(self.config):
            if self._dual_active_player == "B":
                bak = self.config.actor_rollout_ref
                self.config.actor_rollout_ref = self.config.actor_rollout_ref_b
                try:
                    return super()._compute_old_log_prob(batch)
                finally:
                    self.config.actor_rollout_ref = bak
            return super()._compute_old_log_prob(batch)

    def _update_actor(self, batch: DataProto) -> DataProto:
        self._swap_actor_training_context(self._dual_active_player)
        with open_dict(self.config):
            if self._dual_active_player == "B":
                bak = self.config.actor_rollout_ref
                self.config.actor_rollout_ref = self.config.actor_rollout_ref_b
                try:
                    return super()._update_actor(batch)
                finally:
                    self.config.actor_rollout_ref = bak
            return super()._update_actor(batch)

    def _compute_ref_log_prob(self, batch: DataProto) -> DataProto:
        self._swap_actor_training_context(self._dual_active_player)
        with open_dict(self.config):
            if self._dual_active_player == "B":
                bak = self.config.actor_rollout_ref
                self.config.actor_rollout_ref = self.config.actor_rollout_ref_b
                try:
                    return super()._compute_ref_log_prob(batch)
                finally:
                    self.config.actor_rollout_ref = bak
            return super()._compute_ref_log_prob(batch)

    def _rollout_training_step_b(self, batch_dict: dict, curr_step_profile: bool) -> DataProto:
        """frozen A 出题 → B 多采样；GRPO uid = 每道题一组。"""
        from verl.utils.dataset.rl_dataset import collate_fn

        base = DataProto.from_single_dict(batch_dict)
        self._dual_active_player = "A"
        self._swap_actor_training_context("A")
        gen_a = self._get_gen_batch(DataProto.from_single_dict(copy.deepcopy(batch_dict)))
        gen_a.meta_info["temperature"] = self.config.actor_rollout_ref.rollout.temperature
        gen_a.meta_info["global_steps"] = self.global_steps
        gen_a = gen_a.repeat(1, interleave=True)
        if curr_step_profile:
            self.async_rollout_manager.start_profile()
        out_a = self.async_rollout_manager.generate_sequences(gen_a)
        self.checkpoint_manager.sleep_replicas()
        if curr_step_profile:
            self.async_rollout_manager.stop_profile()
        problems = self.tokenizer.batch_decode(out_a.batch["responses"], skip_special_tokens=True)
        bs = len(problems)
        problem_uids = [str(uuid.uuid4()) for _ in range(bs)]
        n_b = int(self.config.dual_agent.rollout_n_b)
        rows = build_solver_rows_for_b(
            problems=problems,
            base_batch=base,
            n_b=n_b,
            problem_uids=problem_uids,
            user_template=str(self.config.dual_agent.solver_prompt_template),
        )
        dict_b = collate_fn(rows)
        batch_b = DataProto.from_single_dict(dict_b)
        self._dual_active_player = "B"
        self._swap_actor_training_context("B")
        gen_b = self._get_gen_batch(
            batch_b.select(
                batch_keys=list(batch_b.batch.keys()),
                non_tensor_batch_keys=list(batch_b.non_tensor_batch.keys()),
                deepcopy=True,
            )
        )
        gen_b.meta_info["temperature"] = self.config.actor_rollout_ref_b.rollout.temperature
        gen_b.meta_info["global_steps"] = self.global_steps
        if curr_step_profile:
            self.async_rollout_manager.start_profile()
        out_b = self.async_rollout_manager.generate_sequences(gen_b)
        self.checkpoint_manager.sleep_replicas()
        if curr_step_profile:
            self.async_rollout_manager.stop_profile()
        batch = batch_b.union(out_b)
        if "response_mask" not in batch.batch:
            batch.batch["response_mask"] = compute_response_mask(batch)
        decoded = self.tokenizer.batch_decode(batch.batch["responses"], skip_special_tokens=True)
        gts = [batch.non_tensor_batch["reward_model"][i].get("ground_truth", None) for i in range(len(decoded))]
        scores = [score_answer(decoded[i], gts[i]) for i in range(len(decoded))]
        uids = []
        for u in problem_uids:
            uids.extend([u] * n_b)
        attach_grpo_uid_and_rm_scores(batch, uids=uids, outcome_scores=scores)
        return batch

    def _rollout_training_step_a(self, batch_dict: dict, curr_step_profile: bool) -> DataProto:
        """frozen B 评 A：A 对每 seed 采样 n_A；每条用 B 生成一次答案，A 的奖励 = 错误率信号。"""
        from verl.utils.dataset.rl_dataset import collate_fn

        batch0 = DataProto.from_single_dict(batch_dict)
        batch0.non_tensor_batch["uid"] = np.array([str(uuid.uuid4()) for _ in range(len(batch0.batch))], dtype=object)
        self._dual_active_player = "A"
        self._swap_actor_training_context("A")
        gen_a = self._get_gen_batch(DataProto.from_single_dict(copy.deepcopy(batch_dict)))
        gen_a.non_tensor_batch["uid"] = batch0.non_tensor_batch["uid"]
        gen_a.meta_info["temperature"] = self.config.actor_rollout_ref.rollout.temperature
        gen_a.meta_info["global_steps"] = self.global_steps
        n_a = int(self.config.dual_agent.rollout_n_a)
        gen_a = gen_a.repeat(n_a, interleave=True)
        if curr_step_profile:
            self.async_rollout_manager.start_profile()
        out_a = self.async_rollout_manager.generate_sequences(gen_a)
        self.checkpoint_manager.sleep_replicas()
        if curr_step_profile:
            self.async_rollout_manager.stop_profile()
        batch_a = batch0.repeat(n_a, interleave=True).union(out_a)
        problems = self.tokenizer.batch_decode(batch_a.batch["responses"], skip_special_tokens=True)
        uids_grp = list(batch_a.non_tensor_batch["uid"])
        rows = build_solver_rows_for_b(
            problems=problems,
            base_batch=batch_a,
            n_b=1,
            problem_uids=uids_grp,
            user_template=str(self.config.dual_agent.solver_prompt_template),
        )
        dict_b = collate_fn(rows)
        batch_solve = DataProto.from_single_dict(dict_b)
        self._dual_active_player = "B"
        self._swap_actor_training_context("B")
        gen_b = self._get_gen_batch(
            batch_solve.select(
                batch_keys=list(batch_solve.batch.keys()),
                non_tensor_batch_keys=list(batch_solve.non_tensor_batch.keys()),
                deepcopy=True,
            )
        )
        gen_b.meta_info["temperature"] = self.config.actor_rollout_ref_b.rollout.temperature
        gen_b.meta_info["global_steps"] = self.global_steps
        if curr_step_profile:
            self.async_rollout_manager.start_profile()
        out_solve = self.async_rollout_manager.generate_sequences(gen_b)
        self.checkpoint_manager.sleep_replicas()
        if curr_step_profile:
            self.async_rollout_manager.stop_profile()
        merged = batch_solve.union(out_solve)
        dec_b = self.tokenizer.batch_decode(merged.batch["responses"], skip_special_tokens=True)
        gts = [merged.non_tensor_batch["reward_model"][i].get("ground_truth", None) for i in range(len(dec_b))]
        b_ok = [score_answer(dec_b[i], gts[i]) for i in range(len(dec_b))]
        r_a = [1.0 - b_ok[i] for i in range(len(b_ok))]
        if "response_mask" not in batch_a.batch:
            batch_a.batch["response_mask"] = compute_response_mask(batch_a)
        attach_grpo_uid_and_rm_scores(batch_a, uids=uids_grp, outcome_scores=r_a)
        return batch_a

    def _ppo_post_rollout_updates(
        self,
        batch: DataProto,
        metrics: dict,
        timing_raw: dict,
        curr_step_profile: bool,
        is_last_step_fn,
    ):
        """自 ``extract_reward`` 起至 ``update_weights``，与单智能体主循环一致（无 REMAX/rollout_corr 分支）。"""
        self._swap_actor_training_context(self._dual_active_player)
        try:
            self._ppo_post_rollout_updates_inner(
                batch, metrics, timing_raw, curr_step_profile, is_last_step_fn
            )
        finally:
            self._swap_actor_training_context("A")

    def _ppo_post_rollout_updates_inner(
        self,
        batch: DataProto,
        metrics: dict,
        timing_raw: dict,
        curr_step_profile: bool,
        is_last_step_fn,
    ):
        if "response_mask" not in batch.batch:
            batch.batch["response_mask"] = compute_response_mask(batch)
        if self.config.trainer.balance_batch:
            self._balance_batch(batch, metrics=metrics)
        batch.meta_info["global_token_num"] = torch.sum(batch.batch["attention_mask"], dim=-1).tolist()
        images_seqlens_all = []
        for multi_modal_input in batch.non_tensor_batch.get("multi_modal_inputs", []):
            if "image_grid_thw" not in multi_modal_input.keys():
                continue
            images_seqlens_all.extend(multi_modal_input["images_seqlens"].tolist())
        batch.meta_info["images_seqlens"] = images_seqlens_all

        reward_extra_infos_dict: dict = {}
        with marked_timer("reward", timing_raw, color="yellow"):
            if self.use_rm and "rm_scores" not in batch.batch.keys():
                batch_reward = self._compute_reward_colocate(batch)
                batch = batch.union(batch_reward)
            reward_tensor, reward_extra_infos_dict = extract_reward(batch)

        rollout_corr_config = self.config.algorithm.get("rollout_correction", None)
        bypass_recomputing_logprobs = rollout_corr_config and rollout_corr_config.get("bypass_mode", False)
        if bypass_recomputing_logprobs:
            from verl.trainer.ppo.rollout_corr_helper import apply_bypass_mode

            apply_bypass_mode(
                batch=batch,
                rollout_corr_config=rollout_corr_config,
                policy_loss_config=self.config.actor_rollout_ref.actor.policy_loss,
            )
        else:
            with marked_timer("old_log_prob", timing_raw, color="blue"):
                old_log_prob, old_log_prob_mfu = self._compute_old_log_prob(batch)
                entropys = old_log_prob.batch["entropys"]
                response_masks = batch.batch["response_mask"]
                actor_config = (
                    self.config.actor_rollout_ref_b.actor
                    if self._dual_active_player == "B"
                    else self.config.actor_rollout_ref.actor
                )
                entropy_agg = agg_loss(
                    loss_mat=entropys,
                    loss_mask=response_masks,
                    loss_agg_mode=actor_config.loss_agg_mode,
                    loss_scale_factor=actor_config.loss_scale_factor,
                )
                metrics["actor/entropy"] = entropy_agg.detach().item()
                metrics["perf/mfu/actor_infer"] = old_log_prob_mfu
                old_log_prob.batch.pop("entropys")
                batch = batch.union(old_log_prob)

        assert "old_log_probs" in batch.batch

        if self.use_reference_policy:
            with marked_timer(str(Role.RefPolicy), timing_raw, color="olive"):
                ref_log_prob = self._compute_ref_log_prob(batch)
                batch = batch.union(ref_log_prob)

        if self.use_critic:
            with marked_timer("values", timing_raw, color="cyan"):
                values = self._compute_values(batch)
                batch = batch.union(values)

        with marked_timer("adv", timing_raw, color="brown"):
            batch.batch["token_level_scores"] = reward_tensor
            if reward_extra_infos_dict:
                batch.non_tensor_batch.update({k: np.array(v) for k, v in reward_extra_infos_dict.items()})

            if self.config.algorithm.use_kl_in_reward:
                batch, kl_metrics = apply_kl_penalty(
                    batch, kl_ctrl=self.kl_ctrl_in_reward, kl_penalty=self.config.algorithm.kl_penalty
                )
                metrics.update(kl_metrics)
            else:
                batch.batch["token_level_rewards"] = batch.batch["token_level_scores"]

            norm_adv_by_std_in_grpo = self.config.algorithm.get("norm_adv_by_std_in_grpo", True)
            n_rep = (
                int(self.config.dual_agent.rollout_n_b)
                if self._dual_active_player == "B"
                else int(self.config.dual_agent.rollout_n_a)
            )
            batch = compute_advantage(
                batch,
                adv_estimator=self.config.algorithm.adv_estimator,
                gamma=self.config.algorithm.gamma,
                lam=self.config.algorithm.lam,
                num_repeat=n_rep,
                norm_adv_by_std_in_grpo=norm_adv_by_std_in_grpo,
                config=self.config.algorithm,
            )

        if self.use_critic:
            with marked_timer("update_critic", timing_raw, color="pink"):
                critic_output = self._update_critic(batch)
            metrics.update(reduce_metrics(critic_output.meta_info["metrics"]))

        if self.config.trainer.critic_warmup <= self.global_steps:
            with marked_timer("update_actor", timing_raw, color="red"):
                actor_output = self._update_actor(batch)
            esi_close = should_save_ckpt_esi(
                max_steps_duration=self.max_steps_duration,
                redundant_time=self.config.trainer.esi_redundant_time,
            )
            if self.config.trainer.save_freq > 0 and (
                is_last_step_fn()
                or self.global_steps % self.config.trainer.save_freq == 0
                or esi_close
            ):
                with marked_timer("save_checkpoint", timing_raw, color="green"):
                    self._save_checkpoint()
            with marked_timer("update_weights", timing_raw, color="red"):
                self.checkpoint_manager.update_weights(self.global_steps)
            metrics.update(reduce_metrics(actor_output.meta_info["metrics"]))

    def _save_checkpoint(self):
        from verl.utils.fs import local_mkdir_safe

        folder = os.path.join(self.config.trainer.default_local_dir, f"global_step_{self.global_steps}")
        actor_a = os.path.join(folder, "actor")
        actor_b = os.path.join(folder, "actor_b")
        remove_prev = self.config.trainer.get("remove_previous_ckpt_in_save", False)
        max_a = self.config.trainer.get("max_actor_ckpt_to_keep", None) if not remove_prev else 1
        hdfs = self.config.trainer.default_hdfs_dir
        ra = None if hdfs is None else os.path.join(hdfs, f"global_step_{self.global_steps}", "actor")
        rb = None if hdfs is None else os.path.join(hdfs, f"global_step_{self.global_steps}", "actor_b")
        self.actor_rollout_wg_a.save_checkpoint(actor_a, ra, self.global_steps, max_ckpt_to_keep=max_a)
        self.actor_rollout_wg_b.save_checkpoint(actor_b, rb, self.global_steps, max_ckpt_to_keep=max_a)
        if self.use_critic:
            cp = os.path.join(folder, str(Role.Critic))
            cr = None if hdfs is None else os.path.join(hdfs, f"global_step_{self.global_steps}", str(Role.Critic))
            max_c = self.config.trainer.get("max_critic_ckpt_to_keep", None) if not remove_prev else 1
            self.critic_wg.save_checkpoint(cp, cr, self.global_steps, max_ckpt_to_keep=max_c)
        local_mkdir_safe(folder)
        torch.save(self.train_dataloader.state_dict(), os.path.join(folder, "data.pt"))
        latest = os.path.join(self.config.trainer.default_local_dir, "latest_checkpointed_iteration.txt")
        if hasattr(self.config.actor_rollout_ref.actor.checkpoint, "async_save") and self.config.actor_rollout_ref.actor.checkpoint.async_save:
            return
        with open(latest, "w") as f:
            f.write(str(self.global_steps))

    def _load_checkpoint(self):
        out = super()._load_checkpoint()
        if self.config.trainer.resume_mode != "disable" and self.config.trainer.default_hdfs_dir is None:
            checkpoint_folder = self.config.trainer.default_local_dir
            if not os.path.isabs(checkpoint_folder):
                checkpoint_folder = os.path.join(os.getcwd(), checkpoint_folder)
            from verl.utils.checkpoint.checkpoint_manager import find_latest_ckpt_path

            gsf = find_latest_ckpt_path(checkpoint_folder)
            if gsf:
                bpath = os.path.join(gsf, "actor_b")
                if os.path.isdir(bpath):
                    self.actor_rollout_wg_b.load_checkpoint(
                        bpath, del_local_after_load=self.config.trainer.del_local_ckpt_after_load
                    )
        return out

    def fit(self):
        from verl.experimental.dataset.sampler import AbstractCurriculumSampler
        from verl.utils.tracking import Tracking

        logger = Tracking(
            project_name=self.config.trainer.project_name,
            experiment_name=self.config.trainer.experiment_name,
            default_backend=self.config.trainer.logger,
            config=OmegaConf.to_container(self.config, resolve=True),
        )
        self.global_steps = 0
        self._load_checkpoint()
        self.checkpoint_manager_a.update_weights(self.global_steps)
        self.checkpoint_manager_b.update_weights(self.global_steps)

        current_epoch = self.global_steps // len(self.train_dataloader)
        if self.config.trainer.get("val_before_train", True):
            val_metrics = self._validate_dual_prefixed()
            assert val_metrics, f"{val_metrics=}"
            pprint(f"Initial validation metrics: {val_metrics}")
            logger.log(data=val_metrics, step=self.global_steps)
            if self.config.trainer.get("val_only", False):
                return

        if self.config.actor_rollout_ref.rollout.skip.get("enable", False):
            RolloutSkip(self.config, self.async_rollout_manager_a).wrap_generate_sequences()

        progress_bar = tqdm(total=self.total_training_steps, initial=self.global_steps, desc="Training Progress")
        self.global_steps += 1
        last_val_metrics = None
        self.max_steps_duration = 0
        prev_step_profile = False
        curr_step_profile = (
            self.global_steps in self.config.global_profiler.steps
            if self.config.global_profiler.steps is not None
            else False
        )
        next_step_profile = False
        start_b = bool(self.config.dual_agent.start_with_player_b)

        for epoch in range(current_epoch, self.config.trainer.total_epochs):
            for batch_dict in self.train_dataloader:
                if hasattr(self.actor_rollout_wg_a, "async_calls_finalize_fn_exec"):
                    self.actor_rollout_wg_a.async_calls_finalize_fn_exec(blocking=False)
                if hasattr(self.actor_rollout_wg_b, "async_calls_finalize_fn_exec"):
                    self.actor_rollout_wg_b.async_calls_finalize_fn_exec(blocking=False)
                metrics = {}
                timing_raw = {}
                train_b = start_b == (self.global_steps % 2 == 1)
                player = "B" if train_b else "A"
                metrics["dual_agent/train_player"] = float(1.0 if train_b else 0.0)
                metrics["dual_agent/active_letter"] = player

                with marked_timer("start_profile", timing_raw):
                    self._start_profiling(
                        not prev_step_profile and curr_step_profile
                        if self.config.global_profiler.profile_continuous_steps
                        else curr_step_profile
                    )

                is_last = self.global_steps >= self.total_training_steps
                with marked_timer("step", timing_raw):
                    with marked_timer("gen_dual", timing_raw, color="red"):
                        if train_b:
                            batch = self._rollout_training_step_b(batch_dict, curr_step_profile)
                            self._dual_active_player = "B"
                        else:
                            batch = self._rollout_training_step_a(batch_dict, curr_step_profile)
                            self._dual_active_player = "A"
                    self._ppo_post_rollout_updates(
                        batch,
                        metrics,
                        timing_raw,
                        curr_step_profile,
                        lambda: is_last,
                    )

                if self.config.trainer.test_freq > 0 and (
                    is_last or self.global_steps % self.config.trainer.test_freq == 0
                ):
                    with marked_timer("testing", timing_raw, color="green"):
                        val_metrics = self._validate_dual_prefixed()
                        if is_last:
                            last_val_metrics = val_metrics
                    metrics.update(val_metrics)

                with marked_timer("stop_profile", timing_raw):
                    next_step_profile = (
                        self.global_steps + 1 in self.config.global_profiler.steps
                        if self.config.global_profiler.steps is not None
                        else False
                    )
                    self._stop_profiling(
                        curr_step_profile and not next_step_profile
                        if self.config.global_profiler.profile_continuous_steps
                        else curr_step_profile
                    )
                    prev_step_profile = curr_step_profile
                    curr_step_profile = next_step_profile

                steps_duration = timing_raw["step"]
                self.max_steps_duration = max(self.max_steps_duration, steps_duration)
                metrics.update({"training/global_step": self.global_steps, "training/epoch": epoch})
                pref = f"dual_agent/{player}/"
                dm = compute_data_metrics(batch=batch, use_critic=self.use_critic)
                for k, v in dm.items():
                    metrics[pref + k.replace("/", "_")] = v
                metrics.update(compute_timing_metrics(batch=batch, timing_raw=timing_raw))
                n_gpus = self.resource_pool_manager.get_n_gpus()
                metrics.update(compute_throughout_metrics(batch=batch, timing_raw=timing_raw, n_gpus=n_gpus))
                metrics.update(
                    compute_variance_proxy_metrics(batch=batch, gradient_norm=metrics.get("actor/grad_norm", None))
                )
                if isinstance(self.train_dataloader.sampler, AbstractCurriculumSampler):
                    self.train_dataloader.sampler.update(batch=batch)
                logger.log(data=metrics, step=self.global_steps)
                progress_bar.update(1)
                self.global_steps += 1
                if is_last:
                    if hasattr(self.actor_rollout_wg_a, "async_calls_finalize_fn_exec"):
                        self.actor_rollout_wg_a.async_calls_finalize_fn_exec(blocking=True)
                    if hasattr(self.actor_rollout_wg_b, "async_calls_finalize_fn_exec"):
                        self.actor_rollout_wg_b.async_calls_finalize_fn_exec(blocking=True)
                    pprint(f"Final validation metrics: {last_val_metrics}")
                    progress_bar.close()
                    return
                if hasattr(self.train_dataset, "on_batch_end"):
                    self.train_dataset.on_batch_end(batch=batch)

    def _validate_dual_prefixed(self) -> dict:
        """验证集跑两次并加前缀，区分 A/B（当前共用同一 ``_validate`` 管线）。"""
        m_a = self._validate_with_player("A")
        m_b = self._validate_with_player("B")
        out = {}
        for k, v in (m_a or {}).items():
            out[f"val_actor_a/{k}"] = v
        for k, v in (m_b or {}).items():
            out[f"val_actor_b/{k}"] = v
        return out

    def _validate_with_player(self, player: str) -> dict:
        saved_wg = self.actor_rollout_wg
        saved_async = self.async_rollout_manager
        saved_ckpt = self.checkpoint_manager
        self._swap_actor_training_context(player)
        try:
            with open_dict(self.config):
                if player == "B":
                    bak = self.config.actor_rollout_ref
                    self.config.actor_rollout_ref = self.config.actor_rollout_ref_b
                    try:
                        return self._validate()
                    finally:
                        self.config.actor_rollout_ref = bak
                return self._validate()
        finally:
            self.actor_rollout_wg = saved_wg
            self.async_rollout_manager = saved_async
            self.checkpoint_manager = saved_ckpt