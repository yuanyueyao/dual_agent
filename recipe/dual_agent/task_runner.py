# Copyright 2024 the verl recipe authors
#
# SPDX-License-Identifier: Apache-2.0
"""
双智能体 Recipe 的 ``TaskRunner``：扩展资源池、注册 ``ActorRolloutB``；按配置选择 Trainer 类。
"""

from __future__ import annotations

import os
import socket

import ray
from omegaconf import OmegaConf

from verl.trainer.distillation import is_distillation_enabled
from verl.trainer.main_ppo import TaskRunner
from verl.trainer.ppo.utils import need_critic, need_reference_policy
from verl.utils.config import validate_config

from recipe.dual_agent.config_prepare import prepare_dual_agent_config
from recipe.dual_agent.roles import DualAgentRole


def _dual_agent_enabled(config) -> bool:
    return bool(OmegaConf.select(config, "dual_agent.enabled", default=False))


class DualAgentTaskRunner(TaskRunner):
    """在官方 TaskRunner 上增加 ``actor_b_pool`` 与第二套 ActorRollout Worker 登记。"""

    def add_actor_rollout_worker_b(self, config):
        """登记智能体 B 的 Workers（与 A 同类 ``ray.remote`` 封装，映射到 ``actor_b_pool``）。"""
        if not _dual_agent_enabled(config):
            return
        use_legacy = config.trainer.get("use_legacy_worker_impl", "auto")
        if use_legacy == "disable":
            from verl.workers.engine_workers import ActorRolloutRefWorker

            worker_cls = ActorRolloutRefWorker
        elif config.actor_rollout_ref.actor.strategy in {"fsdp", "fsdp2"}:
            from verl.workers.fsdp_workers import AsyncActorRolloutRefWorker

            worker_cls = AsyncActorRolloutRefWorker
        elif config.actor_rollout_ref.actor.strategy == "megatron":
            from verl.workers.megatron_workers import AsyncActorRolloutRefWorker

            worker_cls = AsyncActorRolloutRefWorker
        elif config.actor_rollout_ref.actor.strategy in {"veomni", "torchtitan"}:
            raise NotImplementedError(
                f"{config.actor_rollout_ref.actor.strategy} does not support dual_agent actor_b worker registration here"
            )
        else:
            raise NotImplementedError
        self.role_worker_mapping[DualAgentRole.ActorRolloutB] = ray.remote(worker_cls)
        self.mapping[DualAgentRole.ActorRolloutB] = "actor_b_pool"

    def init_resource_pool_mgr(self, config):
        """在 ``global_pool`` / ``reward_pool`` / ``teacher_pool`` 之外可选增加 ``actor_b_pool``。"""
        from verl.trainer.ppo.ray_trainer import ResourcePoolManager

        global_pool_id = "global_pool"
        resource_pool_spec = {
            global_pool_id: [config.trainer.n_gpus_per_node] * config.trainer.nnodes,
        }

        if config.reward.reward_model.enable_resource_pool:
            if config.reward.reward_model.n_gpus_per_node <= 0:
                raise ValueError("config.reward.reward_model.n_gpus_per_node must be greater than 0")
            if config.reward.reward_model.nnodes <= 0:
                raise ValueError("config.reward.reward_model.nnodes must be greater than 0")
            reward_pool = [config.reward.reward_model.n_gpus_per_node] * config.reward.reward_model.nnodes
            resource_pool_spec["reward_pool"] = reward_pool
        else:
            config.reward.reward_model.nnodes = config.trainer.nnodes
            config.reward.reward_model.n_gpus_per_node = config.trainer.n_gpus_per_node

        distillation_config = config.get("distillation")
        if is_distillation_enabled(distillation_config):
            if distillation_config.teacher_model.enable_resource_pool:
                if distillation_config.teacher_model.n_gpus_per_node <= 0:
                    raise ValueError("config.distillation.teacher_model.n_gpus_per_node must be greater than 0")
                if distillation_config.teacher_model.nnodes <= 0:
                    raise ValueError("config.distillation.teacher_model.nnodes must be greater than 0")
                teacher_pool = [
                    distillation_config.teacher_model.n_gpus_per_node
                ] * distillation_config.teacher_model.nnodes
                resource_pool_spec["teacher_pool"] = teacher_pool
            else:
                distillation_config.teacher_model.nnodes = config.trainer.nnodes
                distillation_config.teacher_model.n_gpus_per_node = config.trainer.n_gpus_per_node

        if _dual_agent_enabled(config):
            ng = int(config.dual_agent.actor_b_n_gpus_per_node)
            nn = int(config.dual_agent.actor_b_nnodes)
            if ng <= 0:
                raise ValueError("config.dual_agent.actor_b_n_gpus_per_node must be greater than 0")
            if nn <= 0:
                raise ValueError("config.dual_agent.actor_b_nnodes must be greater than 0")
            resource_pool_spec["actor_b_pool"] = [ng] * nn

        return ResourcePoolManager(resource_pool_spec=resource_pool_spec, mapping=self.mapping)

    def run(self, config) -> None:
        from pprint import pprint

        from verl.utils.fs import copy_to_local

        from verl.trainer.main_ppo import create_rl_dataset, create_rl_sampler

        prepare_dual_agent_config(config)

        from recipe.dual_agent.dual_grpo_trainer import DualAgentGRPORayPPOTrainer
        from recipe.dual_agent.dual_trainer import MinimalDualAgentRayPPOTrainer

        TrainerCls = DualAgentGRPORayPPOTrainer if _dual_agent_enabled(config) else MinimalDualAgentRayPPOTrainer

        print(f"TaskRunner hostname: {socket.gethostname()}, PID: {os.getpid()}")
        pprint(OmegaConf.to_container(config, resolve=True))
        OmegaConf.resolve(config)

        actor_rollout_cls, ray_worker_group_cls = self.add_actor_rollout_worker(config)
        self.add_actor_rollout_worker_b(config)
        self.add_critic_worker(config)
        self.add_reward_model_resource_pool(config)
        self.add_teacher_model_resource_pool(config)
        self.add_ref_policy_worker(config, actor_rollout_cls)

        validate_config(
            config=config,
            use_reference_policy=need_reference_policy(config),
            use_critic=need_critic(config),
        )

        local_path = copy_to_local(
            config.actor_rollout_ref.model.path, use_shm=config.actor_rollout_ref.model.get("use_shm", False)
        )
        from verl.utils import hf_processor, hf_tokenizer

        trust_remote_code = config.data.get("trust_remote_code", False)
        tokenizer = hf_tokenizer(local_path, trust_remote_code=trust_remote_code)
        processor = hf_processor(local_path, trust_remote_code=trust_remote_code, use_fast=True)

        resource_pool_manager = self.init_resource_pool_mgr(config)

        from verl.utils.dataset.rl_dataset import collate_fn

        train_dataset = create_rl_dataset(
            config.data.train_files,
            config.data,
            tokenizer,
            processor,
            is_train=True,
            max_samples=config.data.get("train_max_samples", -1),
        )
        val_dataset = create_rl_dataset(
            config.data.val_files,
            config.data,
            tokenizer,
            processor,
            is_train=False,
            max_samples=config.data.get("val_max_samples", -1),
        )
        train_sampler = create_rl_sampler(config.data, train_dataset)

        trainer = TrainerCls(
            config=config,
            tokenizer=tokenizer,
            processor=processor,
            role_worker_mapping=self.role_worker_mapping,
            resource_pool_manager=resource_pool_manager,
            ray_worker_group_cls=ray_worker_group_cls,
            train_dataset=train_dataset,
            val_dataset=val_dataset,
            collate_fn=collate_fn,
            train_sampler=train_sampler,
        )
        trainer.init_workers()
        trainer.fit()
