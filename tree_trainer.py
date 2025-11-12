"""
TreeAgentTrainer: 自定义 Trainer 用于树状 rollout 训练

核心功能:
1. 继承 AgentLightningTrainer 并覆盖 _train_step()
2. 在 compute_advantage() 之后执行剪枝
3. 实现树内剪枝逻辑: 移除低质量分支

设计思路:
- GRPO 的 compute_advantage() 依赖完整的 rollout 数据
- 必须在 advantage 计算完成后再剪枝
- 剪枝策略: 根据 advantage 或 reward 过滤样本
"""

from typing import Dict
import torch
import random
from copy import deepcopy

from verl import DataProto
from verl.protocol import pad_dataproto_to_divisor, unpad_dataproto
from verl.trainer.ppo.core_algos import agg_loss
from verl.trainer.ppo.metric_utils import (
    compute_data_metrics,
    compute_throughout_metrics,
    compute_timing_metrics,
)
from verl.trainer.ppo.ray_trainer import (
    AdvantageEstimator,
    apply_kl_penalty,
    compute_advantage,
    compute_response_mask,
)
from verl.utils.metric import reduce_metrics

from agentlightning.verl.trainer import AgentLightningTrainer

__all__ = [
    "TreeAgentTrainer",
]


class TreeAgentTrainer(AgentLightningTrainer):
    """
    自定义 Trainer，支持树状 rollout 的训练和剪枝

    与 AgentLightningTrainer 的区别:
    1. 在 compute_advantage() 之后执行树内剪枝
    2. 支持配置剪枝阈值和策略
    """

    def __init__(
        self,
        prune_enabled: bool = True,
        min_advantage_threshold: float = -1.0,
        min_branches_to_keep: int = 1,
        prune_by: str = "advantage",  # "advantage" 或 "reward"
        **kwargs
    ):
        """
        初始化 TreeAgentTrainer

        Args:
            prune_enabled: 是否启用剪枝
            min_advantage_threshold: 剪枝阈值，低于此 advantage 的样本会被移除
            min_branches_to_keep: 即使低于阈值，也保留的最小样本数
            prune_by: 剪枝依据 ("advantage" 或 "reward")
            **kwargs: 传递给 AgentLightningTrainer 的其他参数
        """
        super().__init__(**kwargs)
        self.prune_enabled = prune_enabled
        self.min_advantage_threshold = min_advantage_threshold
        self.min_branches_to_keep = min_branches_to_keep
        self.prune_by = prune_by

    def _prune_low_quality_samples(self, batch: DataProto, metrics: Dict) -> DataProto:
        """
        剪枝低质量样本

        策略:
        1. 根据 advantage 或 reward 排序
        2. 移除低于阈值的样本
        3. 确保至少保留 min_branches_to_keep 个样本

        Args:
            batch: 包含 advantages 的数据批次
            metrics: 用于记录剪枝统计信息的字典

        Returns:
            剪枝后的 batch
        """
        if not self.prune_enabled:
            return batch

        # 1. 提取剪枝依据
        if self.prune_by == "advantage":
            # 使用 advantages (已经计算好)
            if "advantages" not in batch.batch:
                # print("⚠️  Warning: advantages not found in batch, skipping pruning")
                return batch
            quality_scores = batch.batch["advantages"]
        elif self.prune_by == "reward":
            # 使用 token_level_rewards 的总和
            if "token_level_rewards" not in batch.batch:
                # print("⚠️  Warning: token_level_rewards not found in batch, skipping pruning")
                return batch
            quality_scores = batch.batch["token_level_rewards"].sum(dim=-1)
        else:
            raise ValueError(f"Invalid prune_by: {self.prune_by}")

        # 2. 计算质量分数 (如果是多维的，取平均)
        if quality_scores.dim() > 1:
            # 对于序列级别的 advantage/reward，取平均或总和
            quality_scores = quality_scores.mean(dim=-1)

        # 3. 根据质量分数排序
        sorted_indices = torch.argsort(quality_scores, descending=True)

        # 4. 过滤低于阈值的样本
        good_indices = []
        for idx in sorted_indices.tolist():
            if quality_scores[idx] >= self.min_advantage_threshold:
                good_indices.append(idx)

        # 5. 确保至少保留 min_branches_to_keep 个样本
        if len(good_indices) < self.min_branches_to_keep:
            good_indices = sorted_indices[:self.min_branches_to_keep].tolist()

        num_pruned = len(quality_scores) - len(good_indices)

        # 6. 记录剪枝统计
        if num_pruned > 0:
            metrics["tree_pruning/n_samples_pruned"] = num_pruned
            metrics["tree_pruning/n_samples_kept"] = len(good_indices)
            metrics["tree_pruning/prune_ratio"] = num_pruned / len(quality_scores)

            kept_scores = quality_scores[good_indices]
            metrics["tree_pruning/kept_quality_mean"] = kept_scores.mean().item()
            metrics["tree_pruning/kept_quality_min"] = kept_scores.min().item()
            metrics["tree_pruning/kept_quality_max"] = kept_scores.max().item()

            # print(f"🌳 Tree Pruning: removed {num_pruned}/{len(quality_scores)} samples")
            # print(f"   Kept samples with {self.prune_by} >= {self.min_advantage_threshold}")
            # print(f"   Quality range: [{metrics['tree_pruning/kept_quality_min']:.3f}, "
            #       f"{metrics['tree_pruning/kept_quality_max']:.3f}]")

        # 7. 返回剪枝后的 batch
        keep_indices = torch.tensor(good_indices, dtype=torch.long)
        return batch[keep_indices]

    def _train_step(self, batch_dict: dict) -> dict:
        """
        覆盖父类的 _train_step()，在 compute_advantage() 之后执行剪枝

        流程:
        1. 生成 rollouts (调用 agent)
        2. 计算 old_log_prob, ref_log_prob, values
        3. 计算 advantages ⬅️ GRPO 需要完整数据
        4. **树内剪枝** ⬅️ 新增步骤
        5. 剪枝过长样本和 mini-batch 对齐
        6. 更新 actor 和 critic
        """
        from contextlib import contextmanager
        from codetiming import Timer

        @contextmanager
        def _timer(name: str, timing_raw: Dict[str, float]):
            with Timer(name=name, logger=None) as timer:
                yield
            if name not in timing_raw:
                timing_raw[name] = 0
            timing_raw[name] += timer.last

        batch: DataProto = DataProto.from_single_dict(batch_dict)
        metrics = {}
        timing_raw = {}

        with _timer("step", timing_raw):

            # When agent mode is enabled, we read the batch as it is.
            gen_batch = batch

            # generate a batch
            with _timer("gen", timing_raw):
                self.async_rollout_manager.wake_up()
                self.agent_mode_daemon.set_up_data_and_server(
                    gen_batch.non_tensor_batch, self.async_rollout_manager.server_addresses
                )
                self.agent_mode_daemon.run_until_all_finished()
                batch, agent_metrics = self.agent_mode_daemon.get_train_data_batch(
                    max_prompt_length=self.config.data.max_prompt_length,
                    max_response_length=self.config.data.max_response_length,
                    device=gen_batch.batch["fake_ids"].device,
                )
                metrics.update(agent_metrics)
                self.agent_mode_daemon.clear_data_and_server()
                self.async_rollout_manager.sleep()

            if self.config.algorithm.adv_estimator == AdvantageEstimator.REMAX:
                with _timer("gen_max", timing_raw):
                    gen_baseline_batch = deepcopy(gen_batch)
                    gen_baseline_batch.meta_info["do_sample"] = False
                    gen_baseline_output = self.async_rollout_manager.generate_sequences(gen_baseline_batch)

                    batch = batch.union(gen_baseline_output)
                    reward_baseline_tensor = self.reward_fn(batch)
                    reward_baseline_tensor = reward_baseline_tensor.sum(dim=-1)

                    batch.pop(batch_keys=list(gen_baseline_output.batch.keys()))

                    batch.batch["reward_baselines"] = reward_baseline_tensor

                    del gen_baseline_batch, gen_baseline_output

            # uid is used for algorithm like GRPO, should be aligned to data id
            batch.non_tensor_batch["uid"] = batch.non_tensor_batch["data_id_list"]

            batch.batch["response_mask"] = compute_response_mask(batch)

            # compute global_valid tokens
            batch.meta_info["global_token_num"] = torch.sum(batch.batch["attention_mask"], dim=-1).tolist()

            with _timer("reward", timing_raw):
                # compute reward model score
                if self.use_rm:
                    reward_tensor = self.rm_wg.compute_rm_score(batch)
                    batch = batch.union(reward_tensor)

                reward_extra_infos_dict = {}

            # for agent mode, pad the lengths to calculate old log prob, ref, and values
            batch, pad_size = pad_dataproto_to_divisor(batch, self.actor_rollout_wg.world_size)

            # recompute old_log_probs
            with _timer("old_log_prob", timing_raw):
                old_log_prob = self.actor_rollout_wg.compute_log_prob(batch)
                entropys = old_log_prob.batch["entropys"]
                response_masks = batch.batch["response_mask"]
                loss_agg_mode = self.config.actor_rollout_ref.actor.loss_agg_mode
                entropy_loss = agg_loss(loss_mat=entropys, loss_mask=response_masks, loss_agg_mode=loss_agg_mode)
                old_log_prob_metrics = {"actor/entropy_loss": entropy_loss.detach().item()}
                metrics.update(old_log_prob_metrics)
                old_log_prob.batch.pop("entropys")
                batch = batch.union(old_log_prob)

            if self.use_reference_policy:
                # compute reference log_prob
                with _timer("ref", timing_raw):
                    ref_log_prob = self.ref_policy_wg.compute_ref_log_prob(batch)
                    batch = batch.union(ref_log_prob)

            # compute values
            if self.use_critic:
                with _timer("values", timing_raw):
                    values = self.critic_wg.compute_values(batch)
                    batch = batch.union(values)

            # for agent mode, unpad to calculate adv
            # it is important, as adv should be based on the raw traces
            batch = unpad_dataproto(batch, pad_size=pad_size)

            # ========================================
            # Compute Advantage (GRPO needs complete data)
            # ========================================
            with _timer("adv", timing_raw):
                # if agent_mode is enabled, there is already token_level_scores
                # token_level_scores is not needed to compute here

                # compute rewards. apply_kl_penalty if available
                if self.config.algorithm.use_kl_in_reward:
                    batch, kl_metrics = apply_kl_penalty(
                        batch, kl_ctrl=self.kl_ctrl_in_reward, kl_penalty=self.config.algorithm.kl_penalty
                    )
                    metrics.update(kl_metrics)
                else:
                    batch.batch["token_level_rewards"] = batch.batch["token_level_scores"]

                # compute advantages, executed on the driver process

                norm_adv_by_std_in_grpo = self.config.algorithm.get(
                    "norm_adv_by_std_in_grpo", True
                )  # GRPO adv normalization factor

                batch = compute_advantage(
                    batch,
                    adv_estimator=self.config.algorithm.adv_estimator,
                    gamma=self.config.algorithm.gamma,
                    lam=self.config.algorithm.lam,
                    num_repeat=self.config.actor_rollout_ref.rollout.n,
                    norm_adv_by_std_in_grpo=norm_adv_by_std_in_grpo,
                    config=self.config.algorithm,
                )

            # ========================================
            # Tree Pruning (NEW: after advantage calculation)
            # ========================================
            with _timer("tree_prune", timing_raw):
                batch = self._prune_low_quality_samples(batch, metrics)

            # ========================================
            # Standard Pruning (long prompts + mini-batch alignment)
            # ========================================
            # after advantages are assinged, we begin to drop (1) long prompt (2) floor to ppo minisize
            keep_indices = (~batch.batch["is_drop_mask"]).nonzero(as_tuple=True)[0]
            metrics["training/n_triplets_prompt_too_long"] = (
                batch.batch["is_drop_mask"].shape[0] - keep_indices.shape[0]
            )
            batch = batch[keep_indices]
            # next, round to minibatch size
            mini_batch_size = self.config.actor_rollout_ref.actor.ppo_mini_batch_size
            n_transition = len(batch)
            random_indices = list(range(n_transition))
            random.shuffle(random_indices)
            batch.reorder(torch.tensor(random_indices).type(torch.int32))
            n_remained_transition = n_transition // mini_batch_size * mini_batch_size
            batch = batch[list(range(n_remained_transition))]
            metrics["training/n_triplets_dropped_remainder"] = n_transition - n_remained_transition

            # Agent mode note: Change the order of balance batch;
            #     1. first calculate advantage
            #     2. then drop the samples (too long prompt & floor to ppo minisize)
            #     3. balance
            # balance the number of valid tokens on each dp rank.
            # Note that this breaks the order of data inside the batch.
            # Please take care when you implement group based adv computation such as GRPO and rloo
            if self.config.trainer.balance_batch:
                self._balance_batch(batch, metrics=metrics)

            # update critic
            if self.use_critic:
                with _timer("update_critic", timing_raw):
                    critic_output = self.critic_wg.update_critic(batch)
                critic_output_metrics = reduce_metrics(critic_output.meta_info["metrics"])
                metrics.update(critic_output_metrics)

            # for agent mode, pad the lengths to calculate new log prob and do update
            batch, pad_size = pad_dataproto_to_divisor(batch, self.actor_rollout_wg.world_size)

            # update actor
            with _timer("update_actor", timing_raw):
                actor_output = self.actor_rollout_wg.update_actor(batch)

            # for agent mode, unpad
            batch = unpad_dataproto(batch, pad_size=pad_size)
            actor_output = unpad_dataproto(actor_output, pad_size=pad_size)

            # metrics computation
            with _timer("metrics", timing_raw):
                actor_output_metrics = reduce_metrics(actor_output.meta_info["metrics"])
                metrics.update(actor_output_metrics)

                batch = batch.union(actor_output)

                data_metrics = compute_data_metrics(
                    batch,
                    reward_extra_infos_dict,
                    kl_ctrl=self.kl_ctrl_in_reward,
                    adv_estimator=self.config.algorithm.adv_estimator,
                )
                metrics.update(data_metrics)

            # update the kl coeff if enabled
            if self.config.algorithm.use_kl_in_reward:
                self.kl_ctrl_in_reward.update(metrics["data/kl"], n_steps=batch.batch["input_ids"].shape[0])

        # record throughput metrics
        with _timer("throughput", timing_raw):
            # add timing metrics
            metrics.update(compute_timing_metrics(timing_raw))

            throughout_metrics = compute_throughout_metrics(
                metrics=metrics,
                batch=batch,
                gen_batch=gen_batch,
                avg_throughout=self.avg_throughout,
                gen_throughput=self.gen_throughput,
            )
            metrics.update(throughout_metrics)

        return metrics
