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
        prune_by: str = "advantage",  # "advantage" 或 "reward"
        **kwargs
    ):
        """
        初始化 TreeAgentTrainer

        Args:
            prune_enabled: 是否启用剪枝
            prune_by: 剪枝依据 ("advantage" 或 "reward")
            **kwargs: 传递给 AgentLightningTrainer 的其他参数
        """
        super().__init__(**kwargs)
        self.prune_enabled = prune_enabled
        self.prune_by = prune_by

    def _compute_tree_advantage(
        self,
        data: DataProto,
        epsilon: float = 1e-6,
        norm_adv_by_std_in_grpo: bool = True,
    ) -> DataProto:
        """
        树状 GRPO advantage 计算

        与标准 GRPO 的区别:
        - mean/std 基于叶子节点的 reward 计算（每条轨迹最后一个 node）
        - 每个 node 的 advantage 用它自己的 reward（树内回传后）计算

        这样做的好处:
        - 每个 node 得到独立的 advantage，而不是整条轨迹共享同一个值
        - 更精确的 credit assignment

        Args:
            data: 包含 token_level_rewards 和 node rewards 的数据
            epsilon: 数值稳定性
            norm_adv_by_std_in_grpo: 是否用 std 归一化

        Returns:
            更新后的 batch，包含 advantages 和 returns
        """
        from collections import defaultdict

        # 1. 获取必要数据
        uids = data.non_tensor_batch.get("uid", None)
        trajectory_ids = data.non_tensor_batch.get("trajectory_id", None)
        is_final_flags = data.non_tensor_batch.get("is_final", None)
        node_rewards = data.non_tensor_batch.get("reward", None)
        response_mask = data.batch.get("response_mask", None)

        if response_mask is None:
            response_mask = compute_response_mask(data)
            data.batch["response_mask"] = response_mask
        # 如果缺少树结构信息，fallback 到标准 GRPO
        if uids is None or trajectory_ids is None or is_final_flags is None or node_rewards is None:
            # Fallback: 使用标准 GRPO
            # RAISE
            raise NotImplementedError("Fallback to standard GRPO is not implemented yet.")

        bsz = len(uids)
        device = response_mask.device

        # 2. 按 uid 分组，收集叶子节点的 reward
        with torch.no_grad():
            # uid -> list of (trajectory_id, leaf_reward)
            uid_to_leaf_rewards = defaultdict(list)

            # 找到每条轨迹的叶子节点
            # 按 (uid, trajectory_id) 分组，取最后一个（或 is_final=True 的）
            trajectory_groups = defaultdict(list)
            for idx in range(bsz):
                key = (uids[idx], trajectory_ids[idx])
                trajectory_groups[key].append(idx)

            # 对每条轨迹，找到叶子节点的 reward
            for (uid, traj_id), indices in trajectory_groups.items():
                # 找到叶子节点（is_final=True 或最后一个）
                leaf_idx = None
                for idx in indices:
                    if is_final_flags[idx]:
                        leaf_idx = idx
                        break
                if leaf_idx is None:
                    # 如果没有标记 is_final，取最后一个
                    leaf_idx = indices[-1]

                leaf_reward = node_rewards[leaf_idx]
                uid_to_leaf_rewards[uid].append(leaf_reward)

            # 3. 计算每个 uid 的 mean 和 std
            uid_to_mean = {}
            uid_to_std = {}

            for uid, rewards in uid_to_leaf_rewards.items():
                if len(rewards) == 1:
                    # 单条轨迹，不归一化
                    uid_to_mean[uid] = 0.0
                    uid_to_std[uid] = 1.0
                else:
                    rewards_tensor = torch.tensor(rewards, dtype=torch.float32)
                    uid_to_mean[uid] = rewards_tensor.mean().item()
                    uid_to_std[uid] = rewards_tensor.std().item()

            # 4. 对每个 node，计算 advantage
            # advantage = (node_reward - group_mean) / (group_std + epsilon)
            node_advantages = torch.zeros(bsz, dtype=torch.float32, device=device)

            for idx in range(bsz):
                uid = uids[idx]
                node_reward = node_rewards[idx]
                group_mean = uid_to_mean[uid]
                group_std = uid_to_std[uid]

                if norm_adv_by_std_in_grpo:
                    node_advantages[idx] = (node_reward - group_mean) / (group_std + epsilon)
                else:
                    node_advantages[idx] = node_reward - group_mean

            # 5. 将 advantage 广播到 token 级别
            # shape: (bsz,) -> (bsz, response_length)
            token_level_advantages = node_advantages.unsqueeze(-1) * response_mask

        # 6. 更新 batch
        data.batch["advantages"] = token_level_advantages
        data.batch["returns"] = token_level_advantages  # GRPO 中 returns = advantages

        return data

    def _prune_low_quality_samples(self, batch: DataProto, metrics: Dict) -> DataProto:
        """
        剪枝低质量样本（读取 tree_lit_agent 标记的 should_prune）

        策略:
        路径级剪枝 - 对每个序列，遇到第一个 should_prune=True 的节点，
        保留该节点，但丢弃其之后的所有节点

        Args:
            batch: 包含 advantages 的数据批次
            metrics: 用于记录剪枝统计信息的字典

        Returns:
            剪枝后的 batch
        """
        if not self.prune_enabled:
            return batch

        # 1. 读取 should_prune 标记（由 tree_agent.py 设置）
        should_prune_flags = batch.non_tensor_batch.get("should_prune", None)

        if should_prune_flags is None:
            return batch

        # 2. 路径级剪枝：遇到第一个 True，保留该节点，丢弃之后的
        # 注意: batch 中的样本是按照 rollout 生成顺序排列的
        # 每个完整的 rollout 路径是连续的样本序列

        # 获取 trace_id (rollout_id) 和 trajectory_id 来分组路径
        # 一条完整路径由 (trace_id, trajectory_id) 唯一标识
        trace_ids = batch.non_tensor_batch.get("trace_id", None)
        trajectory_ids = batch.non_tensor_batch.get("trajectory_id", None)

        good_indices = []

        if trace_ids is not None and trajectory_ids is not None:
            # 按 (trace_id, trajectory_id) 分组处理每条路径
            from collections import defaultdict
            path_groups = defaultdict(list)

            for idx, (trace_id, seq_id) in enumerate(zip(trace_ids, trajectory_ids)):
                path_groups[(trace_id, seq_id)].append(idx)

            # 对每条路径进行剪枝
            for path_key, indices in path_groups.items():
                # 按索引顺序处理（保证时间顺序）
                indices = sorted(indices)

                for idx in indices:
                    good_indices.append(idx)
                    # 遇到第一个 should_prune=True，保留它但丢弃后续
                    if should_prune_flags[idx]:
                        break
        else:
            # 如果没有 trace_id 或 trajectory_id 信息，fallback 到简单过滤
            good_indices = [idx for idx, flag in enumerate(should_prune_flags) if not flag]

        # 3. 如果没有样本被剪枝，直接返回
        if len(good_indices) == len(should_prune_flags):
            return batch

        num_pruned = len(should_prune_flags) - len(good_indices)

        # 4. 记录剪枝统计
        if num_pruned > 0:
            metrics["tree_pruning/n_samples_pruned"] = num_pruned
            metrics["tree_pruning/n_samples_kept"] = len(good_indices)
            metrics["tree_pruning/prune_ratio"] = num_pruned / len(should_prune_flags)

            # 如果有 quality_scores，记录统计信息
            if self.prune_by == "advantage" and "advantages" in batch.batch:
                quality_scores = batch.batch["advantages"]
                if quality_scores.dim() > 1:
                    quality_scores = quality_scores.mean(dim=-1)
                kept_scores = quality_scores[good_indices]
                metrics["tree_pruning/kept_quality_mean"] = kept_scores.mean().item()
                metrics["tree_pruning/kept_quality_min"] = kept_scores.min().item()
                metrics["tree_pruning/kept_quality_max"] = kept_scores.max().item()

        # 5. 返回剪枝后的 batch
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
            # Compute Advantage (Tree-based GRPO)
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

                # compute advantages using tree-based method
                # 使用树状 GRPO: mean/std 基于叶子 reward，每个 node 用自己的 reward 计算 advantage
                norm_adv_by_std_in_grpo = self.config.algorithm.get(
                    "norm_adv_by_std_in_grpo", True
                )  # GRPO adv normalization factor

                batch = self._compute_tree_advantage(
                    batch,
                    epsilon=1e-6,
                    norm_adv_by_std_in_grpo=norm_adv_by_std_in_grpo,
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
