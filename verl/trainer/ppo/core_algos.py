# Copyright 2024 Bytedance Ltd. and/or its affiliates
# Copyright 2022 The HuggingFace Team. All rights reserved.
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
Core functions to implement PPO algorithms.
The function implemented in this file should be used by trainer with different distributed strategies to
implement PPO
"""

import numpy as np
import torch
from collections import defaultdict

import verl.utils.torch_functional as verl_F


class AdaptiveKLController:
    """
    Adaptive KL controller described in the paper:
    https://arxiv.org/pdf/1909.08593.pdf
    """

    def __init__(self, init_kl_coef, target_kl, horizon):
        self.value = init_kl_coef
        self.target = target_kl
        self.horizon = horizon

    def update(self, current_kl, n_steps):
        target = self.target
        proportional_error = np.clip(current_kl / target - 1, -0.2, 0.2)
        mult = 1 + proportional_error * n_steps / self.horizon
        self.value *= mult


class FixedKLController:
    """Fixed KL controller."""

    def __init__(self, kl_coef):
        self.value = kl_coef

    def update(self, current_kl, n_steps):
        pass


def get_kl_controller(config): # seems never used?
    if config.critic.kl_ctrl.type == 'fixed':
        kl_ctrl = FixedKLController(kl_coef=config.critic.kl_ctrl.kl_coef)
    elif config.critic.kl_ctrl.type == 'adaptive':
        assert config.kl_ctrl.horizon > 0, f'horizon must be larger than 0. Got {config.critic.kl_ctrl.horizon}'
        kl_ctrl = AdaptiveKLController(init_kl_coef=config.critic.kl_ctrl.kl_coef,
                                       target_kl=config.critic.kl_ctrl.target_kl,
                                       horizon=config.critic.kl_ctrl.horizon)
    else:
        raise ValueError('Unknown kl_ctrl type')

    return kl_ctrl


def compute_gae_advantage_return(token_level_rewards: torch.Tensor, values: torch.Tensor, eos_mask: torch.Tensor,
                                 gamma: torch.Tensor, lam: torch.Tensor):
    """Adapted from https://github.com/huggingface/trl/blob/main/trl/trainer/ppo_trainer.py

    Args:
        token_level_rewards: `(torch.Tensor)`
            shape: (bs, response_length)
        values: `(torch.Tensor)`
            shape: (bs, response_length)
        eos_mask: `(torch.Tensor)`
            shape: (bs, response_length). [EOS] mask. The token after [EOS] have mask zero.
        gamma: `(float)`
            discounted factor used in RL
        lam: `(float)`
            lambda value when computing Generalized Advantage Estimation (https://arxiv.org/abs/1506.02438)

    Returns:
        advantages: `(torch.Tensor)`
            shape: (bs, response_length)
        Returns: `(torch.Tensor)`
            shape: (bs, response_length)

    """
    with torch.no_grad():
        lastgaelam = 0
        advantages_reversed = []
        gen_len = token_level_rewards.shape[-1]

        for t in reversed(range(gen_len)):
            nextvalues = values[:, t + 1] if t < gen_len - 1 else 0.0
            delta = token_level_rewards[:, t] + gamma * nextvalues - values[:, t]
            lastgaelam = delta + gamma * lam * lastgaelam
            advantages_reversed.append(lastgaelam)
        advantages = torch.stack(advantages_reversed[::-1], dim=1)

        returns = advantages + values
        advantages = verl_F.masked_whiten(advantages, eos_mask)
    return advantages, returns


# NOTE(sgm): this implementation only consider outcome supervision, where the reward is a scalar.
def compute_grpo_outcome_advantage(token_level_rewards: torch.Tensor,
                                   eos_mask: torch.Tensor,
                                   index: torch.Tensor,
                                   epsilon: float = 1e-6):
    """
    Compute advantage for GRPO, operating only on Outcome reward 
    (with only one scalar reward for each response).
    Args:
        token_level_rewards: `(torch.Tensor)`
            shape: (bs, response_length)
        eos_mask: `(torch.Tensor)`
            shape: (bs, response_length)
    
    Returns:
        advantages: `(torch.Tensor)`
            shape: (bs, response_length)
        Returns: `(torch.Tensor)`
            shape: (bs, response_length)
    """
    response_length = token_level_rewards.shape[-1]
    non_zero_mask = (token_level_rewards != 0)
    scores = (token_level_rewards * non_zero_mask).sum(dim=-1)

    id2score = defaultdict(list)
    id2mean = {}
    id2std = {}

    with torch.no_grad():
        bsz = scores.shape[0]
        for i in range(bsz):
            id2score[index[i]].append(scores[i])
        for idx in id2score:
            if len(id2score[idx]) == 1:
                id2mean[idx] = torch.tensor(0.0)
                id2std[idx] = torch.tensor(1.0)
            elif len(id2score[idx]) > 1:
                id2mean[idx] = torch.mean(torch.tensor(id2score[idx]))
                id2std[idx] = torch.std(torch.tensor([id2score[idx]]))
            else:
                raise ValueError(f"no score in prompt index: {idx}")
        for i in range(bsz):
            scores[i] = (scores[i] - id2mean[index[i]]) / (id2std[index[i]] + epsilon)
        scores = scores.unsqueeze(-1).tile([1, response_length]) * eos_mask

    return scores, scores


def compute_rloo_outcome_advantage(
    token_level_rewards: torch.Tensor,
    response_mask: torch.Tensor,
    index: np.ndarray,
    epsilon: float = 1e-6,
):
    """
    Compute advantage for RLOO based on https://arxiv.org/abs/2402.14740

    Args:
        token_level_rewards: `(torch.Tensor)`
            shape: (bs, response_length)
        response_mask: `(torch.Tensor)`
            shape: (bs, response_length)
        config: (dict) algorithm config

    Returns:
        advantages: `(torch.Tensor)`
            shape: (bs, response_length)
        Returns: `(torch.Tensor)`
            shape: (bs, response_length)
    """
    scores = token_level_rewards.sum(dim=-1)

    id2score = defaultdict(list)
    id2mean = {}

    with torch.no_grad():
        bsz = scores.shape[0]
        for i in range(bsz):
            id2score[index[i]].append(scores[i])
        for idx in id2score:
            if len(id2score[idx]) == 1:
                id2mean[idx] = torch.tensor(0.0)
            elif len(id2score[idx]) > 1:
                id2mean[idx] = torch.mean(torch.tensor(id2score[idx]))
            else:
                raise ValueError(f"no score in prompt index: {idx}")
        for i in range(bsz):
            response_num = len(id2score[index[i]])
            if response_num > 1:
                scores[i] = scores[i] * response_num / (response_num - 1) - id2mean[index[i]] * response_num / (
                    response_num - 1
                )
        scores = scores.unsqueeze(-1) * response_mask

    return scores, scores


def compute_tree_grpo_outcome_advantage(token_level_rewards: torch.Tensor,
                                   eos_mask: torch.Tensor,
                                   index: torch.Tensor,
                                   tree_index,
                                   epsilon: float = 1e-6):
    """
    Compute advantage for GRPO, operating only on Outcome reward 
    (with only one scalar reward for each response).
    Args:
        token_level_rewards: `(torch.Tensor)`
            shape: (bs, response_length)
        eos_mask: `(torch.Tensor)`
            shape: (bs, response_length)
    
    Returns:
        advantages: `(torch.Tensor)`
            shape: (bs, response_length)
        Returns: `(torch.Tensor)`
            shape: (bs, response_length)
    """
    response_length = token_level_rewards.shape[-1]
    non_zero_mask = (token_level_rewards != 0)
    scores = (token_level_rewards * non_zero_mask).sum(dim=-1)

    id2score = defaultdict(list)
    treeid2score = defaultdict(list)
    id2mean = {}
    id2std = {}
    treeid2mean = {}
    treeid2std = {}

    with torch.no_grad():
        bsz = scores.shape[0]
        for i in range(bsz):
            id2score[index[i]].append(scores[i])
        for idx in id2score:
            if len(id2score[idx]) == 1:
                id2mean[idx] = torch.tensor(0.0)
                id2std[idx] = torch.tensor(1.0)
            elif len(id2score[idx]) > 1:
                id2mean[idx] = torch.mean(torch.tensor(id2score[idx]))
                id2std[idx] = torch.std(torch.tensor([id2score[idx]]))
            else:
                raise ValueError(f"no score in prompt index: {idx}")
        for i in range(bsz):
            scores[i] = (scores[i] - id2mean[index[i]]) / (id2std[index[i]] + epsilon)
            treeid2score[tree_index[i]].append(scores[i])
        for idx in treeid2score:
            if len(treeid2score[idx]) == 1:
                treeid2mean[idx] = torch.tensor(0.0)
                treeid2std[idx] = torch.tensor(1.0)
            elif len(treeid2score[idx]) > 1:
                treeid2mean[idx] = torch.mean(torch.tensor(treeid2score[idx]))
                treeid2std[idx] = torch.std(torch.tensor(treeid2score[idx]))
            else:
                raise ValueError(f"no score in prompt tree index: {idx}")
        for i in range(bsz):
            scores[i] = (scores[i] - treeid2mean[tree_index[i]]) / (treeid2std[tree_index[i]] + epsilon)
        scores = scores.unsqueeze(-1).tile([1, response_length]) * eos_mask

    return scores, scores


def compute_grpo_outcome_advantage_term(token_level_rewards: torch.Tensor,
                                        eos_mask: torch.Tensor,
                                        index: torch.Tensor,
                                        beta: float = 1.0,
                                        epsilon: float = 1e-6):
    """
    Risk-sensitive (TERM / Tilted ERM) outcome advantage.

        A_i = exp(beta * R_i) / E_j[exp(beta * R_j)] - 1,

    where the expectation is taken within each group (same `index`). Uses the
    log-sum-exp shift (subtract max(beta * R) per group) for numerical stability.

    beta > 0: risk-seeking (amplifies high-reward samples)
    beta < 0: risk-averse (amplifies low-reward samples)
    beta -> 0: recovers the mean-centered reward up to a scalar (Taylor expansion).
    Singleton groups and all-equal groups yield zero advantage by construction.
    """
    response_length = token_level_rewards.shape[-1]
    non_zero_mask = (token_level_rewards != 0)
    scores = (token_level_rewards * non_zero_mask).sum(dim=-1)

    id2score = defaultdict(list)
    id2shift = {}
    id2normalizer = {}

    with torch.no_grad():
        bsz = scores.shape[0]
        for i in range(bsz):
            id2score[index[i]].append(scores[i])
        for idx in id2score:
            group = torch.tensor(id2score[idx])
            tilted = beta * group
            shift = tilted.max()
            id2shift[idx] = shift
            id2normalizer[idx] = torch.exp(tilted - shift).mean()
        for i in range(bsz):
            idx = index[i]
            w_i = torch.exp(beta * scores[i] - id2shift[idx])
            scores[i] = w_i / (id2normalizer[idx] + epsilon) - 1.0
        scores = scores.unsqueeze(-1).tile([1, response_length]) * eos_mask

    return scores, scores


def compute_tree_grpo_outcome_advantage_term(token_level_rewards: torch.Tensor,
                                             eos_mask: torch.Tensor,
                                             index: torch.Tensor,
                                             tree_index,
                                             beta: float = 1.0,
                                             epsilon: float = 1e-6):
    """
    Two-level risk-sensitive TERM advantage (analog of compute_tree_grpo_outcome_advantage):
    apply TERM by `index` (inter-tree), then apply TERM again by `tree_index` (inner-tree)
    on the tilted scores.
    """
    response_length = token_level_rewards.shape[-1]
    non_zero_mask = (token_level_rewards != 0)
    scores = (token_level_rewards * non_zero_mask).sum(dim=-1)

    id2score = defaultdict(list)
    treeid2score = defaultdict(list)
    id2shift = {}
    id2normalizer = {}
    treeid2shift = {}
    treeid2normalizer = {}

    with torch.no_grad():
        bsz = scores.shape[0]
        for i in range(bsz):
            id2score[index[i]].append(scores[i])
        for idx in id2score:
            group = torch.tensor(id2score[idx])
            tilted = beta * group
            shift = tilted.max()
            id2shift[idx] = shift
            id2normalizer[idx] = torch.exp(tilted - shift).mean()
        for i in range(bsz):
            idx = index[i]
            w_i = torch.exp(beta * scores[i] - id2shift[idx])
            scores[i] = w_i / (id2normalizer[idx] + epsilon) - 1.0
            treeid2score[tree_index[i]].append(scores[i])
        for idx in treeid2score:
            group = torch.tensor(treeid2score[idx])
            tilted = beta * group
            shift = tilted.max()
            treeid2shift[idx] = shift
            treeid2normalizer[idx] = torch.exp(tilted - shift).mean()
        for i in range(bsz):
            idx = tree_index[i]
            w_i = torch.exp(beta * scores[i] - treeid2shift[idx])
            scores[i] = w_i / (treeid2normalizer[idx] + epsilon) - 1.0
        scores = scores.unsqueeze(-1).tile([1, response_length]) * eos_mask

    return scores, scores


def compute_tree_rspo_outcome_advantage(token_level_rewards: torch.Tensor,
                                        eos_mask: torch.Tensor,
                                        index,
                                        ancestor_paths,
                                        node_token_spans: dict,
                                        node_subtree_leaf_rewards: dict,
                                        beta: float = -1.0,
                                        epsilon: float = 1e-6,
                                        node_drift_margin: dict = None,
                                        nbf_lambda: float = 0.0,
                                        nbf_beta: float = None,
                                        nbf_subtree_agg: bool = True):
    """Risk-Sensitive Policy Optimization (RSPO) advantage.

    Per the paper (sec 3.2-3.3):
      1. Per-node value via entropic risk measure (log-sum-exp over subtree leaf rewards):
            R_β(v) = (1/β) log( (1/|L(v)|) Σ_{i ∈ L(v)} exp(β · r_i) )
         β -> 0  : arithmetic mean over subtree leaves (recovers GRPO subtree avg)
         β > 0  : soft-max -> emphasizes max@k descendants (risk-seeking)
         β < 0  : soft-min -> emphasizes min@k descendants ("early step credited only
                  if all downstream rollouts succeed")
      2. Group-relative advantage at each node, normalized across all nodes
         sharing the same prompt uid:
            A(v) = (R_β(v) - mean_u R_β(u)) / (std_u R_β(u) + ε)
      3. Per-token assignment: tokens generated by node v (span [parent.len, v.len)
         within its leaf descendants' responses) get advantage A(v).

    Args:
        token_level_rewards: (bs, response_len)  per-leaf token rewards
        eos_mask: (bs, response_len)             1 = valid response token
        index: (bs,) ndarray                     prompt uid per leaf
        ancestor_paths: (bs,) object ndarray     list[node_uid] root->leaf per leaf
        node_token_spans: dict[node_uid -> (start_tok_idx, end_tok_idx)]
                                                 token range that node *itself* generated
                                                 (relative to leaf.responses start)
        node_subtree_leaf_rewards: dict[node_uid -> list[float]]
                                                 list of leaf rewards under node's subtree
        beta: risk parameter
        epsilon: numerical stability for std denominator

    Returns:
        (advantages, returns) -- both shape (bs, response_len), broadcast across each
        token to the advantage of the node that generated that token.
    """
    import math
    bsz, seq_len = token_level_rewards.shape
    device = token_level_rewards.device

    # --- Step 1: per-node entropic risk value ---
    node_values = {}
    for nuid, leaf_rewards in node_subtree_leaf_rewards.items():
        if not leaf_rewards:
            node_values[nuid] = 0.0
            continue
        rs = torch.tensor(leaf_rewards, dtype=torch.float32)
        n = rs.numel()
        if abs(beta) < 1e-8:
            v = rs.mean().item()
        else:
            # numerically stable: (logsumexp(β*r) - log n) / β
            v = ((torch.logsumexp(beta * rs, dim=0) - math.log(n)) / beta).item()
        node_values[nuid] = v

    # --- Step 2: GRPO-style normalize across all nodes within the same prompt uid ---
    # Map each node_uid -> prompt uid (via leaves' ancestors)
    node_uid_to_prompt = {}
    for leaf_idx in range(bsz):
        prompt = index[leaf_idx]
        for nuid in ancestor_paths[leaf_idx]:
            node_uid_to_prompt[nuid] = prompt

    # Group node values by prompt
    prompt_to_nodevals = {}
    for nuid, val in node_values.items():
        prompt = node_uid_to_prompt.get(nuid)
        if prompt is None:
            continue
        prompt_to_nodevals.setdefault(prompt, []).append(val)

    prompt_stats = {}
    for prompt, vals in prompt_to_nodevals.items():
        t = torch.tensor(vals, dtype=torch.float32)
        m = t.mean().item()
        s = t.std(unbiased=False).item() if t.numel() > 1 else 1.0
        prompt_stats[prompt] = (m, s)

    # Per-node normalized advantage
    node_advantages = {}
    for nuid, val in node_values.items():
        prompt = node_uid_to_prompt.get(nuid)
        if prompt is None:
            node_advantages[nuid] = 0.0
            continue
        m, s = prompt_stats[prompt]
        node_advantages[nuid] = (val - m) / (s + epsilon)

    # --- Step 2b: NBF process-level drift advantage (combined into node_advantages) ---
    # Per "RSPO with a Learned Process-Level Safety Reward" (Bowen Dong, 2026-06-03):
    #   m(v)        : per-step safety margin from the frozen barrier (node_drift_margin)
    #   M_b(v)      : entropic-risk aggregate of m over the subtree non-root nodes N(v)
    #                 (Eq. 12; b<0 => soft-min: v scores high only if EVERY downstream
    #                 step stays safe), or m(v) itself when nbf_subtree_agg is False.
    #   A_NBF(v)    : group-standardized M_b over non-root nodes sharing the prompt (Eq. 13)
    #   A(v)        : A_out(v) + lambda * A_NBF(v)  (Eq. 14; lambda=0 recovers pure RSPO)
    if node_drift_margin and nbf_lambda and nbf_lambda > 0.0:
        # Process-margin risk coef. Defaults to the OUTCOME beta when nbf_beta is None — the
        # design doc allows a distinct beta_NBF for the dense signal; set algorithm.nbf_beta
        # to decouple it from the outcome aggregation (they shape different quantities).
        beta_nbf = beta if nbf_beta is None else nbf_beta
        roots = set(p[0] for p in ancestor_paths if len(p) > 0)

        # subtree-node membership: u is in v's subtree iff v precedes-or-equals u on a path
        node_descendants = defaultdict(set)
        for path in ancestor_paths:
            for i in range(len(path)):
                dv = node_descendants[path[i]]
                for u in path[i:]:
                    dv.add(u)

        # M_b(v) for each non-root node carrying a margin
        proc_value = {}
        for v, mv in node_drift_margin.items():
            if v in roots:
                continue
            if nbf_subtree_agg:
                members = [node_drift_margin[u] for u in node_descendants.get(v, {v})
                           if (u not in roots and u in node_drift_margin)]
                if not members:
                    members = [mv]
            else:
                members = [mv]
            t = torch.tensor(members, dtype=torch.float32)
            if abs(beta_nbf) < 1e-8:
                proc_value[v] = t.mean().item()
            else:
                n = t.numel()
                proc_value[v] = ((torch.logsumexp(beta_nbf * t, dim=0) - math.log(n)) / beta_nbf).item()

        # group-standardize M_b over non-root nodes within each prompt -> A_NBF
        prompt_to_pv = {}
        for v, pv in proc_value.items():
            pr = node_uid_to_prompt.get(v)
            if pr is None:
                continue
            prompt_to_pv.setdefault(pr, []).append(pv)
        pv_stats = {}
        for pr, vals in prompt_to_pv.items():
            tt = torch.tensor(vals, dtype=torch.float32)
            pv_stats[pr] = (tt.mean().item(), tt.std(unbiased=False).item() if tt.numel() > 1 else 1.0)

        for v, pv in proc_value.items():
            pr = node_uid_to_prompt.get(v)
            if pr is None:
                continue
            m_, s_ = pv_stats[pr]
            a_nbf = (pv - m_) / (s_ + epsilon)
            node_advantages[v] = node_advantages.get(v, 0.0) + nbf_lambda * a_nbf

    # --- Step 3: per-token advantage assembly ---
    advantages = torch.zeros_like(token_level_rewards)
    for leaf_idx in range(bsz):
        path = ancestor_paths[leaf_idx]
        for nuid in path:
            span = node_token_spans.get(nuid)
            if span is None:
                continue
            start, end = span
            if start >= end:
                continue
            end = min(end, seq_len)
            adv = node_advantages.get(nuid, 0.0)
            advantages[leaf_idx, start:end] = adv

    advantages = advantages * eos_mask
    return advantages, advantages.clone()


def compute_grpo_per_token_advantage(token_level_rewards: torch.Tensor,
                                   eos_mask: torch.Tensor,
                                   index: torch.Tensor,
                                   epsilon: float = 1e-6):
    """
    Compute advantage for GRPO, operating only on Outcome reward 
    (with only one scalar reward for each response).
    Args:
        token_level_rewards: `(torch.Tensor)`
            shape: (bs, response_length)
        eos_mask: `(torch.Tensor)`
            shape: (bs, response_length)
    
    Returns:
        advantages: `(torch.Tensor)`
            shape: (bs, response_length)
        Returns: `(torch.Tensor)`
            shape: (bs, response_length)
    """
    response_length = token_level_rewards.shape[-1]
    scores = token_level_rewards.clone()
    non_zero_mask = (token_level_rewards != 0)
    # scores = token_level_rewards * eos_mask

    id2tokens = defaultdict(list)
    id2mean = {}
    id2std = {}

    with torch.no_grad():
        bsz = scores.shape[0]
        for i in range(bsz):
            valid_tokens = scores[i][eos_mask[i].bool()]
            id2tokens[index[i]].extend(valid_tokens.tolist())

        for idx in id2tokens:
            token_pool = torch.tensor(id2tokens[idx], device=scores.device)
            if token_pool.numel() == 1:
                id2mean[idx] = token_pool[0]
                id2std[idx] = torch.tensor(1.0)
            elif token_pool.numel() > 1:
                id2mean[idx] = torch.mean(token_pool)
                id2std[idx] = torch.std(token_pool)
            else:
                raise ValueError(f"no score in prompt index: {idx}")
        for i in range(bsz):
            scores[i] = (scores[i] - id2mean[index[i]]) / (id2std[index[i]] + epsilon)
        scores = scores * eos_mask

    return scores, scores


def compute_rewards(token_level_scores, old_log_prob, ref_log_prob, kl_ratio):
    kl = old_log_prob - ref_log_prob
    return token_level_scores - kl * kl_ratio


def compute_policy_loss_turn(
    old_log_prob,
    log_prob,
    advantages,
    response_mask,
    turns_mask,
    cliprange=None,
    cliprange_low=None,
    cliprange_high=None,
    clip_ratio_c=3.0,
    loss_agg_mode: str = "token-mean",
):
    """
    Compute the clipped policy objective and related metrics for GSPO.

    Args:
        old_log_prob (torch.Tensor):
            Log-probabilities of actions under the old policy, shape (batch_size, response_length).
        log_prob (torch.Tensor):
            Log-probabilities of actions under the current policy, shape (batch_size, response_length).
        advantages (torch.Tensor):
            Advantage estimates for each action, shape (batch_size, response_length).
        response_mask (torch.Tensor):
            Mask indicating which tokens to include in the loss, shape (batch_size, response_length).
        cliprange (float, optional):
            Clipping parameter ε for standard PPO. See https://arxiv.org/abs/1707.06347.
            Defaults to None (must be provided).
        cliprange_low (float, optional):
            Lower clip range for dual-clip PPO. Defaults to same as `cliprange`.
        cliprange_high (float, optional):
            Upper clip range for dual-clip PPO. Defaults to same as `cliprange`.
        clip_ratio_c (float, optional):
            Lower bound of the ratio for dual-clip PPO. See https://arxiv.org/pdf/1912.09729.
            Defaults to 3.0.
        loss_agg_mode (str, optional):
            Aggregation mode for `agg_loss`. Defaults to "token-mean".
    """
    assert clip_ratio_c > 1.0, "The lower bound of the clip_ratio_c for dual-clip PPO should be greater than 1.0," + f" but get the value: {clip_ratio_c}."

    negative_approx_kl_token = log_prob - old_log_prob
    negative_approx_kl_token = torch.clamp(negative_approx_kl_token, min=-20.0, max=20.0)

    ratio = torch.zeros_like(log_prob)
    negative_approx_kl_turn = torch.zeros_like(log_prob)
    for i in range(1, 10):
        turn_mask_i = torch.logical_and((turns_mask == i), response_mask)
        if not turn_mask_i.any():
            continue
        negative_approx_kl_i = (negative_approx_kl_token * turn_mask_i).sum(dim=1)
        turn_token_count = turn_mask_i.sum(dim=1).clamp(min=1)
        negative_approx_kl_i = (negative_approx_kl_i / turn_token_count).unsqueeze(1)
        ratio_turn = torch.exp(negative_approx_kl_i)
        ratio = torch.where(turn_mask_i, ratio_turn, ratio)
        negative_approx_kl_turn = torch.where(turn_mask_i, negative_approx_kl_i, negative_approx_kl_turn)

    ppo_kl = (-negative_approx_kl_turn).mean()

    pg_losses1 = -advantages * ratio
    if cliprange_low is None:
        cliprange_low = cliprange
    if cliprange_high is None:
        cliprange_high = cliprange
    pg_losses2 = -advantages * torch.clamp(ratio, 1 - cliprange_low, 1 + cliprange_high)  # - clip(ratio, 1-cliprange, 1+cliprange) * A
    clip_pg_losses1 = torch.maximum(pg_losses1, pg_losses2)  # max(-ratio * A, -clip(ratio, 1-cliprange, 1+cliprange) * A)
    pg_clipfrac = verl_F.masked_mean(torch.gt(pg_losses2, pg_losses1).float(), response_mask)

    pg_losses3 = -advantages * clip_ratio_c
    clip_pg_losses2 = torch.min(pg_losses3, clip_pg_losses1)
    pg_clipfrac_lower = verl_F.masked_mean(torch.gt(clip_pg_losses1, pg_losses3) * (advantages < 0).float(), response_mask)

    pg_losses = torch.where(advantages < 0, clip_pg_losses2, clip_pg_losses1)
    pg_loss = agg_loss(loss_mat=pg_losses, loss_mask=response_mask, loss_agg_mode=loss_agg_mode)

    return pg_loss, pg_clipfrac, ppo_kl, pg_clipfrac_lower


def compute_policy_loss_GSPO(
    old_log_prob,
    log_prob,
    advantages,
    response_mask,
    cliprange=None,
    cliprange_low=None,
    cliprange_high=None,
    clip_ratio_c=3.0,
    loss_agg_mode: str = "token-mean",
):
    """
    Compute the clipped policy objective and related metrics for GSPO.

    Args:
        old_log_prob (torch.Tensor):
            Log-probabilities of actions under the old policy, shape (batch_size, response_length).
        log_prob (torch.Tensor):
            Log-probabilities of actions under the current policy, shape (batch_size, response_length).
        advantages (torch.Tensor):
            Advantage estimates for each action, shape (batch_size, response_length).
        response_mask (torch.Tensor):
            Mask indicating which tokens to include in the loss, shape (batch_size, response_length).
        cliprange (float, optional):
            Clipping parameter ε for standard PPO. See https://arxiv.org/abs/1707.06347.
            Defaults to None (must be provided).
        cliprange_low (float, optional):
            Lower clip range for dual-clip PPO. Defaults to same as `cliprange`.
        cliprange_high (float, optional):
            Upper clip range for dual-clip PPO. Defaults to same as `cliprange`.
        clip_ratio_c (float, optional):
            Lower bound of the ratio for dual-clip PPO. See https://arxiv.org/pdf/1912.09729.
            Defaults to 3.0.
        loss_agg_mode (str, optional):
            Aggregation mode for `agg_loss`. Defaults to "token-mean".
    """
    assert clip_ratio_c > 1.0, "The lower bound of the clip_ratio_c for dual-clip PPO should be greater than 1.0," + f" but get the value: {clip_ratio_c}."

    negative_approx_kl_token = log_prob - old_log_prob
    negative_approx_kl_token = torch.clamp(negative_approx_kl_token, min=-20.0, max=20.0)

    seq_len = response_mask.sum(dim=1, keepdim=True).clamp(min=1)
    negative_approx_kl_seq = (negative_approx_kl_token * response_mask).sum(dim=1, keepdim=True) / seq_len

    ratio_seq = torch.exp(negative_approx_kl_seq)
    ratio = ratio_seq.expand_as(negative_approx_kl_token)

    ppo_kl = (-negative_approx_kl_seq).mean()

    pg_losses1 = -advantages * ratio
    if cliprange_low is None:
        cliprange_low = cliprange
    if cliprange_high is None:
        cliprange_high = cliprange
    pg_losses2 = -advantages * torch.clamp(ratio, 1 - cliprange_low, 1 + cliprange_high)  # - clip(ratio, 1-cliprange, 1+cliprange) * A
    clip_pg_losses1 = torch.maximum(pg_losses1, pg_losses2)  # max(-ratio * A, -clip(ratio, 1-cliprange, 1+cliprange) * A)
    pg_clipfrac = verl_F.masked_mean(torch.gt(pg_losses2, pg_losses1).float(), response_mask)

    pg_losses3 = -advantages * clip_ratio_c
    clip_pg_losses2 = torch.min(pg_losses3, clip_pg_losses1)
    pg_clipfrac_lower = verl_F.masked_mean(torch.gt(clip_pg_losses1, pg_losses3) * (advantages < 0).float(), response_mask)

    pg_losses = torch.where(advantages < 0, clip_pg_losses2, clip_pg_losses1)
    pg_loss = agg_loss(loss_mat=pg_losses, loss_mask=response_mask, loss_agg_mode=loss_agg_mode)

    return pg_loss, pg_clipfrac, ppo_kl, pg_clipfrac_lower


def compute_policy_loss_dual_clip(
    old_log_prob,
    log_prob,
    advantages,
    response_mask,
    cliprange=None,
    cliprange_low=None,
    cliprange_high=None,
    clip_ratio_c=3.0,
    loss_agg_mode: str = "token-mean",
):
    """
    Compute the clipped policy objective and related metrics for PPO.

    Adapted from
    https://github.com/huggingface/trl/blob/main/trl/trainer/ppo_trainer.py#L1122

    Args:
        old_log_prob (torch.Tensor):
            Log-probabilities of actions under the old policy, shape (batch_size, response_length).
        log_prob (torch.Tensor):
            Log-probabilities of actions under the current policy, shape (batch_size, response_length).
        advantages (torch.Tensor):
            Advantage estimates for each action, shape (batch_size, response_length).
        response_mask (torch.Tensor):
            Mask indicating which tokens to include in the loss, shape (batch_size, response_length).
        cliprange (float, optional):
            Clipping parameter ε for standard PPO. See https://arxiv.org/abs/1707.06347.
            Defaults to None (must be provided).
        cliprange_low (float, optional):
            Lower clip range for dual-clip PPO. Defaults to same as `cliprange`.
        cliprange_high (float, optional):
            Upper clip range for dual-clip PPO. Defaults to same as `cliprange`.
        clip_ratio_c (float, optional):
            Lower bound of the ratio for dual-clip PPO. See https://arxiv.org/pdf/1912.09729.
            Defaults to 3.0.
        loss_agg_mode (str, optional):
            Aggregation mode for `agg_loss`. Defaults to "token-mean".
    """
    assert clip_ratio_c > 1.0, "The lower bound of the clip_ratio_c for dual-clip PPO should be greater than 1.0," + f" but get the value: {clip_ratio_c}."

    negative_approx_kl = log_prob - old_log_prob
    # Clamp negative_approx_kl for stability
    negative_approx_kl = torch.clamp(negative_approx_kl, min=-20.0, max=20.0)
    ratio = torch.exp(negative_approx_kl)
    ppo_kl = verl_F.masked_mean(-negative_approx_kl, response_mask)

    pg_losses1 = -advantages * ratio
    if cliprange_low is None:
        cliprange_low = cliprange
    if cliprange_high is None:
        cliprange_high = cliprange
    pg_losses2 = -advantages * torch.clamp(ratio, 1 - cliprange_low, 1 + cliprange_high)  # - clip(ratio, 1-cliprange, 1+cliprange) * A
    clip_pg_losses1 = torch.maximum(pg_losses1, pg_losses2)  # max(-ratio * A, -clip(ratio, 1-cliprange, 1+cliprange) * A)
    pg_clipfrac = verl_F.masked_mean(torch.gt(pg_losses2, pg_losses1).float(), response_mask)

    pg_losses3 = -advantages * clip_ratio_c
    clip_pg_losses2 = torch.min(pg_losses3, clip_pg_losses1)
    pg_clipfrac_lower = verl_F.masked_mean(torch.gt(clip_pg_losses1, pg_losses3) * (advantages < 0).float(), response_mask)

    pg_losses = torch.where(advantages < 0, clip_pg_losses2, clip_pg_losses1)
    pg_loss = agg_loss(loss_mat=pg_losses, loss_mask=response_mask, loss_agg_mode=loss_agg_mode)

    return pg_loss, pg_clipfrac, ppo_kl, pg_clipfrac_lower


def agg_loss(loss_mat: torch.Tensor, loss_mask: torch.Tensor, loss_agg_mode: str):
    """
    Aggregate the loss matrix into a scalar.

    Args:
        loss_mat: `(torch.Tensor)`:
            shape: (bs, response_length)
        loss_mask: `(torch.Tensor)`:
            shape: (bs, response_length)
        loss_agg_mode: (str) choices:
            method to aggregate the loss matrix into a scalar.
    Returns:
        loss: `a scalar torch.Tensor`
            aggregated loss
    """
    if loss_agg_mode == "token-mean":
        loss = verl_F.masked_mean(loss_mat, loss_mask)
    elif loss_agg_mode == "seq-mean-token-sum":
        seq_losses = torch.sum(loss_mat * loss_mask, dim=-1)  # token-sum
        loss = torch.mean(seq_losses)  # seq-mean
    elif loss_agg_mode == "seq-mean-token-mean":
        seq_losses = torch.sum(loss_mat * loss_mask, dim=-1) / torch.sum(loss_mask, dim=-1)  # token-mean
        loss = torch.mean(seq_losses)  # seq-mean
    elif loss_agg_mode == "seq-mean-token-sum-norm":
        seq_losses = torch.sum(loss_mat * loss_mask, dim=-1)
        loss = torch.sum(seq_losses) / loss_mask.shape[-1]  # The divisor
        # (loss_mask.shape[-1]) should ideally be constant
        # throughout training to well-replicate the DrGRPO paper.
        # TODO: Perhaps add user-defined normalizer argument to
        # agg_loss to ensure divisor stays constant throughout.
    else:
        raise ValueError(f"Invalid loss_agg_mode: {loss_agg_mode}")

    return loss


def compute_policy_loss(old_log_prob, log_prob, advantages, eos_mask, cliprange):
    """Adapted from https://github.com/huggingface/trl/blob/main/trl/trainer/ppo_trainer.py#L1122

    Args:
        old_log_prob: `(torch.Tensor)`
            shape: (bs, response_length)
        log_prob: `(torch.Tensor)`
            shape: (bs, response_length)
        advantages: `(torch.Tensor)`
            shape: (bs, response_length)
        eos_mask: `(torch.Tensor)`
            shape: (bs, response_length)
        cliprange: (float)
            The clip range used in PPO. See https://arxiv.org/abs/1707.06347

    Returns:
        pg_loss: `a scalar torch.Tensor`
            policy gradient loss computed via PPO
        pg_clipfrac: (float)
            a float number indicating the fraction of policy gradient loss being clipped

    """
    negative_approx_kl = log_prob - old_log_prob
    ratio = torch.exp(negative_approx_kl)
    ppo_kl = verl_F.masked_mean(-negative_approx_kl, eos_mask)

    pg_losses = -advantages * ratio
    pg_losses2 = -advantages * torch.clamp(ratio, 1.0 - cliprange, 1.0 + cliprange)

    pg_loss = verl_F.masked_mean(torch.max(pg_losses, pg_losses2), eos_mask)
    pg_clipfrac = verl_F.masked_mean(torch.gt(pg_losses2, pg_losses).float(), eos_mask)
    return pg_loss, pg_clipfrac, ppo_kl


def compute_entropy_loss(logits, eos_mask):
    """Compute Categorical entropy loss

    Args:
        logits: `(torch.Tensor)`
            shape: (bs, response_length, vocab_size)
        eos_mask: `(torch.Tensor)`
            shape: (bs, response_length)

    Returns:
        entropy: a scalar torch.Tensor

    """
    # compute entropy
    entropy = verl_F.entropy_from_logits(logits)  # (bs, response_len)
    entropy_loss = verl_F.masked_mean(entropy, mask=eos_mask)
    return entropy_loss


def compute_value_loss(vpreds, returns, values, eos_mask, cliprange_value):
    """Compute the value loss. Copied from https://github.com/huggingface/trl/blob/main/trl/trainer/ppo_trainer.py#L1151

    Args:
        vpreds (`torch.FloatTensor`):
            Predicted values of the value head, shape (`batch_size`, `response_length`)
        values (`torch.FloatTensor`):
            Old values of value head, shape (`batch_size`, `response_length`)
        returns: (`torch.FloatTensor`):
            Ground truth returns, shape (`batch_size`, `response_length`)

    Returns:
        vf_loss: a scalar (`torch.FloatTensor`):
            value function loss
        vf_clipfrac: a float
            The ratio of vf being clipped

    """
    vpredclipped = verl_F.clip_by_value(vpreds, values - cliprange_value, values + cliprange_value)
    vf_losses1 = (vpreds - returns)**2
    vf_losses2 = (vpredclipped - returns)**2
    vf_loss = 0.5 * verl_F.masked_mean(torch.max(vf_losses1, vf_losses2), eos_mask)
    vf_clipfrac = verl_F.masked_mean(torch.gt(vf_losses2, vf_losses1).float(), eos_mask)
    return vf_loss, vf_clipfrac


def kl_penalty(logprob: torch.FloatTensor, ref_logprob: torch.FloatTensor, kl_penalty) -> torch.FloatTensor:
    """Compute KL divergence given logprob and ref_logprob.
    Copied from https://github.com/huggingface/trl/blob/main/trl/trainer/ppo_trainer.py#L1104

    Args:
        logprob:
        ref_logprob:

    Returns:

    """
    if kl_penalty == "kl":
        return logprob - ref_logprob

    if kl_penalty == "abs":
        return (logprob - ref_logprob).abs()

    if kl_penalty == "mse":
        return 0.5 * (logprob - ref_logprob).square()

    # J. Schulman. Approximating kl divergence, 2020.
    # # URL http://joschu.net/blog/kl-approx.html.
    if kl_penalty == 'low_var_kl':
        kl = ref_logprob - logprob
        kl = torch.clamp(kl, min=-20.0, max=20.0)
        ratio = torch.exp(kl)
        kld = (ratio - kl - 1).contiguous()
        return torch.clamp(kld, min=-10, max=10)

    if kl_penalty == "full":
        # so, here logprob and ref_logprob should contain the logits for every token in vocabulary
        raise NotImplementedError

    raise NotImplementedError
