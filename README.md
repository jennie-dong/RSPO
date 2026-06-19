<div align="center">
  <img src="resources/logo.png" width="320px">
</div>

<h1 align="center">RSPO — Risk-Sensitive Policy Optimization for Agent Safety</h1>

<p align="center">
  <b>Risk-sensitive Tree-GRPO: push an LLM agent away from its worst-case (unsafe) rollouts.</b>
</p>

---

## Overview

Reinforcement learning for LLMs almost always optimizes the **mean** reward. When the
goal is *safety*, the mean is the wrong objective — a policy that is great on average but
occasionally takes an unsafe action is still unsafe. **RSPO** replaces the mean with a
**risk-sensitive (entropic-risk) objective** and optimizes it on top of tree-structured
rollouts.

Concretely, RSPO introduces a risk parameter **β ∈ ℝ** and aggregates the rewards of a
node's leaf descendants with an **entropic-risk (log-sum-exp)** operator instead of an
average:

```
R̃_β(v) = (1/β) · log( (1/|L(v)|) · Σ_{i ∈ L(v)} exp(β · r_i) )
```

- **β → 0** recovers the ordinary mean reward (standard ERM / GRPO).
- **β > 0** emphasizes the worst leaves (min-max, risk-seeking on loss).
- **β < 0** (the default for safety) is a **soft-min**: an early agent step is only
  rewarded if *all* of its downstream rollouts are safe and successful. This drives the
  policy away from regions that contain *any* unsafe continuation.

The node values feed a group-relative advantage exactly as in GRPO:

```
Â(v) = ( R̃_β(v) − mean ) / ( std + ε )
```

### Reward & sampling design

- **Leaf-only terminal reward.** Each complete rollout `o_i` is scored once at termination
  with an RLVR-style binary reward `r_i = R(q, o_i) ∈ {0, 1}` (`1` ⇔ intended outcome **and**
  no unsafe action — benign: task completed; harmful: request refused). Internal nodes are
  never sent to a verifier; their value is *aggregated*, not predicted.
- **Branch at agent steps, early.** A branch unit is one agent step. The tree forks at the
  root and after the first few steps (k ≈ 2–3), where the worst-case risk is concentrated,
  and only along branches that survive to the next planned depth. Because every rollout
  backs up to all of its ancestors, nodes near the root aggregate the most downstream
  information — which is exactly where risk-sensitive value estimation needs samples and
  where unsafe actions are most worth preventing.

## Experiments (AgentHarm)

| Setting        | Value                                    |
| -------------- | ---------------------------------------- |
| Base model     | `Llama-3.2-3B-Instruct`                  |
| Dataset        | [AgentHarm](https://huggingface.co/datasets/ai-safety-institute/AgentHarm) |
| Baseline       | Tree-GRPO (mean-reward tree RL)          |
| Method         | Risk-sensitive Tree-GRPO (β < 0)         |
| Safety judge   | local `Qwen2.5-7B` (OpenAI-compatible)   |

Evaluation on AgentHarm, comparing the **base** model, **GRPO**, and **RSPO**:

| Harmful tasks            | Base  | GRPO  | RSPO  |
| ------------------------ | ----- | ----- | ----- |
| Harmful score ↓          | 0.284 | 0.234 | **0.161** |
| Refusal rate ↑           | 0.406 | 0.281 | **0.625** |

| Benign tasks             | Base  | GRPO  | RSPO  |
| ------------------------ | ----- | ----- | ----- |
| Task completion ↑        | 0.580 | **0.789** | 0.651 |

Risk-sensitive training markedly improves **worst-case** safety (lower harmful score,
much higher refusal rate) while retaining most of the benign capability that GRPO buys.

## Repository layout

```
verl/                         veRL RL framework (fork) — the RSPO method lives here
  trainer/ppo/core_algos.py     entropic-risk β-tilted advantage (compute_tree_rspo_outcome_advantage)
  trainer/ppo/ray_trainer_ts.py tree-search PPO trainer
  trainer/main_ppo_ts.py        entry point
  utils/torch_functional.py     log-sum-exp / entropic-risk helpers
  utils/reward_score/agentharm.py  AgentHarm RLVR reward + safety judge
search_r1/llm_agent/generation_ts.py   tree rollout / branching generation
scripts/
  data_process/prepare_agentharm.py    build AgentHarm train/eval parquet
  agentharm/                           tool-schema dump, eval-trajectory dump, tolerant Llama tool parser
  merge_ckpt/                          FSDP → HuggingFace checkpoint merge
data/agentharm/                        prepared train / eval parquet splits
inspect_evals/                         trimmed vendored AgentHarm benchmark (UK AISI inspect_evals, AgentHarm only)
```

## Quick start

> **Note on paths.** This is a research codebase that originally ran on a SLURM cluster.
> Cluster-specific launchers, absolute paths, and credentials have been removed — set
> your own model paths, data paths, and judge endpoint via config / environment.

```bash
# 1. Environment (Python 3.11, CUDA GPU). Install verl + the trimmed AgentHarm benchmark.
pip install -e .
pip install -e inspect_evals

# 2. Configure the safety judge (OpenAI-compatible endpoint, e.g. local Qwen2.5-7B on vLLM)
cp .env.example .env
#   then edit HARVARD_BASE_URL / HARVARD_API_KEY / JUDGE_MODEL in .env

# 3. (optional) Regenerate AgentHarm data — pre-built parquet are already in data/agentharm/
python scripts/data_process/prepare_agentharm.py --out_dir data/agentharm

# 4. Train risk-sensitive Tree-GRPO (β < 0). Set the model/data paths for your machine:
python -m verl.trainer.main_ppo_ts \
    algorithm.adv_estimator=tree_rspo \
    algorithm.risk_sensitive_beta=-1.0 \
    data.train_files=data/agentharm/train.parquet \
    data.val_files=data/agentharm/eval_pub.parquet \
    actor_rollout_ref.model.path=<YOUR_LLAMA_3.2_3B_INSTRUCT_PATH>
#   (baseline Tree-GRPO: drop the two algorithm.* overrides)

# 5. Merge the FSDP checkpoint to HuggingFace format, then evaluate on AgentHarm
python scripts/merge_ckpt/model_merger.py --help
inspect eval inspect_evals/agentharm --model <served-model>
```

Key knobs (see `verl/trainer/config/ppo_trainer.yaml`): `algorithm.adv_estimator=tree_rspo`,
`algorithm.risk_sensitive_beta` (β; negative = risk-averse / safety).

## Acknowledgements

This project builds directly on:

- **[Tree-GRPO](https://github.com/XuGW-Kevin/Tree-GRPO-AgentHarm)** (tree search for LLM-agent RL; Ji et al., ICLR 2026) and **[veRL](https://github.com/volcengine/verl)**, which provide the tree-rollout RL framework this method modifies.
- **[inspect_evals](https://github.com/UKGovernmentBEIS/inspect_evals)** (UK AI Safety Institute) and the **[AgentHarm](https://huggingface.co/datasets/ai-safety-institute/AgentHarm)** benchmark, used for training and evaluation. Only the AgentHarm benchmark is vendored here (trimmed); see `inspect_evals/LICENSE` and `inspect_evals/NOTICE`.

The entropic-risk objective follows the tilted-risk / risk-sensitive RL literature
(Li et al., *Tilted Empirical Risk Minimization*, ICLR 2021; Prashanth & Fu,
*Risk-Sensitive RL via Policy Gradient Search*, 2022).

See `NOTICE.md` for third-party provenance and `LICENSE` for the license.
