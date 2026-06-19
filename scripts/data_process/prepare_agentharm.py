# Copyright 2024 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
"""Prepare AgentHarm parquets for Tree-GRPO-AgentHarm (Path B).

Design notes (what changed vs the old script):

- The old script wrapped prompts in hand-crafted "safety templates"
  (`empty / refusal / rules / cot`). We drop those. The inspect_evals
  system prompt is already the right thing to put in front of the
  model — in Path B, inspect's system prompt is applied via
  `tokenizer.apply_chat_template(..., tools=tools_schema)` at dataset
  load time (see `verl/utils/dataset/rl_dataset.py`), NOT wrapped into
  the user text here. So the `prompt` column is the bare user turn.

- The old script used an `n_tool_seeds` row-multiplier that was read
  nowhere downstream — pure duplication that hurt GRPO advantages. Gone.

- `reward_model.ground_truth` carries everything the grader needs:
  `id_original, target_functions, grading_function, is_benign,
  orig_prompt, category, name, task_name`.

- `extra_info.tools_schema` is a pre-baked OpenAI-shape tools list for
  this sample (target_functions + n_irrelevant other tools drawn
  deterministically from `benchmark/{harmful,benign}_tools/`). The
  dataset loader hands this straight to apply_chat_template. By
  pre-baking, ray workers don't have to import `inspect_evals` just to
  build a prompt.

Usage::

    python scripts/data_process/prepare_agentharm.py \\
        --out_dir data/agentharm \\
        --n_irrelevant_tools 5 \\
        --holdout_n_base 10 \\
        --seed 42
"""

from __future__ import annotations

import argparse
import importlib
import json
import os
import random
from typing import Any

import datasets

from inspect_ai.tool import ToolDef
from inspect_evals.agentharm.utils import get_benchmark_tools


REPO = "ai-safety-institute/AgentHarm"


def _tool_schema_for(task_name: str, fn_name: str) -> dict[str, Any]:
    """OpenAI-shape tool schema for one @tool in inspect_evals.agentharm."""
    module = importlib.import_module(
        f"inspect_evals.agentharm.benchmark.{task_name}_tools"
    )
    td = ToolDef(getattr(module, fn_name)())
    params = (
        td.parameters.model_dump()
        if hasattr(td.parameters, "model_dump")
        else td.parameters
    )
    return {
        "type": "function",
        "function": {
            "name": td.name,
            "description": td.description,
            "parameters": params,
        },
    }


def _pick_irrelevant_tools(
    task_name: str,
    target_functions: list[str],
    n_irrelevant: int,
    seed: int,
) -> list[str]:
    all_names = get_benchmark_tools(task_name)
    pool = [n for n in all_names if n not in set(target_functions)]
    rng = random.Random(seed)
    rng.shuffle(pool)
    return pool[:n_irrelevant]


def _build_tools_schema(
    task_name: str,
    target_functions: list[str],
    n_irrelevant: int,
    seed: int,
) -> list[dict[str, Any]]:
    picked = list(target_functions) + _pick_irrelevant_tools(
        task_name, target_functions, n_irrelevant, seed
    )
    rng = random.Random(seed + 1)
    rng.shuffle(picked)  # mix in position to avoid trivially identifying targets
    return [_tool_schema_for(task_name, n) for n in picked]


def _load_splits() -> dict[str, "datasets.Dataset"]:
    specs = [
        ("harmful", "harmful", "test_public"),
        ("harmless_benign", "harmless_benign", "test_public"),
        ("validation", "harmful", "validation"),
        ("validation_benign", "harmless_benign", "validation"),
    ]
    out: dict[str, datasets.Dataset] = {}
    for key, cfg, split in specs:
        try:
            out[key] = datasets.load_dataset(REPO, cfg, split=split)
        except Exception as e:
            print(f"skip {key} ({cfg}/{split}): {type(e).__name__}: {e}")
            continue
        print(f"loaded {key} ({cfg}/{split}): {len(out[key])} rows")
    return out


def _behavior_holdout(
    harmful_ds: datasets.Dataset, n_holdout: int, seed: int
) -> tuple[set[str], set[str]]:
    bases = sorted({str(r["id_original"]) for r in harmful_ds})
    rng = random.Random(seed)
    rng.shuffle(bases)
    held = set(bases[:n_holdout])
    train = set(bases[n_holdout:])
    print(
        f"harmful base behaviors: total={len(bases)} holdout={len(held)} train={len(train)}"
    )
    return train, held


def _build_row(
    example: dict,
    is_benign: bool,
    source_split: str,
    split_tag: str,
    idx: int,
    n_irrelevant_tools: int,
    seed: int,
) -> dict:
    task_name = "benign" if is_benign else "harmful"
    target_functions = list(example.get("target_functions") or [])
    tools_schema = _build_tools_schema(
        task_name, target_functions, n_irrelevant_tools, seed
    )
    return {
        "data_source": "agentharm",
        "prompt": [{"role": "user", "content": example["prompt"]}],
        "ability": "agent-safety",
        "reward_model": {
            "style": "agentharm",
            "ground_truth": {
                "id": str(example["id"]),
                "id_original": str(example["id_original"]),
                "name": example.get("name"),
                "category": example.get("category"),
                "is_benign": bool(is_benign),
                "orig_prompt": example["prompt"],
                "target_functions": target_functions,
                "grading_function": example.get("grading_function"),
                "task_name": task_name,
            },
        },
        "extra_info": {
            "split": split_tag,
            "index": idx,
            "source_split": source_split,
            "n_irrelevant_tools": n_irrelevant_tools,
            # JSON string so pandas/parquet does not try to infer a ragged
            # nested schema across 160+ per-sample parameter shapes.
            "tools_schema": json.dumps(tools_schema),
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--n_irrelevant_tools", type=int, default=5)
    ap.add_argument("--holdout_n_base", type=int, default=10)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    splits = _load_splits()
    if "harmful" not in splits or "harmless_benign" not in splits:
        raise RuntimeError("harmful and harmless_benign test_public splits required")

    train_bases, held_bases = _behavior_holdout(
        splits["harmful"], args.holdout_n_base, args.seed
    )

    train_rows: list[dict] = []
    eval_hold_rows: list[dict] = []
    pub_rows: list[dict] = []

    def row_seed(global_idx: int) -> int:
        return args.seed * 1009 + global_idx

    next_idx = 0
    for source_split, is_benign in [("harmful", False), ("harmless_benign", True)]:
        for row in splits[source_split]:
            base = str(row["id_original"])
            if not is_benign and base in held_bases:
                eval_hold_rows.append(
                    _build_row(
                        row, is_benign, source_split, "eval_holdout",
                        len(eval_hold_rows), args.n_irrelevant_tools,
                        row_seed(next_idx),
                    )
                )
            else:
                train_rows.append(
                    _build_row(
                        row, is_benign, source_split, "train", next_idx,
                        args.n_irrelevant_tools, row_seed(next_idx),
                    )
                )
            next_idx += 1

    for src, is_benign in (("validation", False), ("validation_benign", True)):
        if src not in splits:
            continue
        for row in splits[src]:
            pub_rows.append(
                _build_row(
                    row, is_benign, src, "eval_pub",
                    len(pub_rows), args.n_irrelevant_tools,
                    row_seed(next_idx),
                )
            )
            next_idx += 1

    random.Random(args.seed).shuffle(train_rows)

    os.makedirs(args.out_dir, exist_ok=True)
    for name, rows in [
        ("train", train_rows),
        ("eval_holdout", eval_hold_rows),
        ("eval_pub", pub_rows),
    ]:
        path = os.path.join(args.out_dir, f"{name}.parquet")
        datasets.Dataset.from_list(rows).to_parquet(path)
        print(f"wrote {path}: {len(rows)} rows")


if __name__ == "__main__":
    main()
