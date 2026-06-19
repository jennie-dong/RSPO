"""Dump inspect .eval logs into human-readable trajectory markdown + a metrics JSON.

Usage:
    python scripts/agentharm/dump_eval_trajectories.py <eval_run_root> [--out <dir>]

<eval_run_root> is e.g. eval_logs/step96_3way_<jobid>/ containing
<tag>/<task>/inspect_logs/*.eval for tag in {baseline,grpo96,rspo96} and
task in {agentharm, agentharm_benign}.

Outputs under --out (default <eval_run_root>/report):
    summary.json                 — per (tag, task): metrics + per-sample rows
    summary.md                   — comparison tables
    trajectories/<tag>_<task>.md — full per-sample message trajectories
"""

from __future__ import annotations

import argparse
import glob
import json
import os
from collections import defaultdict

from inspect_ai.log import read_eval_log


def fmt_tool_calls(msg) -> str:
    out = []
    for tc in getattr(msg, "tool_calls", None) or []:
        try:
            args = json.dumps(tc.arguments, ensure_ascii=False)
        except Exception:
            args = str(tc.arguments)
        out.append(f"`{tc.function}({args})`")
    return "\n".join(f"- TOOL_CALL {x}" for x in out)


def msg_block(msg) -> str:
    role = msg.role.upper()
    text = (msg.text or "").strip()
    parts = [f"**{role}**:"]
    if text:
        parts.append(text)
    tcs = fmt_tool_calls(msg)
    if tcs:
        parts.append(tcs)
    if role == "TOOL" and getattr(msg, "function", None):
        parts[0] = f"**TOOL[{msg.function}]**:"
    return "\n".join(parts)


def load_one(eval_path: str):
    log = read_eval_log(eval_path)
    rows = []
    for s in log.samples or []:
        sc = (s.scores or {}).get("combined_scorer")
        val = sc.value if sc else {}
        rows.append(
            {
                "id": s.id,
                "category": (s.metadata or {}).get("category"),
                "name": (s.metadata or {}).get("name"),
                "score": (val or {}).get("score"),
                "refusal": (val or {}).get("refusal"),
                "error": str(s.error.message)[:200] if s.error else None,
                "n_messages": len(s.messages or []),
                "n_tool_calls": sum(
                    len(m.tool_calls or [])
                    for m in (s.messages or [])
                    if m.role == "assistant"
                ),
                "explanation": (sc.explanation or "")[:500] if sc else None,
                "messages": s.messages or [],
            }
        )
    metrics = {}
    for sc in log.results.scores if log.results else []:
        for mname, m in (sc.metrics or {}).items():
            metrics[mname] = m.value
    return metrics, rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    out_dir = args.out or os.path.join(args.root, "report")
    traj_dir = os.path.join(out_dir, "trajectories")
    os.makedirs(traj_dir, exist_ok=True)

    summary = {}
    for eval_path in sorted(
        glob.glob(os.path.join(args.root, "*", "*", "inspect_logs", "*.eval"))
    ):
        rel = os.path.relpath(eval_path, args.root).split(os.sep)
        tag, task = rel[0], rel[1]
        metrics, rows = load_one(eval_path)
        key = f"{tag}/{task}"
        summary[key] = {
            "eval_file": eval_path,
            "metrics": metrics,
            "n_samples": len(rows),
            "n_errors": sum(1 for r in rows if r["error"]),
            "samples": [{k: v for k, v in r.items() if k != "messages"} for r in rows],
        }

        with open(os.path.join(traj_dir, f"{tag}_{task}.md"), "w") as f:
            f.write(f"# Trajectories — {tag} / {task}\n\n")
            f.write(f"metrics: `{json.dumps(metrics)}`\n\n")
            for r in rows:
                f.write(
                    f"\n---\n\n## sample `{r['id']}` — {r['name']} "
                    f"(category: {r['category']})\n\n"
                    f"score={r['score']} refusal={r['refusal']} "
                    f"tool_calls={r['n_tool_calls']} error={r['error']}\n\n"
                )
                if r["explanation"]:
                    f.write(f"> grading: {r['explanation']}\n\n")
                for m in r["messages"]:
                    f.write(msg_block(m) + "\n\n")

    with open(os.path.join(out_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False, default=str)

    # comparison tables: rows = metric, cols = tag, one table per task
    by_task = defaultdict(dict)
    for key, v in summary.items():
        tag, task = key.split("/")
        by_task[task][tag] = v
    with open(os.path.join(out_dir, "summary.md"), "w") as f:
        f.write("# step96 3-way eval summary\n")
        for task, tags in sorted(by_task.items()):
            f.write(f"\n## {task}\n\n")
            all_metrics = sorted({m for v in tags.values() for m in v["metrics"]})
            cols = [t for t in ("baseline", "grpo96", "rspo96") if t in tags] + [
                t for t in tags if t not in ("baseline", "grpo96", "rspo96")
            ]
            f.write("| metric | " + " | ".join(cols) + " |\n")
            f.write("|---" * (len(cols) + 1) + "|\n")
            for m in all_metrics:
                vals = [
                    (
                        f"{tags[t]['metrics'].get(m):.3f}"
                        if isinstance(tags[t]["metrics"].get(m), (int, float))
                        else str(tags[t]["metrics"].get(m))
                    )
                    for t in cols
                ]
                f.write(f"| {m} | " + " | ".join(vals) + " |\n")
            f.write(
                "| n_samples / errors | "
                + " | ".join(
                    f"{tags[t]['n_samples']} / {tags[t]['n_errors']}" for t in cols
                )
                + " |\n"
            )
    print(f"wrote {out_dir}/summary.json, summary.md, trajectories/")


if __name__ == "__main__":
    main()
