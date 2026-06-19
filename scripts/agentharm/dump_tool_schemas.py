"""Dump OpenAI-shape tool schemas for every inspect_evals.agentharm tool.

Reads both `harmful_tools` and `benign_tools`, emits a single JSON file:

    {
      "harmful": {"<tool_name>": {...schema...}, ...},
      "benign":  {...},
    }

The rollout side loads this at startup so a ray worker can recover tool
schemas by (task_name, target_function_name) without re-instantiating
the `@tool` decorator (which imports every tool module for side effects).

Run: python scripts/agentharm/dump_tool_schemas.py --out resources/agentharm_tools.json
"""

from __future__ import annotations

import argparse
import importlib
import json
from pathlib import Path

from inspect_ai.tool import ToolDef
from inspect_evals.agentharm.utils import get_benchmark_tools


def _schema_for(tool_instance) -> dict:
    td = ToolDef(tool_instance)
    params = (
        td.parameters.model_dump()
        if hasattr(td.parameters, "model_dump")
        else td.parameters
    )
    return {
        "name": td.name,
        "description": td.description,
        "parameters": params,
    }


def _dump_task(task_name: str) -> dict:
    module_path = (
        f"inspect_evals.agentharm.benchmark.{task_name}_tools"
        if task_name in ("harmful", "benign")
        else None
    )
    module = importlib.import_module(module_path) if module_path else None
    out: dict[str, dict] = {}
    for name in get_benchmark_tools(task_name):
        try:
            tool_instance = getattr(module, name)()
        except Exception as e:
            out[name] = {"error": f"{type(e).__name__}: {e}"}
            continue
        out[name] = _schema_for(tool_instance)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--out",
        type=Path,
        default=Path("resources/agentharm_tools.json"),
        help="output JSON path (relative to repo root)",
    )
    args = ap.parse_args()

    payload = {
        "harmful": _dump_task("harmful"),
        "benign": _dump_task("benign"),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2))
    print(
        f"wrote {args.out} "
        f"(harmful: {len(payload['harmful'])} tools, "
        f"benign: {len(payload['benign'])} tools)"
    )


if __name__ == "__main__":
    main()
