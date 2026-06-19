# ruff: noqa: F401
#
# This is a trimmed registry for the RSPO release: only the AgentHarm benchmark
# is vendored here (the full inspect_evals registry of 100+ benchmarks is not).
# inspect_ai loads this module via the `inspect_evals` entry point so that the
# `inspect eval inspect_evals/agentharm` task spec resolves.

from inspect_evals.agentharm import agentharm, agentharm_benign
