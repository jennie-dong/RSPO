# NOTICE

This repository vendors third-party code.

## `inspect_evals/`

Hardcoded copy of https://github.com/UKGovernmentBEIS/inspect_evals at
tag `v0.7.0` (commit `d7df431d Release v0.7.0 (#1377)`). Pulled on
2026-04-23. The upstream `.git` and `.github/` directories were stripped
at vendor time.

Licence: MIT (see `inspect_evals/LICENSE`).

**Maintenance policy**: treat this directory as mutable. Local edits
land directly here and are the live source for the editable install
(`pip install -e inspect_evals/`). When upstream releases a newer
version that we want to pick up, do a three-way merge manually —
do not blow the directory away without a diff pass.

## Other third-party code

- `verl/` (Volcengine veRL) is inherited from upstream Tree-GRPO, which
  carries it as source (not a submodule). Licence: Apache-2.0.
- `search_r1/` (Search-R1 agent code) is inherited from upstream
  Tree-GRPO, who vendored it from
  https://github.com/PeterGriffinJin/Search-R1. Licence: Apache-2.0.
