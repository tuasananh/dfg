---
name: stage-review-protocol
description: >-
  Defines the multi-agent diff audit, severity classification, and fix-verify gate between project stages.
  Use after implementing and committing a project stage to conduct a multi-agent
  code, math, and verification review and drive fixes to completion.
---

# Multi-Agent Stage Review Protocol

Run this procedure at the end of every stage before moving to the next stage.

## 1. Inspect Stage Commits
Gather exact commits introduced in the stage:
```bash
git status -s
git log --oneline -n 15
git diff <stage_start_ref>..HEAD --stat
```

## 2. Parallel Reviewer Checklist
Each reviewer in the spawned team audits its assigned scope:
- **Correctness & Math**: tensor shapes, coordinate normalization, loss gradients, clip-split isolation, boundary padding, numerical stability (`bf16` vs `fp32`).
- **Architecture & Code Quality**: adherence to `AGENTS.md`, no duplicated helpers, shallow single-purpose functions, typed signatures, clean docstrings.
- **Verification & Hygiene**: run `uv run pytest ... -v` and `uv run ruff check src tests`; confirm zero untracked artifacts or ignored blobs committed.

## 3. Reporting Findings
Classify every finding strictly as:
- `CRITICAL` (blocks next stage: wrong math/shape, data leakage, failing tests, OOM/crash)
- `MAJOR` (design flaw, duplicated logic, missing edge-case check, resource leak)
- `MINOR` (clarity, naming, docstring polish)

Cite exact file paths, line numbers, and reproducible command output for each finding.

## 4. Fix & Re-Verify Loop
1. Fix all `CRITICAL` and `MAJOR` findings (plus quick `MINOR` cleanups).
2. Commit fixes with clean `fix(...): ...` commit messages.
3. Re-run the full verification gate (`pytest` + `ruff` + smoke checks) and confirm zero remaining blockers.
