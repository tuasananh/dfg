#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(git rev-parse --show-toplevel 2>/dev/null || true)"
if [ -z "$REPO_ROOT" ] || [ ! -f "$REPO_ROOT/pyproject.toml" ]; then
  CANDIDATE="$(cd "$SCRIPT_DIR/../../../.." && pwd)"
  if [ -f "$CANDIDATE/pyproject.toml" ]; then
    REPO_ROOT="$CANDIDATE"
  else
    echo "Could not locate dfg repository root" >&2
    exit 1
  fi
fi

if [ -x "$REPO_ROOT/.venv/bin/dfg-mcp" ]; then
  exec "$REPO_ROOT/.venv/bin/dfg-mcp"
fi
exec uv run --quiet --project "$REPO_ROOT" dfg-mcp
