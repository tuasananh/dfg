#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../../../.." && pwd)"
if [ -x "$REPO_ROOT/.venv/bin/dfg-mcp" ]; then
  exec "$REPO_ROOT/.venv/bin/dfg-mcp"
fi
exec uv run --quiet --project "$REPO_ROOT" dfg-mcp
