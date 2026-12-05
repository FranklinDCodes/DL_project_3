#!/usr/bin/env bash
# Run the GraphAny baseline from the pinned submodule, inside its own conda env.
#
# Usage: bash scripts/run_graphany.sh graphany.env [extra hydra overrides...]
#
# Writes results/graphany/<timestamp>/{run.log,meta.json}. meta.json records the exact
# GraphAny commit, whether the submodule had local changes, and the command that ran.
set -euo pipefail

ENV_FILE="${1:?usage: run_graphany.sh <env-file> [hydra overrides...]}"
shift

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
GA_DIR="$ROOT/third_party/GraphAny"

[[ -f "$ENV_FILE" ]] || { echo "Env file not found: $ENV_FILE" >&2; exit 1; }
set -a; source "$ENV_FILE"; set +a

# Refuse to start with unset values, same convention as the training config.
missing=()
for v in GRAPHANY_CONDA_ENV GRAPHANY_DATASET GRAPHANY_ARGS GRAPHANY_RESULT_KEY; do
  [[ "${!v:-???}" == "???" ]] && missing+=("$v")
done
if ((${#missing[@]})); then
  echo "These values in $ENV_FILE are still '???' and must be set:" >&2
  printf '  %s\n' "${missing[@]}" >&2
  exit 1
fi

[[ -f "$GA_DIR/graphany/run.py" ]] || {
  echo "GraphAny submodule is empty. Run: git submodule update --init --recursive" >&2; exit 1; }
command -v conda >/dev/null || { echo "conda not found on PATH" >&2; exit 1; }

STAMP="$(date +%Y_%m_%d_%H_%M_%S)"
OUT="$ROOT/results/graphany/$STAMP"
mkdir -p "$OUT"

GA_SHA="$(git -C "$GA_DIR" rev-parse HEAD)"
GA_DIRTY="$(git -C "$GA_DIR" status --porcelain | wc -l | tr -d ' ')"
echo "GraphAny commit: $GA_SHA (uncommitted changes: $GA_DIRTY files)"

# GRAPHANY_ARGS is deliberately word-split into separate Hydra overrides.
# shellcheck disable=SC2206
cmd=(conda run --no-capture-output -n "$GRAPHANY_CONDA_ENV"
     python graphany/run.py "dataset=$GRAPHANY_DATASET" $GRAPHANY_ARGS "$@")

# GraphAny resolves its configs relative to its own root, so run from inside it.
set +e
(cd "$GA_DIR" && "${cmd[@]}") 2>&1 | tee "$OUT/run.log"
status=${PIPESTATUS[0]}
set -e

STAMP="$STAMP" GA_SHA="$GA_SHA" GA_DIRTY="$GA_DIRTY" STATUS="$status" CMD="${cmd[*]}" \
python3 - "$OUT/meta.json" <<'PY'
import json, os, sys
meta = {
    "timestamp": os.environ["STAMP"],
    "graphany_commit": os.environ["GA_SHA"],
    "graphany_uncommitted_files": int(os.environ["GA_DIRTY"]),
    "dataset": os.environ["GRAPHANY_DATASET"],
    "result_key": os.environ["GRAPHANY_RESULT_KEY"],
    "command": os.environ["CMD"],
    "exit_code": int(os.environ["STATUS"]),
}
with open(sys.argv[1], "w") as f:
    json.dump(meta, f, indent=2)
PY

if ((status != 0)); then
  echo "GraphAny exited with status $status. Log: $OUT/run.log" >&2
  exit "$status"
fi
echo "Saved: $OUT"
