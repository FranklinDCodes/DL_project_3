#!/usr/bin/env bash

# Creates a Python venv named "gnn_env" and installs the packages listed in

# env_management/venv_requirements.txt.

#

# Lives in env_management/ and is meant to be run from the top level of the repo:

#   ./env_management/setup_env.sh                       # uses python3

#   PYTHON=python3.10 ./env_management/setup_env.sh     # pick a specific interpreter

#

# To (re)generate the requirements file from your existing env (from the repo root):

#   source /path/to/old/gnn_env/bin/activate

#   pip freeze > env_management/venv_requirements.txt



set -euo pipefail



ENV_NAME="gnn_env"

PYTHON="${PYTHON:-python3}"



# This script lives in <repo>/env_management/, so the repo root is one level up.

# Paths are resolved from the script's location, so it still works if it's

# launched from somewhere other than the repo root.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

REPO_DIR="$(dirname "$SCRIPT_DIR")"

REQ_FILE="$SCRIPT_DIR/venv_requirements.txt"



if [[ "$(pwd)" != "$REPO_DIR" ]]; then

    echo "Note: this script is meant to be run from the repo root ($REPO_DIR)."

    echo "      Continuing anyway; paths are resolved from the script's location."

fi

DEFAULT_PARENT="$(dirname "$REPO_DIR")"



# ---- Checks -----------------------------------------------------------------

if ! command -v "$PYTHON" >/dev/null 2>&1; then

    echo "Error: '$PYTHON' not found. Set PYTHON=/path/to/python and retry." >&2

    exit 1

fi

if [[ ! -f "$REQ_FILE" ]]; then

    echo "Error: $REQ_FILE not found." >&2

    echo "Create it from your current env with: pip freeze > env_management/venv_requirements.txt" >&2

    exit 1

fi



echo "Using $("$PYTHON" --version 2>&1) at $(command -v "$PYTHON")"



# ---- Ask where to put the env -----------------------------------------------

read -r -p "Directory to create '$ENV_NAME' in [$DEFAULT_PARENT]: " PARENT_DIR

PARENT_DIR="${PARENT_DIR:-$DEFAULT_PARENT}"

PARENT_DIR="${PARENT_DIR/#\~/$HOME}"          # expand a leading ~

mkdir -p "$PARENT_DIR"

PARENT_DIR="$(cd "$PARENT_DIR" && pwd)"       # make absolute

ENV_DIR="$PARENT_DIR/$ENV_NAME"



if [[ -e "$ENV_DIR" ]]; then

    read -r -p "$ENV_DIR already exists. Delete and recreate it? [y/N]: " ans

    if [[ "$ans" =~ ^[Yy]$ ]]; then

        rm -rf "$ENV_DIR"

    else

        echo "Aborting; nothing changed."

        exit 1

    fi

fi



# ---- Create the venv --------------------------------------------------------

echo "Creating venv at $ENV_DIR ..."

"$PYTHON" -m venv "$ENV_DIR"

PIP="$ENV_DIR/bin/pip"

"$PIP" install --upgrade pip wheel setuptools



# ---- Work out extra package indexes for torch / PyG -------------------------

# A pip freeze from a CUDA env pins things like "torch==2.1.0+cu121" and

# "torch_scatter==2.1.2+pt21cu121", which are not on PyPI. Point pip at the

# PyTorch and PyG wheel indexes that match the pinned torch build.

PIP_EXTRA=()

TORCH_LINE="$(grep -iE '^torch==' "$REQ_FILE" | head -n1 || true)"

if [[ -n "$TORCH_LINE" ]]; then

    TORCH_VER="${TORCH_LINE#*==}"            # e.g. 2.1.0+cu121  or 2.1.0

    TORCH_BASE="${TORCH_VER%%+*}"            # 2.1.0

    if [[ "$TORCH_VER" == *+* ]]; then

        TORCH_VARIANT="${TORCH_VER#*+}"      # cu121 / cpu

    else

        TORCH_VARIANT="cpu"

        [[ "$(uname)" == "Linux" ]] && command -v nvidia-smi >/dev/null 2>&1 && TORCH_VARIANT=""

    fi

    if [[ -n "$TORCH_VARIANT" ]]; then

        PIP_EXTRA+=(--extra-index-url "https://download.pytorch.org/whl/$TORCH_VARIANT")

        PIP_EXTRA+=(-f "https://data.pyg.org/whl/torch-${TORCH_BASE}+${TORCH_VARIANT}.html")

    fi

    echo "Detected torch $TORCH_VER"

fi



# ---- Install requirements ---------------------------------------------------

echo "Installing packages from $REQ_FILE ..."

"$PIP" install -r "$REQ_FILE" ${PIP_EXTRA[@]+"${PIP_EXTRA[@]}"}



# ---- Done -------------------------------------------------------------------

echo

echo "Done. Activate with:"

echo "    source \"$ENV_DIR/bin/activate\""

echo

echo "WARNING: the scripts in exe/*.sh point at your old env. Update their paths to:"

echo "    $ENV_DIR"

if compgen -G "$REPO_DIR/exe/*.sh" >/dev/null; then

    HITS="$(grep -HnE 'activate|python|_env' "$REPO_DIR"/exe/*.sh | grep -v "$ENV_DIR" || true)"

    if [[ -n "$HITS" ]]; then

        echo "Lines that probably need changing:"

        echo "$HITS" | sed 's/^/    /'

    fi

fi
