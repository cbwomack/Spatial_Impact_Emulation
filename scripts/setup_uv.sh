#!/usr/bin/env bash
# Create the uv environment (.venv) and register it as a Jupyter kernel.
# Alternative to: conda env create -f environment.yaml
set -euo pipefail

cd "$(dirname "$0")/.."

if ! command -v uv >/dev/null 2>&1; then
    echo "uv not found. Install it with: curl -LsSf https://astral.sh/uv/install.sh | sh" >&2
    exit 1
fi

uv sync --frozen
uv run python -m ipykernel install --user \
    --name spatial-impact-emulation-uv \
    --display-name "Python (spatial-impact-emulation, uv)"

echo "Done. Activate with: source .venv/bin/activate (or prefix commands with 'uv run')."
