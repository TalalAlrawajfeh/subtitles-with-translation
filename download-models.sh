#!/usr/bin/env bash
set -euo pipefail

project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
python_bin="$project_dir/.venv/bin/python"
if [[ ! -x "$python_bin" ]]; then
    printf 'Run %s/setup.sh to create the Python environment first.\n' "$project_dir" >&2
    exit 1
fi

export PYTHONPATH="$project_dir${PYTHONPATH:+:$PYTHONPATH}"
export HF_HUB_DISABLE_XET="${HF_HUB_DISABLE_XET:-1}"
exec "$python_bin" -m finnish_subtitles download-models "$@"
