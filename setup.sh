#!/usr/bin/env bash
set -euo pipefail

project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
python_bin="${PYTHON:-python3}"

for program in "$python_bin" ffmpeg ffprobe; do
    if ! command -v "$program" >/dev/null 2>&1; then
        printf 'Missing %s. Install Python 3.10+ and FFmpeg before running setup.\n' "$program" >&2
        exit 1
    fi
done

"$python_bin" -m venv "$project_dir/.venv"
"$project_dir/.venv/bin/python" -m pip install -r "$project_dir/requirements.txt"
"$project_dir/download-models.sh"
