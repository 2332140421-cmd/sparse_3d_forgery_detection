#!/usr/bin/env bash
set -euo pipefail
base=/media/njupt/8FCD3869E2FAB06F/chenyh
prep="$base/data/sparse_3d_forgery_detection/derived/pvst_diffueraser_relayformer_preparation_v1"
out="$base/data/sparse_3d_forgery_detection/derived/pvst_diffueraser_relayformer_matched_v1"
project="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
mkdir -p "$out"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4
export PYTHONPATH="$prep/dependencies/python:$base/envs/v8-ainpaint-packages:$base/envs/rgbd-packages:$project"
tag="$(date +%Y%m%dT%H%M%S)_$$"
set +e
"$base/envs/v8/bin/python" -u -m research_tools.xyz_pilot.relayformer_matched "$@" 2>&1 | tee "$out/$tag.log"
codes=("${PIPESTATUS[@]}")
set -e
printf '%s\n' "${codes[0]}" > "$out/$tag.exit_code"
(( codes[0] == 0 )) || exit "${codes[0]}"
exit "${codes[1]}"
