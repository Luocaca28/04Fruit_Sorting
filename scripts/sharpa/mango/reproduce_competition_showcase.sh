#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../../.."

export PYTHONPATH="$PWD/src${MANGO_DEPS:+:$MANGO_DEPS}${PYTHONPATH:+:$PYTHONPATH}"
export MUJOCO_GL="${MUJOCO_GL:-osmesa}"
if [[ "$MUJOCO_GL" == osmesa ]]; then
    if [[ -n "${DAY9_OSMESA:-}" ]]; then
        export LD_LIBRARY_PATH="$DAY9_OSMESA${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    fi
    export LP_NUM_THREADS="${LP_NUM_THREADS:-2}"
fi
export OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg

sim=${DAY9_PYTHON:-python3}
ffmpeg=${DAY9_FFMPEG:-ffmpeg}
ffprobe=${DAY9_FFPROBE:-ffprobe}
out=${1:-outputs/sharpa/competition_showcase}
stage=${2:-all}
mango=scripts/sharpa/mango

if [[ "$stage" != verify ]]; then
    "$sim" "$mango/competition_showcase.py" "$stage" --output "$out" --ffmpeg "$ffmpeg"
fi
if [[ "$stage" == all || "$stage" == verify ]]; then
    "$sim" "$mango/verify_competition_showcase.py" --output "$out" --ffmpeg "$ffmpeg" --ffprobe "$ffprobe"
fi
