#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../../.."
export PYTHONPATH="src:${MANGO_DEPS:-/home/lyc/.cache/fruit_sorting/mango_real_scans}"
export MUJOCO_GL=osmesa
export LD_LIBRARY_PATH="${DAY9_OSMESA:-/home/lyc/anaconda3/envs/fruit_mujoco/lib/osmesa}"
export LP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg
sim=${DAY9_PYTHON:-/home/lyc/anaconda3/envs/fruit_mujoco/bin/python}
ffmpeg=${DAY9_FFMPEG:-/home/lyc/anaconda3/envs/dff/bin/ffmpeg}
ffprobe=${DAY9_FFPROBE:-/home/lyc/anaconda3/envs/dff/bin/ffprobe}
out=${1:-"outputs/sharpa/mango_system_validation/reproduce_$(date +%Y%m%d_%H%M%S)"}
mango=scripts/sharpa/mango
mkdir -p "$(dirname "$out")"
mkdir "$out"
mkdir "$out/logs"
"$sim" "$mango/day9_system.py" freeze --output "$out"

run_case() {
    local group=$1 condition=$2 strategy=$3 status=0
    "$sim" "$mango/day9_system.py" run --output "$out/${group}_runs" --case "$condition" --strategy "$strategy" \
        > "$out/logs/${group}_${condition}_${strategy}.log" 2>&1 || status=$?
    local result=("$out/${group}_runs/${condition}_${strategy}_"*/safety_evidence.json)
    [[ $status -le 1 && ${#result[@]} -eq 1 && -s "${result[0]}" ]]
}

wait_jobs() {
    local job failed=0
    for job in "$@"; do wait "$job" || failed=1; done
    return "$failed"
}

jobs=()
for condition in nominal xy_shift yaw_shift light_appearance partial_occlusion nominal_repeat; do
    run_case scenario "$condition" tactile &
    jobs+=("$!")
done
for condition in depth_lost unreachable_ik probe_timeout hold_slip force_trip bad_bin_verification stale_duplicate; do
    run_case fault "$condition" tactile &
    jobs+=("$!")
done
wait_jobs "${jobs[@]}"
run_case candidate nominal relief
"$sim" "$mango/day9_evaluate.py" --output "$out"

run=("$out"/scenario_runs/nominal_tactile_*)
"$sim" "$mango/continuous_replay.py" "${run[0]}" --fps 15 --ffmpeg "$ffmpeg"
"$sim" "$mango/verify_continuous_sorting.py" --trial "${run[0]}" --require-video \
    --ffprobe "$ffprobe" --report "$out/nominal_independent_video.json"
"$sim" "$mango/day9_video.py" --run "${run[0]}" --output "$out/nominal_demo.mp4" --ffmpeg "$ffmpeg"
"$sim" - "$out/acceptance.json" <<'PYCODE'
import json
import sys

with open(sys.argv[1]) as file:
    result = json.load(file)
primary = set(result["primary_case_ids"])
scenarios = [run for run in result["runs"] if run["case"] in primary and run["strategy"] == "tactile"]
assert len(scenarios) == len(primary) and all(run["workflow_accepted"] for run in scenarios)
assert result["deterministic_nominal_repeat"]["repeated_exactly"]
assert len(result["fault_validation"]) == 7 and all(fault["passed"] for fault in result["fault_validation"].values())
PYCODE
printf 'Day 9 results written to %s\n' "$out"
