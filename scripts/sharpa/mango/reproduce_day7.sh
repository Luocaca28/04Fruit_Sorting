#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../../.."
export PYTHONPATH="src:${MANGO_DEPS:-/home/lyc/.cache/fruit_sorting/mango_real_scans}"
export MUJOCO_GL=osmesa
export LD_LIBRARY_PATH="${DAY7_OSMESA:-/home/lyc/anaconda3/envs/fruit_mujoco/lib/osmesa}"
export LP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
sim_python=${DAY7_PYTHON:-/home/lyc/anaconda3/envs/fruit_mujoco/bin/python}
ffmpeg=${DAY7_FFMPEG:-/home/lyc/anaconda3/envs/dff/bin/ffmpeg}
output=${1:-"outputs/sharpa/mango_tactile_ablation/reproduce_$(date +%Y%m%d_%H%M%S)"}
mkdir -p "$(dirname "$output")"
mkdir "$output"
mkdir "$output/logs"

run_one() {
    local group=$1 condition=$2 strategy=$3 status=0
    "$sim_python" scripts/sharpa/mango/day7_grasp.py --root "$output/$group" \
        --condition "$condition" --strategy "$strategy" \
        > "$output/logs/${group}_${condition}_${strategy}.log" 2>&1 || status=$?
    local matches=("$output/$group/${condition}_${strategy}_"*/summary.json)
    if [[ $status -gt 1 || ${#matches[@]} -ne 1 || ! -s "${matches[0]}" ]]; then
        printf 'Missing physical result for %s/%s/%s\n' "$group" "$condition" "$strategy" >&2
        return 1
    fi
}

wait_jobs() {
    local job failed=0
    for job in "$@"; do wait "$job" || failed=1; done
    return "$failed"
}

for group in entry_runs p0_runs robustness_runs; do
    jobs=()
    case "$group" in
        entry_runs) conditions=(nominal) ;;
        p0_runs) conditions=(xy_day6 xy_reverse yaw_plus yaw_minus vision_bias) ;;
        robustness_runs) conditions=(friction_low) ;;
    esac
    for condition in "${conditions[@]}"; do
        for strategy in fixed tactile; do
            run_one "$group" "$condition" "$strategy" &
            jobs+=("$!")
        done
    done
    wait_jobs "${jobs[@]}"
done

run_one repeat_runs nominal tactile
"$sim_python" scripts/sharpa/mango/day7_analysis.py "$output" --runs \
    "$output"/{entry_runs,p0_runs,robustness_runs}/* --repeat "$output"/repeat_runs/nominal_tactile_*
"$sim_python" scripts/sharpa/mango/day7_scan003_diagnostic.py "$output/scan003" \
    --history outputs/sharpa/mango_real_scan_grasping/recheck_20261120_210247

job_ids=()
for run in "$output"/entry_runs/*; do
    "$sim_python" scripts/sharpa/mango/continuous_replay.py "$run" --fps 15 --ffmpeg "$ffmpeg" &
    job_ids+=("$!")
done
wait_jobs "${job_ids[@]}"
"$ffmpeg" -hide_banner -loglevel error -n \
    -i "$output"/entry_runs/nominal_fixed_*/continuous_sorting.mp4 \
    -i "$output"/entry_runs/nominal_tactile_*/continuous_sorting.mp4 \
    -filter_complex '[0:v]scale=768:-2,pad=iw:ih+34:0:34:color=black,drawtext=fontfile=/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf:text=A FIXED:x=12:y=8:fontsize=20:fontcolor=white[a];[1:v]scale=768:-2,pad=iw:ih+34:0:34:color=black,drawtext=fontfile=/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf:text=B TACTILE:x=12:y=8:fontsize=20:fontcolor=white[b];[a][b]hstack' \
    -an -c:v libx264 -threads 4 -preset fast -crf 20 -pix_fmt yuv420p -movflags +faststart \
    "$output/nominal_ab_comparison.mp4"
printf 'Day 7 results written to %s\n' "$output"
