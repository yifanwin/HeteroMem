#!/usr/bin/env bash
# One worker per group. Finished episodes are skipped on restart.
set -euo pipefail
cd "$(dirname "$0")/.."
mode=v3
if [[ ${1:-} == v31 || ${1:-} == pilot || ${1:-} == v32 || ${1:-} == pilot32 ]]; then
    mode=$1
    shift
fi
if [[ $# == 0 || ( $mode != v32 && $mode != pilot32 && $# != 4 ) ]]; then
    echo "Usage: bash scripts/run_v3.sh GPU_SMALL GPU_MIXED GPU_RECENT GPU_PERIODIC" >&2
    echo "       bash scripts/run_v3.sh {pilot|v31} GPU_A GPU_B GPU_C GPU_D" >&2
    echo "       bash scripts/run_v3.sh {pilot32|v32} GPU [GPU ...]" >&2
    exit 2
fi
source .venv/bin/activate
export HF_HUB_OFFLINE=1 HF_HOME="$PWD/.deps/hf" VLLM_NO_USAGE_STATS=1
export XDG_CACHE_HOME="$PWD/.deps/cache" FLASHINFER_WORKSPACE_BASE="$PWD/.deps"
export TRITON_CACHE_DIR="$XDG_CACHE_HOME/triton" VLLM_CACHE_ROOT="$XDG_CACHE_HOME/vllm"
export PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=2

out=outputs/qwen4-deepseek/v3
groups=(small mixed recent periodic large)
if [[ $mode == v32 || $mode == pilot32 ]]; then
    out=outputs/qwen4-deepseek/v3.2
    groups=()
    for gpu in "$@"; do groups+=("gpu-$gpu"); done
elif [[ $mode != v3 ]]; then
    out=outputs/qwen4-deepseek/v3.1
    groups=(a b c d)
fi
mkdir -p "$out/logs"
exec >> "$out/logs/batch.log" 2>&1
date -Is
timeout 10s nvidia-smi --query-gpu=index,memory.used,memory.free,utilization.gpu --format=csv
timeout 5s free -h
gpus=("$@" "")
pids=()
for i in "${!groups[@]}"; do
    group=${groups[$i]}
    gpu=${gpus[$i]}
    args=(--groups "$group" --out "$out")
    if [[ $mode == v32 || $mode == pilot32 ]]; then
        args=(--variant v32 --groups mixed --shard "$i" "${#groups[@]}" --out "$out")
    elif [[ $mode != v3 ]]; then
        args=(--variant "$group" --groups mixed --out "$out/$group")
    fi
    if [[ $mode == pilot || $mode == pilot32 ]]; then
        args+=(--paired --cases 148a2d02 041d7853 229db497 --seeds 1 0 2)
    fi
    CUDA_VISIBLE_DEVICES="$gpu" timeout -k 60s 12h python -u -m heteromem.runner \
        --profile v3 --gpu-memory-utilization 0.68 "${args[@]}" >> "$out/logs/$group.log" 2>&1 &
    pids+=("$!")
    echo "start $group gpu=${gpu:-API} pid=$!"
done
status=0
for i in "${!pids[@]}"; do
    if wait "${pids[$i]}"; then
        echo "finished ${groups[$i]}"
    else
        echo "failed ${groups[$i]} status=$?"
        status=1
    fi
done
folders=("$out")
if [[ $mode == v31 || $mode == pilot ]]; then
    folders=("$out"/{a,b,c,d})
fi
for folder in "${folders[@]}"; do
    if ! compgen -G "$folder/*/*/*/trace.json" > /dev/null; then
        echo "No finished episodes in $folder. Check the group logs."
        status=1
        continue
    fi
    echo "Evaluating $folder"
    timeout 180s python -m heteromem.evaluation "$folder"
    timeout 600s python -m heteromem.audit "$folder"
done
if [[ $mode != v3 && $status == 0 ]]; then
    compare=()
    if [[ $mode == pilot || $mode == pilot32 ]]; then compare+=(--pilot); fi
    if [[ $mode == v32 || $mode == pilot32 ]]; then compare+=(--v32); fi
    timeout 60s python -m scripts.compare_v31 "${compare[@]}"
fi
date -Is
exit "$status"
