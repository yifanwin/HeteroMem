#!/usr/bin/env bash
# One worker per group. Finished episodes are skipped on restart.
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ $# != 4 ]]; then
    echo "Usage: bash scripts/run_v3.sh GPU_SMALL GPU_MIXED GPU_RECENT GPU_PERIODIC" >&2
    exit 2
fi
source .venv/bin/activate
export HF_HUB_OFFLINE=1 HF_HOME="$PWD/.deps/hf" VLLM_NO_USAGE_STATS=1
export XDG_CACHE_HOME="$PWD/.deps/cache" FLASHINFER_WORKSPACE_BASE="$PWD/.deps"
export TRITON_CACHE_DIR="$XDG_CACHE_HOME/triton" VLLM_CACHE_ROOT="$XDG_CACHE_HOME/vllm"
export PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=2

out=outputs/qwen4-deepseek/v3
mkdir -p "$out/logs"
exec >> "$out/logs/batch.log" 2>&1
date -Is
timeout 10s nvidia-smi --query-gpu=index,memory.used,memory.free,utilization.gpu --format=csv
timeout 5s free -h
groups=(small mixed recent periodic large)
gpus=("$@" "")
pids=()
for i in "${!groups[@]}"; do
    group=${groups[$i]}
    gpu=${gpus[$i]}
    CUDA_VISIBLE_DEVICES="$gpu" timeout -k 60s 12h python -u -m heteromem.runner \
        --profile v3 --groups "$group" --seeds 0 1 2 --gpu-memory-utilization 0.68 \
        --out "$out" >> "$out/logs/$group.log" 2>&1 &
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
if ! compgen -G "$out/*/*/*/trace.json" > /dev/null; then
    echo "No finished episodes. Check the group logs."
    exit 1
fi
timeout 180s python -m heteromem.evaluation "$out"
timeout 600s python -m heteromem.audit "$out"
date -Is
exit "$status"
