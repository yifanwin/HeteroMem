# HeteroMem · V6

## V5.9 历史实验

同批比较全大（`large`）、全小（`small`）、Flash 复核 Qwen4（`mixed`）、Qwen4 无复核（`independent`）和隐藏 Qwen4 复核建议后重选（`blind`）。V4B 12 关各 3 种排列，每组 36 局，共 180 局。只有原生提交成功才计胜。混合组通关率须严格高于其余四组，并列第一未达标。成本只作次指标。见[实验记录](reports/delivery/v5/V5.9配对实验.md)和[环境配置](reports/docs/实验交接.md#2-环境和模型)。

在仓库根目录激活环境并准备权重、题库和密钥。已有清单跳过 freeze。全大组用 `large` 远端运行，另外四组用 `local`。每片先运行无复核组，全小、混合和隐藏建议组逐步复用同一局的队员回复，直至包含首次复核的原提案。先各跑首局并重放，再跑剩余对局。每次启动本地分片前用 `nvidia-smi` 和 `free -h` 选好空闲卡，设置 GPU。分片按题目和排列划分，自动跳过已保存局。

```bash
python -m heteromem.reference --v4b
python -m scripts.v5 freeze
out=outputs/qwen4-deepseek/v5.9
python -m scripts.v5 large --shard 0 36
CUDA_VISIBLE_DEVICES="${GPU:?set GPU}" python -m scripts.v5 local --shard 0 36
python -m heteromem.audit "$out"
python -m scripts.v5 large
for index in 0 1 2; do
  CUDA_VISIBLE_DEVICES="${GPU:?set GPU}" python -m scripts.v5 local --shard "$index" 3 || break
done
python -m heteromem.audit "$out"
python -m scripts.v5 score
python scripts/replay.py --v4 "$out"
```

## V6 · Direct global captain (Qwen3-VL-8B + DeepSeek thinking)

V6 uses the 12 V4B rooms with three permutations each (144 total episodes).
The four arms are large (DeepSeek workers/captain), small (Qwen workers/captain),
mixed (Qwen workers, DeepSeek captain), and independent (Qwen workers with no captain).
All arms retain 80 environment steps and 100 model calls per episode; captain arms
may spend up to eight calls on global decisions. Captains intervene after initial
discovery or during evidence conflicts, repeated rejections, stalled progress and
blocked requests. The captain can select a validated action at any station
directly, including an upstream supplier. Workers resume after that one action.
A legal worker submission is executed promptly. An invalid captain selection falls
back to the original proposal. Qwen openings are replayed from independent
episodes until the first captain intervention to match initial observations.

Use Python 3.11 or newer and the installed pinned benchmark/reference data. Place or link
the cached `Qwen3-VL-8B-Instruct` model under `.models/` and provide
`DEEPSEEK_API_KEY` (or the existing `.models/.deepseek-key` file).
The text-only local model uses up to 256 output tokens. Remote calls use
`deepseek-flash` with enabled thinking and up to 4,096 completion tokens (including reasoning).
The prompt budget remains 4,096 tokens. Remote token prices retain the V4
estimates of ¥0.5/M input and ¥1/M output; they are estimates and should be
compared against the provider's actual billing. Completion and available reasoning
token counts and finish status are retained in each API call.

```sh
python -m heteromem.reference --v4b
python -m scripts.v6 freeze
python -m scripts.v6 local --shard 0 36 --concurrency 3
python -m scripts.v6 large --shard 0 36 --concurrency 3
python -m heteromem.audit outputs/qwen3-8b-deepseek/v6
python -m scripts.v6 local --concurrency 12
python -m scripts.v6 large --concurrency 6
python -m scripts.v6 score
python -m scripts.replay --v4 outputs/qwen3-8b-deepseek/v6
```

Use matching `--shard INDEX COUNT` on local and large to partition paired episodes.
Completed traces are skipped on retries. Score verifies shared openings and
replays each episode before reporting the standard memory metrics and team CSV.
Results and frozen plan are under `outputs/qwen3-8b-deepseek/v6/`.
