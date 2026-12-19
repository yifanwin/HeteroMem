# HeteroMem · V5.7

同批比较全大（`large`）、全小（`small`）、Flash 复核 Qwen4（`mixed`）、Qwen4 无复核（`independent`）和隐藏 Qwen4 复核建议后重选（`blind`）。V4B 12 关各 3 种排列，每组 36 局，共 180 局。只有原生提交成功才计胜。混合组通关率须严格高于其余四组，并列第一未达标。成本只作次指标。见[实验记录](reports/delivery/v5/V5.7配对实验.md)和[环境配置](reports/docs/实验交接.md#2-环境和模型)。

在仓库根目录激活环境并准备权重、题库和密钥。已有清单跳过 freeze。全大组用 `large` 远端运行，另外四组用 `local`。每片先运行无复核组，全小、混合和隐藏建议组逐步复用同一局的队员回复，直至包含首次复核的原提案。先各跑首局并重放，再跑剩余对局。每次启动本地分片前用 `nvidia-smi` 和 `free -h` 选好空闲卡，设置 GPU。分片按题目和排列划分，自动跳过已保存局。

```bash
python -m heteromem.reference --v4b
python -m scripts.v5 freeze
out=outputs/qwen4-deepseek/v5.7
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
