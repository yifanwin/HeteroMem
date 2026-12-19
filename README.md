# HeteroMem · V5.3

同批比较 Flash 队长带 Qwen4（`mixed`）与 Qwen4 无队长（`independent`）。V4B 12 关各 3 种排列，共 36 对、72 局。见[实验记录](reports/delivery/v5/V5.3配对实验.md)和[环境配置](reports/docs/实验交接.md#2-环境和模型)。

在仓库根目录激活环境并准备权重、题库和密钥。已有清单跳过 freeze。启动前用 `nvidia-smi` 和 `free -h` 选好空闲卡，设置 GPU。先跑一对，再顺序运行两份分片。分片按题目和排列划分，自动跳过已保存局。

```bash
python -m heteromem.reference --v4b
python -m scripts.v5 freeze
out=outputs/qwen4-deepseek/v5.3
CUDA_VISIBLE_DEVICES="${GPU:?set GPU}" python -m scripts.v5 local --shard 0 36
python -m heteromem.audit "$out"
CUDA_VISIBLE_DEVICES="${GPU:?set GPU}" python -m scripts.v5 local --shard 0 2
CUDA_VISIBLE_DEVICES="${GPU:?set GPU}" python -m scripts.v5 local --shard 1 2
python -m heteromem.audit "$out"
python -m scripts.v5 score
python scripts/replay.py --v4 "$out"
```
