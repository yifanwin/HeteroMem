# HeteroMem · V5.2-B

本分支固定 Flash 队长、Qwen4 队员和 V4B 题单，启用任务验收和局部重规划，保留未调整的分工。版本由 Git 分支决定。环境配置和三组实验见[交接文档](reports/docs/实验交接.md)。

在仓库根目录激活环境并准备权重、题库、密钥和空闲 GPU。已有清单跳过 freeze，重复运行 local 跳过已完成局。

```bash
python -m heteromem.reference --v4b
python -m scripts.v5 freeze
CUDA_VISIBLE_DEVICES="${GPU:?set GPU}" python -m scripts.v5 local
python -m heteromem.audit outputs/qwen4-deepseek/v5.2-b
python -m scripts.v5 score
python scripts/replay.py --v4 outputs/qwen4-deepseek/v5.2-b
```
