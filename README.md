# HeteroMem

在 AgentEscapeBench 上运行三个分区角色，比较全小、全大和按需复核。先打开 [六页报告](reports/delivery/HeteroMem.pdf)、[汇报 PPT](reports/delivery/HeteroMem.pptx)、[幻灯片预览](reports/delivery/Slides.pdf) 或 [离线回放](reports/delivery/Replay.html)。[交付记录](reports/delivery/交付记录.md) 列出实际设置、结果与限制。

## 直接查看交付数据

解压初版交付包，在浏览器打开 `reports/delivery/Replay.html`。无需服务。用左右键切换事件，点输入引用追溯来源。下拉列表包含开发演示与两对失败/成功对照，也可导入任意一局 `trace.json`。第 1–10 页为主讲，第 11–12 页为补充，讲稿在 PPT 备注区。提交前在报告 TeX 末尾和 PPT 封面补真实署名、班级与分工。

`outputs/main/{small,large,mixed,recent,periodic}/关卡编号/排列种子/trace.json` 为正式轨迹，每组 36 局。开发关的 9 局在 `outputs/demo`，独立诊断在 `outputs/main/diagnostic.json`。实验输出和本地依赖由 Git 忽略，交付包单独收录实验数据。

只重算指标需要 Python 3.11 和包内 `outputs/reference`，无需 GPU、模型或联网。以下命令均在项目根目录运行。

```bash
python3 -m heteromem.evaluation outputs/main
python3 -m heteromem.evaluation outputs/demo
```

输出 `episodes.csv`、`summary.json` 和逐端口明细 `handoffs.json`。计分使用每条轨迹当时的配置。只有原生提交返回 `is_win=true` 算成功。覆盖率和一致率的分母见报告第 3 页。

## 安装和验证

Python 3.11、Linux、支持 BF16 的 CUDA GPU。实测使用 PyTorch 2.7.1+cu128、Transformers 5.4.0，单卡 RTX PRO 5000 72 GB。交付包不含模型权重或上游题库。运行准备脚本会从[官方仓库](https://github.com/AGI-Eval-Official/Repo-of-AgentEscapeBench)取回固定版本的环境与关卡。

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m heteromem.setup_bench
python -m heteromem.reference
python -m unittest discover -s tests -v
python -m heteromem.audit outputs/main
python -m heteromem.audit outputs/demo
```

若只验收环境与已有轨迹，安装 fastapi==0.115.12 和 uvicorn==0.34.2 即可。回放时上游模拟器可能打印十六进制长度错误，代表轨迹中的失败操作。检查最后的回放总数。当前服务器已有依赖，可直接使用下面的环境，无需重装。

```bash
export PATH=/data1/wenyifan/lmdf/LastMileDataFlow/.venv/bin:$PATH
export PYTHONPATH="$PWD/.deps:$PWD"
export PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=2
```

## 运行模型

本地权重优先读取 `.models/Qwen2.5-1.5B-Instruct` 与 `.models/Qwen2.5-7B-Instruct`。可从 ModelScope 的 Qwen 同名仓库下载标准 Safetensors 版本。若无目录，Transformers 会从 Hugging Face 的 Qwen 同名仓库加载。建议预留至少 20 GB 模型空间。无需付费接口密钥。

先看显存和利用率，再按现场情况设置可见卡。示例用 1 号卡。运行会跳过已存在的 trace，改变配置或重测时请使用新的输出目录。

```bash
nvidia-smi
free -h
export CUDA_VISIBLE_DEVICES=1
python -m heteromem.runner --cases 091c541b --out outputs/new-demo
python -m heteromem.runner --groups small large mixed recent periodic --seeds 0 1 2 --out outputs/new-run
python -m heteromem.evaluation outputs/new-run
python -m heteromem.audit outputs/new-run
```

全新工作区若要复现默认交付路径，请分别改用 `outputs/demo` 和 `outputs/main`。以下工具读取默认目录。独立诊断会调用 7B，仅读取已有混合组前缀，不参与正式决策。

```bash
python -m heteromem.diagnostic
python scripts/figures.py
python scripts/slides.py
python scripts/replay.py
cd reports/delivery
xelatex -halt-on-error HeteroMem.tex
xelatex -halt-on-error HeteroMem.tex
```

报告使用 XeLaTeX、ctex、Fandol。图表和 PPT 建议安装 Noto Sans CJK SC。图表读取汇总文件，正文、幻灯片和解说列出的数字对应初版，换批次后需同步编辑。幻灯片 PDF 可由 PowerPoint 或 LibreOffice 导出。

## 代码入口

| 文件 | 职责 |
|---|---|
| `cases/zones.json`、`configs/experiment.yaml` | 单一操作归属、模型与预算、假设计价 |
| `heteromem/environment.py` | 原生环境、可见性、区域权限 |
| `memory.py`、`agents.py` | 证据发布、用途状态、候选构造与提示 |
| `scheduler.py`、`model.py`、`runner.py` | 轮转、复核、受限推理、轨迹 |
| `reference.py`、`evaluation.py`、`audit.py` | 离线接受性回放、评分、逐步核对 |
| `diagnostic.py` | 独立上下文与错误建议对照 |

轨迹中 `events` 含实际动作、引用、实参、原生反馈、发布字段及状态变化，`calls` 含提示、选项概率、输出字母、模型、时间与用量。`decisions.after` 是决策时已完成的动作数，`actor_call`、`expert_call` 从 1 开始，`choice` 从 0 开始，等于候选数表示暂缓。复核未执行的原因见 `suppressed`。参考标签仅供独立评分和诊断，运行器不会导入参考解。
