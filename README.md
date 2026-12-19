# HeteroMem

在 AgentEscapeBench 上运行三个分区角色，比较全小、全大和按需复核。先打开 [六页报告](reports/delivery/v2/HeteroMem.pdf)、[汇报 PPT](reports/delivery/v2/HeteroMem.pptx)、[幻灯片预览](reports/delivery/v2/Slides.pdf) 或 [离线回放](reports/delivery/v2/Replay.html)。[交付记录](reports/delivery/v2/交付记录.md) 列出实际设置、结果与限制。

## 直接查看交付数据

解压第二版交付包，在浏览器打开 `reports/delivery/v2/Replay.html`。无需服务。用左右键切换事件，点输入引用追溯来源。下拉列表包含开发演示、两组前后对照和预算失败案例，也可导入任意一局 `trace.json`。第 1–10 页为主讲，第 11–12 页为补充，讲稿在 PPT 备注区。提交前在报告 TeX 末尾和 PPT 封面补真实署名、班级与分工。

`outputs/v2/{small,large,mixed,recent,periodic}/关卡编号/排列种子/trace.json` 为正式轨迹，每组 36 局。初版正式数据保存在 `outputs/main`，两批增量实验保存在 `outputs/refresh`、`outputs/grounded`，额外三关保存在 `outputs/transfer`。开发关的 9 局在 `outputs/demo`，独立诊断在 `outputs/main/diagnostic.json`。实验输出和本地依赖由 Git 忽略，交付包单独收录实验数据。

只重算指标需要 Python 3.11 和包内 `outputs/reference`，无需 GPU、模型或联网。以下命令均在项目根目录运行。

```bash
for batch in main refresh grounded v2 demo transfer/main transfer/grounded transfer/v2; do
  python3 -m heteromem.evaluation "outputs/$batch"
done
python3 scripts/compare.py
```

输出 `episodes.csv`、`summary.json` 和逐端口明细 `handoffs.json`。计分使用每条轨迹当时的配置。只有原生提交返回 `is_win=true` 算成功。覆盖率和一致率的分母见报告第 3 页。

## 安装和验证

Python 3.11、Linux。新配置的本地 Qwen4 需要支持 FP8 的 GPU，服务器有 72 GB 显存。历史交付实测使用 PyTorch 2.7.1+cu128、Transformers 5.4.0，每进程单卡 RTX PRO 5000 72 GB。交付包不含模型权重或上游题库。运行准备脚本会从[官方仓库](https://github.com/AGI-Eval-Official/Repo-of-AgentEscapeBench)取回固定版本的环境与关卡。

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m heteromem.setup_bench
python -m heteromem.reference
python -m unittest discover -s tests -v
for batch in main refresh grounded v2 demo transfer/main transfer/grounded transfer/v2; do
  python -m heteromem.audit "outputs/$batch"
done
```

若只验收环境与已有轨迹，安装 fastapi==0.115.12 和 uvicorn==0.34.2 即可。回放时上游模拟器可能打印十六进制长度错误，代表轨迹中的失败操作。检查最后的回放总数。当前服务器已有依赖，可直接使用下面的环境，无需重装。

```bash
source .venv/bin/activate
export HF_HUB_OFFLINE=1 HF_HOME="$PWD/.deps/hf" VLLM_NO_USAGE_STATS=1
export XDG_CACHE_HOME="$PWD/.deps/cache" FLASHINFER_WORKSPACE_BASE="$PWD/.deps"
export TRITON_CACHE_DIR="$XDG_CACHE_HOME/triton" VLLM_CACHE_ROOT="$XDG_CACHE_HOME/vllm"
export PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=2
```

## 运行模型

默认配置见 [experiment.yaml](configs/experiment.yaml)。当前模型的成绩见 [Qwen4 与 DeepSeek 正式复测](reports/delivery/新模型复测.md)，[接入验证](reports/delivery/模型接入.md) 记录单关测试。第二版 PDF、PPT 和离线回放保留原 Qwen2.5 结果。

- 小模型使用 [Qwen4-35B-A3B-FP8](https://modelscope.cn/models/Qwen/Qwen4-35B-A3B-FP8)，权重放在 `.models/Qwen4-35B-A3B-FP8/`，约 56.1 GiB，包含 `tokenizer-compat/`。下载前执行 `proxy_off`，或在下载子进程中执行 `unset http_proxy https_proxy all_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY`。使用 [vLLM nightly](https://recipes.vllm.ai/Qwen/Qwen4-35B-A3B) 进程内推理，无需另启服务。加载本地模型及原生分词器，关闭思考，通过 `logprob_token_ids` 获取所有候选字母的首 token 对数概率，在候选内归一化。
- 大模型使用 `https://newapi.x-era.com/v1` 的 `deepseek-flash`。从 `DEEPSEEK_API_KEY` 或本地 `.models/.deepseek-key` 读取密钥。仅 `--groups large` 时无需本地权重。一次请求取一个 token，关闭思考，按首 token 的前 20 项中有效字母的概率重新归一化。未返回的字母按零处理并记入 `missing_labels`，全部缺失时停止。轨迹记录实际返回的模型名、原始输出和用量。API 用时不计入 GPU 秒数，配置中的价格仍为假设值。
- 默认新轨迹放在 `outputs/qwen4-deepseek/<profile>`，额外关卡放在同目录的 `transfer/<profile>`。可用 `--out` 指定其他目录。

先看显存和利用率，再按现场情况设置可见卡。示例用 7 号卡。运行会跳过已存在的 trace，改变配置或重测时请使用新的输出目录。

```bash
nvidia-smi
free -h
export CUDA_VISIBLE_DEVICES=7
python -m heteromem.runner --cases 091c541b --out outputs/new-demo
python -m heteromem.runner --profile v2 --groups small large mixed recent periodic --seeds 0 1 2 --out outputs/new-run
python -m heteromem.evaluation outputs/new-run
python -m heteromem.audit outputs/new-run
```

### 复现历史 Qwen2.5 实验

在旧环境运行下面的命令，使用 Transformers 5.4.0 和 `.models/` 下的 Qwen2.5-1.5B-Instruct、Qwen2.5-7B-Instruct。完整复现从空输出目录开始。保持 `--profile main` 作为默认值以兼容初版。第二版请显式加 `--profile v2`。额外关卡使用独立分区表，`--cases transfer` 自动写入 `outputs/transfer/<profile>`。运行前确认显存与内存。独立诊断会调用 7B，沿用初版混合组冻结前缀。

```bash
export PATH=/data1/wenyifan/lmdf/LastMileDataFlow/.venv/bin:$PATH
export PYTHONPATH="$PWD/.deps:$PWD"
python -m heteromem.runner --config configs/legacy.yaml --cases 091c541b --out outputs/demo
for profile in main v2; do
  python -m heteromem.runner --config configs/legacy.yaml --profile "$profile" --groups small large mixed recent periodic
done
for profile in refresh grounded; do
  python -m heteromem.runner --config configs/legacy.yaml --profile "$profile" --groups mixed
done
for profile in main grounded v2; do
  python -m heteromem.runner --config configs/legacy.yaml --cases transfer --profile "$profile" --groups mixed
done
python -m heteromem.diagnostic
```

运行前文的重算与回放命令，再生成第二版图表和展示材料。初版生成脚本随初版交付包保留。

```bash
python scripts/figures.py
python scripts/slides.py
python scripts/replay.py
cd reports/delivery/v2
xelatex -halt-on-error HeteroMem.tex
xelatex -halt-on-error HeteroMem.tex
```

报告使用 XeLaTeX、ctex、Fandol。图表和 PPT 建议安装 Noto Sans CJK SC。图表读取汇总文件，正文、幻灯片和解说列出的数字对应第二版，换批次后需同步编辑。幻灯片 PDF 可由 PowerPoint 或 LibreOffice 导出。

## 代码入口

| 文件 | 职责 |
|---|---|
| `cases/zones.json`、`configs/experiment.yaml` | 单一操作归属、模型与预算、假设计价 |
| `heteromem/environment.py` | 原生环境、可见性、区域权限 |
| `memory.py`、`agents.py` | 证据发布、用途状态、候选构造与提示 |
| `scheduler.py`、`model.py`、`runner.py` | 轮转、复核、受限推理、轨迹 |
| `reference.py`、`evaluation.py`、`audit.py` | 离线参考回放、评分、逐步核对 |
| `diagnostic.py` | 独立上下文与错误建议对照 |

轨迹中 `events` 含实际动作、引用、实参、原生反馈、发布字段及状态变化，`calls` 含提示、选项概率、输出字母、模型、时间与用量。`decisions.after` 是决策时已完成的动作数，`actor_call`、`expert_call` 从 1 开始，`choice` 从 0 开始，等于候选数表示暂缓。复核未执行的原因见 `suppressed`。参考标签仅供独立评分和诊断，运行器不会导入参考解。
