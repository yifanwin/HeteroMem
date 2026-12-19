# HeteroMem

在 AgentEscapeBench 上运行三个分区角色，比较全小、全大和按需复核。先打开 [六页报告](reports/delivery/v2/HeteroMem.pdf)、[汇报 PPT](reports/delivery/v2/HeteroMem.pptx)、[幻灯片预览](reports/delivery/v2/Slides.pdf) 或 [离线回放](reports/delivery/v2/Replay.html)。[交付记录](reports/delivery/v2/交付记录.md) 列出实际设置、结果与限制。

## V5.1 队长预算与任务执行

[问题定位、改动和离线检查](reports/delivery/v5/预算与任务执行.md)。默认命令仍运行 V5。按下节准备环境和资源。对 `scripts.v5` 的每个阶段都加同一个 `--policy` 参数。只改预算用 `reserve`（目录 `v5.1-reserve`），只改分工用 `follow`（目录 `v5.1-follow`），两者一起用 `v51`（目录 `v5.1`）。

```bash
out=outputs/qwen4-deepseek/v5.1
python -m scripts.v5 freeze --policy v51
python -m scripts.v5 large --policy v51
CUDA_VISIBLE_DEVICES="${GPU:?set GPU}" python -m scripts.v5 local --policy v51
python -m heteromem.audit "$out"
python -m scripts.v5 score --policy v51
python scripts/replay.py --v4 "$out"
```

## V5 队长与区域协作

[五组实验报告](reports/delivery/v5/队长五组对照.md) · [实验清单](outputs/qwen4-deepseek/v5/plan.json) · [逐局成绩](outputs/qwen4-deepseek/v5/episodes.csv) · [团队任务](outputs/qwen4-deepseek/v5/team.csv) · [回放](outputs/qwen4-deepseek/v5/Replay.html)

沿用 V4B 原版自主行动接口、分区和预算。三组队长实验分别为 `small`（Qwen 带 Qwen）、`mixed`（Flash 带 Qwen）、`large`（Flash 带 Flash）。两组对照为 `independent`（Qwen 无队长）和 `expert`（Qwen 配 Flash 单设备复核）。区域模型自行调查、选择参数及提交。队长根据已知证据分工、指定优先区域，计划保留到下次有效更新。每局至多 80 个环境动作、100 次模型调用，其中至多 4 次队长规划或局部复核。

按下文“安装和验证”激活已有环境并设置缓存，使用现有 Qwen4 权重与 Flash 密钥。首次准备 V4B 参考答案用 `python -m heteromem.reference --v4b`。首次创建批次执行 `freeze`，已有清单直接从下一步开始。运行前检查 `nvidia-smi` 和 `free -h`，将 `GPU` 设为空闲卡号。下列本地和远端命令可独立运行，重跑跳过已保存局。

```bash
out=outputs/qwen4-deepseek/v5
python -m scripts.v5 freeze
python -m scripts.v5 large
CUDA_VISIBLE_DEVICES="${GPU:?set GPU}" python -m scripts.v5 local
python -m heteromem.audit "$out"
python -m scripts.v5 score
python scripts/replay.py --v4 "$out"
```

三卡运行时在三张空闲卡上分别为 `local` 命令添加 `--shard 0 3`、`--shard 1 3`、`--shard 2 3`，同一关同一排列的四个本地组在同一分片。待所有组结束后再回放和评分。回放中的“队长”标注显示该轮前的规划调用，展开“决策、模型输入与输出”查看原始提示和回复。

## V4B 按证据调度与独立复核

[配对实验](reports/delivery/v4/按证据调度实验.md) · [三组清单](outputs/qwen4-deepseek/v4b-frontier-v5/plan.json) · [胜负对照](outputs/qwen4-deepseek/v4b-frontier-v5/comparison.json) · [逐局回放](outputs/qwen4-deepseek/v4b-frontier-v5/Replay.html)

`frontier` 沿用 V4B 题单。调度器按已调查的接口、来源和环境反馈排列待办。区域选择调查编号，自行生成操作和提交 JSON。同一设备同一输入模式有多种候选时，专家可独立复核一次，最终决定仍由区域作出。无效回答被拒后，下次轮到该区时可按字母重选。三组共享相同流程。原 V4B 默认行为保持不变。

先按下节设置环境、缓存、权重和密钥，准备 V4B 参考数据。运行前用 `nvidia-smi` 和 `free -h` 选择资源。首次创建清单后跳过 `freeze`。本地与远端可独立运行，续跑跳过已完成局。评分要求清单完整。

```bash
out=outputs/qwen4-deepseek/v4b-frontier-v5
python -m scripts.v4.frontier freeze
python -m scripts.v4.frontier large
CUDA_VISIBLE_DEVICES="${GPU_A:?set GPU_A}" python -m scripts.v4.frontier local --gpu-memory-utilization .75 --shard 0 2
CUDA_VISIBLE_DEVICES="${GPU_B:?set GPU_B}" python -m scripts.v4.frontier local --gpu-memory-utilization .75 --shard 1 2
python -m heteromem.audit "$out"
python -m scripts.v4.frontier score
python scripts/replay.py --v4 "$out"
```

单卡整批可去掉分片参数，只运行一条 local 命令。单独复现无模型对照用 `python -m scripts.v4.frontier rules`，只写一次 `controls.jsonl`。要复现直接输出设备名的版本，给上述 `scripts.v4.frontier` 命令加 `--version 3`，输出目录末尾改为 `-v3`。该版本本地用两张卡分别传 `--shard 0 2` 和 `--shard 1 2`，显存比例为 0.68。编号但不做字母重选的对照用 `--version 4`，输出目录末尾为 `-v4`。单局可用 `python -m heteromem.runner --profile v4 --suite v4b --variant frontier --groups mixed --cases d86442c8 --seeds 0 --out 新目录`，运行前同样指定 GPU。

## V4B 区域沟通与专家调度

[方案](reports/plan/区域沟通与专家调度.md) · [实验记录](reports/delivery/v4/区域沟通实验.md) · [整局清单](outputs/qwen4-deepseek/v4b-talk/main/plan.json) · [专项分数](outputs/qwen4-deepseek/v4b-talk/probes/scores.json)

在已安装环境和 V4B 题单上使用下方命令。整局五组依次为 base（原版 mixed）、dialogue（用途与受阻反馈）、shared（增加未验证建议与撤销）、routed（更换专家触发）、team（增加复核上下文）。所有组使用相同预算。单独串行运行时使用原 runner 的 `--profile v4 --suite v4b --groups mixed`，除 base 外再传对应的 `--variant`，另设 `--out`。单局 runner 的通信版默认使用修正后的版本 3，可接收与归属一致的 `区域/设备`。冻结批量清单保持版本 2，只接收裸设备名。

批量运行使用本机冻结清单。新工作区缺少整局清单时先运行 `python -m scripts.v4.talk --freeze`。加载本地权重和 Flash 密钥，先检查 GPU 及可用内存。根据资源选择 GPU 和分片数，分片索引从 0 开始。每个分片包含所分关卡与排列的全部五组。中途停止后重跑同一命令会跳过已完成局。

```bash
source .venv/bin/activate
export NO_PROXY=newapi.x-era.com no_proxy=newapi.x-era.com
export HF_HUB_OFFLINE=1 HF_HOME="$PWD/.deps/hf" VLLM_NO_USAGE_STATS=1
export XDG_CACHE_HOME="$PWD/.deps/cache" FLASHINFER_WORKSPACE_BASE="$PWD/.deps"
export TRITON_CACHE_DIR="$XDG_CACHE_HOME/triton" VLLM_CACHE_ROOT="$XDG_CACHE_HOME/vllm"
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=2
python -m scripts.v4.talk --dry-run
nvidia-smi
free -h
CUDA_VISIBLE_DEVICES="${GPU:?set GPU}" python -m scripts.v4.talk --pilot
CUDA_VISIBLE_DEVICES="$GPU" python -m scripts.v4.talk --shard "${INDEX:?set INDEX}" "${COUNT:?set COUNT}"
```

固定现场专项复用 V4B 原始整局、请求优先的 menu.json 与旧专项的冻结现场和 routing.csv。已有产物只运行 score。首次准备时依次执行 `python -m scripts.v4.talk_probe freeze`、`CUDA_VISIBLE_DEVICES="$GPU" python -m scripts.v4.talk_probe run`。

```bash
python -m scripts.v4.talk_probe score
python -m scripts.v4.talk_score
for arm in base dialogue shared routed team; do
  python scripts/replay.py --v4 "outputs/qwen4-deepseek/v4b-talk/main/$arm"
done
```

冻结整局完成后，使用 `python -m scripts.v4.peer_probe freeze` 固定带区域前缀的建议现场，重新核对 GPU 和内存后执行 `CUDA_VISIBLE_DEVICES="$GPU" python -m scripts.v4.peer_probe run`。已有记录只执行 `python -m scripts.v4.peer_probe score`。这部分只测单步决策。

## V4B 整局与专项评测

[144 局整局结果](reports/delivery/v4/整局实验.md) · [整局回放](outputs/qwen4-deepseek/v4b/Replay.html) · [方案 B 评测记录](reports/delivery/v4/方案B评测.md) · [完整专项基线](reports/delivery/v4/完整专项基线.md) · [新版分区](cases/v4b.json) · [两关专项试跑](outputs/qwen4-deepseek/v4b/probes/pilot/summary.json)

V4 和 V4B 只估算 Flash 的远端调用费用。本地 Qwen 的 Token 和 GPU 机时保留用量，费用均为 0。离线重算读取 [V4 配置](configs/v4.yaml) 中的本地单价，原始轨迹、回放和冻结清单保留运行时配置。

按下文安装依赖并激活环境。使用原 V4 Agent，历史命令保持原题单。先准备新版参考与固定历史。如已有 `probes/plan.json`，直接使用已冻结的清单，跳过 `freeze`。

```bash
python -m heteromem.reference --v4b
python -m scripts.v4.memory_audit --v4b
python -m scripts.v4.bench freeze
python -m heteromem.runner --profile v4 --suite v4b --groups small large mixed periodic --dry-run
```

专项先生成 Flash 的独立答案，再调用本地 Qwen 并汇总。运行前检查 `nvidia-smi`、`free -h`，选择空闲卡设置 `GPU`，准备远端密钥。去掉以下三条命令的 `--pilot` 可运行完整专项。已有结果只需运行 `score`，无需模型。更换冻结批次时，四个阶段统一指定 `--out 新目录`。

```bash
python -m scripts.v4.bench large --pilot
CUDA_VISIBLE_DEVICES="${GPU:?set GPU}" python -m scripts.v4.bench small --pilot
python -m scripts.v4.bench score --pilot
```

整局主实验与定期复核对照共 144 局。运行前先用上面的 `--dry-run` 确认待运行清单，结束后再次核对剩余数。

```bash
out=outputs/qwen4-deepseek/v4b
CUDA_VISIBLE_DEVICES="${GPU:?set GPU}" python -m heteromem.runner --profile v4 --suite v4b --groups small large mixed periodic --gpu-memory-utilization 0.68
python -m heteromem.audit "$out"
python -m heteromem.evaluation "$out"
python scripts/replay.py --v4 "$out"
```

### V4B 按请求排列动作

[配对实验记录](reports/delivery/v4/请求优先实验.md) · [配对明细](outputs/qwen4-deepseek/v4b-demand/paired.csv)

保留上面的 V4B 混合组作对照。按前述步骤准备模型、参考数据和空闲卡。实验组使用单独目录，最后一条命令读取两组同关同排列的轨迹。

```bash
out=outputs/qwen4-deepseek/v4b-demand
args=(--profile v4 --suite v4b --variant demand --groups mixed)
python -m heteromem.runner "${args[@]}" --dry-run
CUDA_VISIBLE_DEVICES="${GPU:?set GPU}" python -m heteromem.runner "${args[@]}" --gpu-memory-utilization 0.68
python -m heteromem.audit "$out"
python -m heteromem.evaluation "$out"
python scripts/replay.py --v4 "$out"
python -m scripts.v4.demand
```

## V4 分层记忆与按需复核

[实现与验证记录](reports/delivery/v4/实现与验证.md) · [三组小规模配对验证](reports/delivery/v4/三组小规模配对验证.md) · [P0 专家与记忆验证](reports/delivery/v4/P0验证.md) · [固定分区](cases/v4.json) · [配置](configs/v4.yaml)

先按下文的安装和验证步骤激活环境、设置缓存和准备模型。V4 默认使用新 12 关，三个排列为 0、1、2。离线生成标签并检查计划时不调用模型。

```bash
python -m heteromem.reference --v4
python -m unittest discover -s tests
python -m heteromem.runner --profile v4 --groups small large mixed recent periodic --dry-run
```

先运行 `nvidia-smi` 和 `free -h`，将 `GPU` 设为空闲卡号。主实验和消融组分别为 108 和 72 局，除全小组外均需远端密钥。使用 `--groups small --cases 25a3ba06 041d7853 --seeds 0` 可在旧开发关仅运行本地模型，默认另存到 `v4-dev`。并行时每张卡单独指定 `--shard INDEX COUNT`，索引从零开始。重跑会跳过同配置完整轨迹。

```bash
out=outputs/qwen4-deepseek/v4
CUDA_VISIBLE_DEVICES="${GPU:?set GPU}" python -m heteromem.runner --profile v4 --groups small large mixed --gpu-memory-utilization 0.68
CUDA_VISIBLE_DEVICES="${GPU:?set GPU}" python -m heteromem.runner --profile v4 --groups recent periodic --gpu-memory-utilization 0.68
python -m heteromem.audit "$out"
python -m heteromem.evaluation "$out"
python scripts/replay.py --v4 "$out"
```

查阅 `summary.json`、`episodes.csv`、`by_case.json`、`tiers.json`、`handoffs.json`、`paired_ports.json`、`reviews.json` 和 `Replay.html`。多组评分还会生成 `cost.png`。未完成的局不进分母，正式报告前用同一批参数加 `--dry-run` 核对剩余任务。

独立的建议干预实验默认读取 mixed。先执行 `python -m scripts.probe_v4 "$out"` 固定现场，再执行 `python -m scripts.probe_v4 "$out" --run large` 调用远端复核。小模型对照用 `CUDA_VISIBLE_DEVICES="$GPU" python -m scripts.probe_v4 "$out" --run small`。两者读取同一个 `probe/mixed/sites.json`，每个现场各做三次推理，原始响应和计费信息留在各自 JSONL。准备和运行都不会覆盖既有文件。

## V3 自主行动

参见[课程要求与下一轮设计草案](reports/plan/课程要求与下一轮设计.md)和[V3.3 行动提示诊断](reports/delivery/v3.3/提示词诊断.md)。V3 历史评测保持原题单。

见[课程评测方案和启动记录](reports/plan/课程评测方案.md)、[V3 配置](configs/v3.yaml)和[开发关离线回放](outputs/qwen4-deepseek/v3-dev/Replay.html)。V3 保留模型和分区，区域 Agent 自主生成 JSON 动作。复核时由本区再决定是否采用建议。旧版报告、PPT 和回放仍对应 V2。

按下文完成环境、题库、本地权重与 API 密钥准备。首次使用需运行 `python -m heteromem.reference` 准备离线标签。四卡并行脚本按全小、动态混合、短记忆、定期复核依次接收 GPU 编号，全大单独使用 API。每组 36 局，全部退出后自动汇总并回放。示例卡号请按实时占用调整。

在本机从 Orca 启动长任务时，用 systemd 用户服务托管。新建的 tmux 服务仍可能随 Orca 会话被回收。以下命令在项目根目录执行，使用本地 `.models/.deepseek-key`，服务不自动继承当前终端的环境变量。

```bash
nvidia-smi
free -h
systemd-run --user --collect --unit=heteromem-v3 --working-directory="$PWD" \
  --setenv=NO_PROXY=newapi.x-era.com --setenv=no_proxy=newapi.x-era.com \
  --setenv=LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-}" /bin/bash scripts/run_v3.sh 2 6 3 0
journalctl --user -u heteromem-v3 -n 10 --no-pager
out=outputs/qwen4-deepseek/v3
tail -n 5 "$out"/logs/*.log
find "$out" -name trace.json | wc -l
```

中断后在旧进程已退出时重跑相同命令，自动跳过同配置的完整轨迹，未结束的一局会从头运行。脚本使用每进程 0.68 的 vLLM 显存比例。下列命令可在激活下文环境后独立执行。单卡串行时使用独立输出目录。评分和审计只读取已写完的 `trace.json`。

```bash
CUDA_VISIBLE_DEVICES=6 python -m heteromem.runner --profile v3 --gpu-memory-utilization 0.68 \
  --groups small large mixed recent periodic --seeds 0 1 2 --out outputs/v3-serial
python -m heteromem.evaluation outputs/qwen4-deepseek/v3
python -m heteromem.audit outputs/qwen4-deepseek/v3
```

开发关使用 `--cases 091c541b --seeds 0 --groups mixed large --out outputs/qwen4-deepseek/v3-dev`。有两条开发轨迹后，执行 `python scripts/replay.py --v3`，生成的 `v3-dev/Replay.html` 可打开任意 V3 轨迹。每一轮展示区域提议、独立复核和最终动作，事件 E 编号仅在实际操作环境时增长。

### V3.1 停滞恢复实验

[实验记录](reports/delivery/V3.1停滞恢复.md)比较 A 调度、B 端口提示、C 两项合并、D 加团队重规划。沿用 V3 的 `mixed` 设置，四张卡按 A–D 排列。先用 `pilot` 跑 3 个指定关卡和排列，结束后将 `mode` 改为 `v31` 运行全部 36 个组合。配置相同的诊断局会跳过。按实时负载替换卡号。

```bash
nvidia-smi
free -h
mode=pilot
systemd-run --user --collect --unit="heteromem-$mode-mixed" --working-directory="$PWD" \
  --setenv=NO_PROXY=newapi.x-era.com --setenv=no_proxy=newapi.x-era.com \
  --setenv=LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-}" /bin/bash scripts/run_v3.sh "$mode" 2 3 0 6
out=outputs/qwen4-deepseek/v3.1
tail -n 3 "$out"/logs/*.log
find "$out" -name trace.json | wc -l
```

每个版本输出到 `$out/{a,b,c,d}/mixed/关卡/排列/trace.json`。脚本结束时自动评分、原生回放，再与原 V3 的混合轨迹配对。只重算配对表时在项目根目录用 `.venv/bin/python -m scripts.compare_v31 --pilot` 或 `.venv/bin/python -m scripts.compare_v31`，分别生成 `pilot_*.csv` 和 `paired_*.csv`。单独运行某个版本时给 `--profile v3 --groups mixed` 添加 `--variant a`、`b`、`c` 或 `d`。诊断配对表生成后用 `.venv/bin/python scripts/replay.py --v31` 生成含原版对照的 `$out/Replay.html`。

### V3.2 候选参数对照

[实验记录](reports/delivery/v3.2/实验记录.md)与 V3.1-C 的同关卡、同排列混合组配对。V3.2 为区域模型增加可选的工具、物品和目标提交参数，保留自主选任务和输入。下方的 `mode=v32` 运行全量，若只跑三个诊断案例则改为 `pilot32`。同配置的完整轨迹会跳过。根据实时负载指定一张或多张卡，每张卡承担不同的局。并行度改变时可以在旧进程退出后重新启动。

```bash
nvidia-smi
free -h
mode=v32
systemd-run --user --collect --unit="heteromem-$mode" --working-directory="$PWD" \
  --setenv=NO_PROXY=newapi.x-era.com --setenv=no_proxy=newapi.x-era.com \
  --setenv=LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-}" /bin/bash scripts/run_v3.sh "$mode" 6 2 3 0
out=outputs/qwen4-deepseek/v3.2
tail -n 3 "$out"/logs/*.log
find "$out" -name trace.json | wc -l
```

单次运行入口为 `python -m heteromem.runner --profile v3 --variant v32 --groups mixed --gpu-memory-utilization 0.68`。批量脚本会评分、回放并生成配对 CSV，要求本地已有 V3.1-C 对应轨迹及离线参考。重算时运行 `.venv/bin/python -m scripts.compare_v31 --v32`，仅诊断集加 `--pilot`。用 `.venv/bin/python scripts/replay.py --v32` 生成 `$out/Replay.html`。展开“最终决策时的参数候选”查看候选与实际引用。

单步对照另存于 `$out/probe`。先运行 `.venv/bin/python -m scripts.probe_v32`，从 C 版轨迹固定每局首个符合条件的多选现场。再用 `nvidia-smi` 确认空闲卡，运行 `CUDA_VISIBLE_DEVICES=6 .venv/bin/python -m scripts.probe_v32 --run`（替换卡号）。这两条命令分别重建现场表和模型输出，均会覆盖对应的单步文件。

### V3.3 输出需求与提交来源对照

[实验记录](reports/delivery/v3.3/实验记录.md)与 V3.2 的混合组逐局配对。V3.3 展示终端各模式的输出和缺失字段，同分候选优先覆盖不同值。工具结果只有在输入来源有依据时才推荐提交，Agent 保留自主输入与提交权限。

沿用上节的 systemd 启动命令，将 `mode` 改为 `v33`，按实时负载选择 GPU。结果在 `outputs/qwen4-deepseek/v3.3`。只跑上节三个诊断组合可用 `pilot33`。批量完成后自动核对 V3.2 配对结果，手动重算用 `.venv/bin/python -m scripts.compare_v31 --v33`。运行 `.venv/bin/python scripts/replay.py --v33` 可生成两版的 `Replay.html`，逐轮查看输出需求、提交依据与参数建议。

单步对照要求保留 V3.2 的 `probe/sites.json` 和 V3.1-C 原轨迹。以下命令在 V3.3 的 `probe` 下重建同一批决策现场，比较两版的候选列表。第二条 Python 命令请按实际空闲卡替换卡号。

```bash
.venv/bin/python -m scripts.probe_v32 --v33
nvidia-smi
free -h
CUDA_VISIBLE_DEVICES=6 .venv/bin/python -m scripts.probe_v32 --v33 --run
```

用 V3.3 的 36 条 mixed 轨迹复测角色和规则提示。第一步固定现场，第二步用空闲 GPU 做本地单步推理，最后一步回放历史前缀并检查动作。结果写入 `outputs/qwen4-deepseek/v3.3/prompt_probe/`。

```bash
.venv/bin/python -m scripts.probe_prompt
nvidia-smi
free -h
CUDA_VISIBLE_DEVICES=2 .venv/bin/python -m scripts.probe_prompt --run
.venv/bin/python -m scripts.probe_prompt --score
```

## 直接查看第二版交付数据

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

## 模型与 V1、V2 运行方式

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
| `heteromem/v3/context.py`、`protocol.py`、`episode.py` | V3 观测与记忆检索、结构化动作校验、区域轮转和独立复核 |
| `heteromem/v4/`、`scripts/probe_v4.py` | V4 任务状态、区域和专家上下文、求助、评测与干预实验 |

轨迹中 `events` 含实际动作、引用、实参、原生反馈、发布字段及状态变化，`calls` 含提示、输出、模型、时间与用量。`decisions.after` 是决策时已完成的动作数，`actor_call`、`expert_call` 从 1 开始。V1/V2 的 `choice` 从 0 开始，等于候选数表示暂缓。V3 的 `raw` 为生成原文，`final_call` 指复核后本区再次决策，`chosen` 是最终动作，`event` 关联环境操作。复核未执行的原因见 `suppressed`。参考标签仅供独立评分和诊断，运行器不会导入参考解。
