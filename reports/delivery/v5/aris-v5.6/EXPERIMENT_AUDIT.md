# HeteroMem V5.6 实验完整性审查

- 状态：done
- 日期：2026-12-20
- 替代：无
- 关联：[复盘结论](findings.md)、[结构化结论](EXPERIMENT_AUDIT.json)、[实验报告](../V5.6配对实验.md)

**审查总评 WARN，通关主指标 FAIL。** 已有证据足以判断本批排名。以下保留警告，限制在于复现口径、实验范围及机制归因。

## 方法与范围

使用本机 ARIS 版本 `ae2e4ae` 的 `analyze-results`、`experiment-audit` 和 `result-to-claim`。两个相互独立的新上下文分别审查完整性与主张，完整性评审另核对了候选覆盖。均为本机原生 Codex，使用 ultra 推理设置并继承会话模型。工具未回报具体模型版本，按同系列评审记录为暂定。没有外部评审，也没有重新调用模型进行解谜。

ARIS 的 [20 项主证据](../../../../.aris/evidence_precheck.json)及 [7 项补充证据](../../../../.aris/extra_evidence.json)均通过路径和数值存在性检查。逐局数字另按实际组名、关卡和排列复算。审查聚焦 V5.6 与 V5.5，较早版本仅汇总已有结果。

## 核对结果

| 检查 | 结论 | 证据及边界 |
|---|---|---|
| A 真值与泄漏 | PASS | [原生判定](../../../../third_party/AgentEscapeBench/server.py#L1462)比较提交结果与关卡标准输出。[环境接口](../../../../heteromem/environment.py#L25)限制本区可见对象，[参考轨迹](../../../../heteromem/reference.py#L24)单独准备。本次检查未发现目标值提前进入提示或引用未来事件。原生参数反馈仍是解题线索。 |
| B 分母与成本 | PASS | [逐局评分](../../../../heteromem/evaluation.py#L53)保留超限和未提交局。每组 36 局。按[配置](../../../../configs/v4.yaml#L13)复算全大 ¥1.36287、混合 ¥0.03438。各复用 742 次的全小与混合分别扣除 45.08 秒可得本次新增推理量。费用为估算。 |
| C 结果可追溯 | PASS | [清单](../../../../outputs/qwen4-deepseek/v5.6/plan.json)、[逐局表](../../../../outputs/qwen4-deepseek/v5.6/episodes.csv)、[团队表](../../../../outputs/qwen4-deepseek/v5.6/team.csv)和 144 份轨迹对应。另核对 [72 条程序对照](../../../../outputs/qwen4-deepseek/v5.6/controls.jsonl)。[日志](../../../../outputs/qwen4-deepseek/v5.6/logs/queue.log#L90)记录重放和共享开局检查。 |
| D 实际评分路径 | WARN | [主判](../../../../scripts/v5.py#L106)通过[团队统计](../../../../scripts/batch.py#L143)读取 `stop`，逐局表检查原生提交事件。两种结果本批 144 局完全一致。后续宜共用同一个原生胜负字段。重评分还会读取[当前本地单价](../../../../heteromem/v4/metrics.py#L12)，本批不影响结果。 |
| E 范围与复现 | WARN | 12 个已用开发关，三次排列非独立新关。程序对照保存事件及选择，未保存完整模型式调用。原始报告引用的 V5.5 提前分歧和后端标识无法只靠逐局表验证，已用原始轨迹补核，见下文。 |
| F 评估类型 | WARN | 使用有标准输出的模拟环境。原生通关与参考路径匹配分开报告。[候选排序](../../../../heteromem/v4/numbered.py#L29)本身可解出多数关卡，不能把程序贡献归给模型。 |

## 补核与处理

- 对 V5.5 的原始调用逐对比较，混合与无队长在首次队长调用前出现相同提示但动作不同的共 27 对。V5.5 全大远端的两个返回标识分别出现 1,860、885 次，混合分别 76、1 次。V5.6 全部远端标识均为 `deepseek-flash`。详见 [choices.json](choices.json) 中的 `old_first_difference` 和 `remote_identity`。
- 追加评审复算了 133 次复核和四组记忆题交接。已按意见将“最终改选候选外动作”与“候选均不匹配但最终命中”分为两个字段。前者 4 次，后者 0 次。原有胜负、运行脚本和模型轨迹均未改动。
- 计划主张“混合严格超过全部组合”评定为不支持。可报告本批成绩和远端费用差，复核因果贡献及新题泛化待验证。下一步方案见[复盘第 5 节](findings.md)。

## 证据与复算

[初次完整性评审](../../../../.aris/traces/experiment-audit/2026-12-20_run01/001-review.response.md) · [追加评审](../../../../.aris/traces/experiment-audit/2026-12-20_run01/002-coverage.response.md) · [主张评审](../../../../.aris/traces/result-to-claim/2026-12-20_run01/001-review.response.md)

在仓库根目录使用现有环境，以下脚本把复算结果写到标准输出。原始轨迹目录需在本机可用。

```bash
src=.aris/traces/analyze-results/2026-12-20_run01
timeout 10s .venv/bin/python -B "$src/measure.py"
timeout 10s .venv/bin/python -B "$src/gaps.py"
PYTHONPATH=. timeout 10s .venv/bin/python -B "$src/choices.py"
```
