"""Draw the result panels directly from the offline scores."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/delivery/v2/figures"
OUT.mkdir(parents=True, exist_ok=True)
data = json.loads((ROOT / "outputs/v2/summary.json").read_text())
font = Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
if font.exists():
    fm.fontManager.addfont(font)
    plt.rcParams["font.family"] = fm.FontProperties(fname=font).get_name()
else:
    plt.rcParams["font.family"] = ["Microsoft YaHei", "PingFang SC", "sans-serif"]
ink, muted, teal, rust, blue = "#142F40", "#586F7C", "#00796F", "#B94F27", "#345FBD"
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
                     "axes.edgecolor": "#B9C9CE", "xtick.color": muted, "ytick.color": muted,
                     "text.color": ink, "axes.labelcolor": muted, "font.size": 12})
names = dict(small="全小", large="全大", mixed="动态混合", periodic="定期复核", recent="短记忆")
colors = [blue, muted, teal, rust, "#8B7399"]


def panel(name, size):
    fig, ax = plt.subplots(figsize=size)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#E0E9EA", linewidth=.9)
    ax.tick_params(length=0, pad=7)
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    return fig, ax


fig, ax = panel("cost", (10, 4.05))
ax.set(xlim=(0, 11), ylim=(-.025, .53), yticks=[0,.1,.2,.3,.4,.5],
       xlabel="平均每局折算费用（千分之一元）", ylabel="原生通关率")
offsets = [(-22, 13), (-12, 12), (14, -24), (16, 6), (13, -3)]
for i, (g, name) in enumerate(names.items()):
    s = data[g]
    x, y = s["mean_cost"]*1000, s["win_rate"]
    ax.scatter(x, y, s=128, color=colors[i], marker="D" if i >= 3 else "o", zorder=3)
    ax.annotate(f"{name}  {s['won']}/36", (x, y), xytext=offsets[i], textcoords="offset points",
                color=colors[i], ha="right" if i == 1 else "left", fontsize=13)
fig.tight_layout(pad=.6)
fig.savefig(OUT / "cost.png", dpi=210)
plt.close(fig)

fig, ax = panel("memory", (10, 4.05))
ax.set(ylim=(0,.99), yticks=[0,.2,.4,.6,.8], xticks=list(range(5)), xticklabels=list(names.values()))
for i, (key, label, col) in enumerate([("mc","首次一致率 MC",teal),("coverage","交接覆盖率",blue),
                                       ("overall","首次正确 / 全部端口",rust)]):
    values = [data[g][key] for g in names]
    bars = ax.bar([j + (i-1)*.25 for j in range(5)], values, .21, label=label, color=col)
    ax.bar_label(bars, labels=[f"{v*100:.1f}" for v in values], padding=2, fontsize=10)
ax.legend(ncol=3, frameon=False, loc="lower center", bbox_to_anchor=(.5,.98))
fig.tight_layout(pad=.6)
fig.savefig(OUT / "memory.png", dpi=210)
plt.close(fig)
