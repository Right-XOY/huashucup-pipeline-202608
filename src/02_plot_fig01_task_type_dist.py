"""fig01 任务类型分布饼图。"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

sns.set_theme(style="ticks")
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.size": 11,
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
    "axes.labelsize": 11,
    "axes.linewidth": 1.2,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 10,
    "legend.frameon": False,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.1,
})
plt.rcParams["font.sans-serif"] = ["SimHei", "Noto Sans CJK SC", "Noto Sans SC", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

COLORS = {
    "primary": "#2E5B88",
    "secondary": "#E85D4C",
    "tertiary": "#4A9B7F",
    "neutral": "#7F7F7F",
    "light": "#B8D4E8",
}
FIG_SQUARE = (6, 6)

TYPE_CN = {
    "RealTimeInference": "实时推理",
    "BatchInference": "批量推理",
    "AITraining": "AI训练",
}
TYPE_COLORS = {
    "RealTimeInference": COLORS["primary"],
    "BatchInference": COLORS["secondary"],
    "AITraining": COLORS["tertiary"],
}

ROOT = Path(__file__).resolve().parents[1]
PROC_DIR = ROOT / "data" / "processed"
FIG_DIR = ROOT / "results" / "figs"
FIG_DIR.mkdir(parents=True, exist_ok=True)

task = pd.read_excel(PROC_DIR / "01_task_info_clean.xlsx")

counts = task["TaskType"].map(TYPE_CN).value_counts().reindex(list(TYPE_CN.values()))

fig, ax = plt.subplots(figsize=FIG_SQUARE)
_, _, autotexts = ax.pie(
    counts.values,
    labels=counts.index,
    colors=[TYPE_COLORS[t] for t in TYPE_CN],
    autopct="%.1f%%",
    startangle=90,
    counterclock=False,
    pctdistance=0.75,
    textprops={"fontsize": 11},
)
for autotext in autotexts:
    autotext.set_color("white")
    autotext.set_fontweight("bold")

fig.savefig(FIG_DIR / "fig01_task_type_dist.png")
plt.close(fig)
print("saved:", FIG_DIR / "fig01_task_type_dist.png")
