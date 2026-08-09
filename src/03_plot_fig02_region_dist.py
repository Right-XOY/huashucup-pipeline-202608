"""fig02 来源区域分布柱状图。"""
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
FIG_DOUBLE = (10, 4)

REGION_CN = {
    "RegionA": "区域A", "RegionB": "区域B", "RegionC": "区域C",
    "RegionD": "区域D", "RegionE": "区域E", "RegionF": "区域F",
}
REGION_PAL = [
    COLORS["primary"],
    COLORS["secondary"],
    COLORS["tertiary"],
    COLORS["neutral"],
    "#C9A227",
    "#8A5A9C",
]

ROOT = Path(__file__).resolve().parents[1]
PROC_DIR = ROOT / "data" / "processed"
FIG_DIR = ROOT / "results" / "figs"
FIG_DIR.mkdir(parents=True, exist_ok=True)

task = pd.read_excel(PROC_DIR / "01_task_info_clean.xlsx")

counts = task["SourceRegion"].map(REGION_CN).value_counts().reindex(list(REGION_CN.values()))

fig, ax = plt.subplots(figsize=FIG_DOUBLE)
sns.barplot(x=counts.index, y=counts.values,
            hue=counts.index,
            palette=REGION_PAL, legend=False, ax=ax)
ax.bar_label(ax.containers[0], fontsize=10, padding=2)
ax.tick_params(axis="x", rotation=0)
ax.set_xlabel("来源区域")
ax.set_ylabel("任务数量")

fig.savefig(FIG_DIR / "fig02_region_dist.png")
plt.close(fig)
print("saved:", FIG_DIR / "fig02_region_dist.png")
