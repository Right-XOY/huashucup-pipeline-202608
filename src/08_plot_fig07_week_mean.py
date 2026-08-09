"""fig07 一周各天的平均 GPU 需求。"""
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

WEEK_CN = ["周一", "周二", "周三", "周四", "周五", "周六", "周日"]

ROOT = Path(__file__).resolve().parents[1]
PROC_DIR = ROOT / "data" / "processed"
FIG_DIR = ROOT / "results" / "figs"
FIG_DIR.mkdir(parents=True, exist_ok=True)

demand = pd.read_excel(PROC_DIR / "03_demand_arrival_hour.xlsx")

hourly = demand.drop(columns=["Hour"]).sum(axis=1)
weekday = hourly.index // 24 % 7
mean_by_day = hourly.groupby(weekday).mean().reindex(range(7))

fig, ax = plt.subplots(figsize=FIG_DOUBLE)
mean_by_day.plot.bar(ax=ax, color=COLORS["primary"], width=0.6)
ax.set_xticklabels(WEEK_CN)
ax.set_xlabel("星期")
ax.set_ylabel("平均 GPU需求量")

fig.savefig(FIG_DIR / "fig07_week_mean.png")
plt.close(fig)
print("saved:", FIG_DIR / "fig07_week_mean.png")
