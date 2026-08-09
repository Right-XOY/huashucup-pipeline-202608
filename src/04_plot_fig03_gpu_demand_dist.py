"""fig03 GPU需求分布直方图。"""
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

ROOT = Path(__file__).resolve().parents[1]
PROC_DIR = ROOT / "data" / "processed"
FIG_DIR = ROOT / "results" / "figs"
FIG_DIR.mkdir(parents=True, exist_ok=True)

task = pd.read_excel(PROC_DIR / "01_task_info_clean.xlsx")

fig, ax = plt.subplots(figsize=FIG_DOUBLE)
task["GPU_Demand"].hist(bins=60, ax=ax, color=COLORS["primary"], edgecolor="white")
ax.set_xlabel("GPU需求量（等效GPU单元）")
ax.set_ylabel("任务数量")

fig.savefig(FIG_DIR / "fig03_gpu_demand_dist.png")
plt.close(fig)
print("saved:", FIG_DIR / "fig03_gpu_demand_dist.png")
