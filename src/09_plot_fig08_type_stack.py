"""fig08 每小时 GPU 需求构成（分类型堆叠）。"""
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

TYPES = ["RealTimeInference", "BatchInference", "AITraining"]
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

demand = pd.read_excel(PROC_DIR / "03_demand_arrival_hour.xlsx")

hourly_by_type = pd.DataFrame({
    TYPE_CN[t]: demand.drop(columns=["Hour"]).filter(regex=f"_{t}$").sum(axis=1)
    for t in TYPES
})

fig, ax = plt.subplots(figsize=(9.33, 4.5))
hourly_by_type.plot.area(
    ax=ax, linewidth=0,
    color=[TYPE_COLORS[t] for t in TYPES],
    legend="reverse",
)
ax.legend(loc="upper right")
ax.set_xlabel("到达小时")
ax.set_ylabel("GPU需求量")
ax.set_xlim(0, 2399)

fig.savefig(FIG_DIR / "fig08_type_stack.png")
plt.close(fig)
print("saved:", FIG_DIR / "fig08_type_stack.png")
