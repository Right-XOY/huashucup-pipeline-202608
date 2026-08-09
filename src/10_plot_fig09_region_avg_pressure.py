"""fig09 各区域平均压力（平均需求 / 可用容量）。"""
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

REGIONS = ["RegionA", "RegionB", "RegionC", "RegionD", "RegionE", "RegionF"]
REGION_CN = {
    "RegionA": "区域A", "RegionB": "区域B", "RegionC": "区域C",
    "RegionD": "区域D", "RegionE": "区域E", "RegionF": "区域F",
}

ROOT = Path(__file__).resolve().parents[1]
PROC_DIR = ROOT / "data" / "processed"
FIG_DIR = ROOT / "results" / "figs"
FIG_DIR.mkdir(parents=True, exist_ok=True)

region = pd.read_excel(PROC_DIR / "02_region_info_clean.xlsx")
demand = pd.read_excel(PROC_DIR / "03_demand_arrival_hour.xlsx")

# 压力 = 需求 / 可用容量
cap = dict(zip(region["Region"], region["Available_GPU"]))
hourly_by_region = pd.DataFrame({
    r: demand.drop(columns=["Hour"]).filter(regex=f"^{r}_").sum(axis=1)
    for r in REGIONS
})
pressure = hourly_by_region / pd.Series(cap)
pressure.columns = [REGION_CN[r] for r in REGIONS]

avg_pressure = pressure.mean().sort_values()

fig, ax = plt.subplots(figsize=FIG_DOUBLE)
avg_pressure.plot.bar(ax=ax, color=COLORS["secondary"], width=0.6)
ax.set_xlabel("区域")
ax.set_ylabel("平均压力（需求量/容量）")
ax.tick_params(axis="x", rotation=0)

fig.savefig(FIG_DIR / "fig09_region_avg_pressure.png")
plt.close(fig)
print("saved:", FIG_DIR / "fig09_region_avg_pressure.png")
