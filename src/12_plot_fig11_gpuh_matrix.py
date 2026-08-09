"""fig11 区域 x 类型 GPUh 工作量热力图。"""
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

REGIONS = ["RegionA", "RegionB", "RegionC", "RegionD", "RegionE", "RegionF"]
TYPES = ["RealTimeInference", "BatchInference", "AITraining"]
REGION_CN = {
    "RegionA": "区域A", "RegionB": "区域B", "RegionC": "区域C",
    "RegionD": "区域D", "RegionE": "区域E", "RegionF": "区域F",
}
TYPE_CN = {
    "RealTimeInference": "实时推理",
    "BatchInference": "批量推理",
    "AITraining": "AI训练",
}

ROOT = Path(__file__).resolve().parents[1]
PROC_DIR = ROOT / "data" / "processed"
FIG_DIR = ROOT / "results" / "figs"
FIG_DIR.mkdir(parents=True, exist_ok=True)

task = pd.read_excel(PROC_DIR / "01_task_info_clean.xlsx")

piv = task.pivot_table(index="SourceRegion", columns="TaskType",
                       values="GPUh", aggfunc="sum")
piv = piv.loc[REGIONS, TYPES].rename(index=REGION_CN, columns=TYPE_CN)

fig, ax = plt.subplots(figsize=FIG_SQUARE)
sns.heatmap(piv / 1e6, annot=True, fmt=".2f", cmap="Blues",
            linewidths=0.8, cbar_kws={"label": "GPUh（百万）"}, ax=ax)
ax.set_xlabel("任务类型")
ax.set_ylabel("来源区域")

fig.savefig(FIG_DIR / "fig11_gpuh_matrix.png")
plt.close(fig)
print("saved:", FIG_DIR / "fig11_gpuh_matrix.png")
