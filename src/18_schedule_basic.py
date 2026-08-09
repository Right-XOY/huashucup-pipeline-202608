"""18 问题一基础算力调度：全时域贪心调度（禁跨区，仅 GPU 容量约束）。"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PROC_DIR = ROOT / "data" / "processed"
RES_DIR = ROOT / "results"
FIG_DIR = ROOT / "results" / "figs"
RES_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)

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
TYPE_CN = {"RealTimeInference": "实时推理",
           "BatchInference": "批量推理", "AITraining": "AI训练"}
TYPE_COLORS = {"RealTimeInference": COLORS["primary"],
               "BatchInference": COLORS["secondary"],
               "AITraining": COLORS["tertiary"]}
REGIONS = ["RegionA", "RegionB", "RegionC", "RegionD", "RegionE", "RegionF"]
REGION_CN = {"RegionA": "区域A", "RegionB": "区域B", "RegionC": "区域C",
             "RegionD": "区域D", "RegionE": "区域E", "RegionF": "区域F"}

HORIZON = 2406  # 收尾边界：不得占用第 2406 小时

task = pd.read_excel(PROC_DIR / "01_task_info_clean.xlsx")
region = pd.read_excel(PROC_DIR / "02_region_info_clean.xlsx")
cap = dict(zip(region["Region"], region["Available_GPU"]))

results = []
usage = {r: np.zeros(HORIZON + 1) for r in REGIONS}
makespan = 0.0
unplaced = []

for r in REGIONS:
    # EDD：按最早截止时间升序，批量/训练任务依次贪心放置
    sub = task[task["SourceRegion"] == r].sort_values(
        ["LatestFinishHour", "ArrivalHour"]).reset_index(drop=True)
    for row in sub.itertuples(index=False):
        dur = row.Duration_h
        demand = row.GPU_Demand
        latest_fin = row.LatestFinishHour
        if row.TaskType == "RealTimeInference":
            # 实时：即到即开工
            s = int(row.ArrivalHour)
            if s + dur > latest_fin + 1e-9:
                unplaced.append((row.TaskID, "实时超时限"))
                continue
        else:
            # 批量/训练：自 ArrivalHour 起贪心找最早可行整数开工小时
            s_max = int(min(row.LatestStart_h, latest_fin - dur))
            s = None
            for cand in range(int(row.ArrivalHour), s_max + 1):
                if cand + dur > latest_fin + 1e-9:
                    break
                end_h = int(np.ceil(cand + dur - 1e-9))
                if all(usage[r][h] + demand <= cap[r] + 1e-9 for h in range(cand, end_h)):
                    s = cand
                    break
            if s is None:
                unplaced.append((row.TaskID, "无可行开工时点"))
                continue
        end_h = int(np.ceil(s + dur - 1e-9))
        for h in range(s, end_h):
            usage[r][h] += demand
        finish = s + dur
        makespan = max(makespan, finish)
        results.append({
            "TaskID": row.TaskID, "TaskType": row.TaskType,
            "SourceRegion": r, "ArrivalHour": row.ArrivalHour,
            "GPU_Demand": demand, "Duration_h": round(dur, 3),
            "StartHour": s, "FinishHour": round(finish, 3),
            "LatestFinishHour": latest_fin,
        })

res = pd.DataFrame(results)
print(f"调度完成：{len(res)}/{len(task)} 任务已安排，{len(unplaced)} 个未安排")
if unplaced:
    print("未安排:", unplaced[:10])
print("makespan =", round(makespan, 3))

util_all = {r: usage[r][:2400] / cap[r] for r in REGIONS}
util_last24 = {r: usage[r][2376:2400] / cap[r] for r in REGIONS}
avg_util_all = {r: float(util_all[r].mean()) for r in REGIONS}
avg_util_last24 = {r: float(util_last24[r].mean()) for r in REGIONS}

res.to_excel(RES_DIR / "18_schedule_result.xlsx", index=False,
             sheet_name="schedule")

rep = []
rep.append("# 18 问题一基础算力调度报告\n")
rep.append("## 0. 配置\n")
rep.append("- 调度范围：全时域 0–2399 全部任务，展示末24h")
rep.append("- 跨区：禁止（任务仅在来源区域执行）")
rep.append("- 约束：仅 GPU 容量（Available_GPU）+ 完成时限（<= LatestFinishHour，不占用第 2406 小时）")
rep.append("- 算法：EDD 贪心（最早截止优先），实时即到即开\n")
rep.append(f"## 1. 总体结果\n")
rep.append(f"- 已安排任务：{len(res)} / {len(task)}")
rep.append(f"- 未安排任务：{len(unplaced)}")
rep.append(f"- makespan（最大完成时刻）：{makespan:.3f} 小时\n")
rep.append("## 2. 区域 GPU 利用率\n")
rep.append("| 区域 | 容量 | 全时域平均利用率 | 末24h平均利用率 | 全时域峰值 | 末24h峰值 |")
rep.append("|---|---|---|---|---|---|")
for r in REGIONS:
    rep.append(f"| {REGION_CN[r]} | {cap[r]} | {avg_util_all[r]:.1%} | {avg_util_last24[r]:.1%} | "
               f"{util_all[r].max():.1%} | {util_last24[r].max():.1%} |")
rep.append("\n## 3. 末24h（2376–2399）任务数\n")
last24 = res[(res["StartHour"] < 2400) & (res["FinishHour"] > 2376)]
cnt = last24.groupby(["SourceRegion", "TaskType"]).size().unstack(fill_value=0)
rep.append("```")
rep.append(cnt.rename(index=REGION_CN, columns=TYPE_CN).to_string())
rep.append("```\n")
rep.append("## 4. 文件清单\n")
rep.append("- results/18_schedule_result.xlsx（逐任务开工/完成）")
rep.append("- results/figs/fig14_schedule_gantt.png（末24h 甘特图）")
rep.append("- results/figs/fig15_gpu_utilization.png（区域 GPU 利用率）")
(RES_DIR / "18_schedule_report.md").write_text("\n".join(rep), encoding="utf-8")

fig, axes = plt.subplots(2, 3, figsize=(15, 7))
view = res[(res["StartHour"] < 2400) & (res["FinishHour"] > 2376)].copy()
for ax, r in zip(axes.ravel(), REGIONS):
    sub = view[view["SourceRegion"] == r]
    for i, row in enumerate(sub.itertuples(index=False)):
        s = max(row.StartHour, 2376)
        e = min(row.FinishHour, 2399)
        if e <= s:
            continue
        ax.barh(i, e - s, left=s, height=0.7,
                color=TYPE_COLORS[row.TaskType], edgecolor="white", linewidth=0.4)
    ax.set_xlim(2376, 2399)
    ax.set_title(f"{REGION_CN[r]}（{len(sub)} 个任务）")
    ax.set_xlabel("到达小时")
    ax.tick_params(axis="y", which="both", left=False)
    ax.set_yticks([])
legend_patches = [mpatches.Patch(color=c, label=TYPE_CN[t]) for t, c in TYPE_COLORS.items()]
fig.legend(handles=legend_patches, loc="lower center", ncol=3, fontsize=10,
          frameon=False, bbox_to_anchor=(0.5, -0.02))
fig.suptitle("末24小时（2376–2399）任务调度甘特图（分区域）", fontsize=13)
fig.tight_layout(rect=[0, 0, 1, 0.97])
fig.savefig(FIG_DIR / "fig14_schedule_gantt.png")
plt.close(fig)

import seaborn as sns

sns.set_theme(style="ticks")
# seaborn 会重置 rcParams，需重新指定中文字体
plt.rcParams["font.sans-serif"] = ["SimHei", "Noto Sans CJK SC", "Noto Sans SC", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
heat = np.array([util_last24[r] for r in REGIONS])
fig, ax = plt.subplots(figsize=(12, 4.5))
sns.heatmap(heat, ax=ax, cmap="YlOrRd", cbar_kws={"label": "GPU利用率"},
            linewidths=0.5, linecolor="white")
ax.set_xticks(np.arange(24) + 0.5)
ax.set_xticklabels(np.arange(2376, 2400), rotation=45, ha="right")
ax.set_yticks(np.arange(6) + 0.5)
ax.set_yticklabels([REGION_CN[r] for r in REGIONS], rotation=0)
ax.set_xlabel("到达小时")
ax.set_ylabel("区域")
fig.tight_layout()
fig.savefig(FIG_DIR / "fig15_gpu_utilization.png")
plt.close(fig)

print("已保存: 18_schedule_result.xlsx, 18_schedule_report.md, fig14_schedule_gantt.png, fig15_gpu_utilization.png")
