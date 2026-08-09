"""14 异常值检验：验证型体检"""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PROC_DIR = ROOT / "data" / "processed"
RES_DIR = ROOT / "results"
RES_DIR.mkdir(parents=True, exist_ok=True)

TYPE_CN = {
    "RealTimeInference": "实时推理",
    "BatchInference": "批量推理",
    "AITraining": "AI训练",
}
REGIONS = ["RegionA", "RegionB", "RegionC", "RegionD", "RegionE", "RegionF"]

task = pd.read_excel(PROC_DIR / "01_task_info_clean.xlsx")
n = len(task)

report = []
def line(s=""):
    report.append(str(s))

line("## 1. 字段区间越界检查")
line()
checks = [
    ("TaskID 唯一性", task["TaskID"].is_unique),
    ("ArrivalHour 在 [0, 2406] 内", ((task["ArrivalHour"] >= 0) & (task["ArrivalHour"] <= 2406)).all()),
    ("EarliestStartHour 在 [0, 2406] 内", ((task["EarliestStartHour"] >= 0) & (task["EarliestStartHour"] <= 2406)).all()),
    ("LatestFinishHour 在 (0, 2406] 内", ((task["LatestFinishHour"] > 0) & (task["LatestFinishHour"] <= 2406)).all()),
    ("GPU_Demand > 0", (task["GPU_Demand"] > 0).all()),
    ("EstimatedDuration_min > 0", (task["EstimatedDuration_min"] > 0).all()),
    ("SourceRegion 合法", task["SourceRegion"].isin(REGIONS).all()),
    ("TaskType 合法", task["TaskType"].isin(TYPE_CN).all()),
    ("DelaySensitivity 取值合法", task["DelaySensitivity"].isin(["High", "Medium", "Low"]).all()),
]
for name, ok in checks:
    line(f"- {name}: {'通过' if ok else 'FAIL'}")

line()
line("## 2. 逻辑一致性检查")
line()
log_checks = []
log_checks.append(("到达小时 <= 最早开工小时（语义：可开工不早于到达）",
                   (task["ArrivalHour"] <= task["EarliestStartHour"]).all()))
log_checks.append(("最早开工小时 <= 最晚开工小时", (task["EarliestStartHour"] <= task["LatestStart_h"]).all()))
rt = task[task["TaskType"] == "RealTimeInference"]
log_checks.append(("实时推理: 到达 == 最早开工（即到即开工）",
                   (rt["ArrivalHour"] == rt["EarliestStartHour"]).all()))
delay = task[task["TaskType"] != "RealTimeInference"]
log_checks.append(("批量/训练: 存在延后窗口（最早开工 <= 最晚开工）",
                   (delay["EarliestStartHour"] <= delay["LatestStart_h"]).all()))
for name, ok in log_checks:
    line(f"- {name}: {'通过' if ok else 'FAIL'}")

line()
line("### 延后量（最早开工 - 到达）按任务类型统计")
delay_gap = (task["EarliestStartHour"] - task["ArrivalHour"]).groupby(task["TaskType"]).describe()
line()
line("```")
line(delay_gap.rename(index=TYPE_CN).round(3).to_string())
line("```")

# 仅报告极端值，不删行
line()
line("## 3. 业务边界：极端值报告（99/99.9/99.99 分位 与 最大值）")
line()
for col, cn in [("GPU_Demand", "GPU需求量"), ("Duration_h", "连续执行时长(小时)"), ("GPUh", "工作量GPUh")]:
    s = task[col]
    q = s.quantile([0.99, 0.999, 0.9999]).rename({0.99: "P99", 0.999: "P99.9", 0.9999: "P99.99"})
    line(f"### {cn}（{col}）")
    line()
    line(f"- 最大值: {s.max():.3f}, 均值: {s.mean():.3f}, 标准差: {s.std():.3f}")
    line(f"- 分位数: P99={q['P99']:.3f}, P99.9={q['P99.9']:.3f}, P99.99={q['P99.99']:.3f}")
    line()

line("### GPU需求量 极端值按任务类型")
line()
line("```")
line(task.groupby("TaskType")["GPU_Demand"].describe().rename(index=TYPE_CN).round(3).to_string())
line("```")
line()

line("### GPU需求量 最大的 5 个任务")
line()
line("```")
top5 = task.nlargest(5, "GPU_Demand")[["TaskID", "TaskType", "SourceRegion",
                                        "ArrivalHour", "GPU_Demand", "EstimatedDuration_min", "GPUh"]]
line(top5.assign(TaskType=top5["TaskType"].map(TYPE_CN)).to_string(index=False))
line("```")

line()
line("## 4. 交叉一致性检查")
line()
# 01 阶段 GPUh 已四舍五入到 2 位小数，容差取 0.005
gpu_h_calc = (task["GPU_Demand"] * task["Duration_h"]).round(2)
diff = (gpu_h_calc - task["GPUh"]).abs()
line(f"- GPUh = round(GPU_Demand × Duration_h, 2) 自洽（容差 0.005）: {(diff < 0.005).all()}, 最大差值 {diff.max():.6f}")
line(f"- 区域分布（各区域任务数）:")
line("```")
line(task["SourceRegion"].value_counts().reindex(REGIONS).to_string())
line("```")

line()
line(f"## 汇总：{n} 行，所有硬性检查{'全部通过' if all(ok for _, ok in checks + log_checks) else '存在 FAIL'}，未删除任何行。")

out = RES_DIR / "14_anomaly_check_report.md"
out.write_text("\n".join(report), encoding="utf-8")
print("报告已保存:", out)
print()
print("\n".join(report[:40]))
