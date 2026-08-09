"""01 数据提取与结构化：清洗 workload_trace / GPU_information 并输出 processed 文件。"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
PROC_DIR = ROOT / "data" / "processed"

WORKLOAD_FILE = RAW_DIR / "workload_trace.xlsx"
GPU_FILE = RAW_DIR / "GPU_information.xlsx"

PROC_DIR.mkdir(parents=True, exist_ok=True)

task_raw = pd.read_excel(WORKLOAD_FILE, sheet_name="Sheet1")
gpu_raw = pd.read_excel(GPU_FILE, sheet_name="GPU中心基础情况")

print("=" * 70)
print("原始数据规模")
print(f"  workload_trace : {task_raw.shape[0]} 任务 x {task_raw.shape[1]} 字段")
print(f"  GPU_information: {gpu_raw.shape[0]} 区域  x {gpu_raw.shape[1]} 字段")

issues = []
for col in ["TaskID", "TaskType", "ArrivalHour", "GPU_Demand",
            "EstimatedDuration_min", "SourceRegion", "LatestFinishHour"]:
    n_missing = int(task_raw[col].isna().sum())
    if n_missing:
        issues.append(f"workload_trace.{col} 缺失 {n_missing} 条")

dup = int(task_raw["TaskID"].duplicated().sum())
if dup:
    issues.append(f"TaskID 重复 {dup} 条")

amin, amax = task_raw["ArrivalHour"].min(), task_raw["ArrivalHour"].max()
if amin < 0 or amax > 2399:
    issues.append(f"ArrivalHour 越界: {amin}~{amax}")

mismatch = int((task_raw["EarliestStartHour"] != task_raw["ArrivalHour"]).sum())
if mismatch:
    issues.append(f"EarliestStartHour != ArrivalHour 共 {mismatch} 条")

neg_dur = int((task_raw["EstimatedDuration_min"] <= 0).sum())
if neg_dur:
    issues.append(f"EstimatedDuration_min <= 0 共 {neg_dur} 条")

if issues:
    print("⚠ 数据质量问题：")
    for it in issues:
        print("   -", it)
else:
    print("数据质量检查：全部通过")

task = task_raw.copy()
task["TaskType"] = task["TaskType"].str.strip()

task["Duration_h"] = (task["EstimatedDuration_min"] / 60.0).round(3)
task["LatestStart_h"] = (task["LatestFinishHour"] - task["Duration_h"]).round(3)
task["GPUh"] = (task["GPU_Demand"] * task["Duration_h"]).round(2)

task_cols = [
    "TaskID", "TaskType", "ArrivalHour", "EarliestStartHour",
    "GPU_Demand", "EstimatedDuration_min", "Duration_h",
    "GPUh", "DelaySensitivity", "SourceRegion",
    "MaxLatency_ms", "LatestFinishHour", "LatestStart_h", "ExecutionMode",
]
task = task[task_cols].sort_values("TaskID").reset_index(drop=True)

region = gpu_raw.copy()
region["Region"] = region["Region"].str.strip()

region_cols = [
    "Region", "RegionRole", "Total_GPU", "Max_IT_Power_MW", "PUE",
    "Max_Facility_Power_MW", "Reserved_GPU_Ratio", "Available_GPU",
    "Max_Workload_GPUh_per_h", "CapacityLevel", "Remarks",
]
region = region[region_cols]

REGIONS = ["RegionA", "RegionB", "RegionC", "RegionD", "RegionE", "RegionF"]
TYPES = ["RealTimeInference", "BatchInference", "AITraining"]

full_hours = np.arange(0, 2400)

def build_hour_table(task_df, value_col, fill):
    frames = []
    for r in REGIONS:
        for t in TYPES:
            sub = task_df[(task_df["SourceRegion"] == r) & (task_df["TaskType"] == t)]
            s = (
                sub.groupby("ArrivalHour")[value_col]
                .sum()
                .reindex(full_hours, fill_value=fill)
            )
            frames.append(pd.Series(s, name=f"{r}_{t}"))
    return pd.concat(frames, axis=1)

demand_hour = build_hour_table(task, "GPU_Demand", fill=0)
demand_hour.insert(0, "Hour", full_hours)

count_frames = []
for r in REGIONS:
    for t in TYPES:
        sub = task[(task["SourceRegion"] == r) & (task["TaskType"] == t)]
        s = (
            sub.groupby("ArrivalHour")
            .size()
            .reindex(full_hours, fill_value=0)
            .astype(int)
        )
        count_frames.append(pd.Series(s, name=f"{r}_{t}"))
count_hour = pd.concat(count_frames, axis=1)
count_hour.insert(0, "Hour", full_hours)

out_files = {
    "01_task_info_clean.xlsx": task,
    "02_region_info_clean.xlsx": region,
    "03_demand_arrival_hour.xlsx": demand_hour,
    "04_count_arrival_hour.xlsx": count_hour,
}

print("=" * 70)
print("输出文件：")
for fname, df in out_files.items():
    path = PROC_DIR / fname
    df.to_excel(path, index=False)
    print(f"  {fname:36s} {df.shape[0]:>5} 行 x {df.shape[1]:>3} 列  ->  {path}")

print("=" * 70)
print("汇总校验")
print(f"  任务总数            : {len(task)}")
print(f"  GPUh 总量           : {task['GPUh'].sum():.1f}")
print(f"  需求宽表总和 (GPU)   : {demand_hour.drop(columns='Hour').sum().sum():.1f}")
print(f"  计数宽表总和 (个)    : {count_hour.drop(columns='Hour').sum().sum():.0f}")
print("完成。")
