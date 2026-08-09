"""19 问题二碳感知调度：数据准备（M1），构建调度输入与基准对照表。"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROC = ROOT / "data" / "processed"
PROC.mkdir(parents=True, exist_ok=True)

REGIONS = ["RegionA", "RegionB", "RegionC", "RegionD", "RegionE", "RegionF"]
RT = "RealTimeInference"

wl = pd.read_excel(RAW / "workload_trace.xlsx", sheet_name="Sheet1")
pm = pd.read_excel(RAW / "power_mapping.xlsx", sheet_name="任务功率映射")
lat = pd.read_excel(RAW / "network_latency.xlsx", sheet_name="network_latency")

power_map = dict(zip(pm["TaskType"], pm["GPU_Power_MW_per_EquivalentGPU"]))

lat_pivot = lat.pivot(index="FromRegion", columns="ToRegion", values="NetworkLatency_ms")
assert lat_pivot.shape == (6, 6), "时延矩阵应 6x6"

df = wl.copy()
df["Duration_h"] = df["EstimatedDuration_min"] / 60.0
df["LatestStart_h"] = df["LatestFinishHour"] - df["Duration_h"]
df["GPU_Power_MW"] = df["TaskType"].map(power_map)
df["AI_IT_Power_MW"] = df["GPU_Demand"] * df["GPU_Power_MW"]

# 实时任务按时延 SLA 筛选候选区，批量/训练为全部 6 区域
def candidate_regions(row):
    if row["TaskType"] == RT:
        ok = [r for r in REGIONS if lat_pivot.loc[row["SourceRegion"], r] <= row["MaxLatency_ms"]]
        return ok if ok else [row["SourceRegion"]]  # 兜底本地
    return REGIONS

df["CandidateRegions"] = df.apply(candidate_regions, axis=1)

for r in REGIONS:
    df[f"Lat_{r[-1]}"] = df["SourceRegion"].map(lambda s: lat_pivot.loc[s, r])

out_task = df[
    ["TaskID", "TaskType", "ArrivalHour", "GPU_Demand", "EstimatedDuration_min",
     "Duration_h", "LatestFinishHour", "LatestStart_h", "SourceRegion",
     "MaxLatency_ms", "DelaySensitivity", "GPU_Power_MW", "AI_IT_Power_MW",
     "CandidateRegions"] + [f"Lat_{r[-1]}" for r in REGIONS]
]

assert out_task["TaskID"].is_unique, "TaskID 不唯一"
assert out_task["CandidateRegions"].apply(len).min() >= 1, "存在无候选区域的任务"
n_rt = (out_task["TaskType"] == RT).sum()
assert out_task.loc[out_task["TaskType"] == RT, "LatestStart_h"].sub(
    out_task.loc[out_task["TaskType"] == RT, "ArrivalHour"]).max() <= 1 + 1e-9, "实时任务窗口应<=1h"

out_task.to_excel(PROC / "05_task_schedule_input.xlsx", index=False)
print(f"[OK] 05_task_schedule_input.xlsx  任务 {len(out_task)} 条，"
      f"候选区域数分布: {out_task['CandidateRegions'].apply(len).value_counts().to_dict()}")

rtd = pd.read_excel(RAW / "region_time_data.xlsx", sheet_name="region_time_data")
main = rtd[rtd["DataPeriod"] == "Main_0_2399"].copy()
assert len(main) == 2400 * 6, "主时域应为 2400x6=14400 行"

keep = ["Hour", "Region", "PricePeriod",
        "ElectricityPrice_CNY_per_MWh", "SellPrice_CNY_per_MWh",
        "CarbonIntensity_tCO2_per_MWh", "AvailableRenewable_MW",
        "NonAI_IT_Load_MW",
        "GridPurchase_MW", "GridSell_MW", "NetGridImport_MW",
        "CarbonEmission_tCO2", "UsedRenewable_MW",
        "IT_Load_MW", "Total_Load_MW", "Baseline_AI_IT_Load_MW", "SOC_MWh"]
out_pow = main[keep].sort_values(["Region", "Hour"]).reset_index(drop=True)
out_pow.to_excel(PROC / "06_power_params_hour.xlsx", index=False)
print(f"[OK] 06_power_params_hour.xlsx  电力参数 {len(out_pow)} 行")

gpu = pd.read_excel(RAW / "GPU_information.xlsx", sheet_name="GPU中心基础情况")
cap = gpu[["Region", "RegionRole", "Total_GPU", "Available_GPU",
           "Max_IT_Power_MW", "PUE", "Max_Facility_Power_MW",
           "Max_Workload_GPUh_per_h", "Reserved_GPU_Ratio"]].copy()
# 购售电边界为区域级硬约束（来源：storage_information.xlsx）
sti = pd.read_excel(RAW / "storage_information.xlsx", sheet_name="storage_information")
cap = cap.merge(sti[["Region", "MaxGridImport_MW", "MaxGridExport_MW"]],
                on="Region", how="left")
assert cap["MaxGridImport_MW"].notna().all(), "MaxGridImport 缺失"
with pd.ExcelWriter(PROC / "07_region_capacity_latency.xlsx") as writer:
    cap.to_excel(writer, sheet_name="region_capacity", index=False)
    lat_pivot.reset_index().rename(columns={"FromRegion": "Region"}).to_excel(
        writer, sheet_name="latency_matrix", index=False)
print("[OK] 07_region_capacity_latency.xlsx  区域容量 + 时延矩阵")

print()
print("== 任务类型分布 ==")
print(out_task["TaskType"].value_counts().to_string())
print()
print("== 实时任务候选区域数 ==")
rt_df = out_task[out_task["TaskType"] == RT]
print(rt_df["CandidateRegions"].apply(len).value_counts().sort_index().to_string())
print()
print("== 功率映射 ==")
print(power_map)
print()
print("== 区域容量 ==")
print(cap[["Region", "Available_GPU", "PUE", "Max_IT_Power_MW"]].to_string(index=False))
