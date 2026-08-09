"""28 问题四算-储-电联合优化：数据准备（Q4-M1）。

统一前三问输入（任务/电力 0–2406/容量/时延/储能），并构建三类对比场景参数：
C 碳约束（配额 = 基准碳排×档位）、P 电价机制（峰平谷/售电缩放）、
R 新能源波动（可用新能源缩放），供 Q4-M5 重跑联合模型。
输出 data/processed/28_joint_input.xlsx 与 28_scenarios.xlsx。
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROC = ROOT / "data" / "processed"

REGIONS = ["RegionA", "RegionB", "RegionC", "RegionD", "RegionE", "RegionF"]
CLOSURE_END = 2406
PRICE_PERIODS = ["Peak", "Flat", "Valley"]

# 碳约束场景：碳配额 = 基准碳排 × 档位系数
CARBON_CAP_LEVELS = [1.00, 0.95, 0.90, 0.85, 0.80]
# 电价机制场景
PRICE_SCENARIOS = {
    "P0_基准": {"Peak": 1.00, "Flat": 1.00, "Valley": 1.00, "SellScale": 1.00},
    "P1_峰谷价差扩大": {"Peak": 1.30, "Flat": 1.00, "Valley": 0.70, "SellScale": 1.00},
    "P2_新能源售电价提升": {"Peak": 1.00, "Flat": 1.00, "Valley": 1.00, "SellScale": 1.50},
}
# 新能源波动场景：可用新能源缩放系数
RENEWABLE_SCENARIOS = {
    "R0_基准": 1.00,
    "R1_新能源充裕(+20%)": 1.20,
    "R2_新能源不足(-20%)": 0.80,
}


def load_power_full():
    """合并 06 主时域与 Closure 末端，覆盖 0–2406（口径同 21 号）。"""
    main = pd.read_excel(PROC / "06_power_params_hour.xlsx")
    keep = ["Hour", "Region", "PricePeriod",
            "ElectricityPrice_CNY_per_MWh", "SellPrice_CNY_per_MWh",
            "CarbonIntensity_tCO2_per_MWh", "AvailableRenewable_MW",
            "UsedRenewable_MW", "NonAI_IT_Load_MW",
            "GridPurchase_MW", "GridSell_MW"]
    rtd = pd.read_excel(RAW / "region_time_data.xlsx", sheet_name="region_time_data")
    clo = rtd[rtd["DataPeriod"] == "Closure_2400_2406"][keep].copy()
    full = pd.concat([main, clo], ignore_index=True)
    full = full.sort_values(["Region", "Hour"]).reset_index(drop=True)
    return full


def build_storage_params():
    """储能参数 + 区域购售电边界（region_time_data 的 MaxGrid 字段对齐）。"""
    si = pd.read_excel(RAW / "storage_information.xlsx")
    cols = ["Region", "StorageCapacity_MWh", "MinSOC_MWh", "InitialSOC_MWh",
            "MaxChargePower_MW", "MaxDischargePower_MW", "ChargeEfficiency",
            "DischargeEfficiency", "SellLimit_MW", "MaxGridImport_MW",
            "MaxGridExport_MW"]
    return si[cols].copy()


def build_baseline_state():
    """附件基准状态（0–2406）：用于基准对比与碳配额基准。"""
    rtd = pd.read_excel(RAW / "region_time_data.xlsx", sheet_name="region_time_data")
    cols = ["Hour", "Region", "AvailableRenewable_MW", "UsedRenewable_MW",
            "RenewableCharge_MW", "GridCharge_MW", "GridSell_MW",
            "GridPurchase_MW", "Curtailment_MW", "NetGridImport_MW",
            "CarbonEmission_tCO2", "ChargePower_MW", "DischargePower_MW",
            "ElectricityPrice_CNY_per_MWh", "SellPrice_CNY_per_MWh",
            "CarbonIntensity_tCO2_per_MWh", "SOC_MWh"]
    return rtd[cols].copy()


def build_scenarios(power_full):
    """构建三类场景参数表。"""
    base_carbon = (power_full["GridPurchase_MW"]
                   * power_full["CarbonIntensity_tCO2_per_MWh"]).sum()
    carbon_rows = []
    for lv in CARBON_CAP_LEVELS:
        carbon_rows.append({
            "Scenario": f"C{lv:.0%}",
            "CarbonCap_tCO2": round(base_carbon * lv),
            "CapScale": lv,
            "Desc": f"总碳配额 = 基准碳排×{lv:.0%}（{base_carbon * lv:,.0f} tCO2）",
        })
    carbon = pd.DataFrame(carbon_rows)

    price_rows = []
    for name, s in PRICE_SCENARIOS.items():
        price_rows.append({
            "Scenario": name,
            "Peak_Scale": s["Peak"], "Flat_Scale": s["Flat"],
            "Valley_Scale": s["Valley"], "Sell_Scale": s["SellScale"],
            "Desc": f"购电缩放 峰/平/谷 = {s['Peak']}/{s['Flat']}/{s['Valley']}，"
                    f"售电×{s['SellScale']}",
        })
    price = pd.DataFrame(price_rows)

    renew_rows = [{"Scenario": name, "RenewableScale": v,
                   "Desc": f"可用新能源×{v:.2f}"}
                  for name, v in RENEWABLE_SCENARIOS.items()]
    renew = pd.DataFrame(renew_rows)

    # 电价档缩放落地为逐时系数（供场景直接套用）
    price_map = price.set_index("Scenario")
    scaled = []
    for _, row in price_map.iterrows():
        d = power_full[["Hour", "Region", "PricePeriod",
                        "ElectricityPrice_CNY_per_MWh", "SellPrice_CNY_per_MWh"]].copy()
        s = {"Peak": row["Peak_Scale"], "Flat": row["Flat_Scale"],
             "Valley": row["Valley_Scale"]}
        d["PriceScale"] = d["PricePeriod"].map(s)
        d["SellScale"] = row["Sell_Scale"]
        d["Scenario"] = row.name
        scaled.append(d)
    price_hourly = pd.concat(scaled, ignore_index=True)

    return carbon, price, renew, price_hourly


def main():
    tasks = pd.read_excel(PROC / "05_task_schedule_input.xlsx")
    power = load_power_full()
    cap = pd.read_excel(PROC / "07_region_capacity_latency.xlsx",
                        sheet_name="region_capacity")
    lat = pd.read_excel(PROC / "07_region_capacity_latency.xlsx",
                        sheet_name="latency_matrix")
    storage = build_storage_params()
    baseline = build_baseline_state()
    carbon_sc, price_sc, renew_sc, price_hourly = build_scenarios(power)

    # 校验：全时域覆盖 / 参数完整 / 基准碳排
    issues = []
    if len(power) != len(REGIONS) * (CLOSURE_END + 1):
        issues.append(f"电力行数 {len(power)} != 期望 {len(REGIONS) * (CLOSURE_END + 1)}")
    miss = storage[storage["MaxGridImport_MW"].isna()]
    if len(miss):
        issues.append(f"储能/边界参数缺失: {miss['Region'].tolist()}")
    base_carbon = baseline["CarbonEmission_tCO2"].sum()
    if issues:
        raise RuntimeError("口径校验未通过:\n" + "\n".join(issues))

    out = PROC / "28_joint_input.xlsx"
    with pd.ExcelWriter(out, engine="openpyxl") as w:
        tasks.to_excel(w, sheet_name="tasks", index=False)
        power.to_excel(w, sheet_name="power_full", index=False)
        cap.to_excel(w, sheet_name="region_capacity", index=False)
        lat.to_excel(w, sheet_name="latency_matrix", index=False)
        storage.to_excel(w, sheet_name="storage_params", index=False)
        baseline.to_excel(w, sheet_name="baseline_state", index=False)

    out2 = PROC / "28_scenarios.xlsx"
    with pd.ExcelWriter(out2, engine="openpyxl") as w:
        carbon_sc.to_excel(w, sheet_name="carbon_scenarios", index=False)
        price_sc.to_excel(w, sheet_name="price_scenarios", index=False)
        renew_sc.to_excel(w, sheet_name="renewable_scenarios", index=False)
        price_hourly.to_excel(w, sheet_name="price_hourly_scaled", index=False)

    print(f"已保存 {out}")
    print(f"  任务 {len(tasks)} 条，电力 {len(power)} 行（0–{CLOSURE_END}），"
          f"容量表 {len(cap)} 区域，储能 {len(storage)} 区域")
    print(f"  附件基准碳排 {base_carbon:,.0f} tCO2，"
          f"碳配额档: {[int(v) for v in carbon_sc['CarbonCap_tCO2']]}")
    print(f"已保存 {out2}")
    print("  碳约束场景:")
    for _, r in carbon_sc.iterrows():
        print(f"    {r['Scenario']}: {r['Desc']}")
    print("  电价机制场景:")
    for _, r in price_sc.iterrows():
        print(f"    {r['Scenario']}: {r['Desc']}")
    print("  新能源波动场景:")
    for _, r in renew_sc.iterrows():
        print(f"    {r['Scenario']}: {r['Desc']}")
    print("  校验: 全部通过")


if __name__ == "__main__":
    main()
