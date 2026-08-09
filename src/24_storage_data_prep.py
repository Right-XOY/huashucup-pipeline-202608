"""24 问题三储能协同优化：数据准备（Q3-M1）。

题目给定 IT 负荷 = Baseline_AI + NonAI，设施负荷 = IT × PUE，本问不重新优化
任务迁移；仅优化储能充放电、购售电与新能源分配。合并 region_time_data
（0–2406）+ storage_information + GPU_information，口径自洽校验后输出
data/processed/24_storage_input.xlsx（多 sheet）。
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROC = ROOT / "data" / "processed"
PROC.mkdir(parents=True, exist_ok=True)

REGIONS = ["RegionA", "RegionB", "RegionC", "RegionD", "RegionE", "RegionF"]
T_END = 2406  # 电力与储能结算末端


def load_raw():
    rtd = pd.read_excel(RAW / "region_time_data.xlsx", sheet_name="region_time_data")
    si = pd.read_excel(RAW / "storage_information.xlsx")
    gpu = pd.read_excel(RAW / "GPU_information.xlsx")
    return rtd, si, gpu


def build_load(rtd, gpu):
    """给定负荷：IT 负荷 = Baseline_AI + NonAI，设施负荷 = IT × PUE。"""
    pue = gpu.set_index("Region")["PUE"].to_dict()
    df = rtd[["Hour", "Region", "Baseline_AI_IT_Load_MW", "NonAI_IT_Load_MW",
              "IT_Load_MW", "Total_Load_MW"]].copy()
    df["PUE"] = df["Region"].map(pue)
    df["Given_IT_Load_MW"] = df["Baseline_AI_IT_Load_MW"] + df["NonAI_IT_Load_MW"]
    df["Given_Total_Load_MW"] = df["Given_IT_Load_MW"] * df["PUE"]
    return df


def build_power(rtd):
    """电力参数（0–2406）：电价/售电价/碳强度/可用新能源。"""
    cols = ["Hour", "Region", "PricePeriod", "ElectricityPrice_CNY_per_MWh",
            "SellPrice_CNY_per_MWh", "CarbonIntensity_tCO2_per_MWh",
            "AvailableRenewable_MW"]
    return rtd[cols].copy()


def build_storage(si):
    """储能参数（区域级，并入购电/外送边界）。"""
    cols = ["Region", "StorageCapacity_MWh", "MinSOC_MWh", "InitialSOC_MWh",
            "MaxChargePower_MW", "MaxDischargePower_MW", "ChargeEfficiency",
            "DischargeEfficiency", "SellLimit_MW", "MaxGridImport_MW",
            "MaxGridExport_MW", "SOC_State_Convention"]
    return si[cols].copy()


def build_baseline(rtd):
    """基准运行状态（0–2406，供对比与场景验证）。"""
    cols = ["Hour", "Region", "AvailableRenewable_MW", "UsedRenewable_MW",
            "RenewableCharge_MW", "GridCharge_MW", "GridSell_MW",
            "GridPurchase_MW", "Curtailment_MW", "NetGridImport_MW",
            "CarbonEmission_tCO2", "ChargePower_MW", "DischargePower_MW",
            "ElectricityPrice_CNY_per_MWh", "SellPrice_CNY_per_MWh",
            "CarbonIntensity_tCO2_per_MWh", "SOC_MWh"]
    return rtd[cols].copy()


def consistency_check(load, power, baseline, si):
    """口径自洽校验，全部通过才写盘。"""
    issues = []
    # 1) 给定 IT 负荷应等于附件 IT_Load_MW
    d1 = (load["Given_IT_Load_MW"] - load["IT_Load_MW"]).abs().max()
    if d1 > 1e-3:
        issues.append(f"Given_IT_Load vs IT_Load_MW 最大差 {d1:.4f}")
    # 2) 给定设施负荷应等于附件 Total_Load_MW
    d2 = (load["Given_Total_Load_MW"] - load["Total_Load_MW"]).abs().max()
    if d2 > 1e-3:
        issues.append(f"Given_Total_Load vs Total_Load_MW 最大差 {d2:.4f}")
    # 3) 充电功率 = 新能源充电 + 电网充电
    d3 = (baseline["ChargePower_MW"]
          - baseline["RenewableCharge_MW"] - baseline["GridCharge_MW"]).abs().max()
    if d3 > 1e-3:
        issues.append(f"ChargePower != RenewableCharge+GridCharge 最大差 {d3:.4f}")
    # 4) 净购电 = 购电 − 售电
    d4 = (baseline["NetGridImport_MW"]
          - baseline["GridPurchase_MW"] + baseline["GridSell_MW"]).abs().max()
    if d4 > 1e-3:
        issues.append(f"NetGridImport != GridPurchase-GridSell 最大差 {d4:.4f}")
    # 5) 碳排 = 购电 × 碳强度
    d5 = (baseline["CarbonEmission_tCO2"]
          - baseline["GridPurchase_MW"] * power.set_index(["Hour", "Region"])[
              "CarbonIntensity_tCO2_per_MWh"].values).abs().max()
    if d5 > 1e-3:
        issues.append(f"CarbonEmission != GridPurchase*CI 最大差 {d5:.4f}")
    # 6) 区域-小时覆盖：0–2406 全覆盖且无重复
    n = len(load)
    expect = len(REGIONS) * (T_END + 1)
    if n != expect:
        issues.append(f"区域-小时行数 {n} != 期望 {expect}")
    # 7) 储能参数完整性
    miss = si[si["SellLimit_MW"].isna() | si["MaxGridImport_MW"].isna()]
    if len(miss):
        issues.append(f"储能参数缺失区域: {miss['Region'].tolist()}")
    return issues


def main():
    rtd, si, gpu = load_raw()
    load = build_load(rtd, gpu)
    power = build_power(rtd)
    storage = build_storage(si)
    baseline = build_baseline(rtd)

    issues = consistency_check(load, power, baseline, si)
    if issues:
        raise RuntimeError("口径校验未通过:\n" + "\n".join(issues))

    out = PROC / "24_storage_input.xlsx"
    with pd.ExcelWriter(out, engine="openpyxl") as w:
        load.to_excel(w, sheet_name="given_load", index=False)
        power.to_excel(w, sheet_name="power_params", index=False)
        storage.to_excel(w, sheet_name="storage_params", index=False)
        baseline.to_excel(w, sheet_name="baseline_state", index=False)

    print(f"已保存 {out}")
    print(f"  给定负荷 行数 {len(load)}（{len(REGIONS)} 区域 × {T_END + 1} 小时），"
          f"IT 负荷最大 {load['Given_IT_Load_MW'].max():.1f} MW，"
          f"设施负荷最大 {load['Given_Total_Load_MW'].max():.1f} MW")
    print("  储能参数:")
    for _, r in storage.iterrows():
        print(f"    {r['Region']}: 容量 {r['StorageCapacity_MWh']:>4} MWh, "
              f"SOC [{r['MinSOC_MWh']:.0f}, {r['StorageCapacity_MWh']:.0f}], "
              f"初值 {r['InitialSOC_MWh']:.0f}, "
              f"充/放 {r['MaxChargePower_MW']:.0f}/{r['MaxDischargePower_MW']:.0f} MW, "
              f"ηc/ηd {r['ChargeEfficiency']:.2f}/{r['DischargeEfficiency']:.2f}, "
              f"外送限 {r['SellLimit_MW']:.0f}, 购电限 {r['MaxGridImport_MW']:.0f}")
    print("  基准状态(0–2406): 购电合计 %.0f MWh, 售电 %.0f MWh, 碳排 %.0f tCO2"
          % (baseline["GridPurchase_MW"].sum(), baseline["GridSell_MW"].sum(),
             baseline["CarbonEmission_tCO2"].sum()))
    print("  口径校验: 全部通过")


if __name__ == "__main__":
    main()
