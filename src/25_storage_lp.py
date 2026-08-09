"""25 问题三储能协同优化：单区域储能 LP 求解器（Q3-M2）。

决策变量（每时段 8 个）：g 购电 / s 售电 / gc 电网充电 / rc 新能源充电 /
d 放电 / u 直接消纳 / cu 弃电 / soc 时段末 SOC。
目标 min Σ [ g·电价 − s·售电价 + λ·(g·碳强度) ]；λ=0 纯成本，λ 增大偏好低碳。
约束：功率平衡、新能源分配、SOC 递推与上下限、充放/购售电边界。
storage_on=False 时无储能，用于分解储能独立贡献。
输入 data/processed/24_storage_input.xlsx，输出逐区域时段结果 + 汇总指标。
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linprog
from scipy.sparse import lil_matrix

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
RES = ROOT / "results"
RES.mkdir(parents=True, exist_ok=True)

REGIONS = ["RegionA", "RegionB", "RegionC", "RegionD", "RegionE", "RegionF"]
T_END = 2406          # 结算末端
T = T_END + 1         # 时段数 2407

# 新能源消纳上限 = 基准 UsedRenewable × K_SLACK（口径同问题二；不设上限则
# 最优解退化为 g=0 的平凡解）
K_SLACK = 1.2

# 每时段变量基偏移（8 个变量/时段）
I_G, I_S, I_GC, I_RC, I_D, I_U, I_CU, I_SOC = range(8)


# 数据加载
def load_data():
    x24 = pd.ExcelFile(PROC / "24_storage_input.xlsx")
    load = x24.parse("given_load")
    power = x24.parse("power_params")
    storage = x24.parse("storage_params").set_index("Region")
    baseline = x24.parse("baseline_state")
    return load, power, storage, baseline


def region_slice(load, power, r):
    """返回该区域按 Hour 对齐的 numpy 数组。"""
    l = load[load["Region"] == r].sort_values("Hour").reset_index(drop=True)
    p = power[power["Region"] == r].sort_values("Hour").reset_index(drop=True)
    return l, p


# 单区域 LP 求解
def solve_region(load, power, storage, baseline, r, lambda_carbon=0.0,
                 storage_on=True, verbose=False, carbon_cap=None):
    """求解单区域储能 LP，返回 (summary, df_hourly)。

    lambda_carbon: 碳价权重（元/tCO2），目标 = 成本(元) + λ×碳排(tCO2)
    storage_on   : False 表示无储能场景（充放电置 0）
    carbon_cap   : 区域碳排上限（tCO2），给定则追加硬约束 Σ(CI·G) ≤ carbon_cap
                   （Q4-M5 碳约束场景用）。不可行时 linprog 失败抛 RuntimeError。
    """
    l, p = region_slice(load, power, r)
    if len(l) != T:
        raise ValueError(f"{r} 时域行数 {len(l)} != {T}")
    st = storage.loc[r]
    Price = p["ElectricityPrice_CNY_per_MWh"].values
    SellPrice = p["SellPrice_CNY_per_MWh"].values
    CI = p["CarbonIntensity_tCO2_per_MWh"].values
    Avail = p["AvailableRenewable_MW"].values
    Load = l["Given_Total_Load_MW"].values
    used_renew = baseline[(baseline["Region"] == r)].sort_values("Hour")[
        "UsedRenewable_MW"].values[:T]

    n = T * 8
    # bounds（lb, ub 数组）
    lb = np.zeros(n)
    ub = np.full(n, np.inf)
    ub[I_G::8] = st["MaxGridImport_MW"]
    ub[I_S::8] = st["SellLimit_MW"]
    # 直接消纳 ≤ 负荷 且 ≤ 基准消纳×K_SLACK
    ub[I_U::8] = np.minimum(Load, used_renew * K_SLACK)
    ub[I_CU::8] = Avail                   # 弃电不超过可用新能源
    ub[I_SOC::8] = st["StorageCapacity_MWh"]
    if storage_on:
        ub[I_GC::8] = st["MaxChargePower_MW"]
        ub[I_RC::8] = st["MaxChargePower_MW"]
        ub[I_D::8] = st["MaxDischargePower_MW"]
    else:
        ub[I_GC::8] = 0.0
        ub[I_RC::8] = 0.0
        ub[I_D::8] = 0.0
        ub[I_SOC::8] = st["InitialSOC_MWh"]
    lb[I_SOC::8] = st["MinSOC_MWh"] if storage_on else st["InitialSOC_MWh"]
    bounds = list(zip(lb, ub))

    # 目标系数
    c = np.zeros(n)
    c[I_G::8] = Price + lambda_carbon * CI   # 元/MWh
    c[I_S::8] = -SellPrice

    # 约束矩阵（稀疏）
    A_eq = lil_matrix((3 * T, n))
    b_eq = np.zeros(3 * T)
    # 不等式：gc + rc ≤ MaxChargePower；可选区域碳排上限 Σ(CI·G) ≤ carbon_cap
    has_cap = carbon_cap is not None and np.isfinite(carbon_cap)
    n_ub = T + (1 if has_cap else 0)
    A_ub = lil_matrix((n_ub, n))
    b_ub = np.zeros(n_ub)

    for t in range(T):
        b = 8 * t
        # 1) 功率平衡：g + d − gc − rc − s − cu = Load − Avail
        A_eq[t, b + I_G] = 1.0
        A_eq[t, b + I_D] = 1.0
        A_eq[t, b + I_GC] = -1.0
        A_eq[t, b + I_RC] = -1.0
        A_eq[t, b + I_S] = -1.0
        A_eq[t, b + I_CU] = -1.0
        b_eq[t] = Load[t] - Avail[t]
        # 2) 新能源分配：u + rc + s + cu = Avail
        row = T + t
        A_eq[row, b + I_U] = 1.0
        A_eq[row, b + I_RC] = 1.0
        A_eq[row, b + I_S] = 1.0
        A_eq[row, b + I_CU] = 1.0
        b_eq[row] = Avail[t]
        # 3) SOC 递推：soc(t-1) − soc(t) + ηc·gc + ηc·rc − d/ηd = 0
        row = 2 * T + t
        if t == 0:
            b_eq[row] = -st["InitialSOC_MWh"]
        else:
            A_eq[row, b - 8 + I_SOC] = 1.0
        A_eq[row, b + I_SOC] = -1.0
        A_eq[row, b + I_GC] = st["ChargeEfficiency"]
        A_eq[row, b + I_RC] = st["ChargeEfficiency"]
        A_eq[row, b + I_D] = -1.0 / st["DischargeEfficiency"]
        # 4) 总充电功率上限：gc + rc ≤ MaxChargePower
        A_ub[t, b + I_GC] = 1.0
        A_ub[t, b + I_RC] = 1.0
        b_ub[t] = st["MaxChargePower_MW"]

    if has_cap:
        # 5) 区域碳排上限：Σ_t CI_t·G_t ≤ carbon_cap（碳约束场景硬约束）
        for t in range(T):
            A_ub[T, 8 * t + I_G] = CI[t]
        b_ub[T] = carbon_cap

    res = linprog(c, A_ub=A_ub.tocsr(), b_ub=b_ub, A_eq=A_eq.tocsr(),
                  b_eq=b_eq, bounds=bounds, method="highs")
    if not res.success:
        raise RuntimeError(f"{r} LP 求解失败: {res.message}")

    x = res.x
    df = pd.DataFrame({
        "Hour": np.arange(T),
        "GridPurchase_MW": x[I_G::8],
        "GridSell_MW": x[I_S::8],
        "GridCharge_MW": x[I_GC::8],
        "RenewableCharge_MW": x[I_RC::8],
        "DischargePower_MW": x[I_D::8],
        "UsedRenewable_MW": x[I_U::8],
        "Curtailment_MW": x[I_CU::8],
        "SOC_MWh": x[I_SOC::8],
        "Total_Load_MW": Load,
        "AvailableRenewable_MW": Avail,
        "Price": Price,
        "SellPrice": SellPrice,
        "CI": CI,
    })
    df["ChargePower_MW"] = df["GridCharge_MW"] + df["RenewableCharge_MW"]
    df["NetGridImport_MW"] = df["GridPurchase_MW"] - df["GridSell_MW"]

    summary = settle_region(df)
    if verbose:
        print(f"{r}: λ={lambda_carbon:>5} {'有储能' if storage_on else '无储能'}  "
              f"成本 {summary['cost_千元']:>12,.0f} 千元  "
              f"碳 {summary['carbon_tCO2']:>11,.0f} tCO2  "
              f"利用率 {summary['renew_util']:.1%}  "
              f"峰值净购电 {summary['peak_net_import']:.0f} MW  "
              f"峰谷差 {summary['peak_valley_diff']:.0f} MW")
    return summary, df


# 结算与分析指标
def settle_region(df):
    """统一口径结算单区域指标（成本/碳排/新能源利用率/峰值净购电/负荷波动）。"""
    cost = ((df["GridPurchase_MW"] * df["Price"]
             - df["GridSell_MW"] * df["SellPrice"]) / 1000.0).sum()  # 千元
    carbon = (df["GridPurchase_MW"] * df["CI"]).sum()                # tCO2
    renew_use = (df["UsedRenewable_MW"] + df["RenewableCharge_MW"]
                 + df["GridSell_MW"]).sum()
    renew_avail = df["AvailableRenewable_MW"].sum()
    net = df["NetGridImport_MW"].values
    return {
        "cost_千元": cost,
        "carbon_tCO2": carbon,
        "renew_util": renew_use / max(renew_avail, 1e-9),
        "peak_net_import": float(net.max()),
        "peak_valley_diff": float(net.max() - net.min()),
        "net_std": float(net.std()),
        "total_charge_MWh": float(df["ChargePower_MW"].sum()),
        "total_discharge_MWh": float(df["DischargePower_MW"].sum()),
    }


def baseline_summary(baseline, power):
    """附件基准的单区域/全局指标（同口径；baseline_state 已含价格与可用新能源）。"""
    del power
    rows = []
    for r in REGIONS:
        dd = baseline[baseline["Region"] == r]
        net = dd["NetGridImport_MW"].values
        rows.append({
            "Region": r,
            "cost_千元": ((dd["GridPurchase_MW"] * dd["ElectricityPrice_CNY_per_MWh"]
                           - dd["GridSell_MW"] * dd["SellPrice_CNY_per_MWh"]) / 1000.0).sum(),
            "carbon_tCO2": dd["CarbonEmission_tCO2"].sum(),
            "renew_util": (dd["UsedRenewable_MW"] + dd["RenewableCharge_MW"]
                           + dd["GridSell_MW"]).sum()
                          / max(dd["AvailableRenewable_MW"].sum(), 1e-9),
            "peak_net_import": float(net.max()),
            "peak_valley_diff": float(net.max() - net.min()),
            "net_std": float(net.std()),
        })
    return pd.DataFrame(rows)


# 主流程（自检：λ=0 有储能 / 无储能 / 附件基准）
def main():
    load, power, storage, baseline = load_data()
    print(f"区域 {len(REGIONS)} 个，时段 0–{T_END}（{T} 行/区域）")
    all_sum = []
    for r in REGIONS:
        s_on, df_on = solve_region(load, power, storage, baseline, r,
                                   lambda_carbon=0.0, storage_on=True,
                                   verbose=True)
        s_off, _ = solve_region(load, power, storage, baseline, r,
                                lambda_carbon=0.0, storage_on=False,
                                verbose=True)
        s_on["Region"] = r
        s_off["Region"] = r
        all_sum.append(s_on)
    s_on_df = pd.DataFrame(all_sum)
    s_off_df = pd.DataFrame([
        dict(solve_region(load, power, storage, baseline, r,
                          storage_on=False)[0], Region=r) for r in REGIONS])
    base = baseline_summary(baseline, power)

    print("\n汇总（全局，6 区域合计）：")
    for name, src in [("储能优化(λ=0)", s_on_df), ("无储能", s_off_df)]:
        print(f"  {name}: 成本 {src['cost_千元'].sum():,.0f} 千元  "
              f"碳 {src['carbon_tCO2'].sum():,.0f} tCO2  "
              f"利用率 {src['renew_util'].mean():.1%}")
    print(f"  附件基准: 成本 {base['cost_千元'].sum():,.0f} 千元  "
          f"碳 {base['carbon_tCO2'].sum():,.0f} tCO2  "
          f"利用率 {base['renew_util'].mean():.1%}")
    return s_on_df, base


if __name__ == "__main__":
    main()
