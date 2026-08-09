"""26 问题三储能协同优化：成本-碳帕累托扫描 + 三场景求解（Q3-M3）。
输出 results/26_pareto_points.xlsx、26_compromise_hourly.xlsx、26_nostorage_hourly.xlsx、26_storage_report.md。"""
import os
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
RES.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(Path(__file__).resolve().parent))
from importlib import import_module
g25 = import_module("25_storage_lp")
solve_region = g25.solve_region
load_data = g25.load_data
baseline_summary = g25.baseline_summary
REGIONS = g25.REGIONS

# 碳价扫描序列（元/tCO2）：从纯成本到碳排收敛
LAMBDA_SEQ = [0, 200, 500, 1000, 2000, 3500, 5000, 8000,
              12000, 20000, 35000, 50000]


# 全区域求解与全局聚合
def run_all_regions(lambda_carbon=0.0, storage_on=True, verbose=False):
    """6 区域独立 LP 求解，返回 (区域汇总表, 逐时段拼接表, 全局汇总 dict)。"""
    load, power, storage, baseline = load_data()
    sums, hours = [], []
    for r in REGIONS:
        s, df = solve_region(load, power, storage, baseline, r,
                             lambda_carbon=lambda_carbon,
                             storage_on=storage_on, verbose=False)
        s["Region"] = r
        sums.append(s)
        df["Region"] = r
        hours.append(df)
        if verbose:
            print(f"{r}: 成本 {s['cost_千元']:>12,.0f} 千元  碳 {s['carbon_tCO2']:>10,.0f}")
    sdf = pd.DataFrame(sums)
    hourly = pd.concat(hours, ignore_index=True)

    renew_use = (hourly["UsedRenewable_MW"] + hourly["RenewableCharge_MW"]
                 + hourly["GridSell_MW"]).sum()
    renew_avail = hourly["AvailableRenewable_MW"].sum()
    global_sum = {
        "cost_千元": float(sdf["cost_千元"].sum()),
        "carbon_tCO2": float(sdf["carbon_tCO2"].sum()),
        "renew_util": renew_use / max(renew_avail, 1e-9),
        "peak_net_import": float(sdf["peak_net_import"].max()),
        "peak_valley_diff": float(sdf["peak_valley_diff"].max()),
        "net_std": float(sdf["net_std"].max()),
        "total_charge_MWh": float(sdf["total_charge_MWh"].sum()),
        "total_discharge_MWh": float(sdf["total_discharge_MWh"].sum()),
    }
    return sdf, hourly, global_sum


def run_one(args):
    """多进程 worker：单个 λ 的全局扫描点。"""
    lam = args
    _, _, g = run_all_regions(lam, storage_on=True)
    return {"lambda_carbon": lam, **g}


# 非支配筛选 + 折中解（弦距法，与 22 号同规则）
def non_dominated_lambdas(df):
    df = df.sort_values("cost_千元").reset_index(drop=True)
    keep, best_carbon = [], np.inf
    for _, row in df.iterrows():
        if row["carbon_tCO2"] < best_carbon - 1e-9:
            keep.append(row["lambda_carbon"])
            best_carbon = row["carbon_tCO2"]
    return set(keep)


def choose_compromise(df, tol=0.02):
    """肘部点：归一化 (成本, 碳排) 坐标下距首尾端点连线最远的点。"""
    d = df[df["lambda_carbon"].isin(non_dominated_lambdas(df))]
    d = d.sort_values("cost_千元").reset_index(drop=True)
    if len(d) < 3:
        min_cost = df["cost_千元"].min()
        cand = d[d["cost_千元"] <= min_cost * (1 + tol)]
        if len(cand):
            return cand.loc[cand["carbon_tCO2"].idxmin(), "lambda_carbon"]
        return d.loc[d["carbon_tCO2"].idxmin(), "lambda_carbon"]
    x = (d["cost_千元"] - d["cost_千元"].min()) / \
        (d["cost_千元"].max() - d["cost_千元"].min() + 1e-9)
    y = (d["carbon_tCO2"] - d["carbon_tCO2"].min()) / \
        (d["carbon_tCO2"].max() - d["carbon_tCO2"].min() + 1e-9)
    x0, y0 = x.iloc[0], y.iloc[0]
    x1, y1 = x.iloc[-1], y.iloc[-1]
    a, b, c_ = y1 - y0, -(x1 - x0), (x1 * y0 - y1 * x0)
    denom = (a * a + b * b) ** 0.5 + 1e-12
    dist = np.abs(a * x + b * y + c_) / denom
    return d.loc[int(dist.idxmax()), "lambda_carbon"]


# 主流程
def main(lambda_seq=None):
    lambda_seq = lambda_seq or LAMBDA_SEQ
    n_workers = max(1, min(6, os.cpu_count() or 4))
    print(f"碳价扫描 {len(lambda_seq)} 点，进程数 {n_workers}")

    with Pool(n_workers) as pool:
        results = list(pool.imap_unordered(run_one,
                                           [int(l) for l in lambda_seq]))
    df = pd.DataFrame(results).sort_values("lambda_carbon").reset_index(drop=True)
    print("扫描完成：")
    for _, r in df.iterrows():
        print(f"  λ={int(r['lambda_carbon']):5d}  成本 {r['cost_千元']:>12,.0f} 千元  "
              f"碳 {r['carbon_tCO2']:>11,.0f} tCO2  利用率 {r['renew_util']:.1%}")

    # 非支配 + 折中
    dom = non_dominated_lambdas(df)
    df["on_frontier"] = df["lambda_carbon"].isin(dom)
    comp_lambda = choose_compromise(df)

    # 三场景
    load, power, storage, baseline = load_data()
    base = baseline_summary(baseline, power)
    _, hourly_comp, g_comp = run_all_regions(comp_lambda, storage_on=True,
                                             verbose=True)
    _, hourly_off, g_off = run_all_regions(0.0, storage_on=False)

    print("=" * 70)
    print(f"折中解 λ={comp_lambda}: 成本 {g_comp['cost_千元']:,.0f} 千元  "
          f"碳 {g_comp['carbon_tCO2']:,.0f} tCO2  利用率 {g_comp['renew_util']:.1%}")
    print(f"无储能: 成本 {g_off['cost_千元']:,.0f} 千元  碳 {g_off['carbon_tCO2']:,.0f} tCO2")
    print(f"基准:   成本 {base['cost_千元'].sum():,.0f} 千元  碳 {base['carbon_tCO2'].sum():,.0f} tCO2")

    # 落盘
    df["is_compromise"] = (df["lambda_carbon"] == comp_lambda).astype(int)
    df.to_excel(RES / "26_pareto_points.xlsx", index=False, sheet_name="points")
    hourly_comp.to_excel(RES / "26_compromise_hourly.xlsx", index=False,
                         sheet_name="hourly")
    hourly_off.to_excel(RES / "26_nostorage_hourly.xlsx", index=False,
                        sheet_name="hourly")
    write_report(df, base, g_comp, g_off, comp_lambda,
                 hourly_comp, hourly_off, baseline)
    print("\n已保存: results/26_pareto_points.xlsx, 26_compromise_hourly.xlsx, "
          "26_nostorage_hourly.xlsx, 26_storage_report.md")


def write_report(df, base, g_comp, g_off, comp_lambda,
                 hourly_comp, hourly_off, baseline):
    base_cost = base["cost_千元"].sum()
    base_carbon = base["carbon_tCO2"].sum()
    base_util = (baseline["UsedRenewable_MW"] + baseline["RenewableCharge_MW"]
                 + baseline["GridSell_MW"]).sum() \
                / max(baseline["AvailableRenewable_MW"].sum(), 1e-9)

    rep = ["# 26 问题三储能协同优化报告（Q3-M3）\n",
           "## 0. 方法",
           "- 决策：每区域每时段储能充放电（电网充 gc / 新能源充 rc / 放电 d）、购电 g、售电 s、新能源直接消纳 u、弃风弃光 cu、SOC",
           "- 约束：功率平衡；新能源分配；SOC 递推与上下限；SOC(2406)≥InitialSOC；充放电功率/购电/外送边界",
           "- 新能源消纳上限：直接消纳 ≤ 基准 UsedRenewable×K_SLACK(1.2)（口径与问题二一致，避免平凡解）",
           "- 目标：min(成本 + λ×碳排)，λ∈" +
           f"{[int(v) for v in sorted(df['lambda_carbon'].unique())]}（元/tCO2），扫描得成本-碳帕累托前沿",
           "- 折中解：前沿肘部点（弦距最大法）\n",
           "## 1. 帕累托扫描结果",
           "| λ(元/tCO2) | 运行成本(千元) | 碳排放(tCO2) | 新能源利用率 | 峰值净购电(MW) | 净购电峰谷差(MW) | 帕累托 |",
           "|---|---|---|---|---|---|---|"]
    for _, r in df.iterrows():
        rep.append(f"| {r['lambda_carbon']} | {r['cost_千元']:,.0f} | "
                   f"{r['carbon_tCO2']:,.0f} | {r['renew_util']:.1%} | "
                   f"{r['peak_net_import']:,.0f} | {r['peak_valley_diff']:,.0f} | "
                   f"{'是' if r['on_frontier'] else ''} |")
    rep += ["", "## 2. 帕累托前沿（非支配点）",
            "| λ(元/tCO2) | 成本(千元) | 碳(tCO2) | vs λ=0 成本 | vs λ=0 碳 | 边际减排成本(元/tCO2) |",
            "|---|---|---|---|---|---|"]
    base_row = df[df["lambda_carbon"] == 0].iloc[0]
    prev_c, prev_m = base_row["cost_千元"], base_row["carbon_tCO2"]
    for _, r in df[df["on_frontier"]].sort_values("cost_千元").iterrows():
        dc = r["cost_千元"] - prev_c
        dm = prev_m - r["carbon_tCO2"]
        mac = (dc * 1000.0 / dm) if dm > 1e-9 else float("inf")
        rep.append(f"| {r['lambda_carbon']} | {r['cost_千元']:,.0f} | "
                   f"{r['carbon_tCO2']:,.0f} | "
                   f"{(r['cost_千元'] / base_row['cost_千元'] - 1):+.2%} | "
                   f"{(r['carbon_tCO2'] / base_row['carbon_tCO2'] - 1):+.2%} | "
                   f"{mac:,.0f} |")
        prev_c, prev_m = r["cost_千元"], r["carbon_tCO2"]
    rep += ["", "## 3. 三场景全局对比（0–2406h 同口径）",
            "| 指标 | 附件基准 | 无储能 | 储能优化(折中) | 储能 vs 基准 | 储能 vs 无储能 |",
            "|---|---|---|---|---|---|"]
    rep += [
        f"| 运行成本(千元) | {base_cost:,.0f} | {g_off['cost_千元']:,.0f} | "
        f"{g_comp['cost_千元']:,.0f} | "
        f"{(g_comp['cost_千元'] / base_cost - 1):+.1%} | "
        f"{(g_comp['cost_千元'] / g_off['cost_千元'] - 1):+.1%} |",
        f"| 碳排放(tCO2) | {base_carbon:,.0f} | {g_off['carbon_tCO2']:,.0f} | "
        f"{g_comp['carbon_tCO2']:,.0f} | "
        f"{(g_comp['carbon_tCO2'] / base_carbon - 1):+.1%} | "
        f"{(g_comp['carbon_tCO2'] / g_off['carbon_tCO2'] - 1):+.1%} |",
        f"| 新能源利用率 | {base_util:.1%} | {g_off['renew_util']:.1%} | "
        f"{g_comp['renew_util']:.1%} | — | — |",
        f"| 区域峰值净购电(MW) | — | {g_off['peak_net_import']:,.0f} | "
        f"{g_comp['peak_net_import']:,.0f} | — | — |",
        f"| 净购电峰谷差(MW) | — | {g_off['peak_valley_diff']:,.0f} | "
        f"{g_comp['peak_valley_diff']:,.0f} | — | — |"]
    rep += ["", "## 4. 区域明细（折中解 vs 无储能）",
            "| 区域 | 成本-储能(千元) | 成本-无储能(千元) | 碳-储能(tCO2) | 碳-无储能(tCO2) | "
            "利用率-储能 | 利用率-无储能 | 峰值净购电(MW) | 峰谷差-储能 | 峰谷差-无储能 |",
            "|---|---|---|---|---|---|---|---|---|---|"]
    for r in REGIONS:
        s_comp = summarize_region(hourly_comp, r)
        s_off = summarize_region(hourly_off, r)
        rep.append(f"| {r} | {s_comp['cost_千元']:,.0f} | {s_off['cost_千元']:,.0f} | "
                   f"{s_comp['carbon_tCO2']:,.0f} | {s_off['carbon_tCO2']:,.0f} | "
                   f"{s_comp['renew_util']:.1%} | {s_off['renew_util']:.1%} | "
                   f"{s_comp['peak_net_import']:,.0f} | "
                   f"{s_comp['peak_valley_diff']:,.0f} | "
                   f"{s_off['peak_valley_diff']:,.0f} |")
    rep += ["", "## 5. 折中解",
            f"- 折中 λ = {comp_lambda} 元/tCO2",
            f"- 运行成本 {g_comp['cost_千元']:,.0f} 千元（vs λ=0 "
            f"{base_row['cost_千元']:,.0f}，{(g_comp['cost_千元'] / base_row['cost_千元'] - 1):+.2%}）",
            f"- 碳排放 {g_comp['carbon_tCO2']:,.0f} tCO2（vs λ=0 "
            f"{base_row['carbon_tCO2']:,.0f}，{(g_comp['carbon_tCO2'] / base_row['carbon_tCO2'] - 1):+.2%}）",
            f"- 储能充/放电量：{g_comp['total_charge_MWh']:,.0f} / "
            f"{g_comp['total_discharge_MWh']:,.0f} MWh",
            f"- 折中解逐时段表：results/26_compromise_hourly.xlsx"]
    (RES / "26_storage_report.md").write_text("\n".join(rep), encoding="utf-8")


def summarize_region(hourly, r):
    """由逐时段表重算区域指标（报告用，避免重复求解）。"""
    d = hourly[hourly["Region"] == r]
    net = d["NetGridImport_MW"].values
    return {
        "cost_千元": ((d["GridPurchase_MW"] * d["Price"]
                       - d["GridSell_MW"] * d["SellPrice"]) / 1000.0).sum(),
        "carbon_tCO2": (d["GridPurchase_MW"] * d["CI"]).sum(),
        "renew_util": (d["UsedRenewable_MW"] + d["RenewableCharge_MW"]
                       + d["GridSell_MW"]).sum()
                      / max(d["AvailableRenewable_MW"].sum(), 1e-9),
        "peak_net_import": float(net.max()),
        "peak_valley_diff": float(net.max() - net.min()),
    }


if __name__ == "__main__":
    main()
