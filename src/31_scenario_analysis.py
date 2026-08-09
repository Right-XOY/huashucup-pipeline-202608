"""31 问题四三场景对比分析（Q4-M5）。"""
import argparse
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
RES = ROOT / "results"
RES.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(Path(__file__).resolve().parent))
from importlib import import_module
g28 = import_module("28_carbon_latency_greedy")
g29 = import_module("29_joint_optimize")
g25 = import_module("25_storage_lp")
REGIONS = g28.REGIONS

LC0 = 50000.0      # 折中解碳价权重（Q4-M4 确定）
LL = 200.0         # 折中解时延权重
LS = 2000.0        # 电力层储能 LP 碳价权重
LC_ESC = [50000, 100000, 200000, 500000, 1000000, 2000000]   # 碳配额 λc 升档序列


_JOINT = None


def load_joint():
    tasks, power, cap, lat, storage, baseline = g29.load_joint_data()
    sc = pd.ExcelFile(PROC / "28_scenarios.xlsx")
    carbon = sc.parse("carbon_scenarios")
    price = sc.parse("price_scenarios")
    renew = sc.parse("renewable_scenarios")
    price_hourly = sc.parse("price_hourly_scaled")
    return (tasks, power, cap, lat, storage, baseline,
            carbon, price, renew, price_hourly)


def get_joint():
    """每 worker 进程惰性加载一次（spawn 下每进程独立）。"""
    global _JOINT
    if _JOINT is None:
        _JOINT = load_joint()
    return _JOINT


def apply_price(power, name, price_hourly):
    sc = price_hourly[price_hourly["Scenario"] == name][
        ["Hour", "Region", "PriceScale", "SellScale"]]
    p = power.merge(sc, on=["Hour", "Region"], how="left")
    p["ElectricityPrice_CNY_per_MWh"] *= p["PriceScale"].fillna(1.0)
    p["SellPrice_CNY_per_MWh"] *= p["SellScale"].fillna(1.0)
    return p.drop(columns=["PriceScale", "SellScale"])


def apply_renewable(power, scale):
    p = power.copy()
    p["AvailableRenewable_MW"] *= scale
    p["UsedRenewable_MW"] *= scale
    return p


def evaluate_storage_cap(load, power, storage, baseline, lambda_storage,
                         cap_per_region=None):
    """6 区域储能 LP（可选区域碳配额）。返回 (指标, hourly, discharge, sdf, ok)。"""
    sums, hours = [], []
    for r in REGIONS:
        cap = cap_per_region.get(r) if cap_per_region else None
        try:
            s, df = g25.solve_region(load, power, storage, baseline, r,
                                     lambda_carbon=lambda_storage,
                                     storage_on=True, verbose=False,
                                     carbon_cap=cap)
        except RuntimeError:
            return None, None, None, None, False
        s["Region"] = r
        sums.append(s)
        df["Region"] = r
        hours.append(df)
    sdf = pd.DataFrame(sums)
    hourly = pd.concat(hours, ignore_index=True)
    renew_use = (hourly["UsedRenewable_MW"] + hourly["RenewableCharge_MW"]
                 + hourly["GridSell_MW"]).sum()
    renew_avail = hourly["AvailableRenewable_MW"].sum()
    net = hourly["NetGridImport_MW"].values
    discharge = {(int(row["Hour"]), row["Region"]): float(row["DischargePower_MW"])
                 for _, row in hourly.iterrows()}
    g = {
        "cost_千元": float(sdf["cost_千元"].sum()),
        "carbon_tCO2": float(sdf["carbon_tCO2"].sum()),
        "renew_util": renew_use / max(renew_avail, 1e-9),
        "peak_net_import_MW": float(net.max()),
        "peak_valley_diff_MW": float(net.max() - net.min()),
        "total_charge_MWh": float(sdf["total_charge_MWh"].sum()),
        "total_discharge_MWh": float(sdf["total_discharge_MWh"].sum()),
    }
    return g, hourly, discharge, sdf, True


def run_separated(lc, power, tasks, cap, lat, storage, baseline,
                  cap_per_region=None, renew_scale=1.0):
    """分离两阶段：折中 λ 调度 → 储能 LP（可选碳约束）。返回指标 dict/None。"""
    res = g28.schedule_once(lambda_carbon=lc, lambda_latency=LL,
                            power=power, tasks=tasks, cap=cap, lat=lat,
                            discharge=None)
    load = g29.build_load_from_settle(res["df_settle"])
    bl = baseline
    if renew_scale != 1.0:
        bl = baseline.copy()
        bl["UsedRenewable_MW"] = bl["UsedRenewable_MW"] * renew_scale
    g, hourly, discharge, sdf, ok = evaluate_storage_cap(
        load, power, storage, bl, LS, cap_per_region=cap_per_region)
    if not ok:
        return None
    return {
        "cost_千元": g["cost_千元"],
        "carbon_tCO2": g["carbon_tCO2"],
        "renew_util": g["renew_util"],
        "peak_net_import_MW": g["peak_net_import_MW"],
        "peak_valley_diff_MW": g["peak_valley_diff_MW"],
        "total_charge_MWh": g["total_charge_MWh"],
        "total_discharge_MWh": g["total_discharge_MWh"],
        "qos_all_ms": res["qos_all_ms"],
        "total_latency_ms": res["total_latency_ms"],
        "n_migrated": res["n_migrated"],
        "n_unscheduled": res["n_unscheduled"],
        "lambda_carbon": lc,
        "discharge": discharge,
        "load": load,
        "sdf": sdf,
    }


def worker(job):
    """单场景 worker（Pool 并行）。job = (kind, tag, prm)。"""
    kind, tag, prm = job
    (tasks, power, cap, lat, storage, baseline, carbon, price, renew,
     price_hourly) = get_joint()
    t0 = time.time()

    if kind == "P":
        p = apply_price(power, tag, price_hourly)
        m = run_separated(LC0, p, tasks, cap, lat, storage, baseline)
        if m is None:
            return {"kind": kind, "tag": tag, "feasible": False,
                    "t_s": time.time() - t0}
        m.update({"kind": kind, "tag": tag, "feasible": True,
                  "met": True, "t_s": time.time() - t0})
        return m

    if kind == "R":
        p = apply_renewable(power, prm["renew_scale"])
        m = run_separated(LC0, p, tasks, cap, lat, storage, baseline,
                          renew_scale=prm["renew_scale"])
        if m is None:
            return {"kind": kind, "tag": tag, "feasible": False,
                    "t_s": time.time() - t0}
        m.update({"kind": kind, "tag": tag, "feasible": True,
                  "met": True, "t_s": time.time() - t0})
        return m

    if kind == "C":
        capv = prm["cap"]
        last = None
        for lc in LC_ESC:
            # λc 升档近似碳配额（碳排随 λc 单调下降），取最小达标档；
            # 区域独立 LP 下硬配额拆分后高碳区域可能超配，不可行。
            m = run_separated(lc, power, tasks, cap, lat, storage, baseline)
            if m is None:
                continue
            last = m
            if m["carbon_tCO2"] <= capv * 1.0001:
                last.update({"kind": kind, "tag": tag, "feasible": True,
                             "met": True, "t_s": time.time() - t0,
                             "cap_tCO2": capv})
                return last
        if last is not None:
            last.update({"kind": kind, "tag": tag, "feasible": True,
                         "met": False, "t_s": time.time() - t0,
                         "cap_tCO2": capv})
            return last
        return {"kind": kind, "tag": tag, "feasible": False,
                "met": False, "t_s": time.time() - t0, "cap_tCO2": capv}

    # BASE
    m = run_separated(LC0, power, tasks, cap, lat, storage, baseline)
    if m is None:
        return {"kind": kind, "tag": tag, "feasible": False,
                "t_s": time.time() - t0}
    m.update({"kind": kind, "tag": tag, "feasible": True, "met": True,
              "t_s": time.time() - t0})
    return m


def _no_discharge(rows):
    """去掉放电曲线字段（dict 无法写入 xlsx）。"""
    return [{k: v for k, v in x.items() if k != "discharge"} for x in rows]


def metric_table(rows):
    hdr = "| 场景 | 成本(千元) | 碳(tCO2) | 利用率 | 峰值净购电(MW) | QoS(ms) | 迁移数 | 放电(MWh) |"
    sep = "|---|---|---|---|---|---|---|---|"
    lines = [hdr, sep]
    for r in rows:
        if not r.get("feasible", False):
            lines.append(
                f"| {r['tag']}（储能LP不可行） | — | — | — | — | — | — | — |")
            continue
        met = "✅" if r.get("met", True) else "⚠️未达配额"
        lines.append(
            f"| {r['tag']} {met} | {r['cost_千元']:,.0f} | "
            f"{r['carbon_tCO2']:,.0f} | {r['renew_util']:.1%} | "
            f"{r['peak_net_import_MW']:,.0f} | {r['qos_all_ms']:.2f} | "
            f"{int(r['n_migrated'])} | {r['total_discharge_MWh']:,.0f} |")
    return "\n".join(lines)


def write_report(carbon_rows, price_rows, renew_rows, base_rows,
                 attachment_carbon=None):
    base = base_rows[0]
    rep = ["# 31 问题四三场景对比分析报告（Q4-M5）\n",
           "## 0. 方法",
           "- 统一口径：分离两阶段 = 折中 λ 调度（λc=50000, λl=200）→ 6 区域储能 LP"
           "（λs=2000）；与 Q4-M4 折中解 iter0 一致，联合迭代增益见 29/30 报告",
           "- 碳约束：以 λ_carbon 升档近似配额强度（碳排随 λc 单调下降），"
           "取满足配额的最小 λc 档（≤2000000）；最高档仍未达标则如实标注",
           f"- 基准场景（P0/R0/λc=50000）：成本 {base['cost_千元']:,.0f} 千元，"
           f"碳 {base['carbon_tCO2']:,.0f} tCO2，利用率 {base['renew_util']:.1%}\n",
           "## 1. 碳约束场景（总碳配额档位）",
           f"配额档 = 模型无约束碳排（BASE，{base['carbon_tCO2']:,.0f} tCO2）"
           "×100%/95%/90%/85%/80%；"
           "实际碳为储能结算后总碳排（以 λc 升档近似配额，未达配额档标注⚠️）。",
           metric_table(carbon_rows),
           ""]
    if attachment_carbon:
        rep += [
           "双基准解读：",
           f"- 相对附件基准（{attachment_carbon:,.0f} tCO2）：模型 λc=50000 碳排 "
           f"{base['carbon_tCO2']:,.0f}（{base['carbon_tCO2'] / attachment_carbon:.1%}），"
           "附件口径配额档（基准×80%–100% = "
           f"{attachment_carbon * 0.8:,.0f}–{attachment_carbon:,.0f} tCO2）全部宽松满足"
           " → 算-储-电协同下碳配额不构成瓶颈；",
           f"- 相对模型自身无约束碳排：仅 100% 档满足；95%–80% 档在 λc=2000000 "
           f"（碳下限 {min(r['carbon_tCO2'] for r in carbon_rows if r.get('feasible')):,.0f} tCO2，"
           f"较 λc=50000 仅 −{1 - min(r['carbon_tCO2'] for r in carbon_rows if r.get('feasible')) / base['carbon_tCO2']:.1%})"
           "仍不可达 → 调度迁移+储能减碳已饱和，进一步压碳需 CCUS/绿证等额外手段。",
           ""]
    rep += ["## 2. 电价机制场景",
            metric_table(price_rows),
            "",
            "## 3. 新能源波动场景",
            metric_table(renew_rows),
            ""]
    (RES / "31_scenario_report.md").write_text("\n".join(rep), encoding="utf-8")


def get_base_carbon():
    """已保存 BASE 场景碳排（模型无约束碳排），用作碳配额基准。"""
    path = RES / "31_scenario_results.xlsx"
    if path.exists():
        try:
            df = pd.read_excel(path, sheet_name="all")
            b = df[(df["kind"] == "BASE") & (df["feasible"] == True)]
            if len(b):
                return float(b.iloc[0]["carbon_tCO2"])
        except Exception:
            pass
    return None


def run_base():
    print("先计算 BASE 基准场景（无约束，获取碳配额基准）...")
    r = worker(("BASE", "BASE_基准", {}))
    print(f"  BASE: 成本 {r['cost_千元']:,.0f} 千元，"
          f"碳 {r['carbon_tCO2']:,.0f} tCO2，利用率 {r['renew_util']:.1%}")
    return r


def main(n_workers=None, only=None, report_only=False):
    from multiprocessing import Pool
    import os
    n_workers = n_workers or max(1, min(6, os.cpu_count() or 4))
    (tasks, power, cap, lat, storage, baseline, carbon, price, renew,
     price_hourly) = load_joint()
    attachment_carbon = float(baseline["CarbonEmission_tCO2"].sum())

    if report_only:
        old = pd.read_excel(RES / "31_scenario_results.xlsx", sheet_name="all")
        all_rows = [{k: v for k, v in dict(r).items() if k != "Unnamed: 0"}
                    for _, r in old.iterrows()]
        base_rows = [r for r in all_rows if r["kind"] == "BASE"]
        carbon_rows = [r for r in all_rows if r["kind"] == "C"]
        price_rows = [r for r in all_rows if r["kind"] in ("P", "BASE")]
        renew_rows = [r for r in all_rows if r["kind"] in ("R", "BASE")]
        write_report(carbon_rows, price_rows, renew_rows, base_rows,
                     attachment_carbon=attachment_carbon)
        print("仅重出报告（--report_only，未重算场景）")
        return

    only_set = {x.strip().upper() for x in only.split(",")} if only else None
    # 配额基准用模型无约束碳排（BASE）：附件未优化碳排远高于模型，
    # 以其为基准则所有配额档均为松约束，碳约束场景失效。
    base_carbon = get_base_carbon()
    if base_carbon is None and (only_set is None or "BASE" in only_set
                                or "C" in only_set):
        base_carbon = run_base()["carbon_tCO2"]

    jobs = []
    for _, r in carbon.iterrows():
        jobs.append(("C", r["Scenario"],
                     {"cap": base_carbon * float(r["CapScale"])}))
    for _, r in price.iterrows():
        if r["Scenario"] == "P0_基准":
            continue
        jobs.append(("P", r["Scenario"], {}))
    for _, r in renew.iterrows():
        if r["Scenario"] == "R0_基准":
            continue
        jobs.append(("R", r["Scenario"], {"renew_scale": float(r["RenewableScale"])}))
    if only_set:
        jobs = [j for j in jobs if j[0] in only_set]
    print(f"Q4-M5 三场景对比：{len(jobs)} 个场景（{n_workers} 进程并行）"
          f"{'，类别: ' + only if only else ''}"
          f"{'，碳配额基准=' + format(base_carbon, ',.0f') + ' tCO2' if base_carbon else ''}")
    for j in jobs:
        print("  ", j[1])

    t0 = time.time()
    results = []
    try:
        with Pool(n_workers) as pool:
            for r in pool.imap_unordered(worker, jobs):
                results.append(r)
                print(f"  完成 {r['tag']:<28} "
                      f"{'可行' if r.get('feasible') else '不可行'}  "
                      f"λc={r.get('lambda_carbon', LC0):>8,.0f}  "
                      f"耗时 {r.get('t_s', 0):.0f}s")
    except KeyboardInterrupt:
        print("中断：部分结果已计算，可重跑（多进程场景无 partial，需从头）")
        raise
    print(f"全部场景完成，耗时 {(time.time() - t0) / 60:.1f} 分钟")

    # 合并已有结果（支持 --only 部分重跑，按 tag 覆盖对应场景）
    new_rows = {r["tag"]: r for r in results}
    path = RES / "31_scenario_results.xlsx"
    if path.exists():
        try:
            old = pd.read_excel(path, sheet_name="all")
            for _, row in old.iterrows():
                d = dict(row)
                d.pop("Unnamed: 0", None)
                if d.get("tag") not in new_rows:
                    new_rows[d["tag"]] = d
        except Exception:
            pass
    all_rows = list(new_rows.values())
    res_df = pd.DataFrame(_no_discharge(all_rows))
    base_rows = [r for r in all_rows if r["kind"] == "BASE"]
    carbon_rows = [r for r in all_rows if r["kind"] == "C"]
    price_rows = [r for r in all_rows if r["kind"] in ("P", "BASE")]
    renew_rows = [r for r in all_rows if r["kind"] in ("R", "BASE")]

    with pd.ExcelWriter(RES / "31_scenario_results.xlsx", engine="openpyxl") as w:
        res_df.to_excel(w, sheet_name="all", index=False)
        if carbon_rows:
            pd.DataFrame(_no_discharge(carbon_rows)).to_excel(
                w, sheet_name="carbon", index=False)
        if any(r["kind"] == "P" for r in all_rows):
            pd.DataFrame(_no_discharge(price_rows)).to_excel(
                w, sheet_name="price", index=False)
        if any(r["kind"] == "R" for r in all_rows):
            pd.DataFrame(_no_discharge(renew_rows)).to_excel(
                w, sheet_name="renewable", index=False)
    write_report(carbon_rows, price_rows, renew_rows, base_rows,
                 attachment_carbon=attachment_carbon)

    print("\n=== 碳约束场景 ===")
    for r in sorted(carbon_rows, key=lambda x: x["tag"]):
        if r.get("feasible"):
            print(f"  {r['tag']:<8} 配额 {r.get('cap_tCO2', 0):>12,.0f}  "
                  f"实际碳 {r['carbon_tCO2']:>12,.0f}  "
                  f"λc={r['lambda_carbon']:>8,.0f}  "
                  f"成本 {r['cost_千元']:>12,.0f}  "
                  f"{'达标' if r.get('met') else '未达标'}")
        else:
            print(f"  {r['tag']:<8} 不可达")
    print("=== 电价机制场景 ===")
    for r in price_rows:
        if r.get("feasible"):
            print(f"  {r['tag']:<20} 成本 {r['cost_千元']:>12,.0f}  "
                  f"碳 {r['carbon_tCO2']:>11,.0f}")
    print("=== 新能源波动场景 ===")
    for r in renew_rows:
        if r.get("feasible"):
            print(f"  {r['tag']:<20} 成本 {r['cost_千元']:>12,.0f}  "
                  f"碳 {r['carbon_tCO2']:>11,.0f}  利用率 {r['renew_util']:.1%}")
    print("已保存: results/31_scenario_results.xlsx, 31_scenario_report.md")
    return results


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Q4-M5 三场景对比分析")
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--only", type=str, default=None,
                    help="仅运行指定类别：C / P / R / BASE（逗号分隔）")
    ap.add_argument("--report_only", action="store_true",
                    help="仅重出报告（读 31_scenario_results.xlsx，不重算场景）")
    args = ap.parse_args()
    main(n_workers=args.workers, only=args.only, report_only=args.report_only)
