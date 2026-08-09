"""29 问题四算-储-电联合优化：电力层储能评估 + 迭代耦合循环（Q4-M3）。

双层迭代：算力层（28 schedule_once）给定放电曲线 D 贪心调度 → 电力层
（25 solve_region）用调度后负荷解 6 区域储能 LP → 提取新放电曲线 D' 反馈
算力层（结算 G = max(0, Total_Load − U − D)），直至成本/碳排/调度变化率
低于阈值收敛。分离 = iter0 两阶段，联合 = 收敛迭代解。
输入 28_joint_input.xlsx，输出 results/29_*。
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
RES = ROOT / "results"
RES.mkdir(parents=True, exist_ok=True)

DISCHARGE_PATH = RES / "29_discharge_curve.xlsx"

sys.path.insert(0, str(Path(__file__).resolve().parent))
from importlib import import_module
g28 = import_module("28_carbon_latency_greedy")
schedule_once = g28.schedule_once
REGIONS = g28.REGIONS
g25 = import_module("25_storage_lp")
solve_region = g25.solve_region


# 数据与负荷构造
def load_joint_data():
    """加载联合模型全部输入（算力层 + 电力层）。"""
    tasks, power, cap, lat = g28.load_data()
    storage = pd.read_excel(PROC / "28_joint_input.xlsx",
                            sheet_name="storage_params").set_index("Region")
    baseline = pd.read_excel(PROC / "28_joint_input.xlsx",
                             sheet_name="baseline_state")
    return tasks, power, cap, lat, storage, baseline


def build_load_from_settle(df_settle):
    """调度结算表 → 电力层给定负荷表（solve_region 兼容结构）。

    df_settle 的 IT/Total_Load 口径与 24 号 given_load 一致，仅重命名列。
    """
    d = df_settle[["Hour", "Region", "IT_Load_MW", "Total_Load_MW"]].copy()
    return d.rename(columns={
        "IT_Load_MW": "Given_IT_Load_MW",
        "Total_Load_MW": "Given_Total_Load_MW",
    })


# 电力层：6 区域储能 LP 评估
def evaluate_storage(load, power, storage, baseline, lambda_storage=0.0,
                     verbose=False):
    """电力层储能评估：6 区域独立 LP。

    返回 (全局指标, 逐时段表, 放电曲线 dict, 区域汇总表)；
    放电曲线 {(h, r): MW} 供算力层购电抵扣（迭代耦合反馈）。
    """
    sums, hours = [], []
    for r in REGIONS:
        s, df = solve_region(load, power, storage, baseline, r,
                             lambda_carbon=lambda_storage, storage_on=True,
                             verbose=verbose)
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
    global_sum = {
        "cost_千元": float(sdf["cost_千元"].sum()),
        "carbon_tCO2": float(sdf["carbon_tCO2"].sum()),
        "renew_util": renew_use / max(renew_avail, 1e-9),
        "peak_net_import_MW": float(net.max()),           # 区域峰值净购电最大值
        "peak_valley_diff_MW": float(net.max() - net.min()),
        "total_charge_MWh": float(sdf["total_charge_MWh"].sum()),
        "total_discharge_MWh": float(sdf["total_discharge_MWh"].sum()),
    }
    return global_sum, hourly, discharge, sdf


# 迭代耦合循环
def schedule_key(df_sched):
    """调度稳定度指纹：{(TaskID): (执行区域, 开工时点)}。"""
    if df_sched is None or len(df_sched) == 0:
        return {}
    return {int(r["TaskID"]): (r["ExecRegion"], round(float(r["StartHour"]), 1))
            for _, r in df_sched.iterrows()}


def persist_discharge(discharge, path=None):
    """持久化放电曲线（断点续跑用）。"""
    path = path or DISCHARGE_PATH
    if discharge is None:
        return
    d = pd.DataFrame([{"Hour": h, "Region": r, "DischargePower_MW": v}
                      for (h, r), v in discharge.items()])
    d.to_excel(path, index=False, sheet_name="discharge")


def load_discharge(path=None):
    """读取已保存的放电曲线。"""
    path = path or DISCHARGE_PATH
    d = pd.read_excel(path, sheet_name="discharge")
    return {(int(r["Hour"]), r["Region"]): float(r["DischargePower_MW"])
            for _, r in d.iterrows()}


def iterate_joint(lambda_carbon=1000.0, lambda_latency=200.0,
                  lambda_storage=2000.0, max_iter=6, tol=1e-3,
                  sched_tol=0.15, alpha=1.0, W=168, step=24, progress=True,
                  init_history=None, init_discharge=None, persist=True):
    """算-储-电迭代耦合主循环。

    lambda_storage: 电力层储能 LP 的碳价权重（元/tCO2）
    tol           : 成本/碳排相对变化收敛阈值（默认 1e-3=0.1%；贪心等价解
                    的时点/区域微调会造成成本小幅摆动，0.01% 严格阈值需更多轮次）
    sched_tol     : 相邻轮调度变化率阈值（默认 0.15；目标层收敛后调度层
                    仍可能保持 ~10% 等价抖动）
    alpha         : 放电曲线阻尼系数（<1 抑制振荡）
    init_history/init_discharge: 断点续跑输入（None 表示从"分离"iter0 开始）

    返回 dict：history（iter 0 即"分离"两阶段）、converged、final。
    """
    tasks, power, cap, lat, storage, baseline = load_joint_data()
    discharge = init_discharge
    history = list(init_history) if init_history else []
    prev_pl = None
    prev_key = None
    final = None
    converged = False
    it0 = len(history)
    if history:
        prev_pl = {"cost_千元": history[-1]["cost_千元"],
                   "carbon_tCO2": history[-1]["carbon_tCO2"]}

    for it in range(it0, it0 + max_iter):
        t0 = time.time()
        res = schedule_once(lambda_carbon=lambda_carbon,
                            lambda_latency=lambda_latency, W=W, step=step,
                            progress=False, power=power, tasks=tasks,
                            cap=cap, lat=lat, discharge=discharge)
        t_sched = time.time() - t0

        load = build_load_from_settle(res["df_settle"])
        t1 = time.time()
        pl, hourly, discharge_new, sdf = evaluate_storage(
            load, power, storage, baseline, lambda_storage=lambda_storage)
        t_pl = time.time() - t1

        key = schedule_key(res["df_sched"])
        row = {
            "iter": it,
            "cost_千元": pl["cost_千元"],
            "carbon_tCO2": pl["carbon_tCO2"],
            "renew_util": pl["renew_util"],
            "peak_net_import_MW": pl["peak_net_import_MW"],
            "peak_valley_diff_MW": pl["peak_valley_diff_MW"],
            "qos_all_ms": res["qos_all_ms"],
            "total_latency_ms": res["total_latency_ms"],
            "n_migrated": res["n_migrated"],
            "n_unscheduled": res["n_unscheduled"],
            "total_charge_MWh": pl["total_charge_MWh"],
            "total_discharge_MWh": pl["total_discharge_MWh"],
            "dcost": np.nan, "dcarbon": np.nan, "schedule_changed": np.nan,
            "t_sched_s": t_sched, "t_storage_s": t_pl,
        }
        if prev_pl is not None:
            row["dcost"] = abs(pl["cost_千元"] - prev_pl["cost_千元"]) \
                / max(abs(prev_pl["cost_千元"]), 1.0)
            row["dcarbon"] = abs(pl["carbon_tCO2"] - prev_pl["carbon_tCO2"]) \
                / max(abs(prev_pl["carbon_tCO2"]), 1.0)
            if prev_key is not None:
                n_chg = sum(1 for k in set(key) | set(prev_key)
                            if key.get(k) != prev_key.get(k))
                row["schedule_changed"] = n_chg / max(len(key), 1)
        history.append(row)

        if progress:
            print(f"  iter {it}: 成本 {row['cost_千元']:>12,.0f} 千元  "
                  f"碳 {row['carbon_tCO2']:>11,.0f}  tCO2  "
                  f"利用率 {row['renew_util']:.1%}  "
                  f"峰值净购电 {row['peak_net_import_MW']:,.0f} MW  "
                  f"QoS {row['qos_all_ms']:.2f}ms  "
                  f"放电 {row['total_discharge_MWh']:,.0f} MWh  "
                  f"({t_sched:.0f}s + {t_pl:.0f}s)")

        final = {"res": res, "pl": pl, "hourly": hourly,
                 "discharge": discharge_new, "load": load, "sdf": sdf}
        if prev_pl is not None and (
                row["dcost"] < tol and row["dcarbon"] < tol
                and row["schedule_changed"] < sched_tol):
            converged = True
        prev_pl, prev_key = pl, key
        if converged:
            break
        # 阻尼更新放电曲线，抑制振荡
        if alpha < 1.0 and discharge is not None:
            discharge = {h: alpha * discharge_new.get(h, 0.0)
                         + (1 - alpha) * discharge.get(h, 0.0)
                         for h in set(discharge_new) | set(discharge)}
        else:
            discharge = discharge_new
        if persist:
            persist_discharge(discharge)

    return {"history": history, "converged": converged, "final": final}


# 报告
def write_report(hist, converged, final, params=None, out=None):
    out = out or (RES / "29_joint_report.md")
    params = params or {}
    sep = hist[0]
    joint = hist[-1]
    f = final
    base = sep
    dcost = (joint["cost_千元"] / base["cost_千元"] - 1) if base["cost_千元"] else 0.0
    dcarb = (joint["carbon_tCO2"] / base["carbon_tCO2"] - 1) if base["carbon_tCO2"] else 0.0
    dutil = joint["renew_util"] - base["renew_util"]
    dpeak = joint["peak_net_import_MW"] - base["peak_net_import_MW"]
    dqos = joint["qos_all_ms"] - base["qos_all_ms"]

    rep = ["# 29 问题四算-储-电联合优化报告（Q4-M3）\n",
           "## 0. 运行参数",
           f"- 算力层：λ_carbon = {params.get('lambda_carbon', 0.0):g}，"
           f"λ_latency = {params.get('lambda_latency', 0.0):g}，"
           f"最大迭代 {params.get('max_iter', 0)} 轮，"
           f"收敛阈值 tol = {params.get('tol', 0.0):g}",
           f"- 电力层：6 区域独立储能 LP（λ_storage = {params.get('lambda_storage', 0.0):g}），"
           f"消纳上限口径 = 基准 UsedRenewable×K_SLACK(1.2)",
           "- 迭代耦合：放电曲线反馈算力层购电抵扣，"
           "Δ成本/Δ碳排 与调度变化率同时低于阈值判收敛",
           "- 分离 = iter 0（先调度后储能）；联合 = 收敛迭代解\n",
           "## 1. 迭代耦合过程",
           "| iter | 成本(千元) | 碳(tCO2) | 利用率 | 峰值净购电(MW) | QoS(ms) | "
           "迁移数 | 放电(MWh) | Δ成本 | Δ碳排 | 调度变化率 |",
           "|---|---|---|---|---|---|---|---|---|---|---|"]

    def _fchg(v):
        if v is None or (isinstance(v, float) and np.isnan(v)):
            return "—"
        return f"{v:.2%}"

    for row in hist:
        rep.append(f"| {int(row['iter'])} | {row['cost_千元']:,.0f} | "
                   f"{row['carbon_tCO2']:,.0f} | "
                   f"{row['renew_util']:.1%} | {row['peak_net_import_MW']:,.0f} | "
                   f"{row['qos_all_ms']:.2f} | {int(row['n_migrated'])} | "
                   f"{row['total_discharge_MWh']:,.0f} | "
                   f"{_fchg(row['dcost'])} | {_fchg(row['dcarbon'])} | "
                   f"{_fchg(row['schedule_changed'])} |")
    rep.append("")
    rep.append(f"**迭代收敛：{'是' if converged else '否（已达最大迭代轮数）'}**\n")
    rep += ["## 2. 分离 vs 联合（0–2406h 同口径）",
            "| 指标 | 分离(两阶段) | 联合(迭代收敛) | 变化 |",
            "|---|---|---|---|",
            f"| 运行成本(千元) | {base['cost_千元']:,.0f} | {joint['cost_千元']:,.0f} | "
            f"{dcost:+.2%} |",
            f"| 碳排放(tCO2) | {base['carbon_tCO2']:,.0f} | {joint['carbon_tCO2']:,.0f} | "
            f"{dcarb:+.2%} |",
            f"| 新能源利用率 | {base['renew_util']:.1%} | {joint['renew_util']:.1%} | "
            f"{dutil:+.1%} |",
            f"| 区域峰值净购电(MW) | {base['peak_net_import_MW']:,.0f} | "
            f"{joint['peak_net_import_MW']:,.0f} | {dpeak:+,.0f} |",
            f"| QoS(ms, GPU加权) | {base['qos_all_ms']:.2f} | {joint['qos_all_ms']:.2f} | "
            f"{dqos:+.2f} |",
            f"| 总网络时延(ms) | {base['total_latency_ms']:,.0f} | "
            f"{joint['total_latency_ms']:,.0f} | "
            f"{(joint['total_latency_ms'] / base['total_latency_ms'] - 1):+.2%} |",
            f"| 跨区迁移任务数 | {int(base['n_migrated'])} | {int(joint['n_migrated'])} | "
            f"{int(joint['n_migrated']) - int(base['n_migrated']):+,d} |",
            f"| 未调度任务数 | {int(base['n_unscheduled'])} | {int(joint['n_unscheduled'])} | — |",
            f"| 储能充/放电(MWh) | {base['total_charge_MWh']:,.0f} / "
            f"{base['total_discharge_MWh']:,.0f} | {joint['total_charge_MWh']:,.0f} / "
            f"{joint['total_discharge_MWh']:,.0f} | — |",
            "",
            "## 3. 区域明细（联合收敛解）",
            "| 区域 | 成本(千元) | 碳(tCO2) | 利用率 | 峰值净购电(MW) | 峰谷差(MW) | "
            "充电(MWh) | 放电(MWh) |",
            "|---|---|---|---|---|---|---|---|"]
    sdf = f["sdf"].set_index("Region")
    for r in REGIONS:
        rep.append(f"| {r} | {sdf.loc[r, 'cost_千元']:,.0f} | "
                   f"{sdf.loc[r, 'carbon_tCO2']:,.0f} | "
                   f"{sdf.loc[r, 'renew_util']:.1%} | "
                   f"{sdf.loc[r, 'peak_net_import']:,.0f} | "
                   f"{sdf.loc[r, 'peak_valley_diff']:,.0f} | "
                   f"{sdf.loc[r, 'total_charge_MWh']:,.0f} | "
                   f"{sdf.loc[r, 'total_discharge_MWh']:,.0f} |")
    rep += ["", "## 4. 输出文件",
            "- results/29_iteration_log.xlsx", "- results/29_joint_schedule.xlsx",
            "- results/29_joint_settle.xlsx", "- results/29_power_layer_hourly.xlsx"]
    (out).write_text("\n".join(rep), encoding="utf-8")


# 收敛判定与"仅重出报告"（--finalize，不重跑迭代）
def judge_convergence(history, tol, sched_tol):
    """按最新一轮相对变化判定收敛（dcost/dcarbon < tol 且调度变化率 < sched_tol）。"""
    if len(history) < 2:
        return False
    last = history[-1]

    def _ok(v, t):
        return v is not None and not (isinstance(v, float) and np.isnan(v)) and v < t

    return (_ok(last.get("dcost"), tol) and _ok(last.get("dcarbon"), tol)
            and _ok(last.get("schedule_changed"), sched_tol))


def pl_from_hourly(hourly):
    """由电力层逐时段表重算全局指标（finalize 用，避免重复求解）。"""
    renew_use = (hourly["UsedRenewable_MW"] + hourly["RenewableCharge_MW"]
                 + hourly["GridSell_MW"]).sum()
    renew_avail = hourly["AvailableRenewable_MW"].sum()
    net = hourly["NetGridImport_MW"].values
    return {
        "cost_千元": float(((hourly["GridPurchase_MW"] * hourly["Price"]
                             - hourly["GridSell_MW"] * hourly["SellPrice"]) / 1000.0).sum()),
        "carbon_tCO2": float((hourly["GridPurchase_MW"] * hourly["CI"]).sum()),
        "renew_util": renew_use / max(renew_avail, 1e-9),
        "peak_net_import_MW": float(net.max()),
        "peak_valley_diff_MW": float(net.max() - net.min()),
        "total_charge_MWh": float(hourly["ChargePower_MW"].sum()),
        "total_discharge_MWh": float(hourly["DischargePower_MW"].sum()),
    }


def region_summary_from_hourly(hourly):
    """由逐时段表重算区域汇总表（finalize 用，字段与 solve_region summary 一致）。"""
    rows = []
    for r in REGIONS:
        d = hourly[hourly["Region"] == r]
        net = d["NetGridImport_MW"].values
        rows.append({
            "Region": r,
            "cost_千元": ((d["GridPurchase_MW"] * d["Price"]
                           - d["GridSell_MW"] * d["SellPrice"]) / 1000.0).sum(),
            "carbon_tCO2": (d["GridPurchase_MW"] * d["CI"]).sum(),
            "renew_util": (d["UsedRenewable_MW"] + d["RenewableCharge_MW"]
                           + d["GridSell_MW"]).sum()
                          / max(d["AvailableRenewable_MW"].sum(), 1e-9),
            "peak_net_import": float(net.max()),
            "peak_valley_diff": float(net.max() - net.min()),
            "total_charge_MWh": float(d["ChargePower_MW"].sum()),
            "total_discharge_MWh": float(d["DischargePower_MW"].sum()),
        })
    return pd.DataFrame(rows)


def load_saved_history():
    """读取已保存的迭代日志（29_iteration_log.xlsx）。"""
    hdf = pd.read_excel(RES / "29_iteration_log.xlsx", sheet_name="iter")
    hdf = hdf.where(pd.notnull(hdf), None)
    return [dict(row) for _, row in hdf.iterrows()]


def load_saved_final():
    """由已保存文件重建 final 状态（29_*_schedule/settle/hourly.xlsx）。"""
    sched = pd.read_excel(RES / "29_joint_schedule.xlsx", sheet_name="schedule")
    settle = pd.read_excel(RES / "29_joint_settle.xlsx", sheet_name="settle")
    hourly = pd.read_excel(RES / "29_power_layer_hourly.xlsx", sheet_name="hourly")
    return {"res": {"df_sched": sched, "df_settle": settle},
            "pl": pl_from_hourly(hourly),
            "hourly": hourly,
            "sdf": region_summary_from_hourly(hourly),
            "load": None, "discharge": None}


# 主流程
def main(lambda_carbon=1000.0, lambda_latency=200.0, lambda_storage=2000.0,
         max_iter=6, tol=1e-3, sched_tol=0.15, alpha=1.0, resume=False,
         finalize=False):
    if finalize:
        # 仅重判收敛 + 重出报告（不重跑迭代）
        hist = load_saved_history()
        out = {"history": hist,
               "converged": judge_convergence(hist, tol, sched_tol),
               "final": load_saved_final()}
        print(f"Q4-M3 仅重判收敛（不重跑）：{len(hist)} 轮，"
              f"tol={tol:g}, sched_tol={sched_tol:g}，收敛: {out['converged']}")
    elif resume and (RES / "29_iteration_log.xlsx").exists():
        # 断点续跑：读取历史与放电曲线，从最后轮次继续迭代
        init_history = load_saved_history()
        init_discharge = load_discharge() if DISCHARGE_PATH.exists() else None
        print(f"Q4-M3 断点续跑：已有 {len(init_history)} 轮，"
              f"加载放电曲线 {len(init_discharge or {})} 条，继续 {max_iter} 轮")
    else:
        init_history = None
        init_discharge = None
        print(f"Q4-M3 算-储-电联合优化（λc={lambda_carbon:g}, λl={lambda_latency:g}, "
              f"λs={lambda_storage:g}, max_iter={max_iter}）")
    if not finalize:
        t0 = time.time()
        out = iterate_joint(lambda_carbon=lambda_carbon, lambda_latency=lambda_latency,
                            lambda_storage=lambda_storage, max_iter=max_iter, tol=tol,
                            sched_tol=sched_tol, alpha=alpha,
                            init_history=init_history, init_discharge=init_discharge)
        print(f"\n迭代完成（共 {len(out['history'])} 轮，本次耗时 "
              f"{(time.time() - t0) / 60:.1f} 分钟），收敛: {out['converged']}")
    hist = out["history"]
    final = out["final"]

    # 落盘
    hdf = pd.DataFrame(hist)
    hdf["lambda_carbon"] = lambda_carbon
    hdf["lambda_latency"] = lambda_latency
    hdf["lambda_storage"] = lambda_storage
    hdf.to_excel(RES / "29_iteration_log.xlsx", index=False, sheet_name="iter")

    sched_out = final["res"]["df_sched"]
    cols = ["TaskID", "TaskType", "SourceRegion", "ExecRegion", "StartHour",
            "Duration_h", "Latency_ms", "GPU_Demand"]
    sched_out[cols].sort_values("StartHour").to_excel(
        RES / "29_joint_schedule.xlsx", index=False, sheet_name="schedule")
    final["res"]["df_settle"].to_excel(RES / "29_joint_settle.xlsx",
                                       index=False, sheet_name="settle")
    final["hourly"].to_excel(RES / "29_power_layer_hourly.xlsx",
                             index=False, sheet_name="hourly")

    write_report(hist, out["converged"], final,
                 params={"lambda_carbon": lambda_carbon,
                         "lambda_latency": lambda_latency,
                         "lambda_storage": lambda_storage,
                         "max_iter": max_iter if not finalize else len(hist),
                         "tol": tol})
    print("已保存: results/29_iteration_log.xlsx, 29_joint_schedule.xlsx, "
          "29_joint_settle.xlsx, 29_power_layer_hourly.xlsx, 29_joint_report.md")

    # 摘要对比
    sep, joint = hist[0], hist[-1]
    print("=" * 64)
    print(f"{'指标':<16}{'分离(两阶段)':>16}{'联合(迭代收敛)':>18}")
    print(f"{'运行成本(千元)':<16}{sep['cost_千元']:>16,.0f}{joint['cost_千元']:>18,.0f}")
    print(f"{'碳排放(tCO2)':<16}{sep['carbon_tCO2']:>16,.0f}{joint['carbon_tCO2']:>18,.0f}")
    print(f"{'新能源利用率':<16}{sep['renew_util']:>16.1%}{joint['renew_util']:>18.1%}")
    print(f"{'峰值净购电(MW)':<16}{sep['peak_net_import_MW']:>16,.0f}"
          f"{joint['peak_net_import_MW']:>18,.0f}")
    print(f"{'QoS(ms)':<16}{sep['qos_all_ms']:>16.2f}{joint['qos_all_ms']:>18.2f}")
    print(f"{'跨区迁移数':<16}{int(sep['n_migrated']):>16,d}{int(joint['n_migrated']):>18,d}")
    print(f"{'未调度任务':<16}{int(sep['n_unscheduled']):>16,d}"
          f"{int(joint['n_unscheduled']):>18,d}")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Q4-M3 算-储-电联合优化")
    ap.add_argument("--lc", type=float, default=1000.0, help="算力层碳价权重(元/tCO2)")
    ap.add_argument("--ll", type=float, default=200.0, help="算力层时延权重(元/(ms·GPU))")
    ap.add_argument("--ls", type=float, default=2000.0, help="电力层储能LP碳价权重")
    ap.add_argument("--max_iter", type=int, default=6)
    ap.add_argument("--tol", type=float, default=1e-3,
                    help="成本/碳排相对变化收敛阈值(默认1e-3=0.1%)")
    ap.add_argument("--sched_tol", type=float, default=0.15,
                    help="调度变化率收敛阈值(默认0.15=15%)")
    ap.add_argument("--alpha", type=float, default=1.0, help="放电曲线阻尼系数")
    ap.add_argument("--resume", action="store_true",
                    help="断点续跑：读取 29_iteration_log.xlsx 与 29_discharge_curve.xlsx 继续迭代")
    ap.add_argument("--finalize", action="store_true",
                    help="仅重判收敛+重出报告（不重跑迭代，按当前 tol/sched_tol）")
    args = ap.parse_args()
    main(lambda_carbon=args.lc, lambda_latency=args.ll, lambda_storage=args.ls,
         max_iter=args.max_iter, tol=args.tol, sched_tol=args.sched_tol,
         alpha=args.alpha, resume=args.resume, finalize=args.finalize)
