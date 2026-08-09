"""30 问题四三维帕累托扫描：运行成本-碳排放-网络时延（Q4-M4）。

λ_carbon 12 档 × λ_latency 3 档 = 36 点网格扫描（算力层贪心，多进程）；
三维非支配筛前沿，折中解用极端平面肘部法（过成本/碳/QoS 三极端点平面的
最远点）；对折中解施加 Q4-M3 迭代耦合（储能放电反馈）得联合解。
输入 28_joint_input.xlsx，输出 results/30_*。
"""
import argparse
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
RES.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(Path(__file__).resolve().parent))
from importlib import import_module
g28 = import_module("28_carbon_latency_greedy")
schedule_once = g28.schedule_once
g29 = import_module("29_joint_optimize")
iterate_joint = g29.iterate_joint
REGIONS = g28.REGIONS

# λ 网格（与 Q2/Q3 扫描档位对齐；λ_latency 从 Q4-M2 冒烟取值覆盖低成本/低时延）
LAMBDA_CARBON = [0, 200, 500, 1000, 2000, 3500, 5000, 8000,
                 12000, 20000, 35000, 50000]
LAMBDA_LATENCY = [0, 200, 2000]
LAMBDA_STORAGE = 2000.0     # 电力层储能 LP 碳价（折中解迭代用，对齐 Q3 折中）
COMP_ITER = 4               # 折中解迭代耦合轮数


# 单点扫描 worker
def run_point(args):
    """单个网格点：全时域滚动调度，返回三维目标与相关指标。"""
    lc, ll = args
    r = schedule_once(lambda_carbon=lc, lambda_latency=ll, discharge=None)
    return {
        "lambda_carbon": lc, "lambda_latency": ll,
        "cost_千元": r["cost_千元"],
        "carbon_tCO2": r["carbon_tCO2"],
        "qos_all_ms": r["qos_all_ms"],
        "renew_util": r["renew_util"],
        "peak_net_import_MW": r["peak_net_import_MW"],
        "total_latency_ms": r["total_latency_ms"],
        "n_migrated": r["n_migrated"],
        "n_unscheduled": r["n_unscheduled"],
        "scheduled": r["n_scheduled"],
    }


# 三维非支配与折中解
def non_dominated(df, rel=1e-4):
    """三维非支配（成本/碳/QoS 均最小化）。返回 bool Series。

    用相对容差 rel=1e-4 判断"不劣"：对 1e5~1e6 量级目标相当于数十~百余
    单位绝对容差，吸收浮点求和噪声，且远小于网格点真实差异。
    """
    c = df["cost_千元"].values
    m = df["carbon_tCO2"].values
    q = df["qos_all_ms"].values
    n = len(df)
    keep = np.zeros(n, bool)
    for i in range(n):
        dom = False
        tol_c = rel * max(1.0, abs(c[i]))
        tol_m = rel * max(1.0, abs(m[i]))
        tol_q = rel * max(1.0, abs(q[i]))
        for j in range(n):
            if i == j:
                continue
            if (c[j] <= c[i] + tol_c and m[j] <= m[i] + tol_m
                    and q[j] <= q[i] + tol_q
                    and (c[j] < c[i] - tol_c or m[j] < m[i] - tol_m
                         or q[j] < q[i] - tol_q)):
                dom = True
                break
        keep[i] = not dom
    return keep


def choose_compromise(front):
    """极端平面肘部法：过 3 个极端点（成本/碳/QoS 最小）的平面，取距平面最远点。

    带符号距离（关键）：三目标最小化下肘部点必在平面朝向理想点（归一化
    原点，三目标均更小）一侧，同侧为正、异侧为负，idxmax 只在肘部侧选点；
    np.abs 会把两侧混为一谈而可能误选劣解侧"远点"，不可用。
    极端点重合（平面退化）时退化为"距理想点欧氏距离最小"。
    """
    f = front.reset_index(drop=True)
    x = (f["cost_千元"] - f["cost_千元"].min()) \
        / (f["cost_千元"].max() - f["cost_千元"].min() + 1e-9)
    y = (f["carbon_tCO2"] - f["carbon_tCO2"].min()) \
        / (f["carbon_tCO2"].max() - f["carbon_tCO2"].min() + 1e-9)
    z = (f["qos_all_ms"] - f["qos_all_ms"].min()) \
        / (f["qos_all_ms"].max() - f["qos_all_ms"].min() + 1e-9)
    i_cost = int(x.idxmin())
    i_carbon = int(y.idxmin())
    i_qos = int(z.idxmin())
    p0 = np.array([x.iloc[i_cost], y.iloc[i_cost], z.iloc[i_cost]])
    e1 = np.array([x.iloc[i_carbon] - x.iloc[i_cost],
                   y.iloc[i_carbon] - y.iloc[i_cost],
                   z.iloc[i_carbon] - z.iloc[i_cost]])
    e2 = np.array([x.iloc[i_qos] - x.iloc[i_cost],
                   y.iloc[i_qos] - y.iloc[i_cost],
                   z.iloc[i_qos] - z.iloc[i_cost]])
    n = np.cross(e1, e2)
    norm_n = np.linalg.norm(n)
    # 距理想点(归一化原点)的欧氏距离：越小越好 → 取负与 idxmax(越大越好)一致
    dist_ideal = -np.sqrt((x - x.min()) ** 2 + (y - y.min()) ** 2
                          + (z - z.min()) ** 2)
    if norm_n > 1e-9:
        # 理想点(归一化原点 0,0,0)的带符号平面距离：确定肘部侧
        s_origin = -np.dot(n, p0)
        sign = 1.0 if s_origin >= 0 else -1.0
        signed = ((x - p0[0]) * n[0] + (y - p0[1]) * n[1]
                  + (z - p0[2]) * n[2])
        dist = sign * signed / norm_n      # 肘部侧为正，劣解侧为负
        if not np.any(dist > 0):
            # 理论不应发生：全部点在劣解侧/平面上 → 退化为理想点距离
            dist = dist_ideal
    else:
        # 平面退化（极端点重合）：距理想点最近者为折中解（负距离 + idxmax）
        dist = dist_ideal
    return int(dist.idxmax()), dist


# 放电曲线持久化（30 专属，供折中解迭代续跑）
DISC30 = RES / "30_discharge_curve.xlsx"


def save_discharge_30(discharge):
    if not discharge:
        return
    d = pd.DataFrame([{"Hour": h, "Region": r, "DischargePower_MW": v}
                      for (h, r), v in discharge.items()])
    d.to_excel(DISC30, index=False, sheet_name="discharge")


def load_discharge_30():
    d = pd.read_excel(DISC30, sheet_name="discharge")
    return {(int(r["Hour"]), r["Region"]): float(r["DischargePower_MW"])
            for _, r in d.iterrows()}


# 主流程
def main(n_workers=None, comp_iter=None, resume=False, finalize=False,
         tol=2e-3, sched_tol=0.15):
    n_workers = n_workers or max(1, min(6, os.cpu_count() or 4))
    comp_iter = comp_iter or COMP_ITER
    points_path = RES / "30_pareto_points.xlsx"

    # Phase 1: 扫描（--resume 时加载已扫描结果，跳过 36 点）
    if resume and points_path.exists():
        df = pd.read_excel(points_path)
        df["on_frontier"] = df["on_frontier"].astype(bool)
        df["is_compromise"] = df["is_compromise"].astype(int)
        front = df[df["on_frontier"]].reset_index(drop=True)
        comp = front[front["is_compromise"] == 1].iloc[0]
        print(f"Q4-M4 --resume：加载已扫描 {len(df)} 点，"
              f"折中解 λc={comp['lambda_carbon']:g} λl={comp['lambda_latency']:g}")
    else:
        grid = [(lc, ll) for lc in LAMBDA_CARBON for ll in LAMBDA_LATENCY]
        print(f"Q4-M4 三维帕累托扫描：{len(grid)} 点"
              f"（λ_carbon {len(LAMBDA_CARBON)} 档 × "
              f"λ_latency {len(LAMBDA_LATENCY)} 档），进程数 {n_workers}")
        partial = RES / "30_scan_partial.csv"
        done = {}
        if partial.exists():
            for _, r in pd.read_csv(partial).iterrows():
                done[(int(r["lambda_carbon"]),
                      int(r["lambda_latency"]))] = r.to_dict()
            print(f"加载已有部分结果 {len(done)} 点，续扫剩余点")
        todo = [g for g in grid if g not in done]
        t0 = time.time()
        rows = list(done.values())
        if todo:
            try:
                with Pool(n_workers) as pool:
                    for k, res in enumerate(pool.imap_unordered(run_point, todo)):
                        rows.append(res)
                        # 实时落盘，中断/异常后可续扫
                        pd.DataFrame(rows).to_csv(partial, index=False,
                                                  encoding="utf-8-sig")
                        if (k + 1) % 6 == 0 or k + 1 == len(todo):
                            print(f"  扫描进度 {k + 1}/{len(todo)} 点")
            except Exception as e:
                print(f"扫描中断（{type(e).__name__}: {e}）：已完成的 "
                      f"{len(rows)} 点已实时保存至 {partial.name}，"
                      f"重新运行可自动续扫剩余点")
                raise
            partial.unlink(missing_ok=True)
        df = pd.DataFrame(rows).sort_values(
            ["lambda_carbon", "lambda_latency"]).reset_index(drop=True)
        print(f"扫描完成（{len(df)} 点，耗时 "
              f"{(time.time() - t0) / 60:.1f} 分钟）")

        # 非支配 + 折中解
        df["on_frontier"] = non_dominated(df)
        df["is_compromise"] = 0
        front0 = df[df["on_frontier"]].reset_index(drop=True)
        comp_pos, _ = choose_compromise(front0)
        comp0 = front0.iloc[comp_pos]
        df.loc[(df["lambda_carbon"] == comp0["lambda_carbon"])
               & (df["lambda_latency"] == comp0["lambda_latency"]),
               "is_compromise"] = 1
        front = df[df["on_frontier"]].reset_index(drop=True)
        comp = front[front["is_compromise"] == 1].iloc[0]

        print("=" * 70)
        print("三维非支配前沿点：")
        for _, r in front.iterrows():
            tag = "  <== 折中解" if r["is_compromise"] else ""
            print(f"  λc={r['lambda_carbon']:>6.0f} "
                  f"λl={r['lambda_latency']:>5.0f}  "
                  f"成本 {r['cost_千元']:>12,.0f}  碳 "
                  f"{r['carbon_tCO2']:>11,.0f}  QoS {r['qos_all_ms']:.2f}ms{tag}")

    # Phase 2: 折中解迭代耦合（支持续跑）/ 仅重判（--finalize）
    it_file = RES / "30_compromise_iteration.xlsx"
    if finalize:
        h0 = pd.read_excel(it_file, sheet_name="iter")
        h0 = h0.where(pd.notnull(h0), None)
        hist = [dict(r) for _, r in h0.iterrows()]
        converged = g29.judge_convergence(hist, tol, sched_tol)
        print(f"Q4-M4 --finalize：仅重判收敛（不重跑），已有 {len(hist)} 轮，"
              f"tol={tol:g}, sched_tol={sched_tol:g}，收敛: {converged}")
        out = {"history": hist, "converged": converged, "final": None}
    else:
        init_history = None
        init_discharge = None
        if resume and DISC30.exists() and it_file.exists():
            h0 = pd.read_excel(it_file, sheet_name="iter")
            h0 = h0.where(pd.notnull(h0), None)
            init_history = [dict(r) for _, r in h0.iterrows()]
            init_discharge = load_discharge_30()
            print(f"折中解迭代续跑：已有 {len(init_history)} 轮，"
                  f"加载放电曲线 {len(init_discharge)} 条，再迭代 {comp_iter} 轮")
        print("\n折中解迭代耦合（储能反馈，"
              f"λs={LAMBDA_STORAGE:g}，{comp_iter} 轮，tol={tol:g}）")
        out = iterate_joint(lambda_carbon=comp["lambda_carbon"],
                            lambda_latency=comp["lambda_latency"],
                            lambda_storage=LAMBDA_STORAGE, max_iter=comp_iter,
                            tol=tol, sched_tol=sched_tol,
                            progress=True, persist=False,
                            init_history=init_history,
                            init_discharge=init_discharge)
        hist = out["history"]
        print(f"迭代完成（{len(hist)} 轮），收敛: {out['converged']}")
        if out["final"] is not None and out["final"].get("discharge"):
            save_discharge_30(out["final"]["discharge"])

    # 落盘
    df.to_excel(points_path, index=False, sheet_name="points")
    hdf = pd.DataFrame(hist)
    hdf["lambda_carbon"] = comp["lambda_carbon"]
    hdf["lambda_latency"] = comp["lambda_latency"]
    hdf.to_excel(RES / "30_compromise_iteration.xlsx", index=False,
                 sheet_name="iter")
    cols = ["TaskID", "TaskType", "SourceRegion", "ExecRegion", "StartHour",
            "Duration_h", "Latency_ms", "GPU_Demand"]
    sched_final = None
    if out["final"] is not None:
        sched_final = out["final"].get("res", {}).get("df_sched")
    if sched_final is not None and len(sched_final) and \
            all(c in sched_final.columns for c in cols):
        sched_final[cols].sort_values("StartHour").to_excel(
            RES / "30_compromise_schedule.xlsx", index=False, sheet_name="schedule")
    else:
        print("警告：折中解无可用调度表（30_compromise_schedule.xlsx 未生成）")

    write_report(df, front, comp, hist, out)
    print("已保存: results/30_pareto_points.xlsx, 30_compromise_iteration.xlsx, "
          "30_compromise_schedule.xlsx, 30_pareto_report.md")
    return df, front, comp, out


# 报告
def write_report(df, front, comp, hist, out):
    sep, joint = hist[0], hist[-1]
    rep = ["# 30 问题四三维帕累托扫描报告（Q4-M4）\n",
           "## 0. 方法",
           f"- 网格：λ_carbon {len(LAMBDA_CARBON)} 档 × λ_latency {len(LAMBDA_LATENCY)} 档 "
           f"= {len(df)} 点，每点全时域滚动调度（W=168/step=24）",
           "- 三维目标（均最小化）：运行成本(千元)、碳排放(tCO2)、QoS 加权时延(ms)",
           "- 非支配：不存在其他点三维均不劣且至少一维更优；"
           "折中解：极端平面肘部法（过成本/碳/QoS 三极端点平面的最远点）",
           f"- 折中解（λc={comp['lambda_carbon']:g}, λl={comp['lambda_latency']:g}）"
           f"施加 Q4-M3 迭代耦合（储能放电反馈，λs={LAMBDA_STORAGE:g}，"
           f"{len(hist)} 轮）得联合解",
           "- 口径说明：**分离解 = 算力层扫描（discharge=None，不含储能闭环反馈）**；"
           "联合解 = 折中解经迭代耦合（储能放电反馈参与任务调度评分）后的收敛解。"
           "二者差异即储能协同带来的增益\n",
           "## 1. 网格扫描结果（36 点）",
           "| λc(元/tCO2) | λl(元/(ms·GPU)) | 成本(千元) | 碳(tCO2) | QoS(ms) | "
           "利用率 | 峰值净购电(MW) | 迁移数 | 未调度 | 非支配 |",
           "|---|---|---|---|---|---|---|---|---|---|"]
    for _, r in df.iterrows():
        rep.append(f"| {r['lambda_carbon']:.0f} | {r['lambda_latency']:.0f} | "
                   f"{r['cost_千元']:,.0f} | {r['carbon_tCO2']:,.0f} | "
                   f"{r['qos_all_ms']:.2f} | {r['renew_util']:.1%} | "
                   f"{r['peak_net_import_MW']:,.0f} | {int(r['n_migrated'])} | "
                   f"{int(r['n_unscheduled'])} | "
                   f"{'●' if r['on_frontier'] else ''} |")
    rep += ["", "## 2. 三维非支配前沿",
            "| λc | λl | 成本(千元) | 碳(tCO2) | QoS(ms) | 折中解 |",
            "|---|---|---|---|---|---|"]
    for _, r in front.iterrows():
        rep.append(f"| {r['lambda_carbon']:.0f} | {r['lambda_latency']:.0f} | "
                   f"{r['cost_千元']:,.0f} | {r['carbon_tCO2']:,.0f} | "
                   f"{r['qos_all_ms']:.2f} | "
                   f"{'★' if r['is_compromise'] else ''} |")
    rep += ["", "## 3. 折中解与迭代耦合",
            f"- 折中解：λ_carbon = {comp['lambda_carbon']:.0f}，"
            f"λ_latency = {comp['lambda_latency']:.0f}",
            f"- 扫描值（无储能）：成本 {comp['cost_千元']:,.0f} 千元，"
            f"碳 {comp['carbon_tCO2']:,.0f} tCO2，QoS {comp['qos_all_ms']:.2f}ms",
            "",
            "### 3.1 迭代耦合过程（算-储-电）",
            "| iter | 成本(千元) | 碳(tCO2) | 利用率 | QoS(ms) | 迁移数 | 放电(MWh) | "
            "Δ成本 | Δ碳排 | 调度变化率 |",
            "|---|---|---|---|---|---|---|---|---|---|"]

    def _fchg(v):
        if v is None or (isinstance(v, float) and np.isnan(v)):
            return "—"
        return f"{v:.2%}"

    for row in hist:
        rep.append(f"| {int(row['iter'])} | {row['cost_千元']:,.0f} | "
                   f"{row['carbon_tCO2']:,.0f} | {row['renew_util']:.1%} | "
                   f"{row['qos_all_ms']:.2f} | {int(row['n_migrated'])} | "
                   f"{row['total_discharge_MWh']:,.0f} | "
                   f"{_fchg(row['dcost'])} | {_fchg(row['dcarbon'])} | "
                   f"{_fchg(row['schedule_changed'])} |")
    rep += [f"**迭代收敛：{'是' if out['converged'] else '否（已达最大迭代轮数）'}**\n",
            "### 3.2 折中解：分离（iter0 两阶段）vs 联合（迭代收敛）",
            "| 指标 | 分离(调度+储能单次结算) | 联合(迭代收敛) | 变化 |",
            "|---|---|---|---|",
            f"| 运行成本(千元) | {sep['cost_千元']:,.0f} | "
            f"{joint['cost_千元']:,.0f} | "
            f"{(joint['cost_千元'] / sep['cost_千元'] - 1):+.2%} |",
            f"| 碳排放(tCO2) | {sep['carbon_tCO2']:,.0f} | "
            f"{joint['carbon_tCO2']:,.0f} | "
            f"{(joint['carbon_tCO2'] / sep['carbon_tCO2'] - 1):+.2%} |",
            f"| 新能源利用率 | {sep['renew_util']:.1%} | "
            f"{joint['renew_util']:.1%} | "
            f"{(joint['renew_util'] - sep['renew_util']):+.1%} |",
            f"| QoS(ms) | {sep['qos_all_ms']:.2f} | "
            f"{joint['qos_all_ms']:.2f} | "
            f"{(joint['qos_all_ms'] - sep['qos_all_ms']):+.2f} |",
            f"| 跨区迁移数 | {int(sep['n_migrated'])} | "
            f"{int(joint['n_migrated'])} | "
            f"{int(joint['n_migrated']) - int(sep['n_migrated']):+,d} |",
            f"| 峰值净购电(MW) | {sep['peak_net_import_MW']:,.0f} | "
            f"{joint['peak_net_import_MW']:,.0f} | "
            f"{(joint['peak_net_import_MW'] - sep['peak_net_import_MW']):+,.0f} |",
            f"| 储能放电(MWh) | — | {joint['total_discharge_MWh']:,.0f} | — |",
            "",
            "注：分离值取 iter0（折中解调度 + 单次储能 LP 结算，两阶段口径），"
            "与联合值同口径可比；扫描原始值（无储能结算）见第 1 节。",
            "",
            "## 4. 输出文件",
            "- results/30_pareto_points.xlsx", "- results/30_compromise_iteration.xlsx",
            "- results/30_compromise_schedule.xlsx"]
    (RES / "30_pareto_report.md").write_text("\n".join(rep), encoding="utf-8")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Q4-M4 三维帕累托扫描")
    ap.add_argument("--workers", type=int, default=6, help="并行进程数")
    ap.add_argument("--comp_iter", type=int, default=COMP_ITER,
                    help="折中解迭代耦合轮数")
    ap.add_argument("--resume", action="store_true",
                    help="跳过扫描（加载 30_pareto_points.xlsx）；若存在"
                         "30_discharge_curve.xlsx 与 30_compromise_iteration.xlsx "
                         "则续跑迭代，否则从分离解重新完整迭代")
    ap.add_argument("--finalize", action="store_true",
                    help="仅重判收敛+重出报告（不重跑迭代，按当前 tol/sched_tol）")
    ap.add_argument("--tol", type=float, default=2e-3,
                    help="成本/碳排相对变化收敛阈值(默认2e-3=0.2%)")
    ap.add_argument("--sched_tol", type=float, default=0.15,
                    help="调度变化率收敛阈值(默认0.15=15%)")
    args = ap.parse_args()
    main(n_workers=args.workers, comp_iter=args.comp_iter, resume=args.resume,
         finalize=args.finalize, tol=args.tol, sched_tol=args.sched_tol)
