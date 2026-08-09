"""20 问题二碳感知调度：单窗口贪心调度器（M2，替代原 MILP 版本）。"""
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"

REGIONS = ["RegionA", "RegionB", "RegionC", "RegionD", "RegionE", "RegionF"]
RT = "RealTimeInference"
K_SLACK = 1.2   # 消纳上限 = 基准 UsedRenewable × K_SLACK


def load_data():
    tasks = pd.read_excel(PROC / "05_task_schedule_input.xlsx")
    power = pd.read_excel(PROC / "06_power_params_hour.xlsx")
    x07 = pd.ExcelFile(PROC / "07_region_capacity_latency.xlsx")
    cap = x07.parse("region_capacity").set_index("Region")
    lat = x07.parse("latency_matrix").set_index("Region")
    return tasks, power, cap, lat


def solve_window(tasks, power, cap, lat, w0, w1, time_grid=1,
                 eps=None, verbose=True, init_gpu=None, init_ai=None,
                 exclude=None, lambda_carbon=0.0, lambda_latency=0.0,
                 discharge=None):
    """贪心求解 [w0, w1) 窗口内的碳感知调度。

    lambda_carbon: 碳价权重（元/tCO2），评分 += λ×碳增量，M5 帕累托扫描用
    lambda_latency: 时延权重（元/(ms·GPU)），评分 += λ×迁移时延×GPU，Q4 用
    discharge : 储能放电曲线 {(h,r): MW}，结算 G = max(0, Total_Load−U−D)
    """
    del eps, verbose
    exclude = exclude or set()
    window_hours = list(range(w0, w1))

    # 实时：到达在窗口内；批量/训练：窗口内仍可开工（含结转任务）
    def in_window(row):
        if row["TaskType"] == RT:
            return w0 <= row["ArrivalHour"] < w1
        return (row["ArrivalHour"] < w1) and (row["LatestStart_h"] >= w0)

    win_tasks = tasks[tasks.apply(in_window, axis=1)].copy()
    win_tasks = win_tasks[~win_tasks["TaskID"].isin(exclude)]
    if len(win_tasks) == 0:
        return "Empty", 0.0, pd.DataFrame(), {
            "status": "Empty", "n_tasks": 0, "scheduled": 0, "skipped": 0,
            "obj": 0.0}

    # 预计算 (h, r) 电力参数，加速热循环
    p_price = {}
    p_sell = {}
    p_ci = {}
    p_nonai = {}
    p_urenew = {}  # 基准直接消纳
    p_arenew = {}  # 可用新能源
    for i in range(len(power)):
        h = power.iloc[i]["Hour"]
        r = power.iloc[i]["Region"]
        p_price[(h, r)] = power.iloc[i]["ElectricityPrice_CNY_per_MWh"]
        p_sell[(h, r)] = power.iloc[i]["SellPrice_CNY_per_MWh"]
        p_ci[(h, r)] = power.iloc[i]["CarbonIntensity_tCO2_per_MWh"]
        p_nonai[(h, r)] = power.iloc[i]["NonAI_IT_Load_MW"]
        p_urenew[(h, r)] = power.iloc[i]["UsedRenewable_MW"]
        p_arenew[(h, r)] = power.iloc[i]["AvailableRenewable_MW"]

    avail_gpu = cap["Available_GPU"].to_dict()
    max_it = cap["Max_IT_Power_MW"].to_dict()
    pue = cap["PUE"].to_dict()
    max_gimp = cap["MaxGridImport_MW"].to_dict()
    max_gexp = cap["MaxGridExport_MW"].to_dict()

    t_gpu = dict(zip(win_tasks["TaskID"], win_tasks["GPU_Demand"]))
    t_dur = dict(zip(win_tasks["TaskID"], win_tasks["Duration_h"]))
    t_pwr = dict(zip(win_tasks["TaskID"], win_tasks["AI_IT_Power_MW"]))

    gpu_used = defaultdict(float)
    ai_it = defaultdict(float)
    if init_gpu:
        for k, v in init_gpu.items():
            gpu_used[k] += v
    if init_ai:
        for k, v in init_ai.items():
            ai_it[k] += v

    def settle(h, r, ai):
        """给定 (h,r) 的 AI IT 功率，返回 (购电G, 消纳U, 外送S)。
        储能放电 D 抵扣购电：G = max(0, Total_Load − U − D)。"""
        total = (p_nonai[(h, r)] + ai) * pue[r]
        rc = p_urenew[(h, r)] * K_SLACK
        u = min(rc, total)
        d = discharge.get((h, r), 0.0) if discharge else 0.0
        g = max(0.0, total - u - d)
        s = min(max(0.0, p_arenew[(h, r)] - u), max_gexp[r])
        return g, u, s

    def overlap_of(t0, dur):
        seg = {}
        tau = int(np.floor(t0))
        while tau < t0 + dur + 1e-9:
            o = min(t0 + dur, tau + 1.0) - max(t0, float(tau))
            if o > 1e-9:
                seg[tau] = o
            tau += 1
        return seg

    def feasible(tid, r, seg):
        """返回 (ok, reason)，reason ∈ {'ok','gpu','it_pwr','grid'}。"""
        g = t_gpu[tid]
        p = t_pwr[tid]
        for h, ov in seg.items():
            if (h, r) not in p_nonai:
                return False, "no_data"   # 超出电力数据范围
            if gpu_used[(h, r)] + g * ov > avail_gpu[r] + 1e-9:
                return False, "gpu"
            if p_nonai[(h, r)] + ai_it[(h, r)] + p * ov > max_it[r] + 1e-9:
                return False, "it_pwr"
            g_new, _, _ = settle(h, r, ai_it[(h, r)] + p * ov)
            if g_new > max_gimp[r] + 1e-9:
                return False, "grid"
        return True, "ok"

    def marginal_cost(tid, r, seg):
        """窗口内各重叠小时的购电/外送成本增量（元）。"""
        p = t_pwr[tid]
        dc = 0.0
        for h, ov in seg.items():
            if h < w0 or h >= w1:
                continue
            g_old, _, s_old = settle(h, r, ai_it[(h, r)])
            g_new, _, s_new = settle(h, r, ai_it[(h, r)] + p * ov)
            dc += (g_new - g_old) * p_price[(h, r)] \
                  - (s_new - s_old) * p_sell[(h, r)]
        return dc

    def carbon_of(tid, r, seg):
        """窗口内购电碳强度增量（tCO2）。"""
        p = t_pwr[tid]
        c = 0.0
        for h, ov in seg.items():
            if h < w0 or h >= w1:
                continue
            g_old, _, _ = settle(h, r, ai_it[(h, r)])
            g_new, _, _ = settle(h, r, ai_it[(h, r)] + p * ov)
            c += (g_new - g_old) * p_ci[(h, r)]
        return c

    # 实时优先，批量/训练按 EDD（截止早优先）
    rt_df = win_tasks[win_tasks["TaskType"] == RT].sort_values("ArrivalHour")
    flex_df = win_tasks[win_tasks["TaskType"] != RT].sort_values(
        ["LatestStart_h", "ArrivalHour", "TaskID"])
    order = pd.concat([rt_df, flex_df], ignore_index=True)

    sched_rows = []
    skipped = []
    skip_reason = {"gpu": 0, "it_pwr": 0, "grid": 0}
    for _, row in order.iterrows():
        tid = int(row["TaskID"])
        src = row["SourceRegion"]
        dur = t_dur[tid]
        r_lat = lat.loc[src].to_dict()

        # 候选（区域, 开工时点）
        if row["TaskType"] == RT:
            t0 = int(row["ArrivalHour"])
            cands = [(r, t0) for r in REGIONS
                     if r_lat[r] <= row["MaxLatency_ms"]]
            if not cands:
                cands = [(src, t0)]
        else:
            t_lo = max(int(row["ArrivalHour"]), w0)
            t_hi = min(int(np.floor(row["LatestStart_h"])), w1 - 1)
            t_hi = max(t_lo, t_hi)                 # 至少一个候选
            ts = list(range(t_lo, t_hi + 1, time_grid))
            cands = [(r, t) for r in REGIONS for t in ts]

        # 评分最小：边际成本 + λc×碳增量 + λl×时延×GPU，平局比碳增量
        best_key = None
        best = None
        last_reason = "gpu"
        for (r, t) in cands:
            seg = overlap_of(t, dur)
            ok, reason = feasible(tid, r, seg)
            if not ok:
                last_reason = reason
                continue
            mc = marginal_cost(tid, r, seg)
            cb = carbon_of(tid, r, seg)
            key = (mc + lambda_carbon * cb
                   + lambda_latency * r_lat[r] * t_gpu[tid],
                   cb, r_lat[r], r, t)
            if best_key is None or key < best_key:
                best_key = key
                best = (r, t, seg)

        if best is None:
            skipped.append((tid, row["TaskType"], last_reason))
            skip_reason[last_reason] += 1
            continue

        r, t, seg = best
        for h, ov in seg.items():
            gpu_used[(h, r)] += t_gpu[tid] * ov
            ai_it[(h, r)] += t_pwr[tid] * ov
        sched_rows.append({
            "TaskID": tid,
            "TaskType": row["TaskType"],
            "SourceRegion": src,
            "ExecRegion": r,
            "StartHour": t,
            "Duration_h": dur,
            "Latency_ms": r_lat[r],
            "GPU_Demand": t_gpu[tid],
        })

    df_sched = pd.DataFrame(sched_rows)

    tot_cost = 0.0          # 千元
    tot_carbon = 0.0        # tCO2
    renew_use = 0.0
    renew_avail = 0.0
    for h in window_hours:
        for r in REGIONS:
            if (h, r) not in p_price:
                continue          # 2406 之后无电力数据，不结算
            g, u, s = settle(h, r, ai_it[(h, r)])
            tot_cost += (g * p_price[(h, r)] - s * p_sell[(h, r)]) / 1000.0
            tot_carbon += g * p_ci[(h, r)]
            renew_use += u + s
            renew_avail += p_arenew[(h, r)]

    renew_util = renew_use / max(renew_avail, 1e-9)
    stats = {
        "status": "Greedy",
        "n_tasks": len(win_tasks),
        "scheduled": len(df_sched),
        "skipped": len(skipped),
        "skip_reason": skip_reason,
        "skipped_tasks": skipped,
        "obj": tot_cost,
        "cost_千元": tot_cost,
        "carbon_tCO2": tot_carbon,
        "renew_util": renew_util,
    }
    return "Greedy", tot_cost, df_sched, stats


if __name__ == "__main__":
    import time

    tasks, power, cap, lat = load_data()
    for (w0, w1) in [(0, 24), (0, 48)]:
        t0 = time.time()
        st, obj, df, stats = solve_window(tasks, power, cap, lat, w0, w1)
        print("=" * 60)
        print(f"窗口 [{w0},{w1})  状态: {st}  耗时 {time.time() - t0:.1f}s")
        print(f"任务 {stats['n_tasks']}  已调度 {stats['scheduled']}  "
              f"跳过 {stats['skipped']}")
        print(f"成本(千元): {stats['cost_千元']:.2f}  "
              f"碳(tCO2): {stats['carbon_tCO2']:.2f}  "
              f"新能源利用率: {stats['renew_util']:.3f}")
        print(f"跳过原因: {stats.get('skip_reason')}")
        if len(df):
            df["migrated"] = df["ExecRegion"] != df["SourceRegion"]
            print(f"迁移: 本地 {int((~df['migrated']).sum())}, "
                  f"跨区 {int(df['migrated'].sum())}")
            print("类型 x 执行区域:")
            print(df.pivot_table(index="ExecRegion", columns="TaskType",
                                 values="TaskID", aggfunc="count",
                                 fill_value=0).to_string())
            print("执行区域分布:")
            print(df["ExecRegion"].value_counts().to_string())
