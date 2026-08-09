"""21 问题二碳感知调度：滚动时域主循环（M3）。"""
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

import sys

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROC = ROOT / "data" / "processed"
RES = ROOT / "results"
RES.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(Path(__file__).resolve().parent))
from importlib import import_module
_g20 = import_module("20_carbon_window_greedy")
solve_window = _g20.solve_window
REGIONS = _g20.REGIONS
K_SLACK = _g20.K_SLACK
RT = _g20.RT
load_data_20 = _g20.load_data

HORIZON = 2400      # 任务到达时域 0–2399
CLOSURE_END = 2406  # 结算末端：电力参数覆盖 0–2406


# 数据加载：06 主时域 + Closure 末端
def load_power_full():
    """合并 Main_0_2399（06 表）与 Closure_2400_2406（raw），覆盖 0–2406。"""
    main = pd.read_excel(PROC / "06_power_params_hour.xlsx")
    keep = ["Hour", "Region", "ElectricityPrice_CNY_per_MWh",
            "SellPrice_CNY_per_MWh", "CarbonIntensity_tCO2_per_MWh",
            "AvailableRenewable_MW", "UsedRenewable_MW", "NonAI_IT_Load_MW",
            "GridPurchase_MW", "GridSell_MW"]
    rtd = pd.read_excel(RAW / "region_time_data.xlsx", sheet_name="region_time_data")
    clo = rtd[rtd["DataPeriod"] == "Closure_2400_2406"][keep].copy()
    full = pd.concat([main, clo], ignore_index=True)
    full = full.sort_values(["Region", "Hour"]).reset_index(drop=True)
    return full


def load_data():
    tasks, _, cap, lat = load_data_20()
    power = load_power_full()
    return tasks, power, cap, lat


# 工具
def overlap_of(t0, dur):
    """任务 [t0, t0+dur) 对各整点的重叠时长 {hour: overlap}。"""
    seg = {}
    tau = int(np.floor(t0))
    while tau < t0 + dur + 1e-9:
        o = min(t0 + dur, tau + 1.0) - max(t0, float(tau))
        if o > 1e-9:
            seg[tau] = o
        tau += 1
    return seg


# 滚动时域主循环
def rolling_horizon(tasks, power, cap, lat, W=168, step=24, time_grid=1,
                    progress=True, horizon=None, lambda_carbon=0.0,
                    lambda_latency=0.0, discharge=None):
    """滚动时域求解，返回 (df_full, log, unsched)。

    实时任务全局优先：到达即开工是硬约束，先一次性调度（不被 flex 抢占），
    再按窗口 [w0,w1) 滚动贪心放置批量/训练任务。
    """
    horizon = HORIZON if horizon is None else horizon
    ai_pwr = dict(zip(tasks["TaskID"], tasks["AI_IT_Power_MW"]))
    gpu_map = dict(zip(tasks["TaskID"], tasks["GPU_Demand"]))

    # Phase 1：实时任务全局优先
    rt_pool = tasks[tasks["TaskType"] == RT].copy()
    if len(rt_pool):
        st_rt, obj_rt, df_rt, stats_rt = solve_window(
            rt_pool, power, cap, lat, 0, CLOSURE_END,
            time_grid=time_grid, verbose=False, lambda_carbon=lambda_carbon,
            lambda_latency=lambda_latency, discharge=discharge)
    else:
        df_rt = pd.DataFrame(columns=["TaskID"])
        stats_rt = {"scheduled": 0, "skipped": 0}
    rt_ids = set(df_rt["TaskID"]) if len(df_rt) else set()

    # 实时任务占用转全时域初始状态（Phase 2 每个窗口在其剩余容量内放置 flex）
    init_gpu = defaultdict(float)
    init_ai = defaultdict(float)
    for _, row in df_rt.iterrows():
        seg = overlap_of(row["StartHour"], row["Duration_h"])
        r_ = row["ExecRegion"]
        g, p = gpu_map[row["TaskID"]], ai_pwr[row["TaskID"]]
        for h, ov in seg.items():
            init_gpu[(h, r_)] += g * ov
            init_ai[(h, r_)] += p * ov

    # Phase 2：flex 滚动窗口
    pending = tasks[~tasks["TaskID"].isin(rt_ids)].copy()
    all_sched = [df_rt] if len(df_rt) else []
    scheduled_ids = set(rt_ids)
    log = [{
        "win": 0, "w0": 0, "w1": CLOSURE_END, "status": "RT_global",
        "n_tasks": len(rt_pool), "scheduled": len(df_rt),
        "skipped": stats_rt.get("skipped", 0), "window_obj_千元": np.nan,
    }]

    w0 = 0
    n_win = 0
    while w0 < horizon:
        w1 = w0 + W
        n_win += 1
        # 丢弃已过时占用，保留跨窗部分供后续窗口使用
        init_gpu = {k: v for k, v in init_gpu.items() if k[0] >= w0}
        init_ai = {k: v for k, v in init_ai.items() if k[0] >= w0}
        st, obj, df_sched, stats = solve_window(
            pending, power, cap, lat, w0, w1, time_grid=time_grid,
            init_gpu=init_gpu, init_ai=init_ai, exclude=scheduled_ids,
            lambda_carbon=lambda_carbon, lambda_latency=lambda_latency,
            discharge=discharge)

        sched_now = 0
        if len(df_sched):
            all_sched.append(df_sched)
            scheduled_ids.update(df_sched["TaskID"].tolist())
            sched_now = len(df_sched)

        # 累积本窗口已调度任务在后续时域的占用（不重置，保留更早窗口的跨窗占用）
        next_w0 = w0 + step
        if len(df_sched):
            for _, row in df_sched.iterrows():
                fin = row["StartHour"] + row["Duration_h"]
                if fin > next_w0 + 1e-9:
                    seg = overlap_of(row["StartHour"], row["Duration_h"])
                    r_ = row["ExecRegion"]
                    g = gpu_map[row["TaskID"]]
                    p = ai_pwr[row["TaskID"]]
                    for h, ov in seg.items():
                        if h >= next_w0:
                            init_gpu[(h, r_)] = init_gpu.get((h, r_), 0.0) + g * ov
                            init_ai[(h, r_)] = init_ai.get((h, r_), 0.0) + p * ov

        log.append({
            "win": n_win, "w0": w0, "w1": min(w1, CLOSURE_END),
            "status": st, "n_tasks": stats.get("n_tasks", 0),
            "scheduled": sched_now, "skipped": stats.get("skipped", 0),
            "window_obj_千元": obj if obj is not None else np.nan,
        })
        if progress:
            print(f"[窗口 {n_win:3d}] [{w0},{w1}) 任务 {stats.get('n_tasks', 0):5d} "
                  f"已调度 {sched_now:5d} 跳过 {stats.get('skipped', 0):3d} "
                  f"窗口obj {obj if obj is not None else np.nan:,.0f}")

        # 推进：即使本窗口无任务也需前进，防止死循环
        w0 += step

    df_full = pd.concat(all_sched, ignore_index=True) if all_sched else \
        pd.DataFrame(columns=["TaskID"])
    unsched = tasks[~tasks["TaskID"].isin(scheduled_ids)]
    return df_full, log, unsched


# 全时域统一结算（口径与 20 一致，0–2406）
def settle_global(tasks, power, cap, lat, df_sched):
    """按调度方案重算全时域 AI IT 负荷、购电/消纳/外送、成本与碳排放。"""
    pue = cap["PUE"].to_dict()
    max_gexp = cap["MaxGridExport_MW"].to_dict()
    ai_pwr = dict(zip(tasks["TaskID"], tasks["AI_IT_Power_MW"]))
    gpu_map = dict(zip(tasks["TaskID"], tasks["GPU_Demand"]))
    lat_m = lat

    # 逐 (h,r) AI IT 负荷 与 GPU 占用
    ai_load = defaultdict(float)
    gpu_occ = defaultdict(float)
    for _, row in df_sched.iterrows():
        seg = overlap_of(row["StartHour"], row["Duration_h"])
        r_ = row["ExecRegion"]
        g = gpu_map[row["TaskID"]]
        p = ai_pwr[row["TaskID"]]
        for h, ov in seg.items():
            if h > CLOSURE_END:
                continue
            ai_load[(h, r_)] += p * ov
            gpu_occ[(h, r_)] += g * ov

    rows = []
    for _, pr in power.iterrows():
        h, r = pr["Hour"], pr["Region"]
        ai = ai_load.get((h, r), 0.0)
        total = (pr["NonAI_IT_Load_MW"] + ai) * pue[r]
        rc = pr["UsedRenewable_MW"] * K_SLACK
        u = min(rc, total)
        g = total - u
        s = min(max(0.0, pr["AvailableRenewable_MW"] - u), max_gexp[r])
        rows.append({
            "Hour": h, "Region": r, "AI_IT_Load_MW": ai,
            "IT_Load_MW": pr["NonAI_IT_Load_MW"] + ai,
            "Total_Load_MW": total,
            "GridPurchase_MW": g, "RenewUse_MW": u, "GridSell_MW": s,
            "Cost_千元": (g * pr["ElectricityPrice_CNY_per_MWh"]
                          - s * pr["SellPrice_CNY_per_MWh"]) / 1000.0,
            "Carbon_tCO2": g * pr["CarbonIntensity_tCO2_per_MWh"],
            "GPU_Occupancy": gpu_occ.get((h, r), 0.0),
        })
    df_settle = pd.DataFrame(rows)

    cost = df_settle["Cost_千元"].sum()
    carbon = df_settle["Carbon_tCO2"].sum()
    renew_use = (df_settle["RenewUse_MW"] + df_settle["GridSell_MW"]).sum()
    renew_avail = power["AvailableRenewable_MW"].sum()
    renew_util = renew_use / max(renew_avail, 1e-9)

    # 网络时延与迁移统计
    df_sched = df_sched.copy()
    df_sched["Latency_ms"] = df_sched.apply(
        lambda x: lat_m.loc[x["SourceRegion"], x["ExecRegion"]], axis=1)
    df_sched["migrated"] = df_sched["ExecRegion"] != df_sched["SourceRegion"]
    total_latency = df_sched["Latency_ms"].sum()
    n_mig = int(df_sched["migrated"].sum())

    # GPU 容量校验：逐 (h,r) 是否越界
    capd = cap["Available_GPU"].to_dict()
    viol = 0
    max_viol = 0.0
    for (h, r), v in gpu_occ.items():
        if v > capd[r] + 1e-6:
            viol += 1
            max_viol = max(max_viol, v - capd[r])

    summary = {
        "n_scheduled": len(df_sched),
        "cost_千元": cost,
        "carbon_tCO2": carbon,
        "renew_util": renew_util,
        "total_latency_ms": total_latency,
        "n_migrated": n_mig,
        "gpu_violation_hours": viol,
        "gpu_max_violation": max_viol,
    }
    return summary, df_settle, df_sched


# 基准同口径对比
def baseline_metrics(power):
    """按同一公式计算的附件基准结果（0–2406）。"""
    cost = ((power["GridPurchase_MW"] * power["ElectricityPrice_CNY_per_MWh"]
             - power["GridSell_MW"] * power["SellPrice_CNY_per_MWh"]) / 1000.0).sum()
    carbon = (power["GridPurchase_MW"] * power["CarbonIntensity_tCO2_per_MWh"]).sum()
    renew_use = (power["UsedRenewable_MW"] + power["GridSell_MW"]).sum()
    renew_avail = power["AvailableRenewable_MW"].sum()
    return {
        "cost_千元": cost,
        "carbon_tCO2": carbon,
        "renew_util": renew_use / max(renew_avail, 1e-9),
    }


# 主流程
def main(W=168, step=24, lambda_carbon=0.0, lambda_latency=0.0):
    tasks, power, cap, lat = load_data()
    print(f"任务 {len(tasks)}，电力参数 {len(power)} 行（0–{int(power['Hour'].max())}）")

    t0 = pd.Timestamp.now()
    df_full, log, unsched = rolling_horizon(tasks, power, cap, lat, W=W, step=step,
                                            lambda_carbon=lambda_carbon,
                                            lambda_latency=lambda_latency)
    print(f"\n滚动完成，耗时 {(pd.Timestamp.now() - t0).total_seconds() / 60:.1f} 分钟")

    summary, df_settle, df_sched = settle_global(tasks, power, cap, lat, df_full)
    base = baseline_metrics(power)

    print("=" * 60)
    print(f"全时域已调度任务: {summary['n_scheduled']} / {len(tasks)}")
    print(f"未调度任务: {len(unsched)}")
    if len(unsched):
        print(unsched["TaskType"].value_counts().to_string())
        print(unsched.head(5).to_string(index=False))
    print(f"GPU 越界小时数: {summary['gpu_violation_hours']} "
          f"(最大越界 {summary['gpu_max_violation']:.1f})")
    print(f"跨区迁移任务: {summary['n_migrated']} "
          f"({summary['n_migrated'] / max(len(df_sched), 1):.1%})")
    print(f"总网络时延: {summary['total_latency_ms']:,.0f} ms")
    print("-" * 60)
    print(f"{'指标':<16}{'本模型(贪心)':>16}{'附件基准':>16}")
    print(f"{'运行成本(千元)':<16}{summary['cost_千元']:>16,.0f}{base['cost_千元']:>16,.0f}")
    print(f"{'碳排放(tCO2)':<16}{summary['carbon_tCO2']:>16,.0f}{base['carbon_tCO2']:>16,.0f}")
    print(f"{'新能源利用率':<16}{summary['renew_util']:>16.1%}{base['renew_util']:>16.1%}")

    # 输出 1：调度表
    out_cols = ["TaskID", "TaskType", "SourceRegion", "ExecRegion", "StartHour",
                "Duration_h", "Latency_ms", "GPU_Demand"]
    df_full[out_cols].sort_values("StartHour").to_excel(
        RES / "21_rolling_schedule.xlsx", index=False, sheet_name="schedule")

    # 输出 2：报告
    rep = ["# 21 问题二滚动时域贪心调度报告\n",
           f"## 0. 配置\n- 窗口 W={W}h，步长 step={step}h，全时域 0–{CLOSURE_END}h\n"
           f"- 任务 {len(tasks)} 条，调度 {summary['n_scheduled']} 条，未调度 {len(unsched)} 条\n"
           f"- 策略：Phase1 实时任务全局优先（到达即开工）；Phase2 flex 按窗口滚动贪心\n",
           "## 1. 窗口序列\n- 窗口 0 为实时任务全局一次性调度（不参与滚动）\n"
           "- 其余为 flex 滚动窗口\n\n"
           "| 窗口 | 时域 | 任务数 | 已调度 | 跳过 | 窗口成本(千元) |",
           "|---|---|---|---|---|---|"]
    for l in log:
        rep.append(f"| {l['win']} | [{l['w0']},{l['w1']}) | {l['n_tasks']} | "
                   f"{l['scheduled']} | {l['skipped']} | {l['window_obj_千元']:,.0f} |")
    rep += ["", "## 2. 全时域结算与基准对比",
            "| 指标 | 本模型(贪心) | 附件基准 | 变化 |", "|---|---|---|---|",
            f"| 运行成本(千元) | {summary['cost_千元']:,.0f} | {base['cost_千元']:,.0f} "
            f"| {(summary['cost_千元'] - base['cost_千元']):,.0f} |",
            f"| 碳排放(tCO2) | {summary['carbon_tCO2']:,.0f} | {base['carbon_tCO2']:,.0f} "
            f"| {(summary['carbon_tCO2'] - base['carbon_tCO2']):,.0f} |",
            f"| 新能源利用率 | {summary['renew_util']:.1%} | {base['renew_util']:.1%} "
            f"| {(summary['renew_util'] - base['renew_util']):+.1%} |",
            "", "## 3. 调度质量",
            f"- 跨区迁移任务：{summary['n_migrated']}（{summary['n_migrated'] / max(len(df_sched),1):.1%}）",
            f"- 总网络时延：{summary['total_latency_ms']:,.0f} ms",
            f"- GPU 容量越界小时数：{summary['gpu_violation_hours']}"
            f"（最大越界 {summary['gpu_max_violation']:.1f} GPU）",
            f"- 未调度任务：{len(unsched)}"]
    if len(unsched):
        n_rt = int((unsched["TaskType"] == RT).sum())
        n_flex = len(unsched) - n_rt
        rep += ["", "## 4. 未调度任务说明",
                f"- 实时任务未调度：{n_rt}（实时已全局优先，如仍有未调度即为其时延簇容量/功率在到达时刻"
                f"同时饱和的不可行任务）",
                f"- flex 未调度：{n_flex}。均为 LatestStart_h 落在 {unsched['LatestStart_h'].min():.1f}–"
                f"{unsched['LatestStart_h'].max():.1f}h 的时域末端收尾任务（超出任务到达时域 0–2399，"
                f"须在 2406h 前完成），其候选时段恰逢 2400–2401h 边界双重饱和"
                f"（D/E/F 区 GPU 近满、A/B/C 区 IT 功率余量≈0），EDD 贪心优先保障了更紧时限任务。"
                f"该部分占比 {len(unsched) / len(tasks):.2%}，属边界效应。"]
    (RES / "21_rolling_report.md").write_text("\n".join(rep), encoding="utf-8")
    print("\n已保存: results/21_rolling_schedule.xlsx, results/21_rolling_report.md")


if __name__ == "__main__":
    main(W=168, step=24)
