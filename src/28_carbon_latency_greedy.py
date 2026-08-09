"""28 问题四算力层：λ 加权贪心滚动调度 + QoS 指标（Q4-M2）。

在 20/21 号基础上扩展评分 = 边际成本 + λ_carbon×碳增量 +
λ_latency×迁移时延×GPU需求；QoS = Σ(Latency×GPU) / Σ(GPU) 全网加权平均
跨区时延。本模块只做算力层，储能耦合在 29 号迭代完成。
输入 data/processed/28_joint_input.xlsx（Q4-M1 输出）。
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"

sys.path.insert(0, str(Path(__file__).resolve().parent))
from importlib import import_module
g21 = import_module("21_rolling_horizon")
settle_global = g21.settle_global
rolling_horizon = g21.rolling_horizon
HORIZON = g21.HORIZON
CLOSURE_END = g21.CLOSURE_END

REGIONS = ["RegionA", "RegionB", "RegionC", "RegionD", "RegionE", "RegionF"]


def load_data():
    """从 28 联合输入加载（与 20/21 口径一致）。"""
    tasks = pd.read_excel(PROC / "28_joint_input.xlsx", sheet_name="tasks")
    power = pd.read_excel(PROC / "28_joint_input.xlsx", sheet_name="power_full")
    cap = pd.read_excel(PROC / "28_joint_input.xlsx",
                        sheet_name="region_capacity").set_index("Region")
    lat = pd.read_excel(PROC / "28_joint_input.xlsx",
                        sheet_name="latency_matrix").set_index("Region")
    return tasks, power, cap, lat


# QoS 与峰值净购电
def qos_metrics(df_sched):
    """QoS 加权平均跨区传输时延（GPU 权重）。

    返回：qos_all_ms 全任务加权平均、qos_migrated_ms 仅迁移任务加权平均、
    total_latency_ms 总时延、n_migrated 跨区迁移数。
    """
    if df_sched is None or len(df_sched) == 0:
        return {"qos_all_ms": 0.0, "qos_migrated_ms": 0.0,
                "total_latency_ms": 0.0, "n_migrated": 0}
    d = df_sched
    gpu = d["GPU_Demand"].astype(float)
    lat = d["Latency_ms"].astype(float)
    mig = (d["ExecRegion"] != d["SourceRegion"]).astype(bool)
    w = (lat * gpu).sum()
    wg = gpu.sum()
    qos_all = w / wg if wg > 0 else 0.0
    wm = (lat[mig] * gpu[mig]).sum()
    qos_mig = wm / wg if wg > 0 else 0.0
    return {
        "qos_all_ms": float(qos_all),
        "qos_migrated_ms": float(qos_mig),
        "total_latency_ms": float(lat.sum()),
        "n_migrated": int(mig.sum()),
    }


def peak_net_import(df_settle):
    """区域峰值净购电与峰谷差：max_r max_t (GridPurchase − GridSell)。"""
    if df_settle is None or len(df_settle) == 0:
        return {"peak_net_import_MW": 0.0, "peak_valley_diff_MW": 0.0}
    d = df_settle.copy()
    d["NetGridImport_MW"] = d["GridPurchase_MW"] - d["GridSell_MW"]
    agg = d.groupby("Region")["NetGridImport_MW"].agg(["max", "min"])
    return {
        "peak_net_import_MW": float(agg["max"].max()),
        "peak_valley_diff_MW": float((agg["max"] - agg["min"]).max()),
    }


# 单次全时域算力层调度（供 Q4-M3 迭代 / Q4-M4 扫描）
def schedule_once(lambda_carbon=0.0, lambda_latency=0.0, W=168, step=24,
                  progress=False, horizon=None, power=None,
                  tasks=None, cap=None, lat=None, discharge=None):
    """全时域滚动调度一次，返回结果 dict（含调度表与全部指标）。

    discharge: 储能放电曲线 {(h,r): MW}，算力层评分抵扣购电（Q4-M3 反馈）。
    """
    if tasks is None:
        tasks, power0, cap, lat = load_data()
        power = power0 if power is None else power
    res = {
        "lambda_carbon": lambda_carbon,
        "lambda_latency": lambda_latency,
    }
    df_full, log, unsched = rolling_horizon(
        tasks, power, cap, lat, W=W, step=step, progress=progress,
        horizon=horizon, lambda_carbon=lambda_carbon,
        lambda_latency=lambda_latency, discharge=discharge)
    summary, df_settle, df_sched = settle_global(tasks, power, cap, lat, df_full)
    res.update(summary)
    res.update(qos_metrics(df_sched))
    res.update(peak_net_import(df_settle))
    res["n_unscheduled"] = len(unsched)
    res["df_full"] = df_full
    res["df_settle"] = df_settle
    res["df_sched"] = df_sched
    res["log"] = log
    return res


def print_res(r):
    print(f"  λc={r['lambda_carbon']:5.0f} λl={r['lambda_latency']:5.0f}  "
          f"成本 {r['cost_千元']:>12,.0f} 碳 {r['carbon_tCO2']:>11,.0f} "
          f"利用率 {r['renew_util']:.1%} QoS {r['qos_all_ms']:.2f}ms "
          f"时延 {r['total_latency_ms']:,.0f} 峰值 {r['peak_net_import_MW']:,.0f} "
          f"未调度 {r['n_unscheduled']}")


if __name__ == "__main__":
    # 冒烟测试：验证 λ_latency 扩展逻辑
    print("Q4-M2 算力层冒烟测试（全时域 W=168/step=24）")
    for lam_l in [0.0, 200.0, 2000.0]:
        r = schedule_once(lambda_carbon=0.0, lambda_latency=lam_l)
        print_res(r)
    print("冒烟测试完成")
