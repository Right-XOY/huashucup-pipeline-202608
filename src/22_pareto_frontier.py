"""22 问题二碳感知调度：帕累托前沿扫描（M5）。

贪心评分引入碳价 λ（评分 = 边际成本 + λ×碳增量），λ=0 即 M3 纯成本解，
λ 增大越偏好低碳，得到 (成本, 碳排) 折中解集合；筛非支配点成前沿，
按肘部点（弦距最大）选取折中方案。
输入 data/processed 05/06/07 + raw closure，输出 results/22_* 与 fig16。
"""
import os
import sys
from multiprocessing import Pool
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
FIG = RES / "figs"
FIG.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.size": 11,
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
    "axes.labelsize": 11,
    "axes.linewidth": 1.2,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 10,
    "legend.frameon": False,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.1,
})
plt.rcParams["font.sans-serif"] = ["SimHei", "Noto Sans CJK SC", "Noto Sans SC", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

COLORS = {
    "primary": "#2E5B88",
    "secondary": "#E85D4C",
    "tertiary": "#4A9B7F",
    "neutral": "#7F7F7F",
    "light": "#B8D4E8",
}

sys.path.insert(0, str(Path(__file__).resolve().parent))
from importlib import import_module
g21 = import_module("21_rolling_horizon")

HORIZON = g21.HORIZON  # 2400

# 碳价扫描序列（元/tCO2）：从纯成本到碳排收敛下限
LAMBDA_SEQ = [0, 300, 1000, 2200, 3500, 5000, 6500, 9000,
              14000, 20000, 30000, 50000]


# 单点扫描（多进程 worker）
def run_one(args):
    lambda_carbon, horizon = args
    tasks, power, cap, lat = g21.load_data()
    df_full, log, unsched = g21.rolling_horizon(
        tasks, power, cap, lat, W=168, step=24, progress=False,
        horizon=horizon, lambda_carbon=lambda_carbon)
    summary, _, _ = g21.settle_global(tasks, power, cap, lat, df_full)
    return {
        "lambda_carbon": lambda_carbon,
        "n_scheduled": summary["n_scheduled"],
        "n_unscheduled": len(unsched),
        "cost_千元": summary["cost_千元"],
        "carbon_tCO2": summary["carbon_tCO2"],
        "renew_util": summary["renew_util"],
        "total_latency_ms": summary["total_latency_ms"],
        "n_migrated": summary["n_migrated"],
        "gpu_violation_hours": summary["gpu_violation_hours"],
    }


# 非支配筛选 + 折中解
def non_dominated_lambdas(df):
    """按成本升序扫描，保留碳排严格递减的点（成本—碳双目标非支配）。"""
    df = df.sort_values("cost_千元").reset_index(drop=True)
    keep = []
    best_carbon = np.inf
    for _, row in df.iterrows():
        if row["carbon_tCO2"] < best_carbon - 1e-9:
            keep.append(row["lambda_carbon"])
            best_carbon = row["carbon_tCO2"]
    return set(keep)


def choose_compromise(df, tol=0.02):
    """折中解：帕累托前沿的肘部点（弦距最大法）。

    前沿各点归一化到 (成本, 碳排) 坐标，取距首尾端点连线最远的点为肘部——
    该点之后边际减排成本急剧上升。前沿点不足 3 个时退化为：
    成本增幅 ≤ tol 前提下碳排最低的点。
    """
    d = df[df["lambda_carbon"].isin(non_dominated_lambdas(df))]
    d = d.sort_values("cost_千元").reset_index(drop=True)
    if len(d) < 3:
        min_cost = df["cost_千元"].min()
        cand = d[d["cost_千元"] <= min_cost * (1 + tol)]
        if len(cand):
            return cand.loc[cand["carbon_tCO2"].idxmin(), "lambda_carbon"]
        return d.loc[d["carbon_tCO2"].idxmin(), "lambda_carbon"]
    # 归一化坐标
    x = (d["cost_千元"] - d["cost_千元"].min()) / (d["cost_千元"].max() - d["cost_千元"].min() + 1e-9)
    y = (d["carbon_tCO2"] - d["carbon_tCO2"].min()) / (d["carbon_tCO2"].max() - d["carbon_tCO2"].min() + 1e-9)
    # 点到首尾弦的垂直距离
    x0, y0 = x.iloc[0], y.iloc[0]
    x1, y1 = x.iloc[-1], y.iloc[-1]
    a, b, c = y1 - y0, -(x1 - x0), (x1 * y0 - y1 * x0)
    denom = (a * a + b * b) ** 0.5 + 1e-12
    dist = np.abs(a * x + b * y + c) / denom
    best_i = int(dist.idxmax())
    return d.loc[best_i, "lambda_carbon"]


# 主流程
def main(lambda_seq=None, horizon=None):
    lambda_seq = lambda_seq or LAMBDA_SEQ
    horizon = HORIZON if horizon is None else horizon
    n_workers = max(1, min(6, os.cpu_count() or 4))
    print(f"碳价扫描 {len(lambda_seq)} 点，进程数 {n_workers}，horizon={horizon}")

    with Pool(n_workers) as pool:
        results = []
        for r in pool.imap_unordered(run_one, [(l, horizon) for l in lambda_seq]):
            results.append(r)
            print(f"λ={r['lambda_carbon']:5d} 成本 {r['cost_千元']:>12,.0f} 千元 "
                  f"碳 {r['carbon_tCO2']:>11,.0f} tCO2 利用率 {r['renew_util']:.1%} "
                  f"未调度 {r['n_unscheduled']:4d} 越界 {r['gpu_violation_hours']}")
    df = pd.DataFrame(results).sort_values("lambda_carbon").reset_index(drop=True)
    df.to_excel(RES / "22_pareto_points.xlsx", index=False, sheet_name="points")
    regenerate(df)


def regenerate(df, comp_lambda=None, recompute_schedule=True):
    """由扫描点生成全部输出：折中解调度表、报告、前沿图。

    可从 results/22_pareto_points.xlsx 读回 df 调用，避免重跑全扫描。
    recompute_schedule=False 时跳过折中解重跑，仅重生成报告/图。
    """
    # 非支配 + 折中
    dom = non_dominated_lambdas(df)
    df = df.copy()
    df["on_frontier"] = df["lambda_carbon"].isin(dom)
    comp_lambda = choose_compromise(df) if comp_lambda is None else comp_lambda
    comp_row = df[df["lambda_carbon"] == comp_lambda].iloc[0]
    base = g21.baseline_metrics(g21.load_power_full())

    print("=" * 70)
    print(f"帕累托前沿点（成本升序）:")
    for _, r in df[df["on_frontier"]].sort_values("cost_千元").iterrows():
        print(f"  λ={r['lambda_carbon']:5d}  成本 {r['cost_千元']:>12,.0f} 千元  "
              f"碳 {r['carbon_tCO2']:>11,.0f} tCO2")
    print(f"折中解 λ={comp_lambda}  成本 {comp_row['cost_千元']:,.0f} 千元  "
          f"碳 {comp_row['carbon_tCO2']:,.0f} tCO2  "
          f"(基准成本 {base['cost_千元']:,.0f}，碳 {base['carbon_tCO2']:,.0f})")

    # 全部扫描点
    df.to_excel(RES / "22_pareto_points.xlsx", index=False, sheet_name="points")

    # 折中解调度表（重跑该 λ 全时域并落盘）
    if recompute_schedule:
        tasks, power, cap, lat = g21.load_data()
        df_full, log, unsched = g21.rolling_horizon(
            tasks, power, cap, lat, W=168, step=24, progress=True,
            lambda_carbon=comp_lambda)
        summary, _, _ = g21.settle_global(tasks, power, cap, lat, df_full)
        out_cols = ["TaskID", "TaskType", "SourceRegion", "ExecRegion", "StartHour",
                    "Duration_h", "Latency_ms", "GPU_Demand"]
        df_full[out_cols].sort_values("StartHour").to_excel(
            RES / "22_compromise_schedule.xlsx", index=False, sheet_name="schedule")

    # 输出 3：报告
    lam_list = [int(v) for v in sorted(df["lambda_carbon"].unique())]
    rep = ["# 22 问题二帕累托前沿扫描报告\n",
           "## 0. 方法\n",
           f"- 评分 = 边际成本 + λ×碳增量，λ∈{lam_list}（元/tCO2）",
           f"- 每个 λ 运行全时域滚动（W=168/step=24，与 M3 同配置），全时域统一结算\n",
           "## 1. 扫描结果",
           "| λ(元/tCO2) | 运行成本(千元) | 碳排放(tCO2) | 新能源利用率 | 迁移数 | 时延(ms) | 未调度 | 帕累托 |",
           "|---|---|---|---|---|---|---|---|"]
    for _, r in df.iterrows():
        rep.append(f"| {r['lambda_carbon']} | {r['cost_千元']:,.0f} | {r['carbon_tCO2']:,.0f} "
                   f"| {r['renew_util']:.1%} | {r['n_migrated']} | {r['total_latency_ms']:,.0f} "
                   f"| {r['n_unscheduled']} | {'是' if r['on_frontier'] else ''} |")
    rep += ["", "## 2. 帕累托前沿（非支配点）",
            "| λ(元/tCO2) | 运行成本(千元) | 碳排放(tCO2) | vs λ=0 成本 | vs λ=0 碳 | 边际减排成本(元/tCO2) |",
            "|---|---|---|---|---|---|"]
    base_row = df[df["lambda_carbon"] == 0].iloc[0]
    prev_c, prev_m = base_row["cost_千元"], base_row["carbon_tCO2"]
    for _, r in df[df["on_frontier"]].sort_values("cost_千元").iterrows():
        dc = r["cost_千元"] - prev_c
        dm = prev_m - r["carbon_tCO2"]
        mac = (dc * 1000.0 / dm) if dm > 1e-9 else float("inf")
        rep.append(f"| {r['lambda_carbon']} | {r['cost_千元']:,.0f} | {r['carbon_tCO2']:,.0f} "
                   f"| {(r['cost_千元'] - base_row['cost_千元']) / base_row['cost_千元']:+.2%} "
                   f"| {(r['carbon_tCO2'] - base_row['carbon_tCO2']) / base_row['carbon_tCO2']:+.2%} "
                   f"| {mac:,.0f} |")
        prev_c, prev_m = r["cost_千元"], r["carbon_tCO2"]
    rep += ["", "## 3. 折中解",
            f"- 选择规则：帕累托前沿肘部点（归一化坐标下距首尾端点连线最远的点，"
            f"即边际减排成本开始急剧上升前的最后一点）",
            f"- 折中 λ = {comp_lambda} 元/tCO2",
            f"- 运行成本 {comp_row['cost_千元']:,.0f} 千元（vs λ=0 "
            f"{base_row['cost_千元']:,.0f}，{(comp_row['cost_千元'] / base_row['cost_千元'] - 1):+.2%}）",
            f"- 碳排放 {comp_row['carbon_tCO2']:,.0f} tCO2（vs λ=0 "
            f"{base_row['carbon_tCO2']:,.0f}，{(comp_row['carbon_tCO2'] / base_row['carbon_tCO2'] - 1):+.2%}）",
            f"- 与附件基准对比：成本 {base['cost_千元']:,.0f}（{(comp_row['cost_千元'] / base['cost_千元'] - 1):+.1%}），"
            f"碳 {base['carbon_tCO2']:,.0f}（{(comp_row['carbon_tCO2'] / base['carbon_tCO2'] - 1):+.1%}）",
            f"- GPU 越界小时数：{comp_row['gpu_violation_hours']}",
            f"- 折中解调度表：results/22_compromise_schedule.xlsx"]
    (RES / "22_pareto_report.md").write_text("\n".join(rep), encoding="utf-8")

    # 前沿图
    import seaborn as sns
    sns.set_theme(style="ticks")
    plt.rcParams["font.sans-serif"] = ["SimHei", "Noto Sans CJK SC", "Noto Sans SC", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    dfp = df.copy()
    dfp["cost_亿元"] = dfp["cost_千元"] / 1e5
    dfp["carbon_万吨"] = dfp["carbon_tCO2"] / 1e4
    frontier = dfp[dfp["on_frontier"]].sort_values("cost_千元")
    comp = dfp[dfp["lambda_carbon"] == comp_lambda].iloc[0]

    fig, ax = plt.subplots(figsize=(8.5, 6))
    # 扫描点均为非支配点，直接画前沿折线
    ax.plot(frontier["cost_亿元"], frontier["carbon_万吨"], "-o", ms=6,
            color=COLORS["primary"], lw=1.8, zorder=3, label="帕累托前沿")
    # 折中解标注 λ 值（不重复绘制标记）
    ax.annotate(f"λ={comp_lambda}", (comp["cost_亿元"], comp["carbon_万吨"]),
                textcoords="offset points", xytext=(-60, 25), fontsize=9,
                arrowprops=dict(arrowstyle="->", color=COLORS["secondary"], lw=1.1),
                color=COLORS["secondary"])
    ax.set_xlabel("运行成本（亿元）")
    ax.set_ylabel("碳排放（万吨）")
    ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(FIG / "fig16_pareto_frontier.png")
    plt.close(fig)

    print("\n已保存: results/22_pareto_points.xlsx, results/22_compromise_schedule.xlsx, "
          "results/22_pareto_report.md, results/figs/fig16_pareto_frontier.png")


if __name__ == "__main__":
    main()
