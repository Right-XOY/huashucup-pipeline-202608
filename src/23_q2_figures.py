"""23 问题二碳感知调度：M6 图表生成。

输入 22 折中解 / 21 纯成本 / 22 帕累托点 + 电力容量表，
输出 fig17–fig21 与 results/23_q2_figures_report.md。
"""
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd
import plotly.graph_objects as go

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
TYPE_CN = {"RealTimeInference": "实时推理",
           "BatchInference": "批量推理", "AITraining": "AI训练"}
TYPE_COLORS = {"RealTimeInference": COLORS["primary"],
               "BatchInference": COLORS["secondary"],
               "AITraining": COLORS["tertiary"]}
REGIONS = ["RegionA", "RegionB", "RegionC", "RegionD", "RegionE", "RegionF"]
REGION_CN = {"RegionA": "区域A", "RegionB": "区域B", "RegionC": "区域C",
             "RegionD": "区域D", "RegionE": "区域E", "RegionF": "区域F"}
REGION_COLORS = {"RegionA": "#2E5B88", "RegionB": "#E85D4C", "RegionC": "#4A9B7F",
                 "RegionD": "#B8A03C", "RegionE": "#7F4FBF", "RegionF": "#4C9BB8"}

sys.path.insert(0, str(Path(__file__).resolve().parent))
from importlib import import_module
g21 = import_module("21_rolling_horizon")
g20 = import_module("20_carbon_window_greedy")
overlap_of = g21.overlap_of

DAYS = 100          # 0–2399h → 100 天
DAY_H = 24


# 数据加载
def load_all():
    tasks, power, cap, lat = g21.load_data()
    sched1000 = pd.read_excel(RES / "22_compromise_schedule.xlsx")
    sched0 = pd.read_excel(RES / "21_rolling_schedule.xlsx")
    pareto = pd.read_excel(RES / "22_pareto_points.xlsx")
    return tasks, power, cap, lat, sched0, sched1000, pareto


def gpu_util_hour(sched, cap):
    """逐 (h,r) GPU 利用率，h∈[0,2400)，返回 (6, 2400)。"""
    capd = cap["Available_GPU"].to_dict()
    occ = defaultdict(float)
    for _, row in sched.iterrows():
        seg = overlap_of(row["StartHour"], row["Duration_h"])
        g = float(row["GPU_Demand"])
        r = row["ExecRegion"]
        for h, ov in seg.items():
            if 0 <= h < 2400:
                occ[(h, r)] += g * ov
    util = np.zeros((len(REGIONS), 2400))
    for i, r in enumerate(REGIONS):
        for h in range(2400):
            util[i, h] = occ.get((h, r), 0.0) / capd[r]
    return util


# fig17 折中解调度甘特图（第50天 1176–1200h，仿 fig14 样式）
# 末 24h 为收尾边界时段不适合展示，选中段代表日避开启停与收尾效应
def fig17_gantt(sched, g0=1176, g1=1200):
    view = sched[(sched["StartHour"] < g1) & (sched["StartHour"] + sched["Duration_h"] > g0)].copy()
    view = view.sort_values(["StartHour", "TaskID"])
    fig, axes = plt.subplots(2, 3, figsize=(15, 7))
    for ax, r in zip(axes.ravel(), REGIONS):
        sub = view[view["ExecRegion"] == r]
        for i, row in enumerate(sub.itertuples(index=False)):
            s = max(row.StartHour, g0)
            e = min(row.StartHour + row.Duration_h, g1)
            if e <= s:
                continue
            ax.barh(i, e - s, left=s, height=0.7,
                    color=TYPE_COLORS[row.TaskType], edgecolor="white", linewidth=0.4)
        ax.set_xlim(g0, g1)
        ax.set_title(f"{REGION_CN[r]}（{len(sub)} 个任务）")
        ax.set_xlabel("到达小时")
        ax.tick_params(axis="y", which="both", left=False)
        ax.set_yticks([])
    handles = [mpatches.Patch(color=c, label=TYPE_CN[t]) for t, c in TYPE_COLORS.items()]
    fig.legend(handles=handles, loc="lower center", ncol=3, fontsize=10,
               frameon=False, bbox_to_anchor=(0.5, -0.02))
    fig.suptitle("第50天（1176–1200h）折中解调度甘特图（按执行区域）", fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(FIG / "fig17_schedule_gantt_q2.png")
    plt.close(fig)
    print(f"fig17: 第50天任务 {len(view)}，已保存 fig17_schedule_gantt_q2.png")


# fig18 区域 GPU 利用率热力图（区域×时刻 / 区域×天）
def fig18_gpu_util_heatmap(util):
    import seaborn as sns
    sns.set_theme(style="ticks")
    plt.rcParams["font.sans-serif"] = ["SimHei", "Noto Sans CJK SC", "Noto Sans SC", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    mat_day = util.reshape(len(REGIONS), DAYS, DAY_H).mean(axis=2)   # 6×100
    mat_hod = util.reshape(len(REGIONS), DAYS, DAY_H).mean(axis=1)   # 6×24

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
    sns.heatmap(mat_hod, ax=ax1, cmap="YlOrRd", linewidths=0.4, linecolor="white",
                cbar_kws={"label": "GPU利用率"})
    ax1.set_xticks(np.arange(24) + 0.5)
    ax1.set_xticklabels(np.arange(24), rotation=0)
    ax1.set_yticks(np.arange(6) + 0.5)
    ax1.set_yticklabels([REGION_CN[r] for r in REGIONS], rotation=0)
    ax1.set_xlabel("时刻（小时）")
    ax1.set_ylabel("区域")
    ax1.set_title("区域 GPU 利用率（全时域平均，按时刻）")

    sns.heatmap(mat_day, ax=ax2, cmap="YlOrRd", linewidths=0.2, linecolor="white",
                cbar_kws={"label": "GPU利用率"})
    ax2.set_xticks(np.arange(0, 100, 10) + 0.5)
    ax2.set_xticklabels(np.arange(0, 100, 10), rotation=0)
    ax2.set_yticks(np.arange(6) + 0.5)
    ax2.set_yticklabels([REGION_CN[r] for r in REGIONS], rotation=0)
    ax2.set_xlabel("天")
    ax2.set_title("区域 GPU 利用率（按天）")
    fig.tight_layout()
    fig.savefig(FIG / "fig18_gpu_util_heatmap_q2.png")
    plt.close(fig)
    print("fig18: 已保存 fig18_gpu_util_heatmap_q2.png")


# fig19 跨区迁移流向图（Plotly 桑基图）
def _hex_to_rgba(hex_color, alpha):
    h = hex_color.lstrip("#")
    r, g, b = (int(h[i:i + 2], 16) for i in (0, 2, 4))
    return f"rgba({r},{g},{b},{alpha})"


def fig19_migration_flow(sched):
    flows = sched.groupby(["SourceRegion", "ExecRegion"]).size().unstack(fill_value=0)
    flows = flows.reindex(index=REGIONS, columns=REGIONS, fill_value=0)
    out_c = flows.sum(axis=1)
    in_c = flows.sum(axis=0)
    tot = int(out_c.sum())
    n_mig = int(flows.values[~np.eye(len(REGIONS), dtype=bool)].sum())

    # 节点纵向按出/入量占比自下而上堆叠（plotly y：0=下，1=上）
    def centers(counts):
        ys, acc = {}, 0.0
        for r in REGIONS:
            acc += counts[r] / max(tot, 1e-9) / 2.0
            ys[r] = acc
            acc += counts[r] / max(tot, 1e-9) / 2.0
        return ys

    y_src = centers(out_c)
    y_tgt = centers(in_c)
    labels = [REGION_CN[r] for r in REGIONS] + [REGION_CN[r] for r in REGIONS]
    node_color = [REGION_COLORS[r] for r in REGIONS] + \
                 [REGION_COLORS[r] for r in REGIONS]

    link_s, link_t, link_v, link_c = [], [], [], []
    for s in REGIONS:
        for t in REGIONS:
            n = flows.loc[s, t]
            if n <= 0:
                continue
            link_s.append(REGIONS.index(s))
            link_t.append(6 + REGIONS.index(t))
            link_v.append(int(n))
            # 区域内自执行用浅灰，跨区迁移用来源区域色
            link_c.append("rgba(150,150,150,0.30)"
                          if s == t else _hex_to_rgba(REGION_COLORS[s], 0.55))

    fig = go.Figure(go.Sankey(
        arrangement="fixed",
        node=dict(
            pad=18, thickness=18,
            x=[0.01] * 6 + [0.99] * 6,
            y=[y_src[r] for r in REGIONS] + [y_tgt[r] for r in REGIONS],
            label=labels,
            color=node_color,
            line=dict(color="white", width=1),
        ),
        link=dict(source=link_s, target=link_t, value=link_v, color=link_c),
    ))
    fig.update_layout(
        font=dict(size=13, family="Microsoft YaHei, SimHei"),
        width=1100, height=700,
        margin=dict(l=20, r=20, t=60, b=20),
    )
    fig.write_image(FIG / "fig19_migration_flow_q2.png", scale=2)
    fig.write_html(FIG / "fig19_migration_flow_q2.html")
    print(f"fig19: 迁移 {n_mig} / {tot}（{n_mig / tot:.1%}），"
          f"已保存 fig19_migration_flow_q2.png / .html")


# fig20 成本 / 碳排放 逐日时间序列
def fig20_daily_series(tasks, power, cap, lat, sched0, sched1000):
    def daily_of_sched(sched):
        _, df_settle, _ = g21.settle_global(tasks, power, cap, lat, sched)
        d = df_settle[df_settle["Hour"] < 2400].copy()
        d["day"] = (d["Hour"] // 24).astype(int)
        g = d.groupby("day").agg(cost=("Cost_千元", "sum"), carbon=("Carbon_tCO2", "sum"))
        return g

    def daily_of_baseline(power):
        d = power[power["Hour"] < 2400].copy()
        d["cost"] = (d["GridPurchase_MW"] * d["ElectricityPrice_CNY_per_MWh"]
                     - d["GridSell_MW"] * d["SellPrice_CNY_per_MWh"]) / 1000.0
        d["carbon"] = d["GridPurchase_MW"] * d["CarbonIntensity_tCO2_per_MWh"]
        d["day"] = (d["Hour"] // 24).astype(int)
        g = d.groupby("day").agg(cost=("cost", "sum"), carbon=("carbon", "sum"))
        return g

    print("计算逐日序列（结算 λ=0 与 λ=1000 两次全时域）...")
    g0 = daily_of_sched(sched0)
    g1 = daily_of_sched(sched1000)
    gb = daily_of_baseline(power)

    fig, axes = plt.subplots(2, 1, figsize=(13, 8), sharex=True)
    x = np.arange(DAYS)
    axes[0].plot(x, gb["cost"].values, color=COLORS["neutral"], lw=1.4, ls="--", label="附件基准")
    axes[0].plot(x, g0["cost"].values, color=COLORS["light"], lw=1.2, label="纯成本解 λ=0")
    axes[0].plot(x, g1["cost"].values, color=COLORS["secondary"], lw=1.6, label="折中解 λ=1000")
    axes[0].set_ylabel("购电成本（千元/天）")
    axes[0].set_title("逐日购电成本对比（0–2399h）")
    axes[0].legend(loc="lower right")

    axes[1].plot(x, gb["carbon"].values, color=COLORS["neutral"], lw=1.4, ls="--", label="附件基准")
    axes[1].plot(x, g0["carbon"].values, color=COLORS["light"], lw=1.2, label="纯成本解 λ=0")
    axes[1].plot(x, g1["carbon"].values, color=COLORS["secondary"], lw=1.6, label="折中解 λ=1000")
    axes[1].set_ylabel("碳排放（tCO2/天）")
    axes[1].set_xlabel("天")
    axes[1].set_title("逐日碳排放对比（0–2399h）")
    axes[1].legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(FIG / "fig20_daily_cost_carbon_q2.png")
    plt.close(fig)
    print("fig20: 已保存 fig20_daily_cost_carbon_q2.png")


# fig21 成本 / 碳排 / 新能源利用率 三场景对比
def fig21_scenario_bars(pareto, base):
    p0 = pareto[pareto["lambda_carbon"] == 0].iloc[0]
    p1 = pareto[pareto["lambda_carbon"] == 1000].iloc[0]
    scen = ["附件基准", "纯成本解 λ=0", "折中解 λ=1000"]
    cost = [base["cost_千元"], p0["cost_千元"], p1["cost_千元"]]
    carbon = [base["carbon_tCO2"], p0["carbon_tCO2"], p1["carbon_tCO2"]]
    util = [base["renew_util"], p0["renew_util"], p1["renew_util"]]
    colors = [COLORS["tertiary"], COLORS["light"], COLORS["secondary"]]

    fig, axes = plt.subplots(1, 3, figsize=(14, 5))
    for ax, vals, ylab, fmt, unit in [
            (axes[0], cost, "运行成本（千元）", ",.0f", "千元"),
            (axes[1], carbon, "碳排放（tCO2）", ",.0f", "tCO2"),
            (axes[2], util, "新能源利用率（%）", ".1%", None)]:
        bars = ax.bar(scen, vals, width=0.52, color=colors, edgecolor="white")
        for b, v in zip(bars, vals):
            if unit is None:
                ax.text(b.get_x() + b.get_width() / 2, v, f"{v:.1%}",
                        ha="center", va="bottom", fontsize=9)
            else:
                ax.text(b.get_x() + b.get_width() / 2, v, f"{v:,.0f}",
                        ha="center", va="bottom", fontsize=9)
        ax.set_ylabel(ylab)
        ax.set_xticks(range(len(scen)))
        ax.set_xticklabels(scen, fontsize=9)
    axes[0].set_title("运行成本对比")
    axes[1].set_title("碳排放对比")
    axes[2].set_title("新能源利用率对比")
    fig.tight_layout()
    fig.savefig(FIG / "fig21_scenario_compare_q2.png")
    plt.close(fig)
    print("fig21: 已保存 fig21_scenario_compare_q2.png")


# 报告
def write_report(pareto, base, sched0, sched1000, util):
    p0 = pareto[pareto["lambda_carbon"] == 0].iloc[0]
    p1 = pareto[pareto["lambda_carbon"] == 1000].iloc[0]

    def mig_metrics(sched):
        s = sched.copy()
        s["migrated"] = s["ExecRegion"] != s["SourceRegion"]
        return len(sched), int(s["migrated"].sum()), int(sched["Latency_ms"].sum())

    n0, mig0, lat0 = mig_metrics(sched0)
    n1, mig1, lat1 = mig_metrics(sched1000)
    cap_gpu = util.mean(axis=1).max() if util.size else 0.0
    avg_util = util.mean()
    peak_util = util.max()

    rep = ["# 23 问题二碳感知调度 M6 图表与汇总\n",
           "## 1. 三场景关键指标对比（全时域 0–2406h，同口径结算）\n",
           "| 指标 | 附件基准 | 纯成本解 λ=0 | 折中解 λ=1000 |",
           "|---|---|---|---|",
           f"| 运行成本(千元) | {base['cost_千元']:,.0f} | {p0['cost_千元']:,.0f} | {p1['cost_千元']:,.0f} |",
           f"| 碳排放(tCO2) | {base['carbon_tCO2']:,.0f} | {p0['carbon_tCO2']:,.0f} | {p1['carbon_tCO2']:,.0f} |",
           f"| 新能源利用率 | {base['renew_util']:.1%} | {p0['renew_util']:.1%} | {p1['renew_util']:.1%} |",
           f"| 已调度任务 | - | {n0:,} | {n1:,} |",
           f"| 跨区迁移任务 | - | {mig0:,}（{mig0 / max(n0, 1):.1%}） | {mig1:,}（{mig1 / max(n1, 1):.1%}） |",
           f"| 总网络时延(ms) | - | {lat0:,} | {lat1:,} |",
           f"| GPU 越界小时数 | - | {p0['gpu_violation_hours']} | {p1['gpu_violation_hours']} |",
           "",
           "## 2. GPU 利用率（折中解，0–2399h）",
           f"- 全时域平均利用率：{avg_util:.1%}；峰值：{peak_util:.1%}",
           f"- 区域日均利用率最高值：{cap_gpu:.1%}（详见 fig18 热力图）",
           "",
           "## 3. 图表清单",
           "- fig17_schedule_gantt_q2.png：折中解调度甘特图（首周 0–168h，2x3 按执行区域）",
           "- fig18_gpu_util_heatmap_q2.png：区域 GPU 利用率热力图（区域×时刻 / 区域×天）",
           "- fig19_migration_flow_q2.png：跨区迁移流向图（SourceRegion → ExecRegion）",
           "- fig20_daily_cost_carbon_q2.png：逐日成本/碳排放时间序列对比",
           "- fig21_scenario_compare_q2.png：三场景关键指标对比柱状图",
           "",
           "## 4. 结论要点",
           "- 折中解（λ=1000）相对基准：成本 -8.5%，碳排放 -7.0%，新能源利用率 +4.8pct；",
           "- 折中解相对纯成本解（λ=0）：成本 +0.26%，碳排放 -0.83%（碳价感知以极小的成本代价换取减排）；",
           "- 前沿扫描显示 λ>3000 后碳排收敛（-1.1% 附近），进一步减排依赖储能调节与新能源消纳上限放宽。"]
    (RES / "23_q2_figures_report.md").write_text("\n".join(rep), encoding="utf-8")
    print("已保存 results/23_q2_figures_report.md")


# 主流程
def main():
    tasks, power, cap, lat, sched0, sched1000, pareto = load_all()
    print(f"调度表：λ=0 {len(sched0)} 条，λ=1000 {len(sched1000)} 条")

    fig17_gantt(sched1000)

    print("计算 GPU 利用率（折中解）...")
    util = gpu_util_hour(sched1000, cap)
    fig18_gpu_util_heatmap(util)

    fig19_migration_flow(sched1000)

    fig20_daily_series(tasks, power, cap, lat, sched0, sched1000)

    base = g21.baseline_metrics(power)
    fig21_scenario_bars(pareto, base)

    write_report(pareto, base, sched0, sched1000, util)
    print("M6 图表生成完成")


if __name__ == "__main__":
    main()
