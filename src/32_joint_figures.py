"""32 问题四算-储-电联合优化：图表生成（Q4-M6）。"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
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
TYPE_CN = {"RealTimeInference": "实时推理",
           "BatchInference": "批量推理", "AITraining": "AI训练"}
TYPE_COLORS = {"RealTimeInference": COLORS["primary"],
               "BatchInference": COLORS["secondary"],
               "AITraining": COLORS["tertiary"]}
REGIONS = ["RegionA", "RegionB", "RegionC", "RegionD", "RegionE", "RegionF"]
REGION_CN = {"RegionA": "区域A", "RegionB": "区域B", "RegionC": "区域C",
             "RegionD": "区域D", "RegionE": "区域E", "RegionF": "区域F"}

# 甘特图取代表日单日（第 46 天 24h）：周窗口每区域 ~600 任务柱过密不可分辨
G0, G1 = 1104, 1128


def load_points():
    return pd.read_excel(RES / "30_pareto_points.xlsx", sheet_name="points")


def load_schedule():
    return pd.read_excel(RES / "30_compromise_schedule.xlsx", sheet_name="schedule")


def load_iteration():
    return pd.read_excel(RES / "30_compromise_iteration.xlsx", sheet_name="iter")


def load_scenarios():
    x = pd.ExcelFile(RES / "31_scenario_results.xlsx")
    carbon = x.parse("carbon")
    price = x.parse("price")
    renew = x.parse("renewable")
    return carbon, price, renew


def fig26_pareto3d(pts):
    from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
    from mpl_toolkits.mplot3d import proj3d
    from matplotlib.ticker import MaxNLocator
    d = pts.copy()
    d["cost_亿元"] = d["cost_千元"] / 1e5
    d["carbon_万吨"] = d["carbon_tCO2"] / 1e4
    d = d.sort_values("cost_千元")
    front = d[d["on_frontier"]]
    non_front = d[~d["on_frontier"]]
    comp = front[front["is_compromise"] == 1].iloc[0]

    fig = plt.figure(figsize=(10.5, 7.2))
    ax = fig.add_subplot(111, projection="3d")

    # 三底面投影虚线，避免遮挡下前沿形态不可读
    x0, y0, z0 = (front["cost_亿元"].min(), front["carbon_万吨"].min(),
                  front["qos_all_ms"].min())
    for x, y, z in zip(front["cost_亿元"], front["carbon_万吨"],
                       front["qos_all_ms"]):
        for (px, py, pz) in [(x, y, z0), (x, y0, z), (x0, y, z)]:
            ax.plot([x, px], [y, py], [z, pz],
                    color=COLORS["neutral"], lw=0.6, ls="--", alpha=0.4)

    if len(non_front):
        ax.scatter(non_front["cost_亿元"], non_front["carbon_万吨"],
                   non_front["qos_all_ms"], s=18, color=COLORS["neutral"],
                   alpha=0.5, depthshade=False, label="被支配扫描点")
    ax.plot(front["cost_亿元"], front["carbon_万吨"], front["qos_all_ms"],
            "-o", ms=6.5, lw=2.0, color=COLORS["primary"], zorder=3,
            label="帕累托前沿")

    # 折中解标注（3D 投影到 2D 后 annotate）
    x2, y2, _ = proj3d.proj_transform(comp["cost_亿元"], comp["carbon_万吨"],
                                      comp["qos_all_ms"], ax.get_proj())
    ax.annotate(f"折中解 λc={int(comp['lambda_carbon'])}，λl={int(comp['lambda_latency'])}",
                xy=(x2, y2), xytext=(85, 45), textcoords="offset points",
                fontsize=11, color=COLORS["secondary"],
                arrowprops=dict(arrowstyle="->", color=COLORS["secondary"], lw=1.4),
                bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="none", alpha=0.85))

    ax.view_init(elev=24, azim=-55)
    ax.set_xlabel("运行成本（亿元）", fontsize=13, labelpad=10)
    ax.set_ylabel("碳排放（万吨）", fontsize=13, labelpad=10)
    ax.set_zlabel("QoS 时延（ms）", fontsize=13, labelpad=8)
    ax.tick_params(labelsize=11)
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.set_major_locator(MaxNLocator(nbins=5))
    ax.grid(True, alpha=0.25)

    legend_handles = [
        plt.Line2D([], [], color=COLORS["primary"], marker="o", ms=6.5, lw=2.0,
                   label="帕累托前沿"),
        plt.Line2D([], [], color=COLORS["secondary"], marker="*", ms=13, ls="none",
                   label="折中解"),
        plt.Line2D([], [], color=COLORS["neutral"], marker="o", ms=5, ls="none",
                   alpha=0.5, label="被支配扫描点"),
    ]
    ax.legend(handles=legend_handles, loc="upper center", ncol=3,
              frameon=True, facecolor="white", edgecolor="none",
              framealpha=0.85, fontsize=10.5)
    fig.savefig(FIG / "fig26_3d_pareto_q4.png", pad_inches=0.05)
    plt.close(fig)
    print(f"fig26: 三维帕累托（前沿 {len(front)} 点，折中 "
          f"λc={int(comp['lambda_carbon'])}/λl={int(comp['lambda_latency'])}），已保存")


def fig27_gantt(sched):
    view = sched.copy()
    view["FinishHour"] = view["StartHour"] + view["Duration_h"]
    view = view[(view["StartHour"] < G1) & (view["FinishHour"] > G0)]

    fig, axes = plt.subplots(2, 3, figsize=(15, 9))
    for ax, r in zip(axes.ravel(), REGIONS):
        sub = view[view["ExecRegion"] == r]
        for i, row in enumerate(sub.itertuples(index=False)):
            s = max(row.StartHour, G0)
            e = min(row.FinishHour, G1)
            if e <= s:
                continue
            ax.barh(i, e - s, left=s, height=0.7,
                    color=TYPE_COLORS[row.TaskType],
                    edgecolor="white", linewidth=0.3)
        ax.set_xlim(G0, G1)
        ax.set_title(f"{REGION_CN[r]}（{len(sub)} 个任务）")
        ax.set_xlabel("小时")
        ax.tick_params(axis="y", which="both", left=False)
        ax.set_yticks([])
    legend_patches = [mpatches.Patch(color=c, label=TYPE_CN[t])
                      for t, c in TYPE_COLORS.items()]
    fig.legend(handles=legend_patches, loc="lower center", ncol=3, fontsize=10,
               frameon=False, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(FIG / "fig27_schedule_gantt_q4.png")
    plt.close(fig)
    print(f"fig27: 折中解调度甘特图（代表日 {G0}–{G1}，{len(view)} 个任务），已保存")


def fig28_iteration(hist):
    tol, sched_tol = 2e-3, 0.15
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    ax = axes[0]
    ax.plot(hist["iter"], hist["cost_千元"], "-o", color=COLORS["primary"],
            lw=1.8, ms=4, label="运行成本")
    ax.set_xlabel("迭代轮次")
    ax.set_ylabel("运行成本（千元）", color=COLORS["primary"])
    ax.tick_params(axis="y", labelcolor=COLORS["primary"])
    ax2 = ax.twinx()
    ax2.spines["right"].set_visible(True)
    ax2.spines["right"].set_color(COLORS["secondary"])
    ax2.plot(hist["iter"], hist["carbon_tCO2"], "-s", color=COLORS["secondary"],
             lw=1.8, ms=4, label="碳排放")
    ax2.set_ylabel("碳排放（tCO2）", color=COLORS["secondary"])
    ax2.tick_params(axis="y", labelcolor=COLORS["secondary"])
    lines = ax.get_lines() + ax2.get_lines()
    ax.legend(lines, [l.get_label() for l in lines], loc="upper right")

    ax = axes[1]
    d = hist.dropna(subset=["dcost"]).reset_index(drop=True)
    ax.plot(d["iter"], d["dcost"] * 100, "-o", color=COLORS["primary"],
            lw=1.8, ms=4, label="Δ成本")
    ax.plot(d["iter"], d["dcarbon"] * 100, "-s", color=COLORS["secondary"],
            lw=1.8, ms=4, label="Δ碳排")
    ax.axhline(tol * 100, color=COLORS["primary"], ls="--", lw=1.2, alpha=0.7,
               label=f"成本/碳排收敛阈 {tol*100:g}%")
    ax.set_xlabel("迭代轮次")
    ax.set_ylabel("成本/碳排相对变化（%）", color=COLORS["primary"])
    ax.tick_params(axis="y", labelcolor=COLORS["primary"])
    ax3 = ax.twinx()
    ax3.spines["right"].set_visible(True)
    ax3.spines["right"].set_color(COLORS["tertiary"])
    ax3.plot(d["iter"], d["schedule_changed"] * 100, "-^", color=COLORS["tertiary"],
             lw=1.8, ms=4, label="调度变化率")
    ax3.axhline(sched_tol * 100, color=COLORS["tertiary"], ls=":", lw=1.2, alpha=0.7,
                label=f"调度变化阈 {sched_tol*100:g}%")
    ax3.set_ylabel("调度变化率（%）", color=COLORS["tertiary"])
    ax3.tick_params(axis="y", labelcolor=COLORS["tertiary"])
    lines = ax.get_lines() + ax3.get_lines()
    ax.legend(lines, [l.get_label() for l in lines], loc="center right")

    fig.tight_layout()
    fig.savefig(FIG / "fig28_joint_iteration_q4.png")
    plt.close(fig)
    print(f"fig28: 折中解迭代收敛曲线（{len(hist)} 轮），已保存")


def fig29_carbon(carbon):
    met = carbon[carbon["met"]].sort_values("cap_tCO2", ascending=False).iloc[0]
    unmet = carbon[~carbon["met"]].sort_values("cap_tCO2", ascending=False).iloc[0]
    caps = carbon.sort_values("cap_tCO2", ascending=False)["cap_tCO2"].values
    q95, q80 = float(caps[1]), float(caps[-1])   # 95% 与 80% 档配额（配额带上下界）
    xlabels = ["100%\n无约束", "95%–80%\nλc 饱和"]
    met_c, unmet_c = met["carbon_tCO2"], unmet["carbon_tCO2"]
    c100 = float(caps[0])

    fig, axes = plt.subplots(2, 2, figsize=(12, 8.5))

    ax = axes[0, 0]
    ax.bar([0], [met_c], width=0.5, color=COLORS["primary"],
           edgecolor="white", linewidth=0.8, label="实际碳排（满足配额）")
    ax.bar([1], [unmet_c], width=0.5, color=COLORS["light"],
           edgecolor=COLORS["secondary"], linewidth=1.2, hatch="//",
           label="实际碳排（未达配额）")
    ax.add_patch(mpatches.Rectangle((1 - 0.25, q80), 0.5, q95 - q80,
                                    facecolor=COLORS["tertiary"], alpha=0.28,
                                    label="配额区间（95%–80%）"))
    ax.plot([-0.25, 0.25], [c100, c100], color=COLORS["tertiary"], lw=1.6)
    ax.text(0, met_c * 1.03, "达标", ha="center", va="bottom",
            fontsize=10, color=COLORS["primary"])
    ax.text(1, unmet_c * 1.03, "未达配额", ha="center", va="bottom",
            fontsize=10, color=COLORS["secondary"])
    ax.set_xticks([0, 1]); ax.set_xticklabels(xlabels)
    # ylim 上限加大，避免柱顶与右上角图例重叠
    ax.set_ylim(0, max(met_c, unmet_c) * 1.5)
    ax.set_title("碳排放与配额达标判定（tCO2）")
    ax.legend(loc="upper right", fontsize=9.5)

    panels = [
        ("QoS 时延（ms）", met["qos_all_ms"], unmet["qos_all_ms"],
         "{:.2f}", f"+{(unmet['qos_all_ms'] / met['qos_all_ms'] - 1):.0%}"),
        ("迁移任务数", met["n_migrated"], unmet["n_migrated"],
         "{:,.0f}", f"+{(unmet['n_migrated'] / met['n_migrated'] - 1):.0%}"),
        ("运行成本（千元）", met["cost_千元"], unmet["cost_千元"],
         "{:,.0f}", f"{unmet['cost_千元'] / met['cost_千元'] - 1:+.1%}"),
    ]
    for ax, (title, v1, v2, fmt, chg) in zip(
            [axes[0, 1], axes[1, 0], axes[1, 1]], panels):
        bars = ax.bar([0, 1], [v1, v2], width=0.5,
                      color=[COLORS["primary"], COLORS["light"]],
                      edgecolor=["white", COLORS["secondary"]],
                      linewidth=[0.8, 1.2])
        bars[1].set_hatch("//")
        for b, v in zip(bars, [v1, v2]):
            ax.text(b.get_x() + b.get_width() / 2, v * 1.03, fmt.format(v),
                    ha="center", va="bottom", fontsize=10)
        ax.text(1, v2 * 1.16, chg, ha="center", va="bottom", fontsize=9.5,
                color=COLORS["secondary"])
        ax.set_xticks([0, 1]); ax.set_xticklabels(xlabels)
        ax.set_ylim(0, max(v1, v2) * 1.35)
        ax.set_title(title)
    fig.tight_layout()
    fig.savefig(FIG / "fig29_carbon_quota_q4.png")
    plt.close(fig)
    print(f"fig29: 碳约束两状态对比（满足档 vs λc 饱和未达档 + 配额带），已保存")


def fig30_price_renew(price, renew):
    row_names = [("电价机制", price, ["P0", "P1", "P2"]),
                 ("新能源波动", renew, ["R0", "R1", "R2"])]
    panels = [
        ("运行成本（千元）", "cost_千元", "{:,.0f}"),
        ("碳排放（tCO2）", "carbon_tCO2", "{:,.0f}"),
        ("新能源利用率", "renew_util", "{:.1%}"),
        ("峰值净购电（MW）", "peak_net_import_MW", "{:,.0f}"),
    ]
    fig, axes = plt.subplots(2, 4, figsize=(16, 6.5))
    for i, (rname, df, xlabels) in enumerate(row_names):
        for j, (title, col, fmt) in enumerate(panels):
            ax = axes[i, j]
            vals = df[col].tolist()
            bars = ax.bar(xlabels, vals, width=0.55,
                          color=[COLORS["tertiary"], COLORS["primary"],
                                 COLORS["secondary"]],
                          edgecolor="white", linewidth=0.8)
            for b, v in zip(bars, vals):
                ax.text(b.get_x() + b.get_width() / 2, v * 1.02, fmt.format(v),
                        ha="center", va="bottom", fontsize=9)
            ax.set_title(f"{rname}·{title}", fontsize=10.5)
            ax.tick_params(axis="x", labelsize=10)
    fig.tight_layout()
    fig.savefig(FIG / "fig30_price_renew_q4.png")
    plt.close(fig)
    print(f"fig30: 电价机制与新能源波动场景对比（2×4），已保存")


def main():
    pts = load_points()
    sched = load_schedule()
    hist = load_iteration()
    carbon, price, renew = load_scenarios()
    fig26_pareto3d(pts)
    fig27_gantt(sched)
    fig28_iteration(hist)
    fig29_carbon(carbon)
    fig30_price_renew(price, renew)
    print("\n全部保存至 results/figs/")


if __name__ == "__main__":
    main()
