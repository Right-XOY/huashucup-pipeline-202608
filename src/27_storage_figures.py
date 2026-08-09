"""27 问题三储能协同优化：图表生成（Q3-M5）。

输入 26_compromise/nostorage/pareto + 24_storage_input(baseline_state)，
输出 fig22 充放电策略+SOC、fig23 净购电削峰对比、fig24 成本-碳帕累托、
fig25 三场景对比。
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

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
REGIONS = ["RegionA", "RegionB", "RegionC", "RegionD", "RegionE", "RegionF"]

G0, G1 = 720, 888   # 代表周：第 30–37 天（168h，7 个完整日循环）


def load_data():
    comp = pd.read_excel(RES / "26_compromise_hourly.xlsx")
    off = pd.read_excel(RES / "26_nostorage_hourly.xlsx")
    pts = pd.read_excel(RES / "26_pareto_points.xlsx")
    base = pd.read_excel(ROOT / "data/processed/24_storage_input.xlsx",
                         sheet_name="baseline_state")
    return comp, off, pts, base


def slice_week(df, r, g0=G0, g1=G1):
    return df[(df["Region"] == r) & (df["Hour"] >= g0) & (df["Hour"] < g1)] \
        .sort_values("Hour").reset_index(drop=True)


# fig22 充放电策略 + SOC（RegionE 代表周）
def fig22_dispatch(comp):
    r = "RegionE"
    d = slice_week(comp, r)
    h = d["Hour"]
    fig, ax = plt.subplots(figsize=(12, 6.5))
    ax2 = ax.twinx()
    ax2.spines["right"].set_visible(True)
    ax2.spines["right"].set_color(COLORS["tertiary"])

    ax.plot(h, d["AvailableRenewable_MW"], color=COLORS["light"], lw=1.0,
            ls="--", label="可用新能源")
    ax.plot(h, d["Total_Load_MW"], color=COLORS["neutral"], lw=1.4,
            ls=":", label="设施负荷")
    ax.plot(h, d["GridPurchase_MW"], color=COLORS["primary"], lw=1.6,
            label="电网购电")
    ax.plot(h, d["DischargePower_MW"], color=COLORS["secondary"], lw=1.6,
            label="储能放电")
    ax.plot(h, -d["ChargePower_MW"], color=COLORS["tertiary"], lw=1.6,
            label="储能充电（负）")
    ax.axhline(0, color="black", lw=0.8)

    ax2.fill_between(h, d["SOC_MWh"], alpha=0.35, color=COLORS["tertiary"])
    ax2.plot(h, d["SOC_MWh"], color=COLORS["tertiary"], lw=1.8, label="SOC")
    ax2.set_ylabel("SOC（MWh）", color=COLORS["tertiary"])
    ax2.set_ylim(0, None)

    ax.set_xlim(G0, G1)
    ax.set_xlabel("小时")
    ax.set_ylabel("功率（MW）")
    ax.legend(loc="upper left", ncol=2)
    ax2.legend(loc="lower left")
    fig.tight_layout()
    fig.savefig(FIG / "fig22_storage_dispatch_q3.png")
    plt.close(fig)
    print(f"fig22: RegionE 代表周充放电策略与 SOC，已保存")


# fig23 净购电削峰对比（RegionA / RegionE）
def fig23_netimport(comp, off, base):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for ax, r in zip(axes, ["RegionA", "RegionE"]):
        dc = slice_week(comp, r)
        do = slice_week(off, r)
        db = base[(base["Region"] == r) & (base["Hour"] >= G0)
                  & (base["Hour"] < G1)].sort_values("Hour")
        h = dc["Hour"]
        ax.plot(h, db["NetGridImport_MW"], color=COLORS["neutral"], lw=1.2,
                ls="--", label="附件基准")
        ax.plot(h, do["NetGridImport_MW"], color=COLORS["light"], lw=1.6,
                label="无储能")
        ax.plot(h, dc["NetGridImport_MW"], color=COLORS["primary"], lw=1.8,
                label="储能优化")
        ax.axhline(0, color="black", lw=0.8)
        ax.set_xlim(G0, G1)
        ax.set_xlabel("小时")
        ax.set_ylabel("净购电功率（MW）")
        ax.set_title(f"{r} 净购电削峰对比（{G0}–{G1}h）")
        ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(FIG / "fig23_netimport_shave_q3.png")
    plt.close(fig)
    print(f"fig23: RegionA/E 净购电削峰对比，已保存")


# fig24 成本-碳排 帕累托前沿
def fig24_pareto(pts):
    d = pts.copy()
    d["cost_亿元"] = d["cost_千元"] / 1e5
    d["carbon_万吨"] = d["carbon_tCO2"] / 1e4
    d = d.sort_values("cost_千元")
    if "is_compromise" in d.columns:
        comp = d[d["is_compromise"] == 1].iloc[0]
    else:
        comp = d[d["on_frontier"]].iloc[-1]

    fig, ax = plt.subplots(figsize=(8.5, 6))
    f = d[d["on_frontier"]]
    # 扫描点均为非支配点，散点与前沿线重合，仅画前沿折线
    ax.plot(f["cost_亿元"], f["carbon_万吨"], "-o", ms=6,
            color=COLORS["primary"], lw=1.8, zorder=3, label="帕累托前沿")
    ax.annotate(f"折中解 λ={int(comp['lambda_carbon'])}",
                (comp["cost_亿元"], comp["carbon_万吨"]),
                textcoords="offset points", xytext=(40, 15), fontsize=9.5,
                arrowprops=dict(arrowstyle="->", color=COLORS["secondary"], lw=1.2),
                color=COLORS["secondary"])
    ax.set_xlabel("运行成本（亿元）")
    ax.set_ylabel("碳排放（万吨）")
    ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(FIG / "fig24_storage_pareto_q3.png")
    plt.close(fig)
    print(f"fig24: 成本-碳排帕累托前沿（折中 λ={int(comp['lambda_carbon'])}），已保存")


# fig25 三场景对比（成本/碳/利用率/峰值净购电）
def fig25_scenarios(comp, off, base):
    # 全局指标
    def glob(df):
        return {
            "cost": (df["GridPurchase_MW"] * df["Price"]
                     - df["GridSell_MW"] * df["SellPrice"]).sum() / 1000.0,
            "carbon": (df["GridPurchase_MW"] * df["CI"]).sum(),
            "util": (df["UsedRenewable_MW"] + df["RenewableCharge_MW"]
                     + df["GridSell_MW"]).sum()
                    / df["AvailableRenewable_MW"].sum(),
            "peak": df.groupby("Region")["NetGridImport_MW"].max().max(),
            "pvd": df.groupby("Region")["NetGridImport_MW"].max().max()
                   - df.groupby("Region")["NetGridImport_MW"].min().min(),
        }
    g_comp, g_off = glob(comp), glob(off)
    g_base = {
        "cost": ((base["GridPurchase_MW"] * base["ElectricityPrice_CNY_per_MWh"]
                  - base["GridSell_MW"] * base["SellPrice_CNY_per_MWh"]) / 1000.0).sum(),
        "carbon": base["CarbonEmission_tCO2"].sum(),
        "util": (base["UsedRenewable_MW"] + base["RenewableCharge_MW"]
                 + base["GridSell_MW"]).sum() / base["AvailableRenewable_MW"].sum(),
        "peak": base.groupby("Region")["NetGridImport_MW"].max().max(),
        "pvd": base.groupby("Region")["NetGridImport_MW"].max().max()
               - base.groupby("Region")["NetGridImport_MW"].min().min(),
    }

    panels = [
        ("运行成本（千元）", [g_base["cost"], g_off["cost"], g_comp["cost"]], "{:,.0f}"),
        ("碳排放（tCO2）", [g_base["carbon"], g_off["carbon"], g_comp["carbon"]], "{:,.0f}"),
        ("新能源利用率", [g_base["util"], g_off["util"], g_comp["util"]], "{:.1%}"),
        ("区域峰值净购电（MW）", [g_base["peak"], g_off["peak"], g_comp["peak"]], "{:,.0f}"),
    ]
    labels = ["附件基准", "无储能", "储能优化"]
    colors = [COLORS["tertiary"], COLORS["light"], COLORS["secondary"]]

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    for ax, (title, vals, fmt) in zip(axes.ravel(), panels):
        bars = ax.bar(labels, vals, width=0.55, color=colors,
                      edgecolor="white", linewidth=0.8)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v * 1.02, fmt.format(v),
                    ha="center", va="bottom", fontsize=9.5)
        ax.set_title(title)
        ax.tick_params(axis="x", labelsize=10)
    fig.tight_layout()
    fig.savefig(FIG / "fig25_scenario_compare_q3.png")
    plt.close(fig)
    print(f"fig25: 三场景对比（成本/碳/利用率/峰值净购电），已保存")


def main():
    comp, off, pts, base = load_data()
    fig22_dispatch(comp)
    fig23_netimport(comp, off, base)
    fig24_pareto(pts)
    fig25_scenarios(comp, off, base)
    print("\n全部保存至 results/figs/")


if __name__ == "__main__":
    main()
