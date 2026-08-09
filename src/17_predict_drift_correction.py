"""17 漂移修正：EWMA 水平缩放（基于 15 的 LightGBM 模型）。"""
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PROC_DIR = ROOT / "data" / "processed"
MODEL_DIR = ROOT / "models_lgb_q1"
RES_DIR = ROOT / "results"
FIG_DIR = ROOT / "results" / "figs"
MODEL_DIR.mkdir(parents=True, exist_ok=True)
RES_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)

REGIONS = ["RegionA", "RegionB", "RegionC", "RegionD", "RegionE", "RegionF"]
TYPES = ["RealTimeInference", "BatchInference", "AITraining"]
REGION_CN = {"RegionA": "区域A", "RegionB": "区域B", "RegionC": "区域C",
             "RegionD": "区域D", "RegionE": "区域E", "RegionF": "区域F"}

WARMUP = 168 * 4
TEST_LEN = 24
RECENT_WIN = 30 * 24          # 近 30 天（720 小时）水平估计窗口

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

demand = pd.read_excel(PROC_DIR / "03_demand_arrival_hour.xlsx")
region_req = {}
region_type_req = {}
for r in REGIONS:
    region_req[r] = demand.drop(columns=["Hour"]).filter(regex=f"^{r}_").sum(axis=1).values.astype(float)
    region_type_req[r] = {t: demand[f"{r}_{t}"].values.astype(float) for t in TYPES}

FEATURES = ["hour", "dow", "t", "lag1", "lag2", "lag24", "lag48", "lag168",
            "roll24", "roll72", "roll168", "roll_mean24", "seasonal_mean"]


def make_train_matrix(series):
    n = len(series)
    idx = np.arange(n)
    df = pd.DataFrame({"hour": idx % 24, "dow": (idx // 24) % 7, "t": idx})
    s = pd.Series(series)
    df["lag1"] = s.shift(1)
    df["lag2"] = s.shift(2)
    df["lag24"] = s.shift(24)
    df["lag48"] = s.shift(48)
    df["lag168"] = s.shift(168)
    df["roll24"] = s.rolling(24).sum().shift(1)
    df["roll72"] = s.rolling(72).sum().shift(1)
    df["roll168"] = s.rolling(168).sum().shift(1)
    df["roll_mean24"] = s.rolling(24).mean().shift(1)
    df["seasonal_mean"] = (s.shift(168) + s.shift(336) + s.shift(504) + s.shift(672)) / 4.0
    df["y_log"] = np.log1p(s)
    df = df.loc[WARMUP:]
    return df[FEATURES].values, df["y_log"].values, df.index.values


def feat_at(series_ext, t):
    def v(k):
        return series_ext[t - k] if t - k >= 0 else 0.0
    h = v(1); d = v(24)
    roll24 = sum(series_ext[t - 24:t]) if t >= 24 else sum(series_ext[:t])
    roll72 = sum(series_ext[t - 72:t]) if t >= 72 else sum(series_ext[:t])
    roll168 = sum(series_ext[t - 168:t]) if t >= 168 else sum(series_ext[:t])
    roll_mean24 = roll24 / min(24, t)
    seasonal = (v(168) + v(336) + v(504) + v(672)) / 4.0
    return np.array([t % 24, (t // 24) % 7, t, h, v(2), d, v(48), v(168),
                     roll24, roll72, roll168, roll_mean24, seasonal])


def rolling_forecast(point, q01, q09, hist, n_steps):
    ext = list(hist)
    preds, lo, hi = [], [], []
    H = len(ext)
    for i in range(n_steps):
        t = H + i
        f = feat_at(np.array(ext), t).reshape(1, -1)
        preds.append(np.expm1(point.predict(f)[0]))
        lo.append(np.expm1(q01.predict(f)[0]))
        hi.append(np.expm1(q09.predict(f)[0]))
        ext.append(preds[-1])
    return np.array(preds), np.array(lo), np.array(hi)


def metrics(y, yhat):
    mae = np.mean(np.abs(y - yhat))
    rmse = np.sqrt(np.mean((y - yhat) ** 2))
    wmape = np.sum(np.abs(y - yhat)) / max(np.sum(np.abs(y)), 1e-9)
    return mae, rmse, wmape


test_true_region = {r: region_req[r][2376:2400] for r in REGIONS}
test_true_type = {r: {t: region_type_req[r][t][2376:2400] for t in TYPES} for r in REGIONS}

coeff_rows = []
pre_mae, post_mae, post_rmse, post_wmape = {}, {}, {}, {}
test_region_adj = {}
test_region_lo = {}
test_region_hi = {}
test_region_pre = {}

for r in REGIONS:
    series = region_req[r]
    point = joblib.load(MODEL_DIR / f"{r}_point.joblib")
    q01 = joblib.load(MODEL_DIR / f"{r}_q01.joblib")
    q09 = joblib.load(MODEL_DIR / f"{r}_q09.joblib")

    # 修正前测试窗预测（与 15 相同，递归滚动）
    p_pre, lo_pre, hi_pre = rolling_forecast(point, q01, q09, series[:2376], TEST_LEN)
    test_region_pre[r] = p_pre

    # 系数 k = 近30天真实日均 / 模型同期预测日均
    recent_start = 2376 - RECENT_WIN
    recent_actual = series[recent_start:2376].mean()
    X_all, _, idx_all = make_train_matrix(series)
    mask_recent = (idx_all >= recent_start) & (idx_all < 2376)
    recent_model = np.expm1(point.predict(X_all[mask_recent])).mean()
    k = recent_actual / max(recent_model, 1e-9)

    # 点预测与分位数区间统一缩放
    p_adj = p_pre * k
    lo_adj = lo_pre * k
    hi_adj = hi_pre * k
    test_region_adj[r] = p_adj
    test_region_lo[r] = lo_adj
    test_region_hi[r] = hi_adj

    m_pre = metrics(test_true_region[r], p_pre)
    m_post = metrics(test_true_region[r], p_adj)
    pre_mae[r] = m_pre[0]
    post_mae[r] = m_post[0]
    post_rmse[r] = m_post[1]
    post_wmape[r] = m_post[2]
    coeff_rows.append({
        "区域": REGION_CN[r],
        "近30天真实日均": round(recent_actual, 2),
        "模型近30天预测日均": round(recent_model, 2),
        "修正系数k": round(k, 4),
    })

# 近 28 天滚动类型占比分摊（基于修正后区域需求）
test_pred_type_adj = {}
for r in REGIONS:
    end = 2376
    start = max(end - 28 * 24, 0)
    total = sum(sum(region_type_req[r][t][start:end]) for t in TYPES)
    share = {t: sum(region_type_req[r][t][start:end]) / max(total, 1e-9) for t in TYPES}
    test_pred_type_adj[r] = {t: test_region_adj[r] * share[t] for t in TYPES}

hours_test = np.arange(2376, 2400)
cols_point = [f"{r}_{t}" for r in REGIONS for t in TYPES]
cols_true = [f"{r}_{t}_true" for r in REGIONS for t in TYPES]
pred_df = pd.DataFrame({c: test_pred_type_adj[c.split("_")[0]][c.split("_")[1]] for c in cols_point})
true_df = pd.DataFrame({c: test_true_type[c.split("_")[0]][c.split("_")[1]] for c in cols_true})
region_adj_df = pd.DataFrame({r: test_region_adj[r] for r in REGIONS})
region_pre_df = pd.DataFrame({r: test_region_pre[r] for r in REGIONS})
region_true_df = pd.DataFrame({r: test_true_region[r] for r in REGIONS})
region_lo_df = pd.DataFrame({r: test_region_lo[r] for r in REGIONS})
region_hi_df = pd.DataFrame({r: test_region_hi[r] for r in REGIONS})

cmp_rows = []
for r in REGIONS:
    cmp_rows.append({
        "区域": REGION_CN[r],
        "修正前MAE": round(pre_mae[r], 2),
        "修正后MAE": round(post_mae[r], 2),
        "MAE改进": round(pre_mae[r] - post_mae[r], 2),
        "修正后RMSE": round(post_rmse[r], 2),
        "修正后WMAPE": f"{post_wmape[r]:.2%}",
        "真实均值": round(float(test_true_region[r].mean()), 2),
        "修正后预测均值": round(float(test_region_adj[r].mean()), 2),
    })
coeff_df = pd.DataFrame(coeff_rows)
cmp_df = pd.DataFrame(cmp_rows)

out_df = pd.concat([pred_df, true_df], axis=1)
out_df.insert(0, "Hour", hours_test)

with pd.ExcelWriter(RES_DIR / "17_forecast_test_drift.xlsx") as writer:
    out_df.to_excel(writer, sheet_name="修正后18序列预测", index=False)
    cmp_df.to_excel(writer, sheet_name="修正前后对比", index=False)
    coeff_df.to_excel(writer, sheet_name="修正系数", index=False)
    region_adj_df.to_excel(writer, sheet_name="区域修正后预测", index=False)
    region_lo_df.to_excel(writer, sheet_name="区域下界q01", index=False)
    region_hi_df.to_excel(writer, sheet_name="区域上界q09", index=False)
    region_true_df.to_excel(writer, sheet_name="区域真实", index=False)

rep = []
rep.append("# 17 漂移修正报告（EWMA 水平缩放）\n")
rep.append("## 0. 方法\n")
rep.append(f"- 系数 k_r = 近{RECENT_WIN // 24}天真实日均需求 / 模型近{RECENT_WIN // 24}天预测日均需求")
rep.append(f"- 全部 6 区域统一套用，测试窗点预测与分位数区间均乘以 k_r")
rep.append(f"- 复用 models/ 下 15 号训练的 LightGBM 模型\n")
rep.append("## 1. 修正系数表\n")
rep.append("| 区域 | 近30天真实日均 | 模型近30天预测日均 | 修正系数k |")
rep.append("|---|---|---|---|")
for row in coeff_rows:
    rep.append(f"| {row['区域']} | {row['近30天真实日均']:.2f} | {row['模型近30天预测日均']:.2f} | {row['修正系数k']:.4f} |")
rep.append("\n## 2. 修正前后对比（测试窗 2376–2399）\n")
rep.append("| 区域 | 修正前MAE | 修正后MAE | MAE改进 | 真实均值 | 修正后预测均值 | WMAPE |")
rep.append("|---|---|---|---|---|---|---|")
for row in cmp_rows:
    rep.append(f"| {row['区域']} | {row['修正前MAE']} | {row['修正后MAE']} | {row['MAE改进']} | "
               f"{row['真实均值']} | {row['修正后预测均值']} | {row['修正后WMAPE']} |")
rep.append(f"\n- 总 MAE（6 区域均值）：修正前 {np.mean(list(pre_mae.values())):.2f} → 修正后 {np.mean(list(post_mae.values())):.2f}")
rep.append(f"- 平均 WMAPE：{np.mean(list(post_wmape.values())):.2%}\n")
rep.append("## 3. 文件清单\n")
rep.append("- results/17_forecast_test_drift.xlsx（预测表/对比表/系数表）")
rep.append("- results/figs/fig13_forecast_drift.png（测试窗预测 vs 真实）")
(RES_DIR / "17_forecast_report_drift.md").write_text("\n".join(rep), encoding="utf-8")

fig, axes = plt.subplots(2, 3, figsize=(14, 7))
for ax, r in zip(axes.ravel(), REGIONS):
    x = hours_test
    yt = test_true_region[r]
    yp = test_region_adj[r]
    lo = test_region_lo[r]
    hi = test_region_hi[r]
    ax.fill_between(x, lo, hi, color=COLORS["light"], alpha=0.6, label="q0.1–q0.9 区间")
    ax.plot(x, yt, marker="o", ms=3, linewidth=1.2, color=COLORS["primary"], label="真实值")
    ax.plot(x, yp, marker="s", ms=3, linewidth=1.2, color=COLORS["secondary"], label="修正后预测")
    ax.set_title(REGION_CN[r])
    ax.set_xlabel("到达小时")
    ax.set_ylabel("GPU需求量")
    ax.set_xticks(range(2376, 2400, 3))
    ax.tick_params(axis="x", rotation=45)
    ax.legend(loc="upper right", fontsize=8)
fig.suptitle("测试窗（2376–2399）各区域 GPU 需求预测 vs 真实（含漂移修正）", fontsize=13)
fig.tight_layout(rect=[0, 0, 1, 0.97])
fig.savefig(FIG_DIR / "fig13_forecast_drift.png")
plt.close(fig)

print("已保存: 17_forecast_test_drift.xlsx, 17_forecast_report_drift.md, figs/fig13_forecast_drift.png")
print("修正系数:", {REGION_CN[r]: round(coeff_df.loc[coeff_df['区域'] == REGION_CN[r], '修正系数k'].iloc[0], 3) for r in REGIONS})
print("总 MAE: 修正前 %.2f -> 修正后 %.2f" % (np.mean(list(pre_mae.values())), np.mean(list(post_mae.values()))))
