"""16 GPU 需求短期预测（XGBoost 版，与 15 对比）。"""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb

ROOT = Path(__file__).resolve().parents[1]
PROC_DIR = ROOT / "data" / "processed"
MODEL_DIR = ROOT / "models_xgb_q1"
RES_DIR = ROOT / "results"
MODEL_DIR.mkdir(parents=True, exist_ok=True)
RES_DIR.mkdir(parents=True, exist_ok=True)

REGIONS = ["RegionA", "RegionB", "RegionC", "RegionD", "RegionE", "RegionF"]
TYPES = ["RealTimeInference", "BatchInference", "AITraining"]
REGION_CN = {"RegionA": "区域A", "RegionB": "区域B", "RegionC": "区域C",
             "RegionD": "区域D", "RegionE": "区域E", "RegionF": "区域F"}

WARMUP = 168 * 4          # 特征预热期（4 周），与此前一致
TEST_LEN = 24             # 测试窗长度（2376–2399）
FOLD_LEN = 168            # 验证窗长度（7 天）
N_FOLDS = 4               # 验证窗数量

XGB_PARAMS = dict(
    objective="reg:squarederror",
    eta=0.05,
    max_depth=6,          # 对应 LightGBM num_leaves=31 的深度量级
    n_estimators=800,
    min_child_weight=5,
    subsample=0.8,
    colsample_bytree=0.8,
    n_jobs=-1,
    verbosity=0,
    random_state=42,
)

demand = pd.read_excel(PROC_DIR / "03_demand_arrival_hour.xlsx")

region_req = {}
region_type_req = {}
for r in REGIONS:
    region_req[r] = demand.drop(columns=["Hour"]).filter(regex=f"^{r}_").sum(axis=1).values.astype(float)
    region_type_req[r] = {
        t: demand[f"{r}_{t}"].values.astype(float) for t in TYPES
    }

FEATURES = ["hour", "dow", "t", "lag1", "lag2", "lag24", "lag48", "lag168",
            "roll24", "roll72", "roll168", "roll_mean24", "seasonal_mean"]


def make_train_matrix(series):
    n = len(series)
    idx = np.arange(n)
    df = pd.DataFrame({
        "hour": idx % 24,
        "dow": (idx // 24) % 7,
        "t": idx,
    })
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


def train_models(series):
    X, y, _ = make_train_matrix(series)
    point = xgb.XGBRegressor(**XGB_PARAMS)
    point.fit(X, y)
    q01 = xgb.XGBRegressor(**{**XGB_PARAMS,
                              "objective": "reg:quantileerror", "quantile_alpha": 0.1})
    q01.fit(X, y)
    q09 = xgb.XGBRegressor(**{**XGB_PARAMS,
                              "objective": "reg:quantileerror", "quantile_alpha": 0.9})
    q09.fit(X, y)
    return point, q01, q09


def rolling_forecast(models, hist, n_steps):
    point, q01, q09 = models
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


def baseline_seasonal(series, t):
    vals = [series[t - 168], series[t - 336], series[t - 504], series[t - 672]]
    return float(np.mean([v for v in vals if not np.isnan(v)]))


val_metrics = {"xgb": {"mae": [], "rmse": [], "wmape": []},
               "base": {"mae": [], "rmse": [], "wmape": []}}
fold_summary = []
for k in range(N_FOLDS):
    tr_end = 2376 - (N_FOLDS - k) * FOLD_LEN
    val_start = tr_end
    val_end = tr_end + FOLD_LEN - 1
    for r in REGIONS:
        series = region_req[r]
        train_hist = series[:val_start]
        y_true = series[val_start:val_end + 1]
        models = train_models(train_hist)
        pred, _, _ = rolling_forecast(models, train_hist, FOLD_LEN)
        m_xgb = metrics(y_true, pred)
        b_pred = np.array([baseline_seasonal(np.concatenate([train_hist, y_true]), t)
                           for t in range(val_start, val_end + 1)])
        m_base = metrics(y_true, b_pred)
        for key, m in [("xgb", m_xgb), ("base", m_base)]:
            val_metrics[key]["mae"].append(m[0])
            val_metrics[key]["rmse"].append(m[1])
            val_metrics[key]["wmape"].append(m[2])
    fold_summary.append((val_start, val_end,
                         np.mean(val_metrics["xgb"]["mae"][-6:]),
                         np.mean(val_metrics["base"]["mae"][-6:])))

test_pred = {"point": {}, "lo": {}, "hi": {}}
for r in REGIONS:
    series = region_req[r]
    models = train_models(series)
    p, lo, hi = rolling_forecast(models, series[:2376], TEST_LEN)
    test_pred["point"][r] = p
    test_pred["lo"][r] = lo
    test_pred["hi"][r] = hi
    joblib.dump(models[0], MODEL_DIR / f"{r}_point.joblib")
    joblib.dump(models[1], MODEL_DIR / f"{r}_q01.joblib")
    joblib.dump(models[2], MODEL_DIR / f"{r}_q09.joblib")

# 近 28 天滚动类型占比分摊
test_pred_type = {}
for r in REGIONS:
    end = 2376
    start = max(end - 28 * 24, 0)
    total = sum(sum(region_type_req[r][t][start:end]) for t in TYPES)
    share = {t: sum(region_type_req[r][t][start:end]) / max(total, 1e-9) for t in TYPES}
    test_pred_type[r] = {t: test_pred["point"][r] * share[t] for t in TYPES}

test_true_region = {r: region_req[r][2376:2400] for r in REGIONS}
test_true_type = {r: {t: region_type_req[r][t][2376:2400] for t in TYPES} for r in REGIONS}

hours_test = np.arange(2376, 2400)
cols_point = [f"{r}_{t}" for r in REGIONS for t in TYPES]
cols_true = [f"{r}_{t}_true" for r in REGIONS for t in TYPES]
pred_df = pd.DataFrame({c: test_pred_type[c.split("_")[0]][c.split("_")[1]] for c in cols_point})
true_df = pd.DataFrame({c: test_true_type[c.split("_")[0]][c.split("_")[1]] for c in cols_true})
region_pred_df = pd.DataFrame({r: test_pred["point"][r] for r in REGIONS})
region_true_df = pd.DataFrame({r: test_true_region[r] for r in REGIONS})
out_df = pd.concat([pred_df, true_df], axis=1)
out_df.insert(0, "Hour", hours_test)

with pd.ExcelWriter(RES_DIR / "16_forecast_test_xgb.xlsx") as writer:
    out_df.to_excel(writer, sheet_name="test_pred_true", index=False)
    region_pred_df.to_excel(writer, sheet_name="region_point_pred", index=False)
    region_true_df.to_excel(writer, sheet_name="region_true", index=False)

rep = []
rep.append("# 16 GPU 需求预测报告（XGBoost）\n")
rep.append("## 0. 配置\n")
rep.append(f"- 测试窗：到达小时 2376–2399（{TEST_LEN} 小时）")
rep.append(f"- 架构：区域级单步滚动预测 + 近28天滚动类型占比分摊（与 15 一致）")
rep.append(f"- 模型：每区域 XGBoost 点预测(log1p) + 分位数 q=0.1/0.9（reg:quantileerror / Pinball loss）")
rep.append(f"- 特征（<= t-1）：hour/dow/t + lag1/2/24/48/168 + 滚动和24/72/168 + 滚动均值24 + 4周同期均值")
rep.append(f"- 验证：前向 expanding，训练区最后 4 个 7 天窗（与 15 相同切分）")
rep.append(f"- 基线：同小时过去 4 周均值（季节性朴素）\n")

rep.append("## 1. 前向 expanding 验证（4 个 7 天窗，MAE）\n")
rep.append("| 验证窗 | 区间 | XGBoost MAE | 基线 MAE |")
rep.append("|---|---|---|---|")
for k, (vs, ve, ml, mb) in enumerate(fold_summary):
    rep.append(f"| 窗{k+1} | {vs}-{ve} | {ml:.2f} | {mb:.2f} |")
rep.append(f"| **平均** | | **{np.mean(val_metrics['xgb']['mae']):.2f}** | **{np.mean(val_metrics['base']['mae']):.2f}** |\n")

rep.append("## 2. 验证集整体指标（6 区域合并）\n")
rep.append("| 指标 | XGBoost | 基线 |")
rep.append("|---|---|---|")
rep.append(f"| MAE | {np.mean(val_metrics['xgb']['mae']):.2f} | {np.mean(val_metrics['base']['mae']):.2f} |")
rep.append(f"| RMSE | {np.mean(val_metrics['xgb']['rmse']):.2f} | {np.mean(val_metrics['base']['rmse']):.2f} |")
rep.append(f"| WMAPE | {np.mean(val_metrics['xgb']['wmape']):.2%} | {np.mean(val_metrics['base']['wmape']):.2%} |\n")

rep.append("## 3. 测试窗（2376–2399）区域级预测与真实值\n")
rep.append("| 区域 | 预测均值 | 真实均值 | MAE | WMAPE |")
rep.append("|---|---|---|---|---|")
for r in REGIONS:
    yt = test_true_region[r]
    yp = test_pred["point"][r]
    m = metrics(yt, yp)
    rep.append(f"| {REGION_CN[r]} | {yp.mean():.2f} | {yt.mean():.2f} | {m[0]:.2f} | {m[2]:.2%} |")

rep.append("\n## 4. 模型文件（models_xgb/）\n")
rep.append("| 文件 | 说明 |")
rep.append("|---|---|")
for r in REGIONS:
    rep.append(f"| {r}_point.joblib | {REGION_CN[r]} 点预测 |")
    rep.append(f"| {r}_q01.joblib | {REGION_CN[r]} 分位数 q=0.1 |")
    rep.append(f"| {r}_q09.joblib | {REGION_CN[r]} 分位数 q=0.9 |")

(RES_DIR / "16_forecast_report_xgb.md").write_text("\n".join(rep), encoding="utf-8")
print("已保存: models_xgb/*.joblib (18), 16_forecast_test_xgb.xlsx, 16_forecast_report_xgb.md")
print("验证平均 MAE: XGBoost=%.2f 基线=%.2f" % (np.mean(val_metrics["xgb"]["mae"]), np.mean(val_metrics["base"]["mae"])))
print("测试窗区域 MAE 汇总:", {r: round(float(metrics(test_true_region[r], test_pred["point"][r])[0]), 2) for r in REGIONS})
