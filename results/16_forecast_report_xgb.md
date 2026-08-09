# 16 GPU 需求预测报告（XGBoost）

## 0. 配置

- 测试窗：到达小时 2376–2399（24 小时）
- 架构：区域级单步滚动预测 + 近28天滚动类型占比分摊（与 15 一致）
- 模型：每区域 XGBoost 点预测(log1p) + 分位数 q=0.1/0.9（reg:quantileerror / Pinball loss）
- 特征（<= t-1）：hour/dow/t + lag1/2/24/48/168 + 滚动和24/72/168 + 滚动均值24 + 4周同期均值
- 验证：前向 expanding，训练区最后 4 个 7 天窗（与 15 相同切分）
- 基线：同小时过去 4 周均值（季节性朴素）

## 1. 前向 expanding 验证（4 个 7 天窗，MAE）

| 验证窗 | 区间 | XGBoost MAE | 基线 MAE |
|---|---|---|---|
| 窗1 | 1704-1871 | 71.76 | 71.42 |
| 窗2 | 1872-2039 | 70.54 | 69.16 |
| 窗3 | 2040-2207 | 72.08 | 71.85 |
| 窗4 | 2208-2375 | 70.56 | 71.64 |
| **平均** | | **71.24** | **71.02** |

## 2. 验证集整体指标（6 区域合并）

| 指标 | XGBoost | 基线 |
|---|---|---|
| MAE | 71.24 | 71.02 |
| RMSE | 93.67 | 91.20 |
| WMAPE | 72.84% | 74.68% |

## 3. 测试窗（2376–2399）区域级预测与真实值

| 区域 | 预测均值 | 真实均值 | MAE | WMAPE |
|---|---|---|---|---|
| 区域A | 40.14 | 54.17 | 23.08 | 42.61% |
| 区域B | 51.64 | 59.96 | 20.99 | 35.01% |
| 区域C | 28.99 | 37.04 | 13.46 | 36.33% |
| 区域D | 166.05 | 174.71 | 24.97 | 14.29% |
| 区域E | 146.44 | 195.08 | 87.43 | 44.82% |
| 区域F | 154.92 | 206.08 | 65.05 | 31.57% |

## 4. 模型文件（models_xgb/）

| 文件 | 说明 |
|---|---|
| RegionA_point.joblib | 区域A 点预测 |
| RegionA_q01.joblib | 区域A 分位数 q=0.1 |
| RegionA_q09.joblib | 区域A 分位数 q=0.9 |
| RegionB_point.joblib | 区域B 点预测 |
| RegionB_q01.joblib | 区域B 分位数 q=0.1 |
| RegionB_q09.joblib | 区域B 分位数 q=0.9 |
| RegionC_point.joblib | 区域C 点预测 |
| RegionC_q01.joblib | 区域C 分位数 q=0.1 |
| RegionC_q09.joblib | 区域C 分位数 q=0.9 |
| RegionD_point.joblib | 区域D 点预测 |
| RegionD_q01.joblib | 区域D 分位数 q=0.1 |
| RegionD_q09.joblib | 区域D 分位数 q=0.9 |
| RegionE_point.joblib | 区域E 点预测 |
| RegionE_q01.joblib | 区域E 分位数 q=0.1 |
| RegionE_q09.joblib | 区域E 分位数 q=0.9 |
| RegionF_point.joblib | 区域F 点预测 |
| RegionF_q01.joblib | 区域F 分位数 q=0.1 |
| RegionF_q09.joblib | 区域F 分位数 q=0.9 |