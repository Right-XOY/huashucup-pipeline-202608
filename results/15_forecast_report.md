# 15 GPU 需求预测报告

## 0. 配置

- 测试窗：到达小时 2376–2399（24 小时）
- 架构：区域级单步滚动预测 + 近28天滚动类型占比分摊
- 模型：每区域 LightGBM 点预测(log1p) + 分位数 q=0.1/0.9（Pinball loss）
- 特征（<= t-1）：hour/dow/t + lag1/2/24/48/168 + 滚动和24/72/168 + 滚动均值24 + 4周同期均值
- 验证：前向 expanding，训练区最后 4 个 7 天窗
- 基线：同小时过去 4 周均值（季节性朴素）

## 1. 前向 expanding 验证（4 个 7 天窗，MAE）

| 验证窗 | 区间 | LightGBM MAE | 基线 MAE |
|---|---|---|---|
| 窗1 | 1704-1871 | 70.18 | 71.42 |
| 窗2 | 1872-2039 | 68.40 | 69.16 |
| 窗3 | 2040-2207 | 71.10 | 71.85 |
| 窗4 | 2208-2375 | 70.12 | 71.64 |
| **平均** | | **69.95** | **71.02** |

## 2. 验证集整体指标（6 区域合并）

| 指标 | LightGBM | 基线 |
|---|---|---|
| MAE | 69.95 | 71.02 |
| RMSE | 91.48 | 91.20 |
| WMAPE | 71.62% | 74.68% |

## 3. 测试窗（2376–2399）区域级预测与真实值

| 区域 | 预测均值 | 真实均值 | MAE | WMAPE |
|---|---|---|---|---|
| 区域A | 43.58 | 54.17 | 14.74 | 27.22% |
| 区域B | 52.08 | 59.96 | 20.43 | 34.07% |
| 区域C | 28.11 | 37.04 | 16.57 | 44.74% |
| 区域D | 162.85 | 174.71 | 24.94 | 14.27% |
| 区域E | 134.60 | 195.08 | 87.57 | 44.89% |
| 区域F | 162.22 | 206.08 | 72.06 | 34.97% |

## 4. 模型文件（models/）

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