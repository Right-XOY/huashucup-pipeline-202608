# 算电协同优化建模

面向"算力-储能-电力协同"场景的数学建模竞赛代码库，覆盖数据清洗与 EDA、需求预测、跨区域算力调度、储能配置与优化、算-储-电联合优化四个子问题，最终输出可供论文直接引用的报告与图表。

## 目录结构

```
MLPractice/
├── background/          # 论文写作素材：解题过程、算力电碳协同要点、附件说明
├── data/
│   ├── raw/             # 附件原始数据（GPU、时延、电力、储能、负载等）
│   └── processed/       # 01 号脚本清洗后的结构化数据 + 后续各阶段生成的输入
├── src/                 # 全部脚本（按 01–33 编号，与执行顺序一致）
├── models_lgb_q1/       # Q1 LightGBM 分位回归模型（6 区域 × 3 分位）
├── models_xgb_q1/       # Q1 XGBoost 分位回归模型（对比方案）
└── results/
    ├── figs/            # 论文图表（fig01–fig31，PNG/HTML）
    ├── *_report.md      # 各阶段 Markdown 报告（表格+结论，可直接进论文）
    ├── *_result.xlsx    # 中间/最终结果表
    └── *_schedule.xlsx  # 调度方案明细
```

## 环境要求与安装

- Python 3.11+
- 建议使用虚拟环境：

```bash
python -m venv .venv
.venv\Scripts\activate        # Windows
pip install -r requirements.txt
```

依赖：numpy、pandas、scipy、matplotlib、seaborn、openpyxl、lightgbm、xgboost、joblib、plotly、kaleido。

## 数据准备

将竞赛附件 Excel 放入 `data/raw/`（GPU_information.xlsx、network_latency.xlsx、power_mapping.xlsx、region_time_data.xlsx、storage_information.xlsx、workload_trace.xlsx）。

## 运行流程

脚本按编号顺序执行，后段脚本依赖前段产物；编号 20+ 的脚本通过 `import_module` 复用前序模块，直接运行即可。多进程场景（22/26/30/31）支持断点续跑，部分脚本带 `--help` 参数说明。

### Q1 数据处理与 EDA（01–14）

| 脚本 | 作用 |
|---|---|
| 01 | 清洗附件数据，生成 `data/processed/01–07_*.xlsx` |
| 02–13 | 任务分布、时域特征、区域压力、相关性等 EDA 图表（fig01–fig12） |
| 14 | 异常值/极端值核查报告 |

### Q1 需求预测（15–17）

| 脚本 | 作用 |
|---|---|
| 15 | LightGBM 分位回归（point/q01/q09），输出 `models_lgb_q1/`、预测报告 |
| 16 | XGBoost 对比方案，输出 `models_xgb_q1/` |
| 17 | 漂移校正与组合预测（复用 15 号模型），输出 fig13、预测报告 |

### Q2 跨区域算力调度（18–23）

| 脚本 | 作用 |
|---|---|
| 18 | 基础调度（成本优先），甘特图 fig14 / GPU 利用率 fig15 与报告 |
| 19 | 碳强度数据准备 |
| 20 | 碳感知滑动窗口贪心调度（成本+碳+时延加权） |
| 21 | 滚动时域调度（含 EDD 与窗口调度） |
| 22 | 二维帕累托扫描（成本-碳）与折中解，输出 fig16 |
| 23 | Q2 场景对比与迁移流图（fig17–fig21，含 HTML） |

### Q3 储能配置与优化（24–27）

| 脚本 | 作用 |
|---|---|
| 24 | 储能数据准备（`24_storage_input.xlsx`） |
| 25 | 单区域储能 LP 模型（弃电消纳、充放电、峰谷套利） |
| 26 | 储能容量-成本帕累托扫描与折中解（报告/结果表） |
| 27 | Q3 图表（fig22–fig25） |

### Q4 算-储-电联合优化（28–33）

| 脚本 | 作用 |
|---|---|
| 28_data_prep | 联合模型输入准备（`28_joint_input.xlsx`、`28_scenarios.xlsx`） |
| 28_carbon_latency_greedy | 碳-时延加权贪心调度（Q4 算力层） |
| 29 | 算-储-电双层迭代耦合（电力层储能评估 + 放电反馈，收敛判据） |
| 30 | 三维帕累托扫描（成本-碳-QoS）+ 折中解 + 迭代联合解（报告/结果表） |
| 31 | 碳约束/电价/新能源波动三场景对比分析（Q4-M5） |
| 32 | Q4 图表（fig26–fig30） |
| 33 | 熵权 TOPSIS 场景综合评价（fig31） |

## 主要输出

- **报告**：`results/15–33_*_report.md`，含关键表格、口径说明与结论，可直接摘入论文
- **图表**：`results/figs/fig01–fig31`（PNG，300dpi；fig19 另有 HTML 交互版）
- **预测模型**：`models_lgb_q1/`、`models_xgb_q1/`（18 个 joblib 文件）
- **调度/场景结果**：`results/29/30/31/33` 系列 xlsx

## 说明

- 所有脚本可用绝对路径独立运行，多进程脚本（22/26/30/31）Windows 下使用 spawn 启动，务必在 `if __name__ == "__main__"` 下调用入口。
- 各阶段关键参数（λ 权重、扫描档位、收敛阈值等）就近定义在对应脚本顶部常量中，报告内均注明口径。
