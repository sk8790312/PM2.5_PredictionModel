# 成都 PM2.5 AQI 次日预测

用成都过去连续七天的 **PM2.5 分项 AQI** 预测第八天的同一指标。项目比较 Persistence、线性回归、LSTM 和因果 Transformer，支持在 CPU 上复现训练与评估。

## 复现方式 二选一

| 如果你想 | 选择 |
|---|---|
| 快速复现最终结果，核对测试指标 | **[路线 A · 一键式流程](#4-从头复现-week-18)**。依次运行验证和测试命令，由脚本完成训练、配置选择和最终评价。 |
| 逐步理解项目，检查每一步的输入和输出 | **[路线 B · 逐步复现](docs/reproduction.md)**。依次运行数据处理、简单基线、Transformer、LSTM、配置搜索和误差分析，最后生成 Week 18 结果。 |

两条路线都使用同一个 Week 18 评价入口。路线 B 的前四步额外复现了 Week 13 的阶段实验，适合学习和排查问题。

## Week 18 最终结果

保留测试集覆盖 **2025-09-30 至 2026-07-01**，共 256 个有效预测日期。MAE 和 RMSE 的单位为 AQI 点。两种神经网络的结果为五个随机种子的指标平均值。

| 模型 | MAE ↓ | RMSE ↓ | R² ↑ | 大幅上涨日 MAE ↓（4 天） |
|---|---:|---:|---:|---:|
| Persistence | 19.74 | 25.85 | 0.604 | 50.75 |
| 线性回归 | 18.81 | 24.10 | 0.656 | **43.16** |
| LSTM | 19.23 | 24.38 | 0.648 | 44.80 |
| Transformer | **18.59** | **23.98** | **0.659** | 44.90 |

Transformer 的整体测试误差最低。相对线性回归的配对 MAE 差为 −0.22，95% 日历块自助法区间约为 [−0.81, +0.29]。区间覆盖零，整体优势仍有不确定性。测试期四个大幅上涨日由线性回归取得最低 MAE。三种加权损失均未达到预设的验证改进门槛，因此最终保留常规 MSE 训练的 Transformer。[查看完整实验、峰值分组与缺失审计](docs/week18_final.md)

## 1. 获取代码和数据

在 GitHub 点击 **Code → Download ZIP** 后解压，或使用 Git 克隆仓库。进入包含 `run_final.py` 和 `requirements.txt` 的项目目录。

数据来自 [AQICN 成都历史数据](https://aqicn.org/historical/cn/#city:chengdu)，选用 **2021-07-01 至 2026-07-01（含首尾）**的每日记录。代码支持带有 `date` 和 `pm25` 两列的 Excel 或 CSV。报告中的 `pm25` 单位为分项 AQI 指数点。

将本地数据放入 `data/`。下文以 `data/chengdu_20210701-20260701_sorted.xlsx` 为例，使用其他文件名时请替换两条实验命令中的路径。原始数据和逐日输出保存在本地。来源限制、站点信息和原实验数据指纹见[数据说明](data/README.md)及[最终实验记录](docs/week18_final.md)。复现同一组数字需要使用相同的日期与观测值。

## 2. 预处理和划分

1. 检查日期、重复记录和数值，按日期排序并恢复完整日历。1,827 个日历日中，1,817 天有有效观测。
2. 每个样本使用连续七天的历史 AQI 和第八天的目标值。缺失值保留为空，涉及缺失的窗口被排除。最终保留 1,782 个完整窗口。
3. 按约 70%／15%／15% 的日历边界，根据目标日期划分为 **1,261 个训练窗口、265 个验证窗口、256 个测试窗口**。标准化参数只用训练期数据拟合。
4. 逐日滚动预测。每次使用目标日前七天已观测的值，模型权重在预测过程中保持固定。

## 3. 模型、验证与最终测试

| 模型 | 预测方式 |
|---|---|
| Persistence | 直接将前一天 AQI 作为预测 |
| 线性回归 | 对七个历史值拟合线性组合 |
| LSTM | 单层、32 个隐藏单元，最后隐藏状态接回归头 |
| 因果 Transformer | 单层、32 维、两个注意力头，最后位置接回归头 |

神经网络使用 AdamW，按验证 RMSE 保存最佳权重。Week 18 比较常规 Transformer、三种加权 Transformer 和 LSTM，每种运行五个随机种子（42–46），共 25 次训练。加权方案须在验证期将大幅上涨日 MAE 至少降低 5%，且整体 RMSE 增幅不超过 1%。确定方案并记录数据、代码和权重指纹后，再对保留测试期统一评价。

## 4. 从头复现 Week 18

这里是路线 A，也包含两条路线共用的环境设置。

在 Windows 的 Anaconda Prompt 中创建环境，激活后进入项目目录。如果已有适用环境，可以直接激活。

```text
conda create -n pm25 python=3.12 pip -y
conda activate pm25
python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

如果你用 VS Code 或 Cursor，请在编辑器里选中 `pm25` 对应的 Python 解释器，并确认运行命令的终端也激活了 `pm25`。可运行 `python -c "import sys; print(sys.executable)"` 核对路径。Windows 的 Anaconda Prompt 中，可用 `cd /d "D:\Projects\PM2.5_PredictionModel-main"` 切到项目目录，路径替换成自己的。若编辑器终端找不到 `conda`，可直接在已激活环境的 Anaconda Prompt 运行下列命令。

18 项检查通过后，依次执行验证和测试。首次运行请选择空的输出目录。重新复现时，两条命令统一使用一个新目录。

```text
python run_final.py validate --data "data/chengdu_20210701-20260701_sorted.xlsx" --output "results/week18"
python run_final.py test --data "data/chengdu_20210701-20260701_sorted.xlsx" --output "results/week18"
```

| 相对于 `results/week18/` 的路径 | 内容 |
|---|---|
| `plan.json` | 验证方案、候选配置及数据和代码指纹 |
| `validation_metrics.csv` | 各候选模型的整体验证和分组误差 |
| `selection.json` | 测试前冻结的选择和权重指纹 |
| `test/metrics.csv` 与 `test/predictions.csv` | 测试指标及逐日预测 |
| `test/summary.json` 与 `test/missing_audit.csv` | 配对区间和按月份统计的缺失窗口 |

也可以用复现后生成的 seed 42 Transformer 权重做一次次日预测。下列数字用于演示输入格式，实际使用时请填入从最早到最近的七个连续日观测值。

```text
python predict_transformer.py --checkpoint "results/week18/runs/transformer/seed42/best_model.pt" --history 50 60 70 80 90 100 110
```

## 5. 代码与阶段记录

- [pipeline.py](pipeline.py) 负责数据读取、滑动窗口、日期划分和简单基线。
- [sequence_training.py](sequence_training.py) 负责神经网络训练、早停和保存权重。模型结构见 [transformer_model.py](transformer_model.py) 与 [lstm_model.py](lstm_model.py)。
- [run_final.py](run_final.py) 负责验证比较、方案冻结、最终测试和缺失审计。
- Week 13 的[复现说明](docs/reproduction.md)、[验证结果](docs/stage4_results.md)和[误差分析](docs/stage5_error_analysis.md)记录阶段实验。阶段复现说明也提供单模型训练、预测和旧结果续跑的入口。
