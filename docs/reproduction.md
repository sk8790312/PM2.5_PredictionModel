# 路线 B 逐步理解与复现整个项目

这条路线适合想亲手查看数据、模型和误差分析的读者。前四步复现 Week 13 的阶段性验证，第五步生成 Week 18 最终测试结果。若只需要最终结果，可直接走[路线 A](../README.md#4-从头复现-week-18)。

先按 README [准备数据](../README.md#1-获取代码和数据)，再按[环境说明](../README.md#4-从头复现-week-18)安装依赖并运行 18 项检查。以下命令均从项目目录运行。重新运行时，请使用新输出目录，并让分析命令指向对应的实验结果。

## 1 数据处理与简单基线

```text
python pipeline.py --data "data/chengdu_20210701-20260701_sorted.xlsx" --output "results/walkthrough/baselines"
```

打开 `summary.json`、`missing_dates.csv` 和 `samples.csv`，核对训练、验证、测试的有效窗口数为 1,261、265、256，并观察两个简单基线的验证指标。

## 2 单模型训练与预测

如需分别查看两种神经网络的训练曲线，可使用独立的输出目录。

```text
python train_transformer.py --data "data/chengdu_20210701-20260701_sorted.xlsx" --output "results/transformer/seed42_rerun"
python train_lstm.py --data "data/chengdu_20210701-20260701_sorted.xlsx" --output "results/lstm/seed42_rerun"
python predict_transformer.py --checkpoint "results/transformer/seed42_rerun/best_model.pt" --history 50 60 70 80 90 100 110
python predict_lstm.py --checkpoint "results/lstm/seed42_rerun/best_model.pt" --history 50 60 70 80 90 100 110
```

上面的 LSTM 命令复现其首轮默认配置（学习率 0.001）。要单独训练 Week 13 调参选中的配置，增加 `--lr 0.0003` 并指定新目录。示例数值用于演示格式，实际预测输入须来自连续七天，按日期从早到晚排列。每个训练目录保存权重、指标、训练历史、逐日预测和曲线。

## 3 配置搜索与多种子验证

```text
python run_stage4.py --data "data/chengdu_20210701-20260701_sorted.xlsx" --output "results/walkthrough/stage4"
```

查看 `search_results.csv`、`selection.json` 和 `model_comparison.csv`。这是 Week 13 的三种子验证，Transformer 和 LSTM 的平均验证 RMSE 约为 24.31 和 24.74。

## 4 验证误差分析

```text
python analyze_validation.py --data "data/chengdu_20210701-20260701_sorted.xlsx" --experiments "results/walkthrough/stage4" --baselines "results/walkthrough/baselines" --output "results/walkthrough/stage5"
```

查看 `largest_error_case.png` 和 `change_error_comparison.png`，对照整体指标与突增日误差。如果改了前两项输出目录，请同步调整此处的 `--experiments` 和 `--baselines`。

## 5 生成 Week 18 最终结果

前四步的输出用于理解阶段实验。下面的验证入口会自行训练五种子候选方案。测试命令从同一个目录读取冻结方案和权重。

```text
python run_final.py validate --data "data/chengdu_20210701-20260701_sorted.xlsx" --output "results/walkthrough/week18"
python run_final.py test --data "data/chengdu_20210701-20260701_sorted.xlsx" --output "results/walkthrough/week18"
```

打开 `results/walkthrough/week18/test/metrics.csv`。使用项目原数据时，测试有 256 个有效日期，Transformer 的平均 RMSE 约为 23.98。系统和数学库版本可能带来数值差异。

## 续跑 Week 13 实验

续跑 `run_stage4.py` 时，使用原命令和原输出目录，并追加 `--resume`。代码和数据须与生成该目录时的版本一致。若中断的训练留下非空目录且结果不完整，使用新的输出目录从头运行。完整历史说明可查阅[重排前的 README](https://github.com/sk8790312/PM2.5_PredictionModel/blob/bd25c3f9360a30d633ff48a0a75292d70fcf08ed/README.md)。

## 文件职责

| 文件 | 职责 |
|---|---|
| pipeline.py | 日期检查、连续窗口、时间划分、简单 baseline |
| transformer_model.py / lstm_model.py | 模型结构及保存权重的加载 |
| sequence_training.py | 两种神经网络共用的数据准备、训练及验证协议 |
| train_transformer.py / train_lstm.py | 单配置训练入口 |
| predict_transformer.py / predict_lstm.py | 从连续七天 AQI 预测次日 |
| run_stage4.py | 固定候选调参、三种子复核及指标汇总 |
| analyze_validation.py | 验证误差分组、案例及训练曲线分析 |
| tests/ | 当前共 18 项检查 |

## 提交范围

公开仓库包含代码、依赖说明、测试、数据下载说明和阶段文档。原始 Excel、日历或逐日预测 CSV、模型权重、结果图片、运行缓存以及本地代码压缩包不提交到公开仓库。结果均可通过上述入口在本地重新生成。

本地的 reports/PM25_Week13_Code.zip 是用于备份或向组员交付的代码与文档包，其中不包含原始数据、权重、results 或 Python 缓存。它不能替代课程要求的代码仓库链接。提交前应确认 GitHub main 中包含本阶段新实现。
