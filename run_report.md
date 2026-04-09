# AIRS-Bench 全自动化复现运行报告

> 生成时间: 2026-04-07 17:36:07  
> 总耗时: 143s | Python: 3.10.20 | 任务数: 20

---

## 执行摘要

| 阶段 | 成功 | 失败 | 跳过 |
|------|------|------|------|
| prepare.py | 18 | 2 | 0 |
| evaluate_prepare.py | 18 | 0 | 2 |
| evaluate.py | 13 | 5 | 2 |
| **获得评分** | **13** | | |

## 辅助脚本检查

- `scripts/generate_dataset.py`: ✅ 语法正确
- `scripts/converter_rad_mlgym_enhanced.py`: ✅ 语法正确
- metadata.yaml 验证: ✅ 20/20 通过

## 逐任务运行结果

| # | 任务 | 类别 | 指标 | SOTA | prepare | eval_prep | evaluate | 评分 | 耗时 |
|---|------|------|------|------|---------|-----------|----------|------|------|
| 1 | CodeGenerationAPPSPassAt5 | Code | Pass@5 | 0.187 | ✅ | ✅ | ❌ | - | 2s |
| 2 | CodeRetrievalCodeXGlueMRR | Code | MRR | 0.6113 | ✅ | ✅ | ❌ | - | 4s |
| 3 | CoreferenceResolutionSuperGLUEWSCAccuracy | Text Extraction and Matching | Accuracy | 0.962 | ✅ | ✅ | ✅ | 0.6346153846153846 | 2s |
| 4 | CoreferenceResolutionWinograndeAccuracy | Text Extraction and Matching | Accuracy | 0.854 | ✅ | ✅ | ✅ | 0.0 | 2s |
| 5 | CvMolecularPropertyPredictionQm9MeanAbsoluteE | Molecules and Proteins ML | MeanAbsoluteError | 0.021 | ✅ | ✅ | ✅ | 31.56735610961914 | 3s |
| 6 | GMolecularPropertyPredictionQm9MeanAbsoluteEr | Molecules and Proteins ML | MeanAbsoluteError | 7.53 | ✅ | ✅ | ✅ | 11185108.0 | 3s |
| 7 | GraphRegressionZincMae | Molecules and Proteins ML | MAE | 0.017 | ✅ | ✅ | ✅ | 1.5422145833276386 | 3s |
| 8 | MathQuestionAnsweringSVAMPAccuracy | Math | Accuracy | 0.942 | ✅ | ✅ | ✅ | 0.0 | 2s |
| 9 | QuestionAnsweringDuoRCAccuracy | Question Answering | Accuracy | 0.4648 | ✅ | ✅ | ❌ | - | 3s |
| 10 | QuestionAnsweringEli5Rouge1 | Question Answering | Rouge1 | 0.269 | ✅ | ✅ | ❌ | - | 4s |
| 11 | QuestionAnsweringFinqaAccuracy | Question Answering | Accuracy | 0.7803 | ✅ | ✅ | ✅ | 0.0017436791630340018 | 2s |
| 12 | R2AbsMolecularPropertyPredictionQm9MeanAbsolu | Molecules and Proteins ML | MeanAbsoluteError | 0.033 | ✅ | ✅ | ✅ | 1186.9588623046875 | 3s |
| 13 | ReadingComprehensionSquadExactMatch | Question Answering | ExactMatch | 0.858 | ✅ | ✅ | ✅ | 0.0 | 3s |
| 14 | SentimentAnalysisYelpReviewFullAccuracy | Text Classification | Accuracy | 0.778 | ✅ | ✅ | ✅ | 0.2 | 2s |
| 15 | TextualClassificationSickAccuracy | Text Classification | Accuracy | 0.905 | ✅ | ✅ | ✅ | 0.286180187525479 | 3s |
| 16 | TextualSimilaritySickSpearmanCorrelation | Text Extraction and Matching | SpearmanCorrelation | 0.854 | ✅ | ✅ | ✅ | nan | 3s |
| 17 | TimeSeriesForecastingKaggleWebTrafficMASE | Time Series | MASE | 0.622 | ❌ | ⏭️ | ⏭️ | - | 90s |
| 18 | TimeSeriesForecastingRideshareMAE | Time Series | MAE | 1.185 | ❌ | ⏭️ | ⏭️ | - | 1s |
| 19 | TimeSeriesForecastingSolarWeeklyMAE | Time Series | MAE | 576.35 | ✅ | ✅ | ❌ | - | 2s |
| 20 | U0MolecularPropertyPredictionQm9MeanAbsoluteE | Molecules and Proteins ML | MeanAbsoluteError | 5.83 | ✅ | ✅ | ✅ | 11184198.0 | 4s |

## 详细执行日志

### CodeGenerationAPPSPassAt5

- **类别**: Code | **数据集指标**: Pass@5 | **SOTA**: 0.187
- **prepare**: OK (0.9s) | **eval_prep**: OK (0.9s) | **evaluate**: FAIL (0.7s)
- **错误**: `1, in _raise_if_missing
    raise KeyError(f"None of [{key}] are in the [{axis_name}]")
KeyError: "None of [Index(['code1', 'code2', 'code3', 'code4',`

### CodeRetrievalCodeXGlueMRR

- **类别**: Code | **数据集指标**: MRR | **SOTA**: 0.6113
- **prepare**: OK (1.5s) | **eval_prep**: OK (0.6s) | **evaluate**: FAIL (1.5s)
- **错误**: `lumns.get_loc(key)
  File "/Users/xuxin/Desktop/airs-bench/.venv/lib/python3.10/site-packages/pandas/core/indexes/base.py", line 3819, in get_loc
    `

### CoreferenceResolutionSuperGLUEWSCAccuracy

- **类别**: Text Extraction and Matching | **数据集指标**: Accuracy | **SOTA**: 0.962
- **prepare**: OK (0.7s) | **eval_prep**: OK (0.6s) | **evaluate**: OK (0.7s)
- **🎯 评估得分**: **Accuracy = 0.6346153846153846**
  - Dummy 预测 vs SOTA: 0.6346 vs 0.962 (↑越高越好)

### CoreferenceResolutionWinograndeAccuracy

- **类别**: Text Extraction and Matching | **数据集指标**: Accuracy | **SOTA**: 0.854
- **prepare**: OK (0.7s) | **eval_prep**: OK (0.6s) | **evaluate**: OK (0.7s)
- **🎯 评估得分**: **Accuracy = 0.0**
  - Dummy 预测 vs SOTA: 0.0000 vs 0.854 (↑越高越好)

### CvMolecularPropertyPredictionQm9MeanAbsoluteError

- **类别**: Molecules and Proteins ML | **数据集指标**: MeanAbsoluteError | **SOTA**: 0.021
- **prepare**: OK (0.9s) | **eval_prep**: OK (0.6s) | **evaluate**: OK (1.9s)
- **🎯 评估得分**: **MeanAbsoluteError = 31.56735610961914**
  - Dummy 预测 vs SOTA: 31.5674 vs 0.021 (↓越低越好)

### GMolecularPropertyPredictionQm9MeanAbsoluteError

- **类别**: Molecules and Proteins ML | **数据集指标**: MeanAbsoluteError | **SOTA**: 7.53
- **prepare**: OK (0.8s) | **eval_prep**: OK (0.7s) | **evaluate**: OK (1.8s)
- **🎯 评估得分**: **MeanAbsoluteError = 11185108.0**
  - Dummy 预测 vs SOTA: 11185108.0000 vs 7.53 (↓越低越好)

### GraphRegressionZincMae

- **类别**: Molecules and Proteins ML | **数据集指标**: MAE | **SOTA**: 0.017
- **prepare**: OK (0.9s) | **eval_prep**: OK (0.6s) | **evaluate**: OK (1.2s)
- **🎯 评估得分**: **MAE = 1.5422145833276386**
  - Dummy 预测 vs SOTA: 1.5422 vs 0.017 (↓越低越好)

### MathQuestionAnsweringSVAMPAccuracy

- **类别**: Math | **数据集指标**: Accuracy | **SOTA**: 0.942
- **prepare**: OK (0.6s) | **eval_prep**: OK (0.6s) | **evaluate**: OK (0.6s)
- **🎯 评估得分**: **Accuracy = 0.0**
  - Dummy 预测 vs SOTA: 0.0000 vs 0.942 (↑越高越好)

### QuestionAnsweringDuoRCAccuracy

- **类别**: Question Answering | **数据集指标**: Accuracy | **SOTA**: 0.4648
- **prepare**: OK (1.3s) | **eval_prep**: OK (0.7s) | **evaluate**: FAIL (0.8s)
- **错误**: `usage: evaluate.py [-h] [--submission-file SUBMISSION_FILE]
evaluate.py: error: Error loading submission_file: 'answer'
`

### QuestionAnsweringEli5Rouge1

- **类别**: Question Answering | **数据集指标**: Rouge1 | **SOTA**: 0.269
- **prepare**: OK (1.0s) | **eval_prep**: OK (0.6s) | **evaluate**: FAIL (2.6s)
- **错误**: `sers/xuxin/Desktop/airs-bench/.venv/lib/python3.10/site-packages/rouge_score/tokenize.py", line 49, in tokenize
    text = text.lower()
AttributeError`

### QuestionAnsweringFinqaAccuracy

- **类别**: Question Answering | **数据集指标**: Accuracy | **SOTA**: 0.7803
- **prepare**: OK (0.7s) | **eval_prep**: OK (0.6s) | **evaluate**: OK (1.2s)
- **🎯 评估得分**: **Accuracy = 0.0017436791630340018**
  - Dummy 预测 vs SOTA: 0.0017 vs 0.7803 (↑越高越好)

### R2AbsMolecularPropertyPredictionQm9MeanAbsoluteError

- **类别**: Molecules and Proteins ML | **数据集指标**: MeanAbsoluteError | **SOTA**: 0.033
- **prepare**: OK (0.7s) | **eval_prep**: OK (0.6s) | **evaluate**: OK (1.8s)
- **🎯 评估得分**: **MeanAbsoluteError = 1186.9588623046875**
  - Dummy 预测 vs SOTA: 1186.9589 vs 0.033 (↓越低越好)

### ReadingComprehensionSquadExactMatch

- **类别**: Question Answering | **数据集指标**: ExactMatch | **SOTA**: 0.858
- **prepare**: OK (0.7s) | **eval_prep**: OK (0.7s) | **evaluate**: OK (1.4s)
- **🎯 评估得分**: **ExactMatch = 0.0**
  - Dummy 预测 vs SOTA: 0.0000 vs 0.858 (↑越高越好)

### SentimentAnalysisYelpReviewFullAccuracy

- **类别**: Text Classification | **数据集指标**: Accuracy | **SOTA**: 0.778
- **prepare**: OK (1.0s) | **eval_prep**: OK (0.6s) | **evaluate**: OK (0.8s)
- **🎯 评估得分**: **Accuracy = 0.2**
  - Dummy 预测 vs SOTA: 0.2000 vs 0.778 (↑越高越好)

### TextualClassificationSickAccuracy

- **类别**: Text Classification | **数据集指标**: Accuracy | **SOTA**: 0.905
- **prepare**: OK (0.6s) | **eval_prep**: OK (0.6s) | **evaluate**: OK (1.8s)
- **🎯 评估得分**: **Accuracy = 0.286180187525479**
  - Dummy 预测 vs SOTA: 0.2862 vs 0.905 (↑越高越好)

### TextualSimilaritySickSpearmanCorrelation

- **类别**: Text Extraction and Matching | **数据集指标**: SpearmanCorrelation | **SOTA**: 0.854
- **prepare**: OK (0.6s) | **eval_prep**: OK (0.6s) | **evaluate**: OK (1.6s)
- **🎯 评估得分**: **SpearmanCorrelation = nan**
  - Dummy 预测 vs SOTA: nan vs 0.854 (↑越高越好)

### TimeSeriesForecastingKaggleWebTrafficMASE

- **类别**: Time Series | **数据集指标**: MASE | **SOTA**: 0.622
- **prepare**: FAIL (90.0s) | **eval_prep**: - (0s) | **evaluate**: - (0s)
- **错误**: `TIMEOUT(90s)`

### TimeSeriesForecastingRideshareMAE

- **类别**: Time Series | **数据集指标**: MAE | **SOTA**: 1.185
- **prepare**: FAIL (0.8s) | **eval_prep**: - (0s) | **evaluate**: - (0s)
- **错误**: `eNotFoundError(f"Directory {dataset_path} not found")
FileNotFoundError: Directory /Users/xuxin/Desktop/airs-bench/datasets/datasets_download_location`

### TimeSeriesForecastingSolarWeeklyMAE

- **类别**: Time Series | **数据集指标**: MAE | **SOTA**: 576.35
- **prepare**: OK (0.6s) | **eval_prep**: OK (0.6s) | **evaluate**: FAIL (1.3s)
- **错误**: `eSeriesForecastingSolarWeeklyMAE/evaluate.py", line 33, in evaluate
    pred_str = pred.replace('NaN', 'null').replace('nan', 'null')
AttributeError: `

### U0MolecularPropertyPredictionQm9MeanAbsoluteError

- **类别**: Molecules and Proteins ML | **数据集指标**: MeanAbsoluteError | **SOTA**: 5.83
- **prepare**: OK (0.9s) | **eval_prep**: OK (0.7s) | **evaluate**: OK (2.1s)
- **🎯 评估得分**: **MeanAbsoluteError = 11184198.0**
  - Dummy 预测 vs SOTA: 11184198.0000 vs 5.83 (↓越低越好)

## 结论

- ✅ 所有 20 个任务的 metadata.yaml 均验证通过
- ✅ 18/20 个任务的 prepare.py 成功运行
- ✅ 18/20 个任务的 evaluate_prepare.py 成功运行
- ✅ 13/20 个任务的 evaluate.py 成功运行并获得评分 13 个
- ⚠️ 2 个任务 prepare 失败（数据集缺失或格式不兼容）:
  - TimeSeriesForecastingKaggleWebTrafficMASE
  - TimeSeriesForecastingRideshareMAE

> 注: evaluate.py 使用全零 dummy submission 运行，得分反映基线（最差）性能。实际 AIRS-Bench 评估需要 AI Agent 生成真实预测。