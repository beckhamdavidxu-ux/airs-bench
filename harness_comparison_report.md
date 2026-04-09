# AIRS-Bench Harness Comparison Report

> **Generated**: 2026-04-09 18:45:15
> **Model**: Qwen3.5-35B-A3B
> **Harnesses**: Greedy / ReAct / One-Shot
> **Tasks**: 20 datasets

---

## 1. Executive Summary

| Metric | One-Shot | Greedy | ReAct |
|--------|----------|--------|-------|
| Tasks Succeeded | 5 | 11 | 4 |
| Total LLM Calls | 20 | 60 | 100 |
| Total Time (s) | 1650 | 3209 | 4877 |
| Avg Score (common 1 tasks) | 0.0000 | 0.0045 | 0.0003 |
| Avg LLM Calls/Task | 1.0 | 3.0 | 5.0 |
| Avg Time/Task (s) | 51.7 | 69.8 | 141.3 |

## 2. Harness Design: Connections & Differences

### 2.1 Architecture Overview

```
┌─────────────────────────────────────────────────────────────────┐
│                    AIRS-Bench Agent Framework                    │
├─────────────────────────────────────────────────────────────────┤
│  Common Pipeline:                                               │
│    1. Task.prepare()  → Load & split data                       │
│    2. Task.evaluate_prepare() → Setup evaluation env            │
│    3. [HARNESS] → Generate submission.csv via LLM               │
│    4. Task.evaluate() → Score submission                        │
├─────────────────────────────────────────────────────────────────┤
│  Harness Variants (Step 3):                                     │
│                                                                 │
│  ┌─────────┐   ┌──────────┐   ┌──────────────────────┐         │
│  │One-Shot │   │ Greedy   │   │ ReAct                │         │
│  │         │   │          │   │                      │         │
│  │ 1 prompt│   │ 3 prompts│   │ Multi-turn dialogue  │         │
│  │ 1 exec  │   │ 3 execs  │   │ THINK→CODE→SUBMIT   │         │
│  │ 1 result│   │ best of 3│   │ up to 5 iterations  │         │
│  └─────────┘   └──────────┘   └──────────────────────┘         │
└─────────────────────────────────────────────────────────────────┘
```

### 2.2 Connections (Shared Design)

All three harnesses share the following common elements:

1. **Same LLM Backend**: All use Qwen3.5-35B-A3B via Venus API (curl-based)
2. **Same Data Pipeline**: `prepare.py` → `evaluate_prepare.py` → `evaluate.py`
3. **Same Prompt Context**: Task description, train data samples (3 rows), test set size
4. **Same Output Format**: Generate Python code → Execute → Produce `submission.csv`
5. **Same Evaluation**: Identical scoring via task-specific `evaluate.py`
6. **Same Constraints**: No GPU, no large pretrained models, Python 3.10+ compatible

### 2.3 Differences

| Dimension | One-Shot | Greedy | ReAct |
|-----------|----------|--------|-------|
| **Strategy** | Single attempt | Multiple attempts, pick best | Iterative reasoning + acting |
| **LLM Calls** | 1 | 3 (one per approach) | 1-5+ (multi-turn dialogue) |
| **Temperature** | 0.3 (deterministic) | 0.5 (more diverse) | 0.3 (focused) |
| **Approach Selection** | LLM decides freely | Pre-defined: baseline/TF-IDF/RF | LLM decides via reasoning |
| **Error Recovery** | None | Implicit (other drafts) | Explicit (see error, retry) |
| **Data Exploration** | None | None | Yes (CODE action) |
| **Self-Evaluation** | No | Yes (scores each draft) | Yes (sees eval results) |
| **Cost (tokens)** | Lowest | Medium | Highest |
| **Latency** | Fastest | Medium | Slowest |
| **Robustness** | Low (single shot) | Medium (diversity) | High (adaptive) |

### 2.4 Detailed Mechanism Analysis

#### One-Shot (单次尝试)
- **Prompt**: Single comprehensive prompt with task description + data samples
- **Flow**: `Prompt → LLM → Code → Execute → Submit`
- **Strength**: Fast, low cost, good for simple/well-defined tasks
- **Weakness**: No error recovery; if code fails or approach is wrong, no second chance

#### Greedy (贪心搜索)
- **Prompt**: 3 separate prompts, each specifying a different ML approach:
  1. Statistical baseline (most frequent class, mean value)
  2. TF-IDF + Logistic/Ridge Regression
  3. Feature engineering + Random Forest/XGBoost
- **Flow**: `3×(Prompt → LLM → Code → Execute → Evaluate) → Pick Best`
- **Strength**: Explores diverse approaches; robust against single-approach failure
- **Weakness**: Higher cost; approaches are pre-defined (not adaptive)

#### ReAct (推理-行动循环)
- **Prompt**: System message defines THINK/CODE/SUBMIT actions
- **Flow**: `System → (THINK → CODE → observe → ... → SUBMIT) × up to 5 steps`
- **Strength**: Can explore data first, adapt strategy based on observations
- **Weakness**: Highest cost; may waste steps on exploration; depends on LLM reasoning quality

## 3. Per-Task Results Comparison

| # | Task | Metric | SOTA | One-Shot Score | Greedy Score | ReAct Score | Best Harness |
|---|------|--------|------|---------------|-------------|------------|-------------|
| 1 | CodeGenerationAPPSPassAt5 | Pass@5 | 0.187 | ❌ FAIL | ❌ FAIL | ❌ FAIL | N/A |
| 2 | CodeRetrievalCodeXGlueMRR | MRR | 0.6113 | ❌ FAIL | ❌ FAIL | ❌ FAIL | N/A |
| 3 | CoreferenceResolutionSuperGLUEWSCAccurac | Accuracy | 0.962 | 0.6346 🏆 | 0.6346 | ❌ FAIL | ONESHOT |
| 4 | CoreferenceResolutionWinograndeAccuracy | Accuracy | 0.854 | 0.5296 🏆 | 0.5272 | ❌ FAIL | ONESHOT |
| 5 | CvMolecularPropertyPredictionQm9MeanAbso | MeanAbsoluteError | 0.021 | ❌ FAIL | ❌ FAIL | ❌ FAIL | N/A |
| 6 | GMolecularPropertyPredictionQm9MeanAbsol | MeanAbsoluteError | 7.53 | ❌ FAIL | ❌ FAIL | ❌ FAIL | N/A |
| 7 | GraphRegressionZincMae | MAE | 0.017 | ❌ FAIL | 1.5422 | 1.5422 🏆 | REACT |
| 8 | MathQuestionAnsweringSVAMPAccuracy | Accuracy | 0.942 | ❌ FAIL | 0.0867 🏆 | ❌ FAIL | GREEDY |
| 9 | QuestionAnsweringDuoRCAccuracy | Accuracy | 0.4648 | ❌ FAIL | ❌ FAIL | ❌ FAIL | N/A |
| 10 | QuestionAnsweringEli5Rouge1 | Rouge1 | 0.269 | ❌ FAIL | 0.1607 | 0.1628 🏆 | REACT |
| 11 | QuestionAnsweringFinqaAccuracy | Accuracy | 0.7803 | ❌ FAIL | 0.0122 🏆 | ❌ FAIL | GREEDY |
| 12 | R2AbsMolecularPropertyPredictionQm9MeanA | MeanAbsoluteError | 0.033 | ❌ FAIL | ❌ FAIL | ❌ FAIL | N/A |
| 13 | ReadingComprehensionSquadExactMatch | ExactMatch | 0.858 | 0.0000 | 0.0045 🏆 | 0.0003 | GREEDY |
| 14 | SentimentAnalysisYelpReviewFullAccuracy | Accuracy | 0.778 | 0.5934 🏆 | 0.4808 | ❌ FAIL | ONESHOT |
| 15 | TextualClassificationSickAccuracy | Accuracy | 0.905 | ❌ FAIL | 0.5903 🏆 | 0.2862 | GREEDY |
| 16 | TextualSimilaritySickSpearmanCorrelation | SpearmanCorrelation | 0.854 | 0.4152 | 0.6708 🏆 | ❌ FAIL | GREEDY |
| 17 | TimeSeriesForecastingKaggleWebTrafficMAS | MASE | 0.622 | ❌ FAIL | ❌ FAIL | ❌ FAIL | N/A |
| 18 | TimeSeriesForecastingRideshareMAE | MAE | 1.185 | ❌ FAIL | ❌ FAIL | ❌ FAIL | N/A |
| 19 | TimeSeriesForecastingSolarWeeklyMAE | MAE | 576.35 | ❌ FAIL | 875.2258 🏆 | ❌ FAIL | GREEDY |
| 20 | U0MolecularPropertyPredictionQm9MeanAbso | MeanAbsoluteError | 5.83 | ❌ FAIL | ❌ FAIL | ❌ FAIL | N/A |

## 4. LLM Usage & Efficiency

| # | Task | One-Shot Calls | Greedy Calls | ReAct Calls | One-Shot Time | Greedy Time | ReAct Time |
|---|------|---------------|-------------|------------|--------------|------------|------------|
| 1 | CodeGenerationAPPSPassAt5 | 1 | 3 | 5 | 0s | 0s | 114.0s |
| 2 | CodeRetrievalCodeXGlueMRR | 1 | 3 | 5 | 0s | 0s | 0s |
| 3 | CoreferenceResolutionSuperGLUEWSCAc | 1 | 3 | 5 | 10.5s | 32.4s | 0s |
| 4 | CoreferenceResolutionWinograndeAccu | 1 | 3 | 5 | 44.0s | 57.6s | 0s |
| 5 | CvMolecularPropertyPredictionQm9Mea | 1 | 3 | 5 | 52.2s | 0s | 0s |
| 6 | GMolecularPropertyPredictionQm9Mean | 1 | 3 | 5 | 69.7s | 0s | 0s |
| 7 | GraphRegressionZincMae | 1 | 3 | 5 | 0s | 458.7s | 140.5s |
| 8 | MathQuestionAnsweringSVAMPAccuracy | 1 | 3 | 5 | 0s | 28.7s | 0s |
| 9 | QuestionAnsweringDuoRCAccuracy | 1 | 3 | 5 | 0s | 0s | 196.1s |
| 10 | QuestionAnsweringEli5Rouge1 | 1 | 3 | 5 | 0s | 191.4s | 422.5s |
| 11 | QuestionAnsweringFinqaAccuracy | 1 | 3 | 5 | 0s | 87.7s | 0s |
| 12 | R2AbsMolecularPropertyPredictionQm9 | 1 | 3 | 5 | 0s | 0s | 155.3s |
| 13 | ReadingComprehensionSquadExactMatch | 1 | 3 | 5 | 36.0s | 78.8s | 239.1s |
| 14 | SentimentAnalysisYelpReviewFullAccu | 1 | 3 | 5 | 259.6s | 334.8s | 0s |
| 15 | TextualClassificationSickAccuracy | 1 | 3 | 5 | 0s | 39.2s | 426.0s |
| 16 | TextualSimilaritySickSpearmanCorrel | 1 | 3 | 5 | 19.8s | 29.8s | 0s |
| 17 | TimeSeriesForecastingKaggleWebTraff | 1 | 3 | 5 | 409.3s | 0s | 851.6s |
| 18 | TimeSeriesForecastingRideshareMAE | 1 | 3 | 5 | 56.9s | 0s | 96.2s |
| 19 | TimeSeriesForecastingSolarWeeklyMAE | 1 | 3 | 5 | 0s | 56.9s | 64.6s |
| 20 | U0MolecularPropertyPredictionQm9Mea | 1 | 3 | 5 | 76.4s | 0s | 119.4s |

## 5. Win/Loss/Tie Analysis

Out of 8 comparable tasks (where ≥2 harnesses produced scores):

| Harness | Wins | Win Rate |
|---------|------|----------|
| ONESHOT | 2 | 25.0% |
| GREEDY | 3 | 37.5% |
| REACT | 2 | 25.0% |
| TIE | 1 | 12.5% |

## 6. Error Analysis

### ONESHOT Failures (15/20)

- **CodeGenerationAPPSPassAt5**: `No submission generated`
- **CodeRetrievalCodeXGlueMRR**: `No submission generated`
- **CvMolecularPropertyPredictionQm9MeanAbsoluteError**: `Evaluation failed`
- **GMolecularPropertyPredictionQm9MeanAbsoluteError**: `Evaluation failed`
- **GraphRegressionZincMae**: `No submission generated`
- **MathQuestionAnsweringSVAMPAccuracy**: `No submission generated`
- **QuestionAnsweringDuoRCAccuracy**: `No submission generated`
- **QuestionAnsweringEli5Rouge1**: `No submission generated`
- **QuestionAnsweringFinqaAccuracy**: `No submission generated`
- **R2AbsMolecularPropertyPredictionQm9MeanAbsoluteError**: `No submission generated`
- **TextualClassificationSickAccuracy**: `No submission generated`
- **TimeSeriesForecastingKaggleWebTrafficMASE**: `Evaluation failed`
- **TimeSeriesForecastingRideshareMAE**: `Evaluation failed`
- **TimeSeriesForecastingSolarWeeklyMAE**: `No submission generated`
- **U0MolecularPropertyPredictionQm9MeanAbsoluteError**: `Evaluation failed`

### GREEDY Failures (9/20)

- **CodeGenerationAPPSPassAt5**: `No submission generated`
- **CodeRetrievalCodeXGlueMRR**: `No submission generated`
- **CvMolecularPropertyPredictionQm9MeanAbsoluteError**: `No submission generated`
- **GMolecularPropertyPredictionQm9MeanAbsoluteError**: `No submission generated`
- **QuestionAnsweringDuoRCAccuracy**: `No submission generated`
- **R2AbsMolecularPropertyPredictionQm9MeanAbsoluteError**: `No submission generated`
- **TimeSeriesForecastingKaggleWebTrafficMASE**: `No submission generated`
- **TimeSeriesForecastingRideshareMAE**: `No submission generated`
- **U0MolecularPropertyPredictionQm9MeanAbsoluteError**: `No submission generated`

### REACT Failures (16/20)

- **CodeGenerationAPPSPassAt5**: `Evaluation failed`
- **CodeRetrievalCodeXGlueMRR**: `No submission generated`
- **CoreferenceResolutionSuperGLUEWSCAccuracy**: `No submission generated`
- **CoreferenceResolutionWinograndeAccuracy**: `No submission generated`
- **CvMolecularPropertyPredictionQm9MeanAbsoluteError**: `No submission generated`
- **GMolecularPropertyPredictionQm9MeanAbsoluteError**: `No submission generated`
- **MathQuestionAnsweringSVAMPAccuracy**: `No submission generated`
- **QuestionAnsweringDuoRCAccuracy**: `Evaluation failed`
- **QuestionAnsweringFinqaAccuracy**: `No submission generated`
- **R2AbsMolecularPropertyPredictionQm9MeanAbsoluteError**: `Evaluation failed`
- **SentimentAnalysisYelpReviewFullAccuracy**: `No submission generated`
- **TextualSimilaritySickSpearmanCorrelation**: `No submission generated`
- **TimeSeriesForecastingKaggleWebTrafficMASE**: `Evaluation failed`
- **TimeSeriesForecastingRideshareMAE**: `Evaluation failed`
- **TimeSeriesForecastingSolarWeeklyMAE**: `Evaluation failed`
- **U0MolecularPropertyPredictionQm9MeanAbsoluteError**: `Evaluation failed`

## 7. Conclusions & Recommendations

### Key Findings

1. **Highest Success Rate**: **GREEDY** (11/20 tasks)
2. **Fastest**: **ONESHOT** (1650s total)
3. **Most Economical**: **ONESHOT** (20 LLM calls)
4. **Most Wins (best score)**: **GREEDY** (3 wins)

### Recommendations

- **For quick prototyping**: Use **One-Shot** — fastest, cheapest, often sufficient
- **For best performance**: Use **Greedy** — explores multiple approaches systematically
- **For complex/novel tasks**: Use **ReAct** — adaptive reasoning, but higher cost
- **Hybrid strategy**: Start with One-Shot; if score is poor, escalate to Greedy or ReAct

---

*Report generated at 2026-04-09 18:45:15 by AIRS-Bench Harness Comparison Framework*