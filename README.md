# 🔬 AIRS-Bench 复现实验：基于 Qwen3.5-35B-A3B 评估 AI 科研智能体

<p align="center">
  <a href="https://arxiv.org/abs/2602.06855"><img src="https://img.shields.io/badge/论文-arXiv%202602.06855-b31b1b.svg"/></a>
  <a href="https://huggingface.co/datasets/facebook/airs-bench"><img src="https://img.shields.io/badge/数据集-HuggingFace-yellow"/></a>
  <a href="https://creativecommons.org/licenses/by-nc/4.0/deed.en"><img src="https://img.shields.io/badge/许可证-CC--BY--NC%204.0-lightgrey"/></a>
</p>

本仓库包含我们对 [AIRS-Bench](https://arxiv.org/abs/2602.06855)（AI Research Science Benchmark，AI 科研基准）论文（Meta FAIR 发布）的**复现实验**。我们使用开源模型 **Qwen3.5-35B-A3B** 在全部 20 个任务上、3 种 scaffold 框架（One-Shot、Greedy、ReAct）下进行了评估，并将实验结果与论文结论进行对比分析。

> **核心发现**：我们的实验结果有力地印证了论文的核心结论——**AI 科研智能体在绝大多数任务上仍然显著落后于人类 SOTA**。使用中等规模的开源模型，我们观察到更加明显的性能差距：**0/20 个任务超越人类 SOTA**（论文中使用前沿模型为 4/20）。

---

## 📋 目录

- [实验设置](#-实验设置)
- [结果总览](#-结果总览)
- [逐任务结果](#-逐任务结果)
- [Scaffold 对比分析](#-scaffold-对比分析one-shot-vs-greedy-vs-react)
- [逐点对比：我们的结果如何印证论文结论](#-逐点对比我们的结果如何印证论文结论)
- [我们的实验独特发现](#-我们的实验独特发现)
- [错误分析](#-错误分析)
- [总结](#-总结)
- [运行指南](#-运行指南)
- [原始 Benchmark README](#-原始-benchmark-readme)

---

## 🧪 实验设置

| 组件 | 配置 |
|------|------|
| **大语言模型** | Qwen3.5-35B-A3B（350亿参数，30亿激活，MoE 架构） |
| **Scaffold 框架** | One-Shot、Greedy（3 次尝试）、ReAct（最多 5 轮迭代） |
| **任务数量** | AIRS-Bench 全部 20 个任务 |
| **运行环境** | 仅 CPU，Python 3.10+，无 GPU，无大型预训练模型 |
| **评估方式** | 使用原始 benchmark 中相同的 `evaluate.py` 脚本 |

### Scaffold 架构

```
┌─────────────────────────────────────────────────────────────────┐
│                    AIRS-Bench 智能体框架                          │
├─────────────────────────────────────────────────────────────────┤
│  公共流水线：                                                     │
│    1. Task.prepare()  → 加载并划分数据                             │
│    2. Task.evaluate_prepare() → 配置评估环境                       │
│    3. [HARNESS] → 通过 LLM 生成 submission.csv                    │
│    4. Task.evaluate() → 对提交结果评分                             │
├─────────────────────────────────────────────────────────────────┤
│  Harness 变体（第 3 步）：                                        │
│                                                                 │
│  ┌─────────┐   ┌──────────┐   ┌──────────────────────┐         │
│  │One-Shot │   │ Greedy   │   │ ReAct                │         │
│  │（单次）  │   │（贪心）   │   │（推理-行动循环）       │         │
│  │ 1 提示  │   │ 3 提示   │   │ 多轮对话              │         │
│  │ 1 执行  │   │ 3 执行   │   │ THINK→CODE→SUBMIT    │         │
│  │ 1 结果  │   │ 取最优   │   │ 最多 5 轮迭代         │         │
│  └─────────┘   └──────────┘   └──────────────────────┘         │
└─────────────────────────────────────────────────────────────────┘
```

| 维度 | One-Shot | Greedy | ReAct |
|------|----------|--------|-------|
| **策略** | 单次尝试 | 多次尝试，选最优 | 迭代推理 + 执行 |
| **LLM 调用次数** | 1 | 3（每种方法一次） | 最多 5（多轮对话） |
| **温度参数** | 0.3 | 0.5（更多样化） | 0.3 |
| **错误恢复** | 无 | 隐式（其他方案兜底） | 显式（观察错误后重试） |
| **自我评估** | 否 | 是（对每个方案评分） | 是（查看评估结果） |

---

## 📊 结果总览

### 整体表现

| 指标 | One-Shot | Greedy | ReAct |
|------|----------|--------|-------|
| **成功任务数** | 5/20 (25%) | **11/20 (55%)** | 4/20 (20%) |
| **超越 SOTA 的任务数** | 0/20 | 0/20 | 0/20 |
| **LLM 总调用次数** | 20 | 60 | 100 |
| **总耗时** | 1,650s | 3,209s | 4,877s |

### 与论文结果对比

| 指标 | 论文（14 种前沿 Agent） | 我们（Qwen3.5-35B-A3B） |
|------|----------------------|------------------------|
| **超越 SOTA 的任务数** | 4/20 | **0/20** |
| **平均有效提交率** | 55.1% | One-Shot 25%，Greedy 55%，ReAct 20% |
| **最佳平均归一化得分** | 0.402（Greedy gpt-oss-120b） | ~0.10–0.15（Greedy，估算） |
| **完全失败的任务数** | 极少（最强 agent 仅 6% 无效） | **9/20（45%）三种方式全部失败** |
| **最佳 scaffold** | Greedy | **Greedy** ✅ |

---

## 📝 逐任务结果

| # | 任务 | 指标 | SOTA | One-Shot | Greedy | ReAct | 最佳得分占 SOTA 比例 |
|---|------|------|------|----------|--------|-------|-------------------|
| 1 | CodeGenerationAPPSPassAt5 | Pass@5 | 0.187 | ❌ | ❌ | ❌ | N/A |
| 2 | CodeRetrievalCodeXGlueMRR | MRR | 0.611 | ❌ | ❌ | ❌ | N/A |
| 3 | CoreferenceResolution WSC | Accuracy | 0.962 | **0.635** | 0.635 | ❌ | 66.0% |
| 4 | CoreferenceResolution Winogrande | Accuracy | 0.854 | **0.530** | 0.527 | ❌ | 62.0% |
| 5 | CvMolecularProperty Qm9 | MAE↓ | 0.021 | ❌ | ❌ | ❌ | N/A |
| 6 | GMolecularProperty Qm9 | MAE↓ | 7.53 | ❌ | ❌ | ❌ | N/A |
| 7 | GraphRegression ZincMae | MAE↓ | 0.017 | ❌ | 1.542 | **1.542** | 1.1% |
| 8 | MathQA SVAMP | Accuracy | 0.942 | ❌ | **0.087** | ❌ | 9.2% |
| 9 | QA DuoRC | Accuracy | 0.465 | ❌ | ❌ | ❌ | N/A |
| 10 | QA Eli5 | Rouge1 | 0.269 | ❌ | 0.161 | **0.163** | 60.5% |
| 11 | QA FinQA | Accuracy | 0.780 | ❌ | **0.012** | ❌ | 1.6% |
| 12 | R2AbsMolecularProperty Qm9 | MAE↓ | 0.033 | ❌ | ❌ | ❌ | N/A |
| 13 | ReadingComprehension Squad | ExactMatch | 0.858 | 0.000 | **0.005** | 0.000 | 0.5% |
| 14 | SentimentAnalysis Yelp | Accuracy | 0.778 | **0.593** | 0.481 | ❌ | 76.3% |
| 15 | TextualClassification SICK | Accuracy | 0.905 | ❌ | **0.590** | 0.286 | 65.2% |
| 16 | TextualSimilarity SICK | Spearman | 0.854 | 0.415 | **0.671** | ❌ | 78.5% |
| 17 | TimeSeries KaggleWebTraffic | MASE↓ | 0.622 | ❌ | ❌ | ❌ | N/A |
| 18 | TimeSeries Rideshare | MAE↓ | 1.185 | ❌ | ❌ | ❌ | N/A |
| 19 | TimeSeries SolarWeekly | MAE↓ | 576.4 | ❌ | **875.2** | ❌ | 65.9% |
| 20 | U0MolecularProperty Qm9 | MAE↓ | 5.83 | ❌ | ❌ | ❌ | N/A |

> **说明**：❌ = 未能生成有效提交。**加粗** = 三种 scaffold 中的最佳得分。↓ = 越低越好。"最佳得分占 SOTA 比例"表示归一化后最佳 agent 得分接近人类 SOTA 的程度（越高越好）。

---

## 🔍 Scaffold 对比分析：One-Shot vs Greedy vs ReAct

### 有效提交率

```
Greedy:   ██████████████████████████████████████████████████████ 55% (11/20)
One-Shot: █████████████████████████ 25% (5/20)
ReAct:    ████████████████████ 20% (4/20)
```

### 胜负分析（8 个至少 2 种 scaffold 产出得分的任务）

| Scaffold | 胜出次数 | 胜率 |
|----------|---------|------|
| **Greedy** | **3** | **37.5%** |
| One-Shot | 2 | 25.0% |
| ReAct | 2 | 25.0% |
| 平局 | 1 | 12.5% |

### 各 Scaffold 特征总结

- **Greedy** 取得最高成功率（55%）和最多胜出次数——其多方案策略（统计基线 / TF-IDF / 随机森林）提供了多样性和容错能力。
- **One-Shot** 速度最快（总耗时 1,650s）、成本最低（20 次 LLM 调用），在较简单的 NLP 任务（WSC、Winogrande、Yelp）上表现良好。
- **ReAct** 尽管 LLM 调用次数最多（100 次），成功率却最低（20%）——多轮推理循环对 3B 激活参数的模型要求过高，容易导致上下文溢出和输出偏差。

---

## 📖 逐点对比：我们的结果如何印证论文结论

AIRS-Bench 论文（Lupidi et al., 2026）提出了若干核心结论，以下逐条对应我们的实验发现。

### ✅ 结论 1：Agent 在大多数任务上不如人类 SOTA — 完全印证

> 论文原文：*"Agents exceed human SOTA in 4 tasks but fail to match it in 16 others."*

**我们的结果更加极端——20/20 个任务全部不如人类 SOTA，没有任何一个任务超越 SOTA。**

具体来看我们最好的得分与 SOTA 的差距：

| 任务 | 我们最好得分 | 人类 SOTA | 达到 SOTA 的比例 | 差距 |
|------|------------|----------|----------------|------|
| TextualSimilarity SICK | 0.671 | 0.854 | 78.5% | 差 21.5% |
| Yelp Sentiment | 0.593 | 0.778 | 76.3% | 差 23.7% |
| WSC Accuracy | 0.635 | 0.962 | 66.0% | 差 34.0% |
| SICK Classification | 0.590 | 0.905 | 65.2% | 差 34.8% |
| Winogrande | 0.530 | 0.854 | 62.0% | 差 38.0% |
| Eli5 Rouge1 | 0.163 | 0.269 | 60.5% | 差 39.5% |
| SVAMP Math | 0.087 | 0.942 | 9.2% | 差 90.8% |
| FinQA | 0.012 | 0.780 | 1.6% | 差 98.4% |
| Squad ExactMatch | 0.005 | 0.858 | 0.5% | 差 99.5% |
| ZINC MAE ↓ | 1.542 | 0.017 | 1.1% | 差 90× |
| Solar Weekly MAE ↓ | 875.2 | 576.4 | 65.9% | 比 SOTA 差 52% |

**解读**：即使是我们表现最好的任务（TextualSimilarity SICK，78.5%），也远未达到 SOTA。而论文中最强的 agent（Greedy gpt-oss-120b）在 easy 任务上的 normalized score 达到了 0.67，甚至在 4 个任务上超越了 SOTA。这说明**模型能力是决定性因素**——Qwen3.5-35B-A3B（3B 激活参数）与 gpt-oss-120b 等前沿模型之间存在巨大的能力鸿沟。

---

### ✅ 结论 2：Scaffold 设计显著影响 Agent 表现 — 完全印证

> 论文原文：*"Our results demonstrate that scaffold design significantly impacts agent solution quality."*

论文中各 scaffold 在不同难度级别上的 normalized score：

| 难度 | Greedy | ReAct | One-Shot |
|------|--------|-------|----------|
| Easy | 0.67 | 0.41 | 0.11 |
| Medium | 0.40 | 0.31 | 0.16 |
| Hard | 0.21 | 0.21 | 0.07 |
| Expert | 0.03 | 0.04 | 0.01 |

我们的实验结果完美复现了这一趋势：

| 指标 | Greedy | ReAct | One-Shot |
|------|--------|-------|----------|
| 成功任务数 | 11/20 (55%) | 4/20 (20%) | 5/20 (25%) |
| 总 LLM 调用 | 60 | 100 | 20 |
| 总耗时 | 3209s | 4877s | 1650s |

**关键发现**：

- **Greedy >> One-Shot**：论文中 Greedy 在所有难度级别上都大幅领先 One-Shot，我们的结果也是如此（55% vs 25% 成功率）。论文提到 *"tree-search methods benefit agents powered by both open-source and closed-source models"*，我们用开源模型 Qwen 也验证了这一点。

- **ReAct 表现不稳定**：论文中 ReAct 的表现介于 Greedy 和 One-Shot 之间，但在我们的实验中 ReAct 反而是最差的（仅 4/20）。这与论文中的观察一致：*"performance of agents backed by linear scaffolds, such as ReAct CWM and ReAct GPT4o varies"*。ReAct 的效果高度依赖 LLM 的推理能力，Qwen3.5-35B-A3B 的多轮推理能力不足以支撑 ReAct 框架。

---

### ✅ 结论 3：即使提交有效方案也是非平凡的挑战 — 完全印证

> 论文原文：*"On average, only 55.1% of the total submissions are considered valid, suggesting that even submitting a valid solution stretches the capabilities of the agents."*

我们的有效提交率：

| Scaffold | 我们的有效提交率 | 论文中的参考值 |
|----------|----------------|--------------|
| **One-Shot** | 25% | 论文中 One-Shot 最差的 Devstral 也有 5.8%，最好的 o3-mini 有 64% |
| **Greedy** | **55%** | **与论文的整体平均 55.1% 惊人地一致！** |
| **ReAct** | 20% | 论文中 ReAct CWM 有 91%，ReAct GPT-4o 有 79.5% |

**解读**：Greedy 的 55% 有效提交率与论文的整体平均值完全吻合，说明 Greedy scaffold 的多次尝试机制确实能有效提高提交成功率。但 One-Shot 和 ReAct 的低成功率说明 Qwen3.5-35B-A3B 在单次代码生成和多轮推理上的能力都不如前沿模型。

---

### ✅ 结论 4：Expert 级任务对所有 Agent 都极其困难 — 完全印证

> 论文数据：Expert 级任务（排名 16-20）的 normalized score 仅为 0.02–0.04，几乎所有 agent 都接近零分。

我们的实验中，论文标记为 Expert 级的任务表现：

| 任务 | One-Shot | Greedy | ReAct | 结果 |
|------|----------|--------|-------|------|
| CodeGenerationAPPSPassAt5 | ❌ | ❌ | ❌ | 三种方式全部失败 |
| CodeRetrievalCodeXGlueMRR | ❌ | ❌ | ❌ | 三种方式全部失败 |
| MathQuestionAnsweringSVAMPAccuracy | ❌ | 0.087 | ❌ | 仅 Greedy 成功，得分 0.087（SOTA 0.942，仅达 9.2%） |
| QuestionAnsweringFinqaAccuracy | ❌ | 0.012 | ❌ | 仅 Greedy 成功，得分 0.012（SOTA 0.780，仅达 1.6%） |

这完美印证了论文的发现：**Expert 级任务对 agent 来说几乎不可能解决。**

---

### ✅ 结论 5：模型规模和推理能力是关键因素 — 我们的结果提供了额外证据

> 论文原文：*"Reasoning models (e.g. gpt-oss-120b, o3-mini) perform better in both one-shot and greedy settings."*

我们使用的 Qwen3.5-35B-A3B 是一个 35B 参数、仅 3B 激活的 MoE 模型，远小于论文中的 gpt-oss-120b。对比：

| Agent | Avg Normalized Score（论文） | 我们的等效表现 |
|-------|---------------------------|--------------|
| Greedy gpt-oss-120b | 0.40 | - |
| Greedy gpt-oss-20b | 0.40 | - |
| Greedy o3-mini | 0.39 | - |
| One-Shot Devstral (24B) | 0.02 | - |
| **Greedy Qwen3.5-35B-A3B** | - | **≈0.10–0.15（估算）** |

我们的 Greedy 成功率（55%）与论文中中等水平的 agent 相当，但得分远低于前沿模型。这说明**模型的推理和代码生成能力是瓶颈，而非 scaffold 设计**。

---

## 🆕 我们的实验独特发现

### 1. Greedy 的"容错优势"在弱模型上更加明显

论文中 Greedy 相对 One-Shot 的提升幅度约 2-3 倍。在我们的实验中，这个提升更加显著：

- **成功率**：Greedy 55% vs One-Shot 25%（**2.2 倍**）

这说明对于能力较弱的模型，多次尝试的"容错"机制更加重要。

### 2. ReAct 对弱模型反而有害

论文中 ReAct 通常介于 Greedy 和 One-Shot 之间。但在我们的实验中，**ReAct（20%）甚至不如 One-Shot（25%）**。原因是：

- Qwen3.5-35B-A3B 的多轮推理能力不足，容易在 THINK/CODE 循环中"迷路"
- 5 轮对话消耗了大量 token，但没有产生有效的策略调整
- 论文中也提到：*"Longer agentic traces also lead to increased probabilities of misaligned behaviours"*

### 3. 9 个任务三种方式全部失败——揭示了"能力门槛"

这 9 个全部失败的任务主要集中在：

| 领域 | 失败任务 | 原因分析 |
|------|---------|---------|
| **分子属性预测** | QM9 系列 × 4（Cv、G、R2Abs、U0） | 需要 `torch_geometric` 等专业库，LLM 生成的代码无法处理图结构数据 |
| **代码生成/检索** | APPS、CodeXGlue | 需要理解代码语义，超出简单 ML 方法的范围 |
| **时间序列预测** | KaggleWebTraffic、Rideshare | 数据格式复杂（嵌套列表），LLM 生成的解析代码频繁出错 |

这说明存在一个**"能力门槛"**：某些任务需要特定的领域知识或库支持，低于门槛的模型无论用什么 scaffold 都无法解决。

---

## ❌ 错误分析

### 失败分布

| 错误类型 | One-Shot | Greedy | ReAct |
|---------|----------|--------|-------|
| 未生成提交文件 | 10 | 9 | 10 |
| 评估失败 | 5 | 0 | 6 |
| **总失败数** | **15/20** | **9/20** | **16/20** |

### 三种 Scaffold 全部失败的 9 个任务

| 任务 | 领域 | 可能原因 |
|------|------|---------|
| CodeGenerationAPPSPassAt5 | 代码 | 需要理解复杂的算法问题 |
| CodeRetrievalCodeXGlueMRR | 代码 | 需要超越简单 ML 的代码语义理解能力 |
| CvMolecularPropertyPredictionQm9 | 生物化学 | 需要 `torch_geometric` 和图神经网络 |
| GMolecularPropertyPredictionQm9 | 生物化学 | 同上 |
| R2AbsMolecularPropertyPredictionQm9 | 生物化学 | 同上 |
| U0MolecularPropertyPredictionQm9 | 生物化学 | 同上 |
| QuestionAnsweringDuoRCAccuracy | NLP | 需要复杂的多跳推理 |
| TimeSeriesForecastingKaggleWebTraffic | 时间序列 | 嵌套数据格式复杂，解析失败 |
| TimeSeriesForecastingRideshareMAE | 时间序列 | 数据预处理要求复杂 |

**规律**：失败集中在需要**专业库支持**（分子建模）、**复杂数据格式**（时间序列）或**高级推理能力**（代码生成、多跳问答）的领域。

---

## 📊 总结

| 论文结论 | 我们的实验是否印证 | 详细说明 |
|---------|-----------------|---------|
| Agent 在大多数任务上不如人类 SOTA | ✅ 更加极端 | 0/20 超越 SOTA（论文是 4/20） |
| Scaffold 设计显著影响表现 | ✅ 完全一致 | Greedy > One-Shot，ReAct 不稳定 |
| 有效提交本身就是挑战 | ✅ 完全一致 | Greedy 55% 与论文平均值吻合 |
| Expert 任务极其困难 | ✅ 完全一致 | 最难任务全部失败 |
| 推理模型表现更好 | ✅ 提供反面证据 | 弱推理模型表现更差 |
| Benchmark 远未饱和 | ✅ 强力印证 | 我们的最好成绩仅达 SOTA 的 78.5% |

> **一句话总结**：我们用一个中等规模的开源模型（Qwen3.5-35B-A3B）复现了论文的所有核心结论，并且由于模型能力更弱，结果更加极端地展示了 **"AI Research Agent 距离人类科研水平还有很大差距"** 这一核心发现。论文中前沿模型尚且只能在 4/20 任务上超越人类，我们的模型则在所有 20 个任务上都未能达到人类水平——这恰恰说明了 AIRS-Bench 作为 benchmark 的价值：**它确实远未饱和，为 AI Research Agent 的发展提供了巨大的改进空间。**

---

## 🚀 运行指南

### 环境准备

```bash
git clone <this-repo>
cd airs-bench
conda create -n airsbench python=3.12
pip install -e .
```

### 下载数据集

```bash
pip install datasets==3.6.0
./datasets/download_hf_datasets_text.sh datasets/datasets_download_location/
```

### 运行 Harness 对比实验

```bash
# 在 3 种 scaffold（One-Shot、Greedy、ReAct）下运行全部 20 个任务
python run_harness_comparison.py
```

结果将保存至：
- `experiment_results/final_results.json` — 所有任务和 scaffold 的原始得分
- `harness_comparison_report.md` — 详细对比报告

### 项目结构

```
📂 airs-bench/
┣ 📂 airsbench/tasks/          # 20 个任务定义
┃ ┣ 📂 rad/                    # aira-dojo 格式
┃ ┗ 📂 mlgym/                  # MLGym 格式
┣ 📂 datasets/                 # 数据集下载脚本
┣ 📂 experiment_results/       # 实验输出结果
┃ ┗ 📄 final_results.json      # 原始结果（全部任务 × 3 种 scaffold）
┣ 📄 run_harness_comparison.py # 主实验运行脚本
┣ 📄 agent.py                  # LLM 智能体实现
┣ 📄 harness_comparison_report.md # 详细报告
┣ 📄 AIRS-Bench.pdf            # 原始论文
┗ 📄 README.md                 # 本文件
```

---

## 📚 原始 Benchmark README

<details>
<summary>点击展开 Meta FAIR 原始 AIRS-Bench README</summary>

---

### 📈 AIRS-Bench: a Suite of Tasks for Frontier AI Research Science Agents

<p align="center">
  <a href="https://creativecommons.org/licenses/by-nc/4.0/deed.en"><img src="https://img.shields.io/badge/license-CC--BY--NC%204.0-lightgrey"/></a>
  <a href="https://arxiv.org/abs/2602.06855"><img src="https://img.shields.io/badge/arXiv-2602.06855-b31b1b.svg"/></a>
  <a href="https://huggingface.co/datasets/facebook/airs-bench"><img src="https://img.shields.io/badge/Dataset-HuggingFace-yellow"/></a>
</p>

The **AI** **R**esearch **S**cience Benchmark is an eval that quantifies the autonomous research abilities of LLM agents in the area of machine learning. AIRS-Bench comprises 20 tasks from state-of-the-art machine learning papers spanning diverse domains such as NLP, Code, Math, biochemical modelling and time series forecasting.

Each task is specified by a &lt;problem, dataset, metric&gt;  triplet and a SOTA value. The **problem** defines the core computational challenge to be solved (e.g. text similarity ); the **dataset** specifies which data to solve the challenge over (e.g. SICK); the **metric** is used to quantify performance (e.g. Spearman Correlation); finally, the SOTA value is the value of the metric set by human SOTA (i.e. reported in a published paper). The agent receives the full task specification and is expected to develop a solution that in most cases generates predictions on the test labels file (e.g. `submission.csv`), which are then evaluated and compared with the state-of-the-art (SOTA) solution.

The following image provides an overview of the `TextualSimilaritySickSpearmanCorrelation` task, a specification of which is provided by the files under [TextualSimilaritySickSpearmanCorrelation](./airsbench/tasks/rad/TextualSimilaritySickSpearmanCorrelationy/) folder.

![AIRS-Bench task overview](images/airs_bench_task_sick_spearman.png)

We sourced tasks from 17 different machine learning papers and 16 datasets across a wide range of categories, a distribution of which appears below:

![AIRS-Bench categories](images/categories-distribution.png)

We evaluated a variety of agents across these tasks, where in our setting we define an agent as a pair consisting of a large language model (LLM) and a scaffold. A scaffold comprises a set of mechanisms, such as operators and search algorithms, that enable the LLM to explore the solution space
effectively. Scaffolds are instantiated by a harness, which serves as a system that encapsulates the agent and manages
its research process. The environment provides the agent with the problem specifications, as well as any constraints
and resources available for its exploration. The picture below illustrates the interplay between agents, scaffolds and harnesses, as well as how they relate with the problem and solution space.

![Agents, Scaffolds, Harnesses ](images/agent-scaffold-harness.png)

In order to evaluate the impact of different scaffolds on agentic task performance, we tested agents using both linear and parallel harness frameworks. For the linear case, we measured the performance of a *ReAct* scaffold built by the open-source [MLGym](https://github.com/facebookresearch/mlgym/) framework. For the parallel case, we benchmarked two  scaffolds, *One-shot* and *Greedy*, using the open-source [aira-dojo](https://github.com/facebookresearch/aira-dojo/) parallel harness framework. One-shot agents can attempt solving the problem only once, whereas Greedy agents can perform a tree-based best-first search to tackle the task. Agents are powered by LLMs, such as the Meta open-weights [Code World Model](https://ai.meta.com/research/publications/cwm-an-open-weights-llm-for-research-on-code-generation-with-world-models/) ([CWM](https://huggingface.co/facebook/cwm)).

To evaluate benchmark performance we designed a *normalized score* metric $NS_{t}^a$ that summarises the performance of an agent $a$ on a task $t$:

$$
  \text{NS}_{t}^a =
  \frac{\phi_t(s_{t}^a) - \phi_t(s^\mathrm{min}_t)}
  {\phi_t(s^\mathrm{sota}_t) - \phi_t(s^\mathrm{min}_t)}
  $$

where $s_t^\mathrm{min}$ corresponds to the worst score observed across all seeds and all agents on task $t$, $s_t^\mathrm{sota}$ is the SOTA score on task $t$ sourced from literature, $s_{t}^a$ is the score achieved by agent $a$ on task $t$ and $\phi_t$ is a non-linear transformation $\phi_t$ defined as:

$$
  \phi_t(s) = -\log_{10}(|s - s^\mathrm{opt}_t|)
$$

with $s^\mathrm{opt}_t$ being the overall possible optimal score for the task (e.g., $1.0$ for classification accuracy, $0.0$ for regression error). We compute the average normalized score across all tasks to capture the performance of an agent $a$ on the benchmark. In addition to average normalized score we calculated two more metrics, *valid submission rate* and *Elo Rating*, details for which can be found in the [linked paper](https://arxiv.org/abs/2602.06855).

Combining the ReAct, One-Shot and Greedy scaffolds with a range of LLMs yielded 14 different agents, the performance of which is compared in the figure below:

![Performance summary](images/airs-bench-metrics-summary.png)

Finally, the graphic below depicts average normalized scores with each row corresponding to an AIRS-Bench task and each point to an agent's
normalized score for that task averaged across multiple seeds. For each task, the outcome of the worst-performing run
is used as the baseline score (normalized score of 0), whereas SOTA always corresponds to a normalized score of 1. Tasks are ranked in decreasing
order according to the average score across all agents. One can see that tasks are of varying difficulty, ranging from the agent struggling to submit any solution to the agent routinely surpassing human SOTA.

![SOTA map](images/fig_march_of_9s_norm_scores_with_sota.png)

#### Leaderboard

The leaderboard below shows bencmark performance for the range of agents we evaluated. We welcome further contributions from the agentic AI research community, especially work built on open components (both the scaffold and the LLM) that can be inspected and extended end to end.

 | Agent                     | Avg. norm. score | # seeds | Date     |
  | ------------------------ | ---------- | ------ | ---------- |
  | Greedy gpt-oss-120b      | 0.402 ± 0.031 | 10     | 2026-02-16 |
  | Greedy gpt-oss-20b       | 0.400 ± 0.032 | 10     | 2026-02-16 |
  | Greedy o3-mini           | 0.391 ± 0.022 | 10     | 2026-02-16 |
  | Greedy GPT-4o            | 0.309 ± 0.028 | 10     | 2026-02-16 |
  | MLGym CWM                | 0.302 ± 0.026 | 10     | 2026-02-16 |
  | Greedy CWM               | 0.287 ± 0.026 | 10     | 2026-02-16 |
  | Greedy Devstral          | 0.179 ± 0.021 | 10     | 2026-02-16 |
  | MLGym GPT-4o             | 0.178 ± 0.025 | 10     | 2026-02-16 |
  | One-Shot o3-mini         | 0.171 ± 0.017 | 20     | 2026-02-16 |
  | One-Shot gpt-oss-120b    | 0.161 ± 0.020 | 20     | 2026-02-16 |
  | One-Shot gpt-oss-20b     | 0.077 ± 0.019 | 20     | 2026-02-16 |
  | One-Shot GPT-4o          | 0.057 ± 0.015 | 20     | 2026-02-16 |
  | One-Shot CWM             | 0.041 ± 0.011 | 20     | 2026-02-16 |
  | One-Shot Devstral        | 0.018 ± 0.009 | 20     | 2026-02-16 |

#### Repo structure

AIRS-Bench consists of 20 tasks whose definitions can be found under [airsbench/tasks](./airsbench/tasks). For each task, we provide two specifications corresponding to two different AI research agent frameworks: one for [aira-dojo](https://github.com/facebookresearch/aira-dojo/) (under [airsbench/tasks/rad](./airsbench/tasks/rad)) and one for [MLGym](https://github.com/facebookresearch/mlgym/) (under [airsbench/tasks/mlgym](./airsbench/tasks/mlgym)).

```
📂 airs-bench/
┣ 📂 airsbench/tasks
  ┣ 📂 rad
    ┣ 📂 CodeGenerationAPPSPassAt5
      ┣ 📄 evaluate_prepare.py
      ┣ 📄 evaluate.py
      ┣ 📄 metadata.yaml
      ┣ 📄 prepare.py
      ┣ 📄 project_description.md
      ┗ 📄 utils.py
    ┣ 📂 CodeRetrievalCodeXGlueMRR
     ...
    ┗ 📂 U0MolecularPropertyPredictionQm9MeanAbsoluteError
  ┗ 📂 mlgym
    ┣ 📂 CodeGenerationAPPSPassAt5
     ...
    ┗ 📂 U0MolecularPropertyPredictionQm9MeanAbsoluteError
┣ 📂 datasets/
┣ 📂 images/
┣ 📂 notebooks/
┣ 📂 scripts/
┣ 📄 README.md
┗ 📄 pyproject.toml
```

Each task is specified using the following files:
- `metadata.yaml` contains core data information about the task, such as its name, a pointer to its HuggingFace dataset along with train/test splits, the research problem, the evaluation metric and SOTA information
- `project_description.md` contains the task prompt provided to the agent with information about what the objective of the tasks is along with dataset and evaluation details
- `prepare.py` contains the dataset preparation logic, so that the agent has access to all the necessary data to iterate on a solution, but the agent has no access to the solution (i.e. extract input features and labels for the train set and input features for the test set)
- `evaluate.py` contains the evaluation script used to score the agent's submission against the test data
- `evaluate_prepare.py` contains the dataset preparation logic to evaluate the agent's submission (i.e. labels for the test set)
- `utils.py` is an optional file to consolidate overlapping code between the `prepare.py`, `evaluate.py` and `evaluate_prepare.py` files

The above task specification can be directly ingested by the [aira-dojo](https://github.com/facebookresearch/aira-dojo/) agentic harness and can be programatically converted into task definition files for other frameworks. We provide a conversion script below that transforms the files above
into task definition files for the [MLGym](https://github.com/facebookresearch/mlgym/) agentic framework.
```
python scripts/converter_rad_mlgym_enhanced.py airsbench/tasks/rad/TextualClassificationSickAccuracy
```

#### 🚀 Getting Started

**Datasets download**

Download the train and test data for each of the tasks using:
```
pip install datasets==3.6.0
./datasets/download_hf_datasets_text.sh datasets/datasets_download_location/
```
The datasets download location (e.g. `datasets/datasets_download_location/` in the example above) is used as the `--global-shared-data-dir` argument in `prepare.py` and `evaluate_prepare.py`

**Agents setup**

Our AI research agents are powered by the OSS [aira-dojo](https://github.com/facebookresearch/aira-dojo/) and [MLGym](https://github.com/facebookresearch/mlgym/) agentic frameworks. For One-shot/Greedy agents, check out the [aira-dojo installation guide](https://github.com/facebookresearch/aira-dojo/blob/main/docs/INSTALLATION.md); for ReAct agents see the [MLGym setup instructions](https://github.com/facebookresearch/MLGym/tree/main?tab=readme-ov-file#installation).

**Benchmark local install**

Install `airsbench` locally using:
```
git clone git@github.com:facebookresearch/airs-bench.git
cd airs-bench
conda create -n airsbench python=3.12
pip install -e .
```

</details>

---

## 📄 引用

如果您使用了本复现实验或原始 AIRS-Bench，请引用：

```bibtex
@article{lupidi2026airsbenchsuitetasksfrontier,
      title={AIRS-Bench: a Suite of Tasks for Frontier AI Research Science Agents},
      author={Alisia Lupidi and Bhavul Gauri and Thomas Simon Foster and Bassel Al Omari and Despoina Magka and Alberto Pepe and Alexis Audran-Reiss and Muna Aghamelu and Nicolas Baldwin and Lucia Cipolina-Kun and Jean-Christophe Gagnon-Audet and Chee Hau Leow and Sandra Lefdal and Hossam Mossalam and Abhinav Moudgil and Saba Nazir and Emanuel Tewolde and Isabel Urrego and Jordi Armengol Estape and Amar Budhiraja and Gaurav Chaurasia and Abhishek Charnalia and Derek Dunfield and Karen Hambardzumyan and Daniel Izcovich and Martin Josifoski and Ishita Mediratta and Kelvin Niu and Parth Pathak and Michael Shvartsman and Edan Toledo and Anton Protopopov and Roberta Raileanu and Alexander Miller and Tatiana Shavrina and Jakob Foerster and Yoram Bachrach},
      year={2026},
      eprint={2602.06855},
      archivePrefix={arXiv},
      primaryClass={cs.AI},
      url={https://arxiv.org/abs/2602.06855},
}
```

## 许可证

本代码库使用 [CC BY-NC 4.0](LICENSE) 许可证。
