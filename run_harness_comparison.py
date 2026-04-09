#!/usr/bin/env python3
"""
AIRS-Bench Harness Comparison Experiment
=========================================
Run Greedy / ReAct / One-Shot harnesses on ALL datasets with Qwen3.5-35B-A3B,
then generate a detailed comparison report.

Usage:
  nohup python3 run_harness_comparison.py > experiment.log 2>&1 &
"""

import os, sys, json, time, traceback
from pathlib import Path
from datetime import datetime

# Ensure we use the project root
ROOT = Path(__file__).resolve().parent
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))

from agent import (
    LLMClient, Task, get_all_tasks, run_task,
    DEFAULT_API_BASE, DEFAULT_APP_GROUP_ID
)

# ============ Configuration ============
# API_KEY = "your-api-key-here@app-group-id"  # TODO: Set your own API key
API_KEY = os.environ.get("AGENT_API_KEY", "")
if not API_KEY:
    print("❌ Please set API key: export AGENT_API_KEY='your-api-key@app-group-id'")
    sys.exit(1)
MODEL = "qwen3.5-35b-a3b"
SCAFFOLDS = ["oneshot", "greedy", "react"]
SCAFFOLD_PARAMS = {
    "oneshot": {},
    "greedy": {"num_drafts": 3},
    "react": {"max_steps": 5},
}
RESULTS_DIR = ROOT / "experiment_results"
RESULTS_DIR.mkdir(exist_ok=True)

def log(msg):
    ts = datetime.now().strftime("%H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)

def run_all_experiments():
    """Run all 3 scaffolds on all tasks and collect results."""
    tasks = get_all_tasks()
    log(f"Found {len(tasks)} tasks")
    log(f"Scaffolds: {SCAFFOLDS}")
    log(f"Model: {MODEL}")
    log(f"Total experiments: {len(tasks)} x {len(SCAFFOLDS)} = {len(tasks) * len(SCAFFOLDS)}")
    log("=" * 70)

    # Store all results: {scaffold: [result_dicts]}
    all_results = {}

    for scaffold in SCAFFOLDS:
        log(f"\n{'='*70}")
        log(f"  SCAFFOLD: {scaffold.upper()}")
        log(f"  Params: {SCAFFOLD_PARAMS[scaffold]}")
        log(f"{'='*70}")

        # Create a fresh LLM client for each scaffold to track usage separately
        llm = LLMClient(
            api_key=API_KEY,
            base_url=DEFAULT_API_BASE,
            model=MODEL,
            app_group_id=DEFAULT_APP_GROUP_ID,
        )

        scaffold_results = []
        scaffold_t0 = time.time()

        for i, task_name in enumerate(tasks, 1):
            log(f"\n[{scaffold.upper()}] [{i}/{len(tasks)}] {task_name}")
            try:
                result = run_task(
                    task_name, scaffold, llm,
                    **SCAFFOLD_PARAMS[scaffold]
                )
                scaffold_results.append(result)

                status = "✅" if result["status"] == "OK" else "❌"
                score_str = f" = {result['score']}" if result['score'] is not None else ""
                log(f"  → {status} {result['metric']}{score_str} "
                    f"({result['time']}s, {result.get('llm_calls', 0)} calls)")
                if result.get("error"):
                    log(f"  → Error: {result['error'][:100]}")
            except Exception as e:
                log(f"  → EXCEPTION: {e}")
                scaffold_results.append({
                    "task": task_name, "scaffold": scaffold, "status": "FAIL",
                    "score": None, "metric": "", "time": 0, "llm_calls": 0,
                    "error": str(e)[:200], "sota": ""
                })

        scaffold_time = time.time() - scaffold_t0
        ok_count = sum(1 for r in scaffold_results if r["status"] == "OK")
        total_calls = sum(r.get("llm_calls", 0) for r in scaffold_results)

        log(f"\n[{scaffold.upper()}] Done: {ok_count}/{len(tasks)} OK, "
            f"{total_calls} LLM calls, {scaffold_time:.0f}s total")

        all_results[scaffold] = {
            "results": scaffold_results,
            "total_time": scaffold_time,
            "total_calls": total_calls,
            "ok_count": ok_count,
        }

        # Save intermediate results after each scaffold
        save_json(all_results, RESULTS_DIR / "all_results.json")
        log(f"  Intermediate results saved.")

    return all_results, tasks

def save_json(data, path):
    """Save results to JSON (make serializable)."""
    def convert(obj):
        if isinstance(obj, Path):
            return str(obj)
        if hasattr(obj, 'item'):  # numpy types
            return obj.item()
        return str(obj)
    with open(path, "w") as f:
        json.dump(data, f, indent=2, default=convert, ensure_ascii=False)

def generate_comparison_report(all_results, tasks):
    """Generate a detailed Markdown comparison report."""
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    L = []

    # ===== Header =====
    L.append("# AIRS-Bench Harness Comparison Report")
    L.append(f"\n> **Generated**: {ts}")
    L.append(f"> **Model**: Qwen3.5-35B-A3B")
    L.append(f"> **Harnesses**: Greedy / ReAct / One-Shot")
    L.append(f"> **Tasks**: {len(tasks)} datasets\n")
    L.append("---\n")

    # ===== 1. Executive Summary =====
    L.append("## 1. Executive Summary\n")
    L.append("| Metric | One-Shot | Greedy | ReAct |")
    L.append("|--------|----------|--------|-------|")

    for scaffold in SCAFFOLDS:
        data = all_results[scaffold]
        # will fill in below

    # Build summary row data
    summary_rows = {}
    for key, label in [("ok_count", "Tasks Succeeded"),
                        ("total_calls", "Total LLM Calls"),
                        ("total_time", "Total Time (s)")]:
        vals = []
        for s in SCAFFOLDS:
            v = all_results[s][key]
            if key == "total_time":
                vals.append(f"{v:.0f}")
            else:
                vals.append(str(v))
        summary_rows[label] = vals

    # Avg score (for tasks where all 3 succeeded)
    common_ok_tasks = set(tasks)
    for s in SCAFFOLDS:
        ok_tasks = {r["task"] for r in all_results[s]["results"] if r["status"] == "OK"}
        common_ok_tasks &= ok_tasks

    avg_scores = []
    for s in SCAFFOLDS:
        scores = [r["score"] for r in all_results[s]["results"]
                  if r["task"] in common_ok_tasks and r["score"] is not None]
        if scores:
            avg_scores.append(f"{sum(scores)/len(scores):.4f}")
        else:
            avg_scores.append("N/A")
    summary_rows[f"Avg Score (common {len(common_ok_tasks)} tasks)"] = avg_scores

    # Avg LLM calls per task
    avg_calls = []
    for s in SCAFFOLDS:
        calls = [r.get("llm_calls", 0) for r in all_results[s]["results"]]
        avg_calls.append(f"{sum(calls)/len(calls):.1f}")
    summary_rows["Avg LLM Calls/Task"] = avg_calls

    # Avg time per task
    avg_time = []
    for s in SCAFFOLDS:
        times = [r["time"] for r in all_results[s]["results"]]
        avg_time.append(f"{sum(times)/len(times):.1f}")
    summary_rows["Avg Time/Task (s)"] = avg_time

    for label, vals in summary_rows.items():
        L.append(f"| {label} | {vals[0]} | {vals[1]} | {vals[2]} |")

    L.append("")

    # ===== 2. Harness Design Comparison =====
    L.append("## 2. Harness Design: Connections & Differences\n")
    L.append("### 2.1 Architecture Overview\n")
    L.append("```")
    L.append("┌─────────────────────────────────────────────────────────────────┐")
    L.append("│                    AIRS-Bench Agent Framework                    │")
    L.append("├─────────────────────────────────────────────────────────────────┤")
    L.append("│  Common Pipeline:                                               │")
    L.append("│    1. Task.prepare()  → Load & split data                       │")
    L.append("│    2. Task.evaluate_prepare() → Setup evaluation env            │")
    L.append("│    3. [HARNESS] → Generate submission.csv via LLM               │")
    L.append("│    4. Task.evaluate() → Score submission                        │")
    L.append("├─────────────────────────────────────────────────────────────────┤")
    L.append("│  Harness Variants (Step 3):                                     │")
    L.append("│                                                                 │")
    L.append("│  ┌─────────┐   ┌──────────┐   ┌──────────────────────┐         │")
    L.append("│  │One-Shot │   │ Greedy   │   │ ReAct                │         │")
    L.append("│  │         │   │          │   │                      │         │")
    L.append("│  │ 1 prompt│   │ 3 prompts│   │ Multi-turn dialogue  │         │")
    L.append("│  │ 1 exec  │   │ 3 execs  │   │ THINK→CODE→SUBMIT   │         │")
    L.append("│  │ 1 result│   │ best of 3│   │ up to 5 iterations  │         │")
    L.append("│  └─────────┘   └──────────┘   └──────────────────────┘         │")
    L.append("└─────────────────────────────────────────────────────────────────┘")
    L.append("```\n")

    L.append("### 2.2 Connections (Shared Design)\n")
    L.append("All three harnesses share the following common elements:\n")
    L.append("1. **Same LLM Backend**: All use Qwen3.5-35B-A3B via Venus API (curl-based)")
    L.append("2. **Same Data Pipeline**: `prepare.py` → `evaluate_prepare.py` → `evaluate.py`")
    L.append("3. **Same Prompt Context**: Task description, train data samples (3 rows), test set size")
    L.append("4. **Same Output Format**: Generate Python code → Execute → Produce `submission.csv`")
    L.append("5. **Same Evaluation**: Identical scoring via task-specific `evaluate.py`")
    L.append("6. **Same Constraints**: No GPU, no large pretrained models, Python 3.10+ compatible\n")

    L.append("### 2.3 Differences\n")
    L.append("| Dimension | One-Shot | Greedy | ReAct |")
    L.append("|-----------|----------|--------|-------|")
    L.append("| **Strategy** | Single attempt | Multiple attempts, pick best | Iterative reasoning + acting |")
    L.append("| **LLM Calls** | 1 | 3 (one per approach) | 1-5+ (multi-turn dialogue) |")
    L.append("| **Temperature** | 0.3 (deterministic) | 0.5 (more diverse) | 0.3 (focused) |")
    L.append("| **Approach Selection** | LLM decides freely | Pre-defined: baseline/TF-IDF/RF | LLM decides via reasoning |")
    L.append("| **Error Recovery** | None | Implicit (other drafts) | Explicit (see error, retry) |")
    L.append("| **Data Exploration** | None | None | Yes (CODE action) |")
    L.append("| **Self-Evaluation** | No | Yes (scores each draft) | Yes (sees eval results) |")
    L.append("| **Cost (tokens)** | Lowest | Medium | Highest |")
    L.append("| **Latency** | Fastest | Medium | Slowest |")
    L.append("| **Robustness** | Low (single shot) | Medium (diversity) | High (adaptive) |")
    L.append("")

    L.append("### 2.4 Detailed Mechanism Analysis\n")
    L.append("#### One-Shot (单次尝试)")
    L.append("- **Prompt**: Single comprehensive prompt with task description + data samples")
    L.append("- **Flow**: `Prompt → LLM → Code → Execute → Submit`")
    L.append("- **Strength**: Fast, low cost, good for simple/well-defined tasks")
    L.append("- **Weakness**: No error recovery; if code fails or approach is wrong, no second chance\n")

    L.append("#### Greedy (贪心搜索)")
    L.append("- **Prompt**: 3 separate prompts, each specifying a different ML approach:")
    L.append("  1. Statistical baseline (most frequent class, mean value)")
    L.append("  2. TF-IDF + Logistic/Ridge Regression")
    L.append("  3. Feature engineering + Random Forest/XGBoost")
    L.append("- **Flow**: `3×(Prompt → LLM → Code → Execute → Evaluate) → Pick Best`")
    L.append("- **Strength**: Explores diverse approaches; robust against single-approach failure")
    L.append("- **Weakness**: Higher cost; approaches are pre-defined (not adaptive)\n")

    L.append("#### ReAct (推理-行动循环)")
    L.append("- **Prompt**: System message defines THINK/CODE/SUBMIT actions")
    L.append("- **Flow**: `System → (THINK → CODE → observe → ... → SUBMIT) × up to 5 steps`")
    L.append("- **Strength**: Can explore data first, adapt strategy based on observations")
    L.append("- **Weakness**: Highest cost; may waste steps on exploration; depends on LLM reasoning quality\n")

    # ===== 3. Per-Task Results =====
    L.append("## 3. Per-Task Results Comparison\n")
    L.append("| # | Task | Metric | SOTA | One-Shot Score | Greedy Score | ReAct Score | Best Harness |")
    L.append("|---|------|--------|------|---------------|-------------|------------|-------------|")

    for i, task_name in enumerate(tasks, 1):
        scores = {}
        metric = ""
        sota = ""
        lower_is_better = False

        for s in SCAFFOLDS:
            for r in all_results[s]["results"]:
                if r["task"] == task_name:
                    scores[s] = r.get("score")
                    if r.get("metric"):
                        metric = r["metric"]
                    if r.get("sota"):
                        sota = r["sota"]
                    # Try to determine lower_is_better from task metadata
                    break

        # Determine best
        valid_scores = {s: v for s, v in scores.items() if v is not None}
        best = ""
        if valid_scores:
            # Check if metric suggests lower is better
            lower_kw = ["error", "mae", "mase", "loss", "mse"]
            is_lower = any(kw in metric.lower() for kw in lower_kw)
            if is_lower:
                best = min(valid_scores, key=valid_scores.get)
            else:
                best = max(valid_scores, key=valid_scores.get)

        def fmt_score(s):
            v = scores.get(s)
            if v is None:
                return "❌ FAIL"
            marker = " 🏆" if s == best else ""
            return f"{v:.4f}{marker}" if isinstance(v, float) else f"{v}{marker}"

        short_name = task_name[:40]
        L.append(f"| {i} | {short_name} | {metric} | {sota} | "
                 f"{fmt_score('oneshot')} | {fmt_score('greedy')} | {fmt_score('react')} | "
                 f"{best.upper() if best else 'N/A'} |")

    L.append("")

    # ===== 4. LLM Usage Comparison =====
    L.append("## 4. LLM Usage & Efficiency\n")
    L.append("| # | Task | One-Shot Calls | Greedy Calls | ReAct Calls | One-Shot Time | Greedy Time | ReAct Time |")
    L.append("|---|------|---------------|-------------|------------|--------------|------------|------------|")

    for i, task_name in enumerate(tasks, 1):
        row = [str(i), task_name[:35]]
        for s in SCAFFOLDS:
            for r in all_results[s]["results"]:
                if r["task"] == task_name:
                    row.append(str(r.get("llm_calls", 0)))
                    break
        for s in SCAFFOLDS:
            for r in all_results[s]["results"]:
                if r["task"] == task_name:
                    row.append(f"{r['time']}s")
                    break
        L.append("| " + " | ".join(row) + " |")

    L.append("")

    # ===== 5. Win/Loss Analysis =====
    L.append("## 5. Win/Loss/Tie Analysis\n")

    # Count wins for each scaffold
    wins = {s: 0 for s in SCAFFOLDS}
    ties = 0
    comparable = 0

    for task_name in tasks:
        scores = {}
        metric = ""
        for s in SCAFFOLDS:
            for r in all_results[s]["results"]:
                if r["task"] == task_name:
                    scores[s] = r.get("score")
                    if r.get("metric"):
                        metric = r["metric"]
                    break

        valid = {s: v for s, v in scores.items() if v is not None}
        if len(valid) >= 2:
            comparable += 1
            lower_kw = ["error", "mae", "mase", "loss", "mse"]
            is_lower = any(kw in metric.lower() for kw in lower_kw)

            vals = list(valid.values())
            if len(set(vals)) == 1:
                ties += 1
            else:
                if is_lower:
                    winner = min(valid, key=valid.get)
                else:
                    winner = max(valid, key=valid.get)
                wins[winner] += 1

    L.append(f"Out of {comparable} comparable tasks (where ≥2 harnesses produced scores):\n")
    L.append("| Harness | Wins | Win Rate |")
    L.append("|---------|------|----------|")
    for s in SCAFFOLDS:
        rate = f"{wins[s]/comparable*100:.1f}%" if comparable > 0 else "N/A"
        L.append(f"| {s.upper()} | {wins[s]} | {rate} |")
    if ties > 0:
        L.append(f"| TIE | {ties} | {ties/comparable*100:.1f}% |")
    L.append("")

    # ===== 6. Error Analysis =====
    L.append("## 6. Error Analysis\n")
    for s in SCAFFOLDS:
        fails = [r for r in all_results[s]["results"] if r["status"] != "OK"]
        L.append(f"### {s.upper()} Failures ({len(fails)}/{len(tasks)})\n")
        if fails:
            for r in fails:
                L.append(f"- **{r['task']}**: `{r.get('error', 'unknown')[:120]}`")
        else:
            L.append("- No failures! 🎉")
        L.append("")

    # ===== 7. Conclusions =====
    L.append("## 7. Conclusions & Recommendations\n")

    # Auto-generate conclusions based on data
    best_scaffold = max(SCAFFOLDS, key=lambda s: all_results[s]["ok_count"])
    fastest_scaffold = min(SCAFFOLDS, key=lambda s: all_results[s]["total_time"])
    cheapest_scaffold = min(SCAFFOLDS, key=lambda s: all_results[s]["total_calls"])

    L.append(f"### Key Findings\n")
    L.append(f"1. **Highest Success Rate**: **{best_scaffold.upper()}** "
             f"({all_results[best_scaffold]['ok_count']}/{len(tasks)} tasks)")
    L.append(f"2. **Fastest**: **{fastest_scaffold.upper()}** "
             f"({all_results[fastest_scaffold]['total_time']:.0f}s total)")
    L.append(f"3. **Most Economical**: **{cheapest_scaffold.upper()}** "
             f"({all_results[cheapest_scaffold]['total_calls']} LLM calls)")

    if wins:
        most_wins = max(SCAFFOLDS, key=lambda s: wins[s])
        L.append(f"4. **Most Wins (best score)**: **{most_wins.upper()}** ({wins[most_wins]} wins)")

    L.append(f"\n### Recommendations\n")
    L.append("- **For quick prototyping**: Use **One-Shot** — fastest, cheapest, often sufficient")
    L.append("- **For best performance**: Use **Greedy** — explores multiple approaches systematically")
    L.append("- **For complex/novel tasks**: Use **ReAct** — adaptive reasoning, but higher cost")
    L.append("- **Hybrid strategy**: Start with One-Shot; if score is poor, escalate to Greedy or ReAct\n")

    L.append("---\n")
    L.append(f"*Report generated at {ts} by AIRS-Bench Harness Comparison Framework*")

    report = "\n".join(L)
    report_path = ROOT / "harness_comparison_report.md"
    with open(report_path, "w") as f:
        f.write(report)
    log(f"📄 Report saved: {report_path}")
    return report_path


def main():
    log("=" * 70)
    log("  AIRS-Bench Harness Comparison Experiment")
    log(f"  Model: Qwen3.5-35B-A3B")
    log(f"  Harnesses: {', '.join(s.upper() for s in SCAFFOLDS)}")
    log(f"  Start: {datetime.now()}")
    log("=" * 70)

    t0 = time.time()

    try:
        all_results, tasks = run_all_experiments()
        total_time = time.time() - t0

        log(f"\n{'='*70}")
        log(f"  ALL EXPERIMENTS COMPLETE!")
        log(f"  Total time: {total_time:.0f}s ({total_time/60:.1f} min)")
        log(f"{'='*70}")

        # Generate comparison report
        report_path = generate_comparison_report(all_results, tasks)

        # Save final JSON results
        save_json(all_results, RESULTS_DIR / "final_results.json")

        log(f"\n📊 Final results: {RESULTS_DIR / 'final_results.json'}")
        log(f"📄 Comparison report: {report_path}")
        log(f"✅ ALL DONE! Total: {total_time:.0f}s")

    except Exception as e:
        log(f"❌ FATAL ERROR: {e}")
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
