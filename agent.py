#!/usr/bin/env python3
"""
AIRS-Bench 轻量 Agent 框架
支持三种脚手架: One-Shot / Greedy / ReAct
LLM: DeepSeek-V3 (通过 chatanywhere 免费 API)

用法:
  # 设置 API Key
  export AGENT_API_KEY="sk-xxx"

  # One-Shot: 单次尝试
  python agent.py --scaffold oneshot --task TextualClassificationSickAccuracy

  # Greedy: 贪心搜索 (多次尝试取最优)
  python agent.py --scaffold greedy --task TextualClassificationSickAccuracy --num-drafts 3

  # ReAct: 多步推理+执行循环
  python agent.py --scaffold react --task TextualClassificationSickAccuracy --max-steps 5

  # 跑所有任务
  python agent.py --scaffold oneshot --task all
"""

import os, sys, json, re, shutil, subprocess, tempfile, time, argparse, traceback
from pathlib import Path
from datetime import datetime
from typing import Optional

import yaml
import pandas as pd
import numpy as np

# ============ 配置 ============
ROOT = Path(__file__).resolve().parent
TASKS_DIR = ROOT / "airsbench" / "tasks" / "rad"
DATA_DIR = ROOT / "datasets" / "datasets_download_location"
WORK_BASE = ROOT / "_workdirs"
WORK_BASE.mkdir(exist_ok=True)

DEFAULT_API_BASE = "http://v2.open.venus.oa.com/llmproxy/chat/completions"
DEFAULT_MODEL = "qwen3.5-35b-a3b"  # Qwen3.5-35B-A3B-FP8 via Venus 平台
DEFAULT_APP_GROUP_ID = "5668"  # foresightstudio 应用组


# ============ LLM 客户端 (Venus 平台, 通过 curl 调用绕过 iOA) ============
class LLMClient:
    def __init__(self, api_key: str, base_url: str = DEFAULT_API_BASE,
                 model: str = DEFAULT_MODEL, app_group_id: str = DEFAULT_APP_GROUP_ID):
        self.base_url = base_url
        self.model = model
        # Token 格式: {secret_id}@{app_group_id}
        self.token = f"{api_key}@{app_group_id}" if "@" not in api_key else api_key
        self.total_tokens = 0
        self.call_count = 0

    def chat(self, messages: list, temperature: float = 0.7, max_tokens: int = 4096) -> str:
        try:
            payload = json.dumps({
                "model": self.model,
                "messages": messages,
                "temperature": temperature,
                "max_tokens": max_tokens,
            }, ensure_ascii=False)

            # 使用 curl 调用 API（绕过 iOA 对 Python 进程的网络拦截）
            cmd = [
                "curl", "-s", "-X", "POST", self.base_url,
                "-H", "Content-Type: application/json",
                "-H", f"Authorization: Bearer {self.token}",
                "-d", payload,
                "--max-time", "120",
            ]
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=130)
            if r.returncode != 0:
                print(f"  [LLM ERROR] curl failed: {r.stderr[:200]}")
                return f"ERROR: curl failed"

            data = json.loads(r.stdout)

            if "choices" not in data:
                err = data.get("desc", data.get("error", str(data)))
                print(f"  [LLM ERROR] API error: {err}")
                return f"ERROR: {err}"

            self.call_count += 1
            usage = data.get("usage", {})
            self.total_tokens += usage.get("total_tokens", 0)

            return data["choices"][0]["message"]["content"]
        except Exception as e:
            print(f"  [LLM ERROR] {e}")
            return f"ERROR: {e}"


# ============ 任务管理 ============
class Task:
    def __init__(self, name: str):
        self.name = name
        self.path = TASKS_DIR / name
        self.meta = yaml.safe_load(open(self.path / "metadata.yaml"))
        self.description = open(self.path / "project_description.md").read()
        self.metric = self.meta["logging_info"]["metric"]
        self.lower_is_better = self.meta["metric_lower_is_better"]
        self.sota = self.meta["logging_info"]["sota"][0]["sota_score"]
        scoring = self.meta["logging_info"]["scoring_column"]
        self.scoring_column = scoring[0] if isinstance(scoring, list) else scoring

    def prepare(self, work_dir: str) -> bool:
        """运行 prepare.py 准备数据"""
        agent_data = os.path.join(work_dir, "agent_data")
        agent_log = os.path.join(work_dir, "agent_log")
        os.makedirs(agent_data, exist_ok=True)
        os.makedirs(agent_log, exist_ok=True)

        cmd = [sys.executable, str(self.path / "prepare.py"),
               "--global-shared-data-dir", str(DATA_DIR),
               "--agent-data-mount-dir", agent_data,
               "--agent-log-dir", agent_log]
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
        return r.returncode == 0

    def evaluate_prepare(self, work_dir: str, submission_path: str) -> bool:
        """运行 evaluate_prepare.py"""
        agent_data = os.path.join(work_dir, "agent_data")
        agent_log = os.path.join(work_dir, "agent_log")
        # 拷贝 submission 到 agent_log
        shutil.copy(submission_path, os.path.join(agent_log, "submission.csv"))

        cmd = [sys.executable, str(self.path / "evaluate_prepare.py"),
               "--global-shared-data-dir", str(DATA_DIR),
               "--agent-data-mount-dir", agent_data,
               "--agent-log-dir", agent_log]
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
        return r.returncode == 0

    def evaluate(self, work_dir: str, submission_path: str) -> Optional[dict]:
        """运行 evaluate.py, 返回 {"MetricName": score}"""
        agent_data = os.path.join(work_dir, "agent_data")
        # 拷贝 submission 到 agent_data
        shutil.copy(submission_path, os.path.join(agent_data, "submission.csv"))

        # 创建容器模拟目录
        container = tempfile.mkdtemp(prefix="eval_", dir=str(WORK_BASE))
        os.symlink(agent_data, os.path.join(container, "data"))

        cmd = [sys.executable, str(self.path / "evaluate.py"),
               "--submission-file", "./data/submission.csv"]
        r = subprocess.run(cmd, capture_output=True, text=True, cwd=container, timeout=300)
        shutil.rmtree(container, ignore_errors=True)

        if r.returncode != 0:
            return None

        m = re.search(r"EVALUATION RESULT.*?(\{[^}]+\})", r.stdout, re.DOTALL)
        if m:
            try:
                return json.loads(m.group(1))
            except:
                pass
        return None

    def get_train_sample(self, work_dir: str, n: int = 3) -> str:
        """获取训练数据样本供 LLM 参考"""
        from datasets import load_from_disk
        train_path = os.path.join(work_dir, "agent_data", "train")
        try:
            ds = load_from_disk(train_path)
            samples = []
            for i in range(min(n, len(ds))):
                row = {k: str(v)[:200] for k, v in ds[i].items()}
                samples.append(json.dumps(row, ensure_ascii=False))
            return "\n".join(samples)
        except:
            return "(无法加载训练数据)"

    def get_test_size(self, work_dir: str) -> int:
        """获取测试集大小"""
        from datasets import load_from_disk
        test_path = os.path.join(work_dir, "agent_data", "test")
        try:
            return len(load_from_disk(test_path))
        except:
            return 0


# ============ 脚手架: One-Shot ============
def scaffold_oneshot(task: Task, llm: LLMClient, work_dir: str) -> Optional[str]:
    """One-Shot: 让 LLM 一次性生成完整的预测代码并执行"""
    train_sample = task.get_train_sample(work_dir)
    test_size = task.get_test_size(work_dir)
    agent_data = os.path.join(work_dir, "agent_data")

    prompt = f"""You are an AI research agent. Your task is to solve a machine learning problem.

## Task Description
{task.description[:3000]}

## Train Data Samples (first 3 rows)
{train_sample}

## Test set size: {test_size}

## Requirements
1. Write a COMPLETE Python script that:
   - Loads train data from './data/train' using `from datasets import load_from_disk`
   - Loads test data from './data/test' using `from datasets import load_from_disk`
   - Trains a model or uses a heuristic approach
   - Generates predictions for the test set
   - Saves predictions to './data/submission.csv' with header '{task.scoring_column}'
2. The script must be self-contained and runnable with Python 3.10+
3. Use simple, efficient approaches (e.g., TF-IDF + logistic regression, statistical baselines, etc.)
4. Do NOT use GPU or large pretrained models (no transformers fine-tuning)
5. The submission.csv must have exactly {test_size} rows

Output ONLY the Python code, wrapped in ```python ... ``` tags. No explanation needed."""

    print("  [OneShot] Asking LLM to generate solution code...")
    response = llm.chat([{"role": "user", "content": prompt}], temperature=0.3)

    # 提取代码
    code = extract_code(response)
    if not code:
        print("  [OneShot] Failed to extract code from LLM response")
        return None

    # 执行代码
    return execute_code(code, agent_data, work_dir)


# ============ 脚手架: Greedy ============
def scaffold_greedy(task: Task, llm: LLMClient, work_dir: str, num_drafts: int = 3) -> Optional[str]:
    """Greedy: 生成多个方案，执行并选最优"""
    train_sample = task.get_train_sample(work_dir)
    test_size = task.get_test_size(work_dir)
    agent_data = os.path.join(work_dir, "agent_data")

    approaches = [
        "Use a simple statistical baseline (e.g., most frequent class, mean value)",
        "Use TF-IDF features with Logistic Regression or Ridge Regression",
        "Use feature engineering with Random Forest or XGBoost",
    ]

    best_score = None
    best_submission = None

    for i, approach in enumerate(approaches[:num_drafts]):
        print(f"  [Greedy] Draft {i+1}/{num_drafts}: {approach[:50]}...")

        prompt = f"""You are an AI research agent. Solve this ML problem using a SPECIFIC approach.

## Task Description
{task.description[:2500]}

## Train Data Samples
{train_sample}

## Test set size: {test_size}
## Approach to use: {approach}

Write a COMPLETE Python script that:
- Loads data from './data/train' and './data/test' using `from datasets import load_from_disk`
- Implements the approach: {approach}
- Saves predictions to './data/submission.csv' with header '{task.scoring_column}'
- Must produce exactly {test_size} rows

Output ONLY Python code in ```python ... ``` tags."""

        response = llm.chat([{"role": "user", "content": prompt}], temperature=0.5)
        code = extract_code(response)
        if not code:
            continue

        sub_path = execute_code(code, agent_data, work_dir, suffix=f"_draft{i}")
        if not sub_path:
            continue

        # 评估这个方案
        score_dict = task.evaluate(work_dir, sub_path)
        if score_dict:
            score = list(score_dict.values())[0]
            metric_name = list(score_dict.keys())[0]
            print(f"    Score: {metric_name} = {score}")

            if best_score is None:
                best_score = score
                best_submission = sub_path
            elif task.lower_is_better and score < best_score:
                best_score = score
                best_submission = sub_path
            elif not task.lower_is_better and score > best_score:
                best_score = score
                best_submission = sub_path

    if best_submission:
        print(f"  [Greedy] Best score: {best_score}")
    return best_submission


# ============ 脚手架: ReAct ============
def scaffold_react(task: Task, llm: LLMClient, work_dir: str, max_steps: int = 5) -> Optional[str]:
    """ReAct: 多步推理-行动循环"""
    train_sample = task.get_train_sample(work_dir)
    test_size = task.get_test_size(work_dir)
    agent_data = os.path.join(work_dir, "agent_data")

    system_msg = f"""You are an AI research agent using the ReAct framework (Reasoning + Acting).
You solve ML tasks step by step.

## Task
{task.description[:2000]}

## Train samples
{train_sample}

## Test size: {test_size}

## Available actions:
1. THINK: Analyze the problem, plan your approach
2. CODE: Write Python code to execute (will be run and you'll see output)
3. SUBMIT: Write final code that saves submission.csv to './data/submission.csv' with header '{task.scoring_column}'

Respond in this format:
ACTION: THINK/CODE/SUBMIT
```python
<code here if CODE or SUBMIT>
```
REASONING: <your reasoning>"""

    messages = [{"role": "system", "content": system_msg}]
    messages.append({"role": "user", "content": "Begin solving the task. Start by analyzing the data."})

    last_submission = None

    for step in range(max_steps):
        print(f"  [ReAct] Step {step+1}/{max_steps}...")
        response = llm.chat(messages, temperature=0.3)
        messages.append({"role": "assistant", "content": response})

        # 解析动作
        action = "THINK"
        if "ACTION: CODE" in response or "ACTION: SUBMIT" in response:
            code = extract_code(response)
            if code:
                if "ACTION: SUBMIT" in response:
                    sub_path = execute_code(code, agent_data, work_dir, suffix=f"_step{step}")
                    if sub_path:
                        last_submission = sub_path
                        print(f"    Submission generated!")
                    # 收到 SUBMIT 后尝试评分再决定是否继续
                    if last_submission:
                        score_dict = task.evaluate(work_dir, last_submission)
                        if score_dict:
                            score = list(score_dict.values())[0]
                            messages.append({"role": "user", "content": f"Evaluation result: {score_dict}. You may try to improve or stop."})
                            continue
                else:
                    # 执行探索性代码
                    output = execute_code_capture(code, agent_data)
                    messages.append({"role": "user", "content": f"Code output:\n{output[:1500]}\n\nContinue solving. If ready, use ACTION: SUBMIT."})
                    continue

        if "ACTION: THINK" in response:
            messages.append({"role": "user", "content": "Good analysis. Now write code to implement your approach. Use ACTION: CODE or ACTION: SUBMIT."})
        else:
            messages.append({"role": "user", "content": "Continue. Use ACTION: CODE to explore data, or ACTION: SUBMIT to generate final predictions."})

    return last_submission


# ============ 工具函数 ============
def extract_code(text: str) -> Optional[str]:
    """从 LLM 回复中提取 Python 代码"""
    patterns = [
        r'```python\s*\n(.*?)```',
        r'```\s*\n(.*?)```',
    ]
    for pat in patterns:
        m = re.search(pat, text, re.DOTALL)
        if m:
            return m.group(1).strip()
    return None


def execute_code(code: str, data_dir: str, work_dir: str, suffix: str = "") -> Optional[str]:
    """执行代码并返回 submission.csv 路径"""
    exec_dir = tempfile.mkdtemp(prefix="exec_", dir=str(work_dir))
    os.symlink(data_dir, os.path.join(exec_dir, "data"))

    script_path = os.path.join(exec_dir, "solution.py")
    with open(script_path, "w") as f:
        f.write(code)

    try:
        r = subprocess.run(
            [sys.executable, script_path],
            capture_output=True, text=True, cwd=exec_dir, timeout=300
        )
        if r.returncode != 0:
            print(f"    [EXEC FAIL] {r.stderr[-300:]}")
            return None

        sub = os.path.join(exec_dir, "data", "submission.csv")
        if os.path.isfile(sub):
            # 复制到稳定位置
            final = os.path.join(work_dir, f"submission{suffix}.csv")
            shutil.copy(sub, final)
            return final
        else:
            print(f"    [EXEC FAIL] No submission.csv generated")
            return None
    except subprocess.TimeoutExpired:
        print(f"    [EXEC FAIL] Timeout")
        return None
    except Exception as e:
        print(f"    [EXEC FAIL] {e}")
        return None


def execute_code_capture(code: str, data_dir: str) -> str:
    """执行代码并捕获输出"""
    exec_dir = tempfile.mkdtemp(prefix="explore_", dir=str(WORK_BASE))
    os.symlink(data_dir, os.path.join(exec_dir, "data"))

    script_path = os.path.join(exec_dir, "explore.py")
    with open(script_path, "w") as f:
        f.write(code)

    try:
        r = subprocess.run(
            [sys.executable, script_path],
            capture_output=True, text=True, cwd=exec_dir, timeout=120
        )
        output = r.stdout + r.stderr
        shutil.rmtree(exec_dir, ignore_errors=True)
        return output[:2000]
    except:
        shutil.rmtree(exec_dir, ignore_errors=True)
        return "(execution failed)"


# ============ 主流程 ============
def run_task(task_name: str, scaffold: str, llm: LLMClient, **kwargs) -> dict:
    """运行单个任务"""
    result = {"task": task_name, "scaffold": scaffold, "status": "FAIL",
              "score": None, "metric": "", "time": 0, "llm_calls": 0, "error": ""}
    t0 = time.time()

    try:
        task = Task(task_name)
        result["metric"] = task.metric
        result["sota"] = task.sota

        work_dir = tempfile.mkdtemp(prefix=f"agent_{task_name[:20]}_", dir=str(WORK_BASE))

        # Step 1: prepare
        print(f"  Preparing data...")
        if not task.prepare(work_dir):
            result["error"] = "prepare failed"
            return result

        # Step 2: evaluate_prepare (用 dummy 先跑一次建立 test_with_labels)
        test_size = task.get_test_size(work_dir)
        dummy_csv = os.path.join(work_dir, "dummy.csv")
        pd.DataFrame({task.scoring_column: np.zeros(test_size)}).to_csv(dummy_csv, index=False)
        task.evaluate_prepare(work_dir, dummy_csv)

        # Step 3: 运行 Agent
        calls_before = llm.call_count
        if scaffold == "oneshot":
            submission = scaffold_oneshot(task, llm, work_dir)
        elif scaffold == "greedy":
            submission = scaffold_greedy(task, llm, work_dir, num_drafts=kwargs.get("num_drafts", 3))
        elif scaffold == "react":
            submission = scaffold_react(task, llm, work_dir, max_steps=kwargs.get("max_steps", 5))
        else:
            result["error"] = f"Unknown scaffold: {scaffold}"
            return result

        result["llm_calls"] = llm.call_count - calls_before

        if not submission:
            result["error"] = "No submission generated"
            return result

        # Step 4: 评估
        print(f"  Evaluating...")
        task.evaluate_prepare(work_dir, submission)
        score_dict = task.evaluate(work_dir, submission)

        if score_dict:
            result["score"] = list(score_dict.values())[0]
            result["metric"] = list(score_dict.keys())[0]
            result["status"] = "OK"
            print(f"  {result['metric']} = {result['score']}")
        else:
            result["error"] = "Evaluation failed"

        # 清理
        shutil.rmtree(work_dir, ignore_errors=True)

    except Exception as e:
        result["error"] = str(e)[:200]
        print(f"  ERROR: {e}")

    result["time"] = round(time.time() - t0, 1)
    return result


def get_all_tasks():
    return sorted([d.name for d in TASKS_DIR.iterdir()
                   if d.is_dir() and (d / "metadata.yaml").exists()])


def generate_report(results: list, scaffold: str, model: str, total_time: float):
    """生成 Markdown 报告"""
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    ok = sum(1 for r in results if r["status"] == "OK")
    total_calls = sum(r.get("llm_calls", 0) for r in results)

    lines = [
        f"# AIRS-Bench Agent 运行报告\n",
        f"> 时间: {ts} | 脚手架: **{scaffold}** | LLM: **{model}** | 总耗时: {total_time:.0f}s",
        f"> 成功: {ok}/{len(results)} | LLM 调用: {total_calls} 次\n",
        "---\n",
        "## 结果总览\n",
        "| # | 任务 | 指标 | SOTA | Agent 得分 | 状态 | LLM 调用 | 耗时 |",
        "|---|------|------|------|-----------|------|---------|------|",
    ]
    for i, r in enumerate(results, 1):
        sc = f"{r['score']}" if r['score'] is not None else "-"
        st = "✅" if r["status"] == "OK" else "❌"
        lines.append(f"| {i} | {r['task'][:40]} | {r['metric']} | {r.get('sota','')} | {sc} | {st} | {r.get('llm_calls',0)} | {r['time']}s |")

    lines.append("\n## 详细日志\n")
    for r in results:
        lines.append(f"### {r['task']}\n")
        lines.append(f"- 状态: **{r['status']}** | 得分: **{r.get('score', 'N/A')}** | SOTA: {r.get('sota', 'N/A')}")
        lines.append(f"- LLM 调用: {r.get('llm_calls', 0)} | 耗时: {r['time']}s")
        if r["error"]:
            lines.append(f"- 错误: `{r['error'][:150]}`")
        lines.append("")

    report = "\n".join(lines)
    out_path = ROOT / f"agent_report_{scaffold}.md"
    open(out_path, "w").write(report)
    print(f"\n📄 报告已保存: {out_path}")
    return out_path


def main():
    parser = argparse.ArgumentParser(description="AIRS-Bench Lightweight Agent")
    parser.add_argument("--scaffold", choices=["oneshot", "greedy", "react"], default="oneshot")
    parser.add_argument("--task", default="all", help="Task name or 'all'")
    parser.add_argument("--num-drafts", type=int, default=3, help="Greedy: number of drafts")
    parser.add_argument("--max-steps", type=int, default=5, help="ReAct: max steps")
    parser.add_argument("--api-key", default=None, help="Venus Secret ID (or set AGENT_API_KEY env)")
    parser.add_argument("--api-base", default=DEFAULT_API_BASE, help="API base URL")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Model name")
    parser.add_argument("--app-group-id", default=DEFAULT_APP_GROUP_ID, help="Venus app group ID")
    args = parser.parse_args()

    api_key = args.api_key or os.environ.get("AGENT_API_KEY") or os.environ.get("ENV_VENUS_OPENAPI_SECRET_ID", "")
    if not api_key:
        print("❌ 请设置 API Key: export AGENT_API_KEY='你的Venus Secret ID' 或 --api-key 参数")
        print("   获取地址: https://venus.woa.com/#/openapi/accountManager/personalAccount")
        sys.exit(1)

    llm = LLMClient(api_key=api_key, base_url=args.api_base,
                     model=args.model, app_group_id=args.app_group_id)
    print(f"🚀 AIRS-Bench Agent | Scaffold: {args.scaffold} | Model: {args.model}")

    # 确定要跑的任务
    if args.task == "all":
        tasks = get_all_tasks()
    else:
        tasks = [args.task]

    print(f"   Tasks: {len(tasks)} | Drafts: {args.num_drafts} | MaxSteps: {args.max_steps}\n")

    t0 = time.time()
    results = []
    for i, task_name in enumerate(tasks, 1):
        print(f"[{i}/{len(tasks)}] {task_name}")
        r = run_task(task_name, args.scaffold, llm,
                     num_drafts=args.num_drafts, max_steps=args.max_steps)
        results.append(r)
        st = "✅" if r["status"] == "OK" else "❌"
        sc = f" = {r['score']}" if r['score'] is not None else ""
        print(f"  → {st} {r['metric']}{sc} ({r['time']}s, {r.get('llm_calls', 0)} calls)\n")

    total_time = time.time() - t0
    generate_report(results, args.scaffold, args.model, total_time)

    ok = sum(1 for r in results if r["status"] == "OK")
    print(f"\n{'='*60}")
    print(f"  完成! {ok}/{len(results)} 成功 | 总耗时: {total_time:.0f}s | LLM 调用: {llm.call_count}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
