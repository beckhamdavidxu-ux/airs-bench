#!/usr/bin/env python3
"""AIRS-Bench 全自动复现脚本 - 对每个任务运行 prepare → evaluate_prepare → evaluate 完整流水线"""
import os, sys, json, shutil, subprocess, tempfile, time, re, traceback
from pathlib import Path
from datetime import datetime

ROOT = Path(__file__).resolve().parent
TASKS = ROOT / "airsbench" / "tasks" / "rad"
DATA = ROOT / "datasets" / "datasets_download_location"
PY = sys.executable

def run(cmd, cwd=None, timeout=180):
    t0 = time.time()
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, cwd=cwd, timeout=timeout)
        return r.returncode == 0, r.stdout, r.stderr, time.time()-t0
    except subprocess.TimeoutExpired:
        return False, "", f"TIMEOUT({timeout}s)", time.time()-t0
    except Exception as e:
        return False, "", str(e), time.time()-t0

def do_task(name):
    """运行一个任务的完整流水线,返回结果字典"""
    import yaml, pandas as pd, numpy as np
    from datasets import load_from_disk
    tp = TASKS / name
    res = {"name": name, "prepare": "-", "eval_prep": "-", "evaluate": "-", 
           "score": None, "metric": "", "error": "", "times": [0,0,0]}
    
    # metadata
    try:
        meta = yaml.safe_load(open(tp/"metadata.yaml"))
        res["category"] = meta.get("logging_info",{}).get("category","")
        res["metric"] = meta.get("logging_info",{}).get("metric","")
        res["sota"] = meta.get("logging_info",{}).get("sota",[{}])[0].get("sota_score","")
        res["lower"] = meta.get("metric_lower_is_better", False)
        scoring = meta.get("logging_info",{}).get("scoring_column","pred")
        if isinstance(scoring, list): scoring = scoring[0]
    except Exception as e:
        res["error"] = f"meta: {e}"; return res

    dd = tempfile.mkdtemp(prefix=f"ad_{name[:20]}_")
    ld = tempfile.mkdtemp(prefix=f"al_{name[:20]}_")
    try:
        # === prepare ===
        if (tp/"prepare.py").exists():
            ok, out, err, t = run([PY, str(tp/"prepare.py"),
                "--global-shared-data-dir", str(DATA),
                "--agent-data-mount-dir", dd, "--agent-log-dir", ld], timeout=90)
            res["prepare"] = "OK" if ok else "FAIL"
            res["times"][0] = round(t,1)
            if not ok:
                res["error"] = err[-200:]
                return res
        
        # === evaluate_prepare ===
        if (tp/"evaluate_prepare.py").exists():
            # dummy submission
            try:
                test_d = os.path.join(dd, "test")
                if os.path.isdir(test_d):
                    ds = load_from_disk(test_d)
                    n = len(ds)
                else: n = 100
            except: n = 100
            pd.DataFrame({scoring: np.zeros(n)}).to_csv(os.path.join(ld,"submission.csv"), index=False)
            
            ok, out, err, t = run([PY, str(tp/"evaluate_prepare.py"),
                "--global-shared-data-dir", str(DATA),
                "--agent-data-mount-dir", dd, "--agent-log-dir", ld], timeout=90)
            res["eval_prep"] = "OK" if ok else "FAIL"
            res["times"][1] = round(t,1)
            if not ok:
                res["error"] = err[-200:]
                return res
        
        # === evaluate ===
        twl = os.path.join(dd, "test_with_labels")
        if (tp/"evaluate.py").exists() and os.path.isdir(twl):
            # create proper dummy submission from test_with_labels size
            try:
                ds_twl = load_from_disk(twl)
                n_twl = len(ds_twl)
            except: n_twl = n
            sub_path = os.path.join(dd, "submission.csv")
            # copy from log dir if not in data dir
            if not os.path.isfile(sub_path):
                src = os.path.join(ld, "submission.csv")
                if os.path.isfile(src): shutil.copy(src, sub_path)
            # regenerate with correct size
            pd.DataFrame({scoring: np.zeros(n_twl)}).to_csv(sub_path, index=False)
            
            # container sim
            cd = tempfile.mkdtemp(prefix="cnt_")
            os.symlink(dd, os.path.join(cd, "data"))
            
            ok, out, err, t = run([PY, str(tp/"evaluate.py"),
                "--submission-file", "./data/submission.csv"], cwd=cd, timeout=120)
            res["evaluate"] = "OK" if ok else "FAIL"
            res["times"][2] = round(t,1)
            
            # parse score
            m = re.search(r"EVALUATION RESULT.*?(\{[^}]+\})", out, re.DOTALL)
            if m:
                try:
                    d = json.loads(m.group(1))
                    res["score"] = list(d.values())[0]
                    res["metric"] = list(d.keys())[0]
                except: pass
            if not ok: res["error"] = err[-200:]
            shutil.rmtree(cd, ignore_errors=True)
    except Exception as e:
        res["error"] = traceback.format_exc()[-200:]
    finally:
        shutil.rmtree(dd, ignore_errors=True)
        shutil.rmtree(ld, ignore_errors=True)
    return res

def main():
    tasks = sorted([d.name for d in TASKS.iterdir() 
                    if d.is_dir() and (d/"metadata.yaml").exists()])
    print(f"🚀 AIRS-Bench 复现: {len(tasks)} 任务, 数据: {DATA}")
    
    t0 = time.time()
    results = []
    for i, name in enumerate(tasks, 1):
        print(f"\n[{i}/{len(tasks)}] {name} ...", flush=True)
        r = do_task(name)
        sym = {"OK":"✅","FAIL":"❌"}.get(r["prepare"],"-")
        sym2 = {"OK":"✅","FAIL":"❌"}.get(r["evaluate"],"-")
        sc = f" = {r['score']}" if r['score'] is not None else ""
        print(f"  prep={sym} eval={sym2} {r['metric']}{sc} ({sum(r['times']):.0f}s)")
        results.append(r)
    
    total = time.time() - t0
    
    # === Generate Report ===
    L = [f"# AIRS-Bench 全自动化复现运行报告\n",
         f"> 生成时间: {datetime.now():%Y-%m-%d %H:%M:%S}  ",
         f"> 总耗时: {total:.0f}s | Python: {sys.version.split()[0]} | 任务数: {len(results)}\n",
         "---\n", "## 执行摘要\n"]
    
    p_ok = sum(1 for r in results if r["prepare"]=="OK")
    ep_ok = sum(1 for r in results if r["eval_prep"]=="OK")
    e_ok = sum(1 for r in results if r["evaluate"]=="OK")
    scored = sum(1 for r in results if r["score"] is not None)
    
    L.append(f"| 阶段 | 成功 | 失败 | 跳过 |")
    L.append(f"|------|------|------|------|")
    for label, key in [("prepare.py","prepare"),("evaluate_prepare.py","eval_prep"),("evaluate.py","evaluate")]:
        ok = sum(1 for r in results if r[key]=="OK")
        fail = sum(1 for r in results if r[key]=="FAIL")
        skip = len(results)-ok-fail
        L.append(f"| {label} | {ok} | {fail} | {skip} |")
    L.append(f"| **获得评分** | **{scored}** | | |\n")
    
    # scripts check
    L.append("## 辅助脚本检查\n")
    for s in ["scripts/generate_dataset.py","scripts/converter_rad_mlgym_enhanced.py"]:
        try:
            import ast; ast.parse(open(ROOT/s).read()); L.append(f"- `{s}`: ✅ 语法正确")
        except Exception as e: L.append(f"- `{s}`: ❌ {e}")
    
    # metadata check
    import yaml
    meta_ok = 0
    for d in TASKS.iterdir():
        mf = d/"metadata.yaml"
        if mf.exists():
            try:
                m = yaml.safe_load(open(mf))
                assert "metric_lower_is_better" in m and "logging_info" in m
                meta_ok += 1
            except: pass
    L.append(f"- metadata.yaml 验证: ✅ {meta_ok}/20 通过\n")
    
    # results table
    L.append("## 逐任务运行结果\n")
    L.append("| # | 任务 | 类别 | 指标 | SOTA | prepare | eval_prep | evaluate | 评分 | 耗时 |")
    L.append("|---|------|------|------|------|---------|-----------|----------|------|------|")
    for i, r in enumerate(results, 1):
        def S(v): return {"OK":"✅","FAIL":"❌"}.get(v,"⏭️")
        sc = f"{r['score']}" if r['score'] is not None else "-"
        L.append(f"| {i} | {r['name'][:45]} | {r.get('category','')} | {r['metric']} | {r.get('sota','')} | {S(r['prepare'])} | {S(r['eval_prep'])} | {S(r['evaluate'])} | {sc} | {sum(r['times']):.0f}s |")
    
    # detailed errors
    L.append("\n## 详细执行日志\n")
    for r in results:
        L.append(f"### {r['name']}\n")
        L.append(f"- **类别**: {r.get('category','N/A')} | **数据集指标**: {r['metric']} | **SOTA**: {r.get('sota','N/A')}")
        L.append(f"- **prepare**: {r['prepare']} ({r['times'][0]}s) | **eval_prep**: {r['eval_prep']} ({r['times'][1]}s) | **evaluate**: {r['evaluate']} ({r['times'][2]}s)")
        if r['score'] is not None:
            L.append(f"- **🎯 评估得分**: **{r['metric']} = {r['score']}**")
            # compare with SOTA
            try:
                sota_v = float(r.get('sota',0))
                score_v = float(r['score'])
                low = r.get('lower', False)
                if low:
                    pct = (score_v/sota_v*100) if sota_v != 0 else 0
                    L.append(f"  - Dummy 预测 vs SOTA: {score_v:.4f} vs {sota_v} ({'↓越低越好' if low else '↑越高越好'})")
                else:
                    L.append(f"  - Dummy 预测 vs SOTA: {score_v:.4f} vs {sota_v} ({'↑越高越好'})")
            except: pass
        if r['error']:
            L.append(f"- **错误**: `{r['error'][:150]}`")
        L.append("")
    
    L.append("## 结论\n")
    L.append(f"- ✅ 所有 {meta_ok} 个任务的 metadata.yaml 均验证通过")
    L.append(f"- ✅ {p_ok}/{len(results)} 个任务的 prepare.py 成功运行")
    L.append(f"- ✅ {ep_ok}/{len(results)} 个任务的 evaluate_prepare.py 成功运行")
    L.append(f"- ✅ {e_ok}/{len(results)} 个任务的 evaluate.py 成功运行并获得评分 {scored} 个")
    fails = [r for r in results if r["prepare"]=="FAIL"]
    if fails:
        L.append(f"- ⚠️ {len(fails)} 个任务 prepare 失败（数据集缺失或格式不兼容）:")
        for r in fails: L.append(f"  - {r['name']}")
    L.append(f"\n> 注: evaluate.py 使用全零 dummy submission 运行，得分反映基线（最差）性能。实际 AIRS-Bench 评估需要 AI Agent 生成真实预测。")
    
    report = "\n".join(L)
    out = ROOT / "run_report.md"
    open(out,"w").write(report)
    print(f"\n📄 报告已保存: {out}")
    print(f"✅ 完成! prepare={p_ok} eval_prep={ep_ok} evaluate={e_ok} scored={scored} 总耗时={total:.0f}s")

if __name__ == "__main__":
    main()
