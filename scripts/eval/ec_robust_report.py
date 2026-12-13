"""Common-mask trial validation, pilot decision and paired generalization reports."""
from collections import defaultdict, Counter
from fractions import Fraction
import json
import numpy as np

import analyze_ec_all as metrics
from ec_robust_plan import ec, base, PRE, OUT, PILOT, GROUPS, MODELS, read, require, sha, write
from ec_robust_worker import verify_initial


def rows_for(root, plan, model, zero=False):
    name = "zero" if zero else plan["suite"]
    digest = sha(ec.AUDIT/"plan.json" if zero else PRE/f"{name}.json")
    data = {}
    for rank in range(8):
        path = root/model/f"worker{rank}"
        done = read(path/"complete.json")
        require(done["results_sha256"] == sha(path/"results.jsonl") and done["plan_sha256"] == digest,
                "Unexpected result or schedule hash")
        if not zero:
            require(done["init_sha256"] == sha(path/"initializations.jsonl"), "Reset log changed")
        trials = plan["trials"][rank::8]
        rows = (path/"results.jsonl").read_text().splitlines()
        require(len(rows) == done["episodes"] == len(trials), "Missing or extra trials")
        for line, trial in zip(rows, trials):
            r = json.loads(line)
            tid = r["trial_id"]
            require(tid not in data and r["model_id"] == model and r["task"] == trial["task_name"]
                    and (zero or r["suite"] == name), "Duplicate or mislabeled result")
            for k in ("trial_id","record_id","trial_index","repeat_index","reset_seed","inference_seed",
                      "report_group","report_category","seen_in_current_rl_pool"):
                require(r[k] == trial[k], f"Trial identity mismatch {k}")
            info = r.pop("final_info")
            ec.terminal_accept(trial, info)
            require(r["status"] == ("invalid" if info.get("eval_invalid") else "complete")
                    and r["success"] == bool(info.get("won")) and r["environment_action_steps"] == info["step_count"],
                    "Terminal mismatch")
            if not zero and r["status"] == "complete":
                r["initial"] = verify_initial(trial, info)
            data[tid] = r
    return data


def exact_macro(rows):
    # Handle an exact tie at 20% without rounding or floating point comparisons.
    by_group = {g:defaultdict(list) for g in GROUPS}
    for r in rows.values():
        by_group[r["report_group"]][r["record_id"]].append(int(r["success"]))
    require(all(by_group.values()), "No valid episodes in a group")
    return sum(sum(Fraction(sum(v),len(v)) for v in rr.values())/len(rr) for rr in by_group.values())/3


def select(scores):
    require(set(scores) == set(PILOT), "Use only GROW and e4")
    return "middle" if all(v < Fraction(1,5) for v in scores.values()) else "hard"


def table(data):
    result = {}
    for name, rows in data.items():
        groups = {g:metrics.stats([r for r in rows.values() if r["report_group"] == g]) for g in GROUPS}
        macro = float(exact_macro(rows))
        curves = {str(b):float(np.mean([v["success_by_budget"][str(b)] for v in groups.values()]))
                  for b in (100,200,300,400,600)}
        require(abs(macro-curves["600"]) < 1e-10, "Budget endpoint differs")
        result[name] = dict(groups=groups, overall=metrics.stats(list(rows.values())),
                            macro_ASR=macro, macro_by_budget=curves)
    if set(MODELS) <= set(result):
        for label, (a,b) in {"RL150":("e4","e4b"), "EC150":("ec0","ec1")}.items():
            x,y = result[a], result[b]
            result[label] = dict(models=[a,b], macro_ASR=(x["macro_ASR"]+y["macro_ASR"])/2,
                groups={g:dict(ASR=(x["groups"][g]["ASR"]+y["groups"][g]["ASR"])/2) for g in GROUPS},
                macro_by_budget={k:(v+y["macro_by_budget"][k])/2 for k,v in x["macro_by_budget"].items()})
    return result


def delta(data):
    # Average the two RL and two EC checkpoints per record before resampling.
    # Duplicate record names in GUI remain a single bootstrap cluster.
    clusters = {g:defaultdict(lambda:defaultdict(list)) for g in GROUPS}
    for tid,r in data["e4"].items():
        d = sum(sign*int(data[m][tid]["success"]) for m,sign in
                (("ec0",1),("ec1",1),("e4",-1),("e4b",-1))) / 2
        clusters[r["report_group"]][r["task"]][r["record_id"]].append(d)
    rng = np.random.default_rng(20261213)
    sims = np.zeros(10000)
    for names in clusters.values():
        values = [[np.mean(v) for v in records.values()] for records in names.values()]
        sums, counts = np.array(list(map(sum,values))), np.array(list(map(len,values)))
        for start in range(0,len(sims),500):
            idx = rng.integers(len(sums),size=(500,len(sums)))
            sims[start:start+500] += sums[idx].sum(1)/counts[idx].sum(1)/3
    return dict(paired_task_name_stratified_CI95_pp=np.quantile(100*sims,[.025,.975]).tolist(),
                resamples=len(sims), seed=20261213, training_seed_uncertainty_included=False)


def summarize(suite, plan, data):
    kept, mask = metrics.common_cohort(data)
    stats = table(kept)
    first = next(iter(kept.values()))
    report = dict(utc=ec.stamp(), suite=suite, difficulty=plan["difficulty"], invalid=mask, models=stats,
        scheduled=plan["episodes_per_model"], retained_per_model=len(first),
        retry_episodes={m:sum(r["attempt_count"]-1 for r in rows.values()) for m,rows in data.items()},
        observed_action_steps_final_attempt={m:sum(r["environment_action_steps"] for r in rows.values())
                                             for m,rows in data.items()},
        inventory_agreement=sum(len({rows[tid]["initial"]["inventory_sha256"] for rows in kept.values()})==1
                                for tid in first),
        initial_diagnostics={m:dict(occupied=Counter(r["initial"]["occupied"] for r in rows.values()),
            tool_mismatches=sum(r["initial"]["tool_matches"] is False for r in rows.values()))
            for m,rows in kept.items()})
    if suite == "pilot":
        scores = {m:exact_macro(rows) for m,rows in kept.items()}
        require(len({r["record_id"] for r in first.values()}) == 50, "Pilot lost an entire task")
        report.update(selected=select(scores), exact_macro={m:str(v) for m,v in scores.items()})
    else:
        zero_plan = base.frozen_check()
        zero = {"zero_"+m:rows_for(base.BASE, zero_plan, m, True) for m in MODELS}
        paired, cross_mask = metrics.common_cohort({**zero, **data})
        z = table({m:paired["zero_"+m] for m in MODELS})
        rob = table({m:paired[m] for m in MODELS})
        report["paired_zero"] = dict(invalid=cross_mask, zero=z, robust=rob,
             macro_drop_pp={m:100*(z[m]["macro_ASR"]-rob[m]["macro_ASR"]) for m in z})
        report["EC150_minus_RL150"] = dict(pp=100*(stats["EC150"]["macro_ASR"]-stats["RL150"]["macro_ASR"]),
                                           **delta(kept))
    folder = OUT/suite
    lines = [f"# OpenHA {suite}", "", f"每个模型保留 {len(first)} / {plan['episodes_per_model']} 局。三类等权，组内按清单记录等权。", "",
             "| 模型 | 采集 % | GUI % | 战斗 % | 宏平均 % | 配对 zero 下降 pp |",
             "|---|---:|---:|---:|---:|---:|"]
    for name,s in stats.items():
        values = [s["groups"][g]["ASR"] for g in GROUPS] + [s["macro_ASR"]]
        drop = "—" if suite=="pilot" else f"{report['paired_zero']['macro_drop_pp'][name]:+.2f}"
        lines.append("| "+name+" | "+" | ".join(f"{v*100:.2f}" for v in values)+" | "+drop+" |")
    if suite == "pilot":
        lines.extend(["", f"正式评测选择 {report['selected']}。试跑数据单列。"])
    else:
        d = report["EC150_minus_RL150"]
        lo,hi = d["paired_task_name_stratified_CI95_pp"]
        lines.extend(["",f"EC150 比 RL150 高 {d['pp']:+.2f} 个百分点，按任务名分层重采样的 95% 区间为 [{lo:.2f}, {hi:.2f}]。",
                      "下降按两个难度共同有效的局计算。ecL 单列，区间未涵盖重新训练的波动。"])
    lines.extend(["","## 步数预算下的宏平均成功率（%）","","| 模型 | 100 | 200 | 300 | 400 | 600 |","|---|---:|---:|---:|---:|---:|"])
    for name,s in stats.items():
        lines.append("| "+name+" | "+" | ".join(f"{v*100:.2f}" for v in s["macro_by_budget"].values())+" |")
    (folder/"table.md").write_text("\n".join(lines)+"\n")
    write(folder/"analysis.json", report)
    return report
