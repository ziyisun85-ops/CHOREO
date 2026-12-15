"""Rebuild outline tables from immutable episode records; missing metrics stay null."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
from execution_runtime.validation.assignment_metrics import sequence_assignment_quality, sequence_assignment_stability
from scripts.tools.run_outline_study import load, write
from scripts.tools.preflight_experimental_outline import METHODS


def mean(values):
    values = [v for v in values if v is not None]
    return float(np.mean(values)) if values else None


def summarize(rows, planned):
    if len(rows) > planned or len({r["trial_key"] for r in rows}) != len(rows):
        raise ValueError("Invalid/duplicate trial population")
    successes = sum(r["success"] for r in rows)
    falls = sum(bool(r.get("fall")) for r in rows)
    observed = [r for r in rows if (r.get("observed_frames") or 0) > 0]
    finished = len(rows) == planned
    boundaries = [b for r in rows for b in r.get("boundaries", [])]
    attempted = sum(b["attempted"] for b in boundaries)
    metrics = {}
    for name in ("sequence_mpjpe_m", "global_mpjpe_m", "transition_mpjpe_m", "sequence_velocity_error_m_s",
                 "transition_velocity_error_m_s", "segment_velocity_error_m_s"):
        metrics[name] = mean([r.get("metrics", {}).get(name) for r in observed])
    for kind in ("reference", "executed"):
        for field in ("position_jump_rad", "velocity_jump_rad_s", "window_max_abs_velocity_rad_s",
                      "window_mean_abs_acceleration_rad_s2", "window_max_abs_acceleration_rad_s2"):
            # Equal episode weighting; within each episode, equal boundary weighting.
            per_episode = []
            for row in rows:
                per_boundary = [mean([(e.get(kind) or {}).get(field) for e in b.get("edges", [])]) for b in row.get("boundaries", [])]
                per_episode.append(mean(per_boundary))
            metrics[kind+"_"+field] = mean(per_episode)
    return {"planned": planned, "recorded": len(rows), "missing": planned-len(rows), "complete_records": finished,
            "executed_with_observations": len(observed), "successes": successes, "falls": falls,
            "ssr_percent": 100*successes/planned if finished and observed else None,
            "fr_percent": 100*falls/planned if finished and observed else None,
            "attempted": attempted, "transition_successes": sum(b["transition_success"] for b in boundaries),
            "tsr_percent": 100*sum(b["transition_success"] for b in boundaries)/attempted if finished and attempted else None,
            "rejects": sum(b["reject"] for b in boundaries), "unreached": sum(not b["reached"] for b in boundaries),
            "classified_boundaries": len(boundaries), "failure_counts": dict(Counter(r.get("failure_category") or "unspecified" for r in rows if not r["success"])),
            "observed_frames": sum(r.get("observed_frames") or 0 for r in rows), "metrics": metrics,
            "observed_metric_episodes": len(observed),
            "success_failure_metric_groups": {name: {metric: mean([r.get("metrics", {}).get(metric) for r in observed if bool(r["success"]) == success])
              for metric in ("sequence_mpjpe_m", "global_mpjpe_m", "sequence_velocity_error_m_s")}
              for name, success in (("success", True), ("failure", False))}}


def paired(rows, tasks, manifest):
    lookup = {(r["method"], r["sequence_id"], r["seed"]): bool(r["success"]) for r in rows}
    seeds = manifest["test_seeds"]
    if any((method, t["task_id"], seed) not in lookup for method in METHODS for t in tasks for seed in seeds):
        return {"status": "Not evaluated: incomplete paired matrix", "comparisons": []}
    rng = np.random.default_rng(manifest["bootstrap_seed"])
    comparisons = []
    strata = [np.array([i for i, t in enumerate(tasks) if t["sequence_length"] == length]) for length in (2, 3, 5, 8)]
    for method in METHODS[:-1]:
        delta = np.array([np.mean([int(lookup["choreo", t["task_id"], s])-int(lookup[method, t["task_id"], s]) for s in seeds]) for t in tasks])
        draws = [float(delta[np.concatenate([rng.choice(ids, len(ids), replace=True) for ids in strata])].mean())
                 for _ in range(manifest["bootstrap_iterations"])]
        signs = rng.choice([-1., 1.], size=(manifest["randomization_iterations"], len(tasks)))
        p = (1 + np.count_nonzero(np.abs((signs*delta).mean(axis=1)) >= abs(delta.mean())-1e-12)) / (len(signs)+1)
        comparisons.append({"baseline": method, "ssr_difference_pp": float(delta.mean()*100),
                            "ci95_pp": (np.quantile(draws, [.025, .975])*100).tolist(), "p_two_sided": float(p)})
    running = 0.
    for rank, item in enumerate(sorted(comparisons, key=lambda x: x["p_two_sided"])):
        running = max(running, min(1., (4-rank)*item["p_two_sided"]))
        item.update(holm_p=running, supports_ssr_advantage=bool(item["ci95_pp"][0] > 0 and running < .05))
    return {"status": "computed", "comparisons": comparisons}


def report(out):
    m, tasks = load(out / "manifest.json"), load(out / "tasks.json")
    rows = [load(p) for p in (out / "episodes").glob("*/*/episode.json")]
    if len({r["trial_key"] for r in rows}) != len(rows):
        raise ValueError("Duplicate trial keys")
    fixed = [r for r in rows if r["phase"] == "fixed"]
    adaptive = [r for r in rows if r["phase"] == "adaptive"]
    transitions = [r for r in rows if r["phase"] == "transition"]
    result1 = {method: summarize([r for r in fixed+adaptive if r["method"] == method], 2000)
               for method in [f"fixed:{t}" for t in m["trackers"]]+["choreo"]} if (fixed or adaptive) else {}
    result3 = {method: summarize([r for r in transitions if r["method"] == method], 2000) for method in METHODS}
    for method, summary in result3.items():
        summary["by_length"] = {str(length): summarize([r for r in transitions if r["method"] == method and r["sequence_length"] == length], 500)
                                for length in (2, 3, 5, 8)}
        summary["planned_boundaries"] = 7000
        summary["unclassified_or_missing_boundaries"] = 7000-summary["classified_boundaries"]
    for method, summary in result1.items():
        summary["by_length"] = {str(length): summarize([r for r in fixed+adaptive if r["method"] == method and r["sequence_length"] == length], 500)
                                for length in (2, 3, 5, 8)}
    assignments = load(out / "assignments.json") if (out / "assignments.json").exists() else None
    quality = {"status": "Not evaluated: assignments not frozen"}
    stability = {"status": "Not evaluated: assignments not frozen"}
    if assignments:
        groups = [{s: value["tracker"] for s, value in group.items()} for group in assignments["groups"]]
        stability = sequence_assignment_stability(groups, [t["task_id"] for t in tasks], m["trackers"])
        quality = sequence_assignment_quality([{**r, "tracker_id": r["tracker"]} for r in fixed], groups[0], m["trackers"], m["test_seeds"])
    validation = [r for r in rows if r["phase"] == "validation"]
    stats = paired(transitions, tasks, m)
    phases = set(r["phase"] for r in rows)
    formal_planned = ((m["planned_validation_rollouts"] if "validation" in phases else 0)
                      + (m["planned_experiment1_rollouts"] if phases & {"fixed", "adaptive"} else 0)
                      + (m["planned_experiment3_rollouts"] if "transition" in phases else 0))
    output = {"scope": m["scope"], "run_id": m["run_id"], "experiment1": result1, "experiment2": {
        "quality": quality, "stability": stability, "validation_cost": {"planned_rollouts": m["planned_validation_rollouts"],
        "recorded_trials": len(validation), "observed_rollouts": sum((r.get("observed_frames") or 0)>0 for r in validation),
        "episode_seconds": sum(r.get("duration", 0) for r in validation), "cached_rollouts_reused": 0,
        "incremental_rollouts": 0, "incremental_policy": "all required task/bridge asset validation planned offline"}},
        "experiment3": result3, "paired_statistics": stats, "phase_counts": dict(Counter(r["phase"] for r in rows)),
        "formal_record_count": len(fixed)+len(adaptive)+len(transitions), "formal_planned": formal_planned,
        "notes": ["Missing metric values are N/A, never zero-filled.", "Rates remain N/A until the entire planned method population is recorded.",
                  "0.3m threshold has not been independently calibrated.", "All outcomes are in simulation; smoke records are excluded.",
                  "Native model, PD and control-rate differences imply a comparison of complete execution systems."]}
    destination = out / "results"
    write(destination / "results.json", output)
    (destination / "raw_formal_episodes.jsonl").write_text("".join(json.dumps(r, allow_nan=False)+"\n" for r in fixed+adaptive+transitions))
    lines = [f"# {m['run_id']} — 正文实验进度与结果", "", f"正式记录 {output['formal_record_count']} / {output['formal_planned']}；预检和验证不计入正文SSR。所有实验均为 in simulation。", "",
             "N/A 表示尚未完成或缺少观测，不表示0。0.3m阈值未独立校准。", ""]
    def display(value):
        if value is None:
            return "N/A"
        if isinstance(value, float):
            return f"{value:.6g}"
        return str(value)
    def table(title, columns, values):
        lines.extend([f"## {title}", "", "|"+"|".join(columns)+"|", "|"+"|".join(["---"]*len(columns))+"|"])
        lines.extend("|"+"|".join(display(x) for x in row)+"|" for row in values)
        lines.append("")
    table("实验1：完整序列执行", ["方法", "计划", "记录", "有观测", "成功数", "SSR%", "MPJPE(m)"],
          [[name, v["planned"], v["recorded"], v["executed_with_observations"], v["successes"], v["ssr_percent"], v["metrics"]["sequence_mpjpe_m"]] for name, v in result1.items()])
    lines += ["## 实验2：分配质量", "", f"Regret: {display(quality.get('mean_regret_pp'))} pp；Top-1: {display(quality.get('top1_hit_percent'))}%；Stability: {display(stability.get('mean_percent'))}%。",
              f"离线验证记录 {len(validation)} / {m['planned_validation_rollouts']}；新增序列验证0；缓存复用0。", ""]
    comparisons = {c["baseline"]:c for c in stats["comparisons"]}
    table("实验3 综合表", ["方法","L=2","L=3","L=5","L=8","SSR%","TSR%","FR%","全序列MPJPE","窗口MPJPE","窗口速度误差","实际Jdq","峰值速度","峰值加速度","CHOREO−基线SSR(pp)","95%CI","Holm p"],
        [[name,*[v["by_length"][str(n)]["ssr_percent"] for n in (2,3,5,8)],v["ssr_percent"],v["tsr_percent"],v["fr_percent"],
          *[v["metrics"][k] for k in ("sequence_mpjpe_m","transition_mpjpe_m","transition_velocity_error_m_s","executed_velocity_jump_rad_s","executed_window_max_abs_velocity_rad_s","executed_window_max_abs_acceleration_rad_s2")],
          *[comparisons.get(name,{}).get(k) for k in ("ssr_difference_pp","ci95_pp","holm_p")]] for name,v in result3.items()])
    table("表1：SSR", ["方法","L=2","L=3","L=5","L=8","总体"],
          [[name,*[v["by_length"][str(n)]["ssr_percent"] for n in (2,3,5,8)],v["ssr_percent"]] for name,v in result3.items()])
    table("表2：成功与稳定性", ["方法","成功数","计划","SSR%","TSR%","跌倒数","FR%"],
          [[name,*[v[k] for k in ("successes","planned","ssr_percent","tsr_percent","falls","fr_percent")]] for name,v in result3.items()])
    table("表3：跟踪误差", ["方法","全序列MPJPE","过渡MPJPE","全序列速度误差","过渡速度误差","片段速度误差"],
          [[name,*[v["metrics"][k] for k in ("sequence_mpjpe_m","transition_mpjpe_m","sequence_velocity_error_m_s","transition_velocity_error_m_s","segment_velocity_error_m_s")]] for name,v in result3.items()])
    table("表4：边界不连续性", ["方法","参考Jq","参考Jdq","实际Jq","实际Jdq"],
          [[name,*[v["metrics"][kind+"_"+field] for kind in ("reference","executed") for field in ("position_jump_rad","velocity_jump_rad_s")]] for name,v in result3.items()])
    table("表5：边界窗口平滑性", ["方法","峰值速度","平均加速度","峰值加速度"],
          [[name,*[v["metrics"]["executed_"+field] for field in ("window_max_abs_velocity_rad_s","window_mean_abs_acceleration_rad_s2","window_max_abs_acceleration_rad_s2")]] for name,v in result3.items()])
    comparisons = {c["baseline"]:c for c in stats["comparisons"]}
    table("表6：配对SSR", ["基线","SSR差(pp)","95%CI","Holm p","支持SSR优势"],
          [[name,*[comparisons.get(name,{}).get(k) for k in ("ssr_difference_pp","ci95_pp","holm_p","supports_ssr_advantage")]] for name in METHODS[:-1]])
    table("表7：过渡分母", ["方法","计划","尝试","成功","Reject","未到达","未记录/未分类"],
          [[name,*[v[k] for k in ("planned_boundaries","attempted","transition_successes","rejects","unreached","unclassified_or_missing_boundaries")]] for name,v in result3.items()])
    table("表8：失败与覆盖", ["方法","物理失败","过渡/跟踪","资源/运行时/超时","观测帧数"],
          [[name,v["failure_counts"].get("physical",0),v["failure_counts"].get("transition_or_tracking",0),
            sum(v["failure_counts"].get(k,0) for k in ("resource","runtime","timeout")),v["observed_frames"]] for name,v in result3.items()])
    (destination / "results_summary.md").write_text("\n".join(lines))
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    result = report(parser.parse_args().output_dir.resolve())
    print(json.dumps({"formal_record_count":result["formal_record_count"], "formal_planned":result["formal_planned"], "phases":result["phase_counts"]}))
