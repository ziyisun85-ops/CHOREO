"""Read-only result export and trajectory replay for the current transition study.

--wait waits for the full worker to release its lock, then exports final results.
It never runs, repeats, selects for admission, or modifies simulation episodes.
"""
from __future__ import annotations

import argparse
import csv
import fcntl
import hashlib
import html
import json
import os
from pathlib import Path
import time
import xml.etree.ElementTree as ET

os.environ.setdefault("MPLCONFIGDIR", "/tmp/choreo_transition_matplotlib")
os.environ["OMP_NUM_THREADS"] = os.environ["OPENBLAS_NUM_THREADS"] = "1"
import numpy as np

METHODS = ("direct", "fixed_hermite", "fixed_stand_bridge", "motion_matching", "choreo")
LABELS = ("Direct", "Fixed Hermite", "Fixed Stand", "Motion Matching", "CHOREO")
ERRORS = ("sequence_mpjpe_m", "transition_mpjpe_m", "sequence_velocity_error_m_s", "transition_velocity_error_m_s")
SEAMS = ("position_jump_rad", "velocity_jump_rad_s", "window_max_abs_velocity_rad_s",
         "window_mean_abs_acceleration_rad_s2", "window_max_abs_acceleration_rad_s2")


def write_csv(path, rows):
    keys = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def mean(values):
    values = [value for value in values if value is not None]
    return float(np.mean(values)) if values else None


def cluster_ci(group):
    if len(group) not in {500, 2000}:
        return None, None
    tasks = sorted({r["task_id"] for r in group})
    values = np.array([np.mean([r["success"] for r in group if r["task_id"]==task]) for task in tasks])
    rng = np.random.default_rng(20261022)
    if len(values)==400:
        indices=np.concatenate([rng.integers(i,i+100,(2000,100)) for i in range(0,400,100)],axis=1)
    else:
        indices=rng.integers(0,len(values),(2000,len(values)))
    draws = values[indices].mean(axis=1)
    return tuple(float(x) for x in np.quantile(draws,[.025,.975]))


def tables(rows):
    summary, episodes, boundaries, edges = [], [], [], []
    for row in rows:
        episodes.append({key:row.get(key) for key in
                         ("trial_key", "method", "task_id", "seed", "sequence_length", "success", "fall",
                          "failure_category", "elapsed_s", "evidence_dir")} | row["metrics"])
        episodes[-1].update(tracker_selection=row.get("tracker_selection","gmt_g1"),
                            observed_tracker_switch_count=row.get("observed_tracker_switch_count"),
                            observed_tracker_path=json.dumps(row.get("observed_tracker_path",[])),
                            planned_tracker_path=json.dumps(row.get("planned_tracker_path",[])))
        for boundary in row["boundaries"]:
            identifier = {key:row[key] for key in ("trial_key","method","task_id","seed","sequence_length")}
            boundaries.append(identifier | {k:v for k,v in boundary.items() if k!="edges"})
            for edge in boundary.get("edges",[]):
                for trajectory in ("reference","executed"):
                    if edge.get(trajectory):
                        edges.append(identifier | dict(boundary_index=boundary["index"],
                             sample_index=edge["sample_index"],trajectory=trajectory) | edge[trajectory])
    for method in METHODS:
        for length in (2,3,5,8,"all"):
            group=[r for r in rows if r["method"]==method and (length=="all" or r["sequence_length"]==length)]
            planned=2000 if length=="all" else 500
            attempted=[b for r in group for b in r["boundaries"] if b["attempted"]]
            low,high=cluster_ci(group)
            result=dict(method=method,length=length,completed=len(group),planned=planned,
                successful=sum(r["success"] for r in group),
                SSR_pct=100*sum(r["success"] for r in group)/planned,
                SSR_observed_pct=100*sum(r["success"] for r in group)/len(group) if group else None,
                SSR_cluster_ci95_low_pct=100*low if low is not None else None,
                SSR_cluster_ci95_high_pct=100*high if high is not None else None,
                TSR_pct=100*sum(b["success"] for b in attempted)/len(attempted) if attempted else None,
                FR_pct=100*sum(r["fall"] for r in group)/planned,
                FR_observed_pct=100*sum(r["fall"] for r in group)/len(group) if group else None,
                transitions_attempted=len(attempted),
                transitions_successful=sum(b["success"] for b in attempted),
                transitions_rejected=sum(b.get("rejected",False) for b in attempted),
                transitions_not_reached=sum(not b["attempted"] for r in group for b in r["boundaries"]),
                observed_frames=sum(r["metrics"].get("observed_frames",0) for r in group),
                transition_frames=sum(r["metrics"].get("transition_frames",0) for r in group))
            result["observed_tracker_switches"]=sum(r.get("observed_tracker_switch_count",0) for r in group)
            for metric in ERRORS:
                result[metric]=mean([r["metrics"].get(metric) for r in group])
                result[metric+"_n"]=sum(r["metrics"].get(metric) is not None for r in group)
            for kind in ("resource","runtime","timeout","physical","transition_or_tracking"):
                result[kind+"_failures"]=sum(r["failure_category"]==kind for r in group)
            for trajectory in ("reference","executed"):
                relevant=[e for e in edges if e["method"]==method and e["trajectory"]==trajectory
                          and (length=="all" or e["sequence_length"]==length)]
                result[trajectory+"_edges_n"]=len(relevant)
                for metric in SEAMS:
                    result[trajectory+"_"+metric]=mean([e.get(metric) for e in relevant])
            summary.append(result)
    return summary,episodes,boundaries,edges


def figures(destination, summary, statistics):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size":10,"axes.spines.top":False,"axes.spines.right":False})
    colors=plt.get_cmap("tab10").colors
    groups=[("success_stability",["SSR_pct","TSR_pct","FR_pct"],
             ["Sequence success (%) ↑","Transition success (%) ↑","Rollouts with fall (%) ↓"]),
            ("tracking_error",list(ERRORS),["Sequence MPJPE (m) ↓","Transition MPJPE (m) ↓",
                                              "Sequence velocity error (m/s) ↓","Transition velocity error (m/s) ↓"]),
            ("boundary_discontinuity",[t+"_"+m for t in ("reference","executed") for m in SEAMS[:2]],
             ["Reference position jump (rad) ↓","Reference velocity jump (rad/s) ↓",
              "Executed position jump (rad) ↓","Executed velocity jump (rad/s) ↓"]),
            ("boundary_window_smoothness",["executed_"+m for m in SEAMS[2:]],
             ["Window peak velocity (rad/s) ↓","Window mean acceleration (rad/s²) ↓","Window peak acceleration (rad/s²) ↓"])]
    for name,metrics,titles in groups:
        fig,axes=plt.subplots(1,len(metrics),figsize=(4.2*len(metrics),3.7),squeeze=False)
        for axis,key,title in zip(axes[0],metrics,titles):
            for i,method in enumerate(METHODS):
                selected=[next(r for r in summary if r["method"]==method and r["length"]==length)
                          for length in (2,3,5,8)]
                values=[row.get(key) if row["completed"] else None for row in selected]
                axis.plot([2,3,5,8],[np.nan if v is None else v for v in values],"o-",label=LABELS[i],color=colors[i])
            axis.set(title=title,xlabel="Sequence length",xticks=[2,3,5,8])
            axis.grid(alpha=.2)
        axes[0][-1].legend(fontsize=8)
        if sum(r["completed"] for r in summary if r["length"]=="all") < 10000:
            fig.suptitle("INCOMPLETE: observed prefixes; planned-denominator rates are lower bounds",fontsize=10)
        fig.tight_layout()
        fig.savefig(destination/(name+".png"),dpi=240)
        fig.savefig(destination/(name+".pdf"))
        plt.close(fig)
    fig,axis=plt.subplots(figsize=(8,4))
    failures=["physical","transition_or_tracking","timeout","runtime","resource"]
    bottom=np.zeros(5)
    for kind in failures:
        values=[next(r for r in summary if r["method"]==method and r["length"]=="all")[kind+"_failures"] for method in METHODS]
        axis.bar(LABELS,values,bottom=bottom,label=kind)
        bottom+=values
    axis.set(ylabel="Rollouts",title="Failure classes (all planned trials retained)")
    axis.legend(fontsize=8)
    fig.tight_layout()
    for extension in ("png","pdf"):
        fig.savefig(destination/f"failure_breakdown.{extension}",dpi=240)
    plt.close(fig)
    if statistics:
        comparisons=statistics["comparisons"]
        fig,axis=plt.subplots(figsize=(7,3.6))
        for index,item in enumerate(comparisons):
            value=item["ssr_difference"]*100
            low,high=np.asarray(item["ci95"])*100
            axis.errorbar(value,index,xerr=[[value-low],[high-value]],fmt="o",capsize=4)
        axis.axvline(0,color="gray",linestyle="--")
        axis.set(yticks=range(4),yticklabels=[x["baseline"] for x in comparisons],
                 xlabel="CHOREO − baseline SSR (percentage points), paired cluster 95% CI")
        fig.tight_layout()
        for extension in ("png","pdf"):
            fig.savefig(destination/f"paired_ssr_difference.{extension}",dpi=240)
        plt.close(fig)


def parent_names(model):
    parents={}
    def walk(element,parent=None):
        name=element.get("name") if element.tag=="body" else parent
        if element.tag=="body":
            parents[name]=parent
        for child in element:
            walk(child,name)
    walk(ET.parse(model).getroot())
    return parents


def replay_cases(out, rows):
    cases=[]
    lookup={(r["task_id"],r["seed"],r["method"]):r for r in rows}
    parents=parent_names(Path(__file__).resolve().parents[2]/"assets/robots/g1/g1.xml")
    for length in (2,3,5,8):
        keys=sorted({(r["task_id"],r["seed"]) for r in rows if r["sequence_length"]==length})
        complete=[key for key in keys if all((*key,m) in lookup for m in METHODS)]
        if not complete:
            continue
        # Deterministic success and disagreement examples; no new trials or cherry-picked reruns.
        candidates=[complete[0]]
        disagreement=next((key for key in complete if len({lookup[*key,m]["success"] for m in METHODS})>1),None)
        if disagreement and disagreement not in candidates:
            candidates.append(disagreement)
        for task,seed in candidates:
            methods=[]
            for method in METHODS:
                row=lookup[task,seed,method]
                path=out/"episodes"/method/task/str(seed)/"trace.npz"
                if not path.exists():
                    continue
                with np.load(path) as trace:
                    if "p" not in trace or not len(trace["p"]):
                        continue
                    indices=np.arange(0,len(trace["p"]),5)
                    links=row["body_links"]
                    connections=[]
                    for name in links:
                        parent=parents.get(name)
                        while parent not in links and parent in parents:
                            parent=parents[parent]
                        connections.append(links.index(parent) if parent in links else -1)
                    methods.append(dict(method=method,success=row["success"],links=links,parents=connections,
                        time=trace["time"][indices].astype(float).round(3).tolist(),
                        p=trace["p"][indices].astype(float).round(4).tolist(),
                        ref=trace["ref_p"][indices].astype(float).round(4).tolist(),
                        error=np.linalg.norm(trace["p"]-trace["ref_p"],axis=-1).mean(axis=-1)[indices].astype(float).round(5).tolist()))
            cases.append(dict(task_id=task,seed=seed,length=length,methods=methods))
    return cases


def export(out):
    manifest=json.loads((out/"manifest.json").read_text())
    selection=manifest.get("tracker_selection","gmt_g1")
    destination=out/"results"
    destination.mkdir(exist_ok=True)
    rows=[json.loads(p.read_text()) for p in sorted((out/"episodes").glob("*/*/*/episode.json"))]
    if not rows:
        raise ValueError("No episode results exist")
    complete=len(rows)==10000 and len({r["trial_key"] for r in rows})==10000
    summary,episodes,boundaries,edges=tables(rows)
    for name,data in (("main_results",summary),("episodes",episodes),("boundaries",boundaries),("seams",edges)):
        write_csv(destination/(name+".csv"),data)
    import openpyxl
    book=openpyxl.Workbook(write_only=True)
    for name,data in (("Main results",summary),("Episodes",episodes),("Boundaries",boundaries),("Seams",edges)):
        sheet=book.create_sheet(name)
        keys=list(dict.fromkeys(key for row in data for key in row))
        sheet.append(keys)
        for row in data:
            sheet.append([row.get(key) for key in keys])
    book.save(destination/"experiment3_results.xlsx")
    latex=[r"\begin{tabular}{lrrrrrr}",r"\hline",
           r"Method & SSR (\%) & TSR (\%) & FR (\%) & MPJPE (m) & Trans. MPJPE (m) & Trans. VE (m/s) \\",r"\hline"]
    for row in summary:
        if row["length"]=="all":
            values=[row[k] for k in ("SSR_pct","TSR_pct","FR_pct","sequence_mpjpe_m",
                                      "transition_mpjpe_m","transition_velocity_error_m_s")]
            latex.append(row["method"].replace("_",r"\_")+" & "+" & ".join(
                "--" if v is None else f"{v:.4f}" for v in values)+r" \\")
    latex.extend([r"\hline",r"\end{tabular}"])
    (destination/"main_results.tex").write_text("\n".join(latex)+"\n")
    statistics_path=out/"paired_statistics.json"
    statistics=json.loads(statistics_path.read_text()) if statistics_path.exists() and complete else None
    figures(destination,summary,statistics)
    evaluation=[f"实验 3：{'全量完成' if complete else '未完成，仅为阶段记录'}；{len(rows)}/10000 rollout。",
        "SSR/FR 使用全部计划次数；TSR 分母含 Reject；未到达边界数量单列。",
        "误差为已观测轨迹前缀的逐 episode 均值，必须结合样本数、轨迹覆盖量和失败率阅读，不能由低误差推断高成功率。",
        f"五方法使用相同固定序列、种子、Tracker分配策略（{selection}）、机器人及扰动，所有权重冻结；Motion Matching 与 CHOREO 共享 Bridge 候选与边界检索窗。",
        "SSR 表示固定 SkillMotion 的顺序执行与跟踪通过，不是独立的语言语义或真实任务完成评估。",
        "阈值为本实验预固定口径，不代表任意 G1 动作、Tracker 或真实机器人的通用标准。"]
    if not complete:
        evaluation.insert(1,"注意：SSR_pct / FR_pct 使用计划分母，当前只是下界，不能作为最终成功率/跌倒率。SSR_observed_pct / FR_observed_pct 仅描述已完成子集；未执行长度显示缺失，不代表失败。")
    if selection=="auto":
        switches=sum(r.get("observed_tracker_switch_count",0) for r in rows)
        evaluation.append(f"实际观测到的跨Tracker切换共{switches}次；自动分配开关不等于实际发生切换。")
    if statistics:
        for item in statistics["comparisons"]:
            evaluation.append(f"CHOREO vs {item['baseline']}：SSR 差 {item['ssr_difference']*100:.2f} 个百分点，"
                f"配对95% CI [{item['ci95'][0]*100:.2f}, {item['ci95'][1]*100:.2f}]，"
                f"Holm校正 p={item['holm_adjusted_p']:.5g}；"
                f"{'支持预设主指标上的优势' if item['choreo_superior_on_primary_ssr'] else '未满足预设优势检验'}。")
        evaluation.append("结论仅适用于本任务集、库、Tracker 和扰动范围；不能据此声称普遍最优。")
    (destination/"evaluation.txt").write_text("\n".join(evaluation)+"\n")
    payload=json.dumps(dict(summary=summary,cases=replay_cases(out,rows)),ensure_ascii=False).replace("<","\\u003c")
    page='''<!doctype html><meta charset="utf-8"><title>CHOREO Experiment 3</title>
<style>body{font:15px system-ui;margin:24px;color:#172334;background:#f5f7fa}table{border-collapse:collapse;background:white}td,th{padding:9px;border:1px solid #ddd}canvas{background:white;border:1px solid #ddd}select,button,input{margin:10px;padding:5px}pre{white-space:pre-wrap}img{max-width:100%}</style>
<h1>实验 3 · 结果与真实轨迹回放</h1><pre>ASSESSMENT</pre>
<p><a href="experiment3_results.xlsx">Excel 数据表</a> · <a href="main_results.csv">主表 CSV</a> · <a href="episodes.csv">逐次结果</a> · <a href="boundaries.csv">逐边界数据</a> · <a href="seams.csv">边界平滑性</a></p>
<p>表中 SSR_pct / FR_pct 为计划分母口径，未完成时仅为下界；observed 列仅描述已完成子集。</p><label>序列长度 <select id="length"><option>all</option><option>2</option><option>3</option><option>5</option><option>8</option></select></label><div id="table"></div>
<h2>真实执行与参考轨迹</h2><p>蓝色：实际执行；灰色：参考。由保存的 MuJoCo FK 数据重建，根节点居中，10 FPS 展示；不是新仿真或原始录像。示例按任务编号选择首个完整五方法组及首个结果不一致组。失败截断原样保留。</p>
<select id="case"></select><select id="method"></select><select id="view"><option value="0,2">侧面 X/Z</option><option value="1,2">正面 Y/Z</option><option value="0,1">俯视 X/Y</option></select><button id="play">播放 / 暂停</button><br>
<input id="frame" type="range" min="0" value="0" style="width:650px"><span id="info"></span><br><canvas id="canvas" width="700" height="500"></canvas>
<h2>按序列长度比较</h2>FIGURES
<script>const data=PAYLOAD;let playing=false;const $=id=>document.getElementById(id);
function table(){const keys=['method','completed','planned','SSR_pct','SSR_observed_pct','TSR_pct','FR_pct','FR_observed_pct','sequence_mpjpe_m','transition_mpjpe_m','transition_velocity_error_m_s','transitions_not_reached'];const t=document.createElement('table');const head=t.insertRow();keys.forEach(k=>{const c=document.createElement('th');c.textContent=k;head.append(c)});data.summary.filter(r=>String(r.length)==$('length').value).forEach(r=>{const tr=t.insertRow();keys.forEach(k=>{tr.insertCell().textContent=typeof r[k]=='number'?Number(r[k].toFixed(5)):r[k]??'缺失'})});$('table').replaceChildren(t)}
data.cases.forEach((c,i)=>{const o=new Option(c.task_id+' · seed '+c.seed,i);$('case').add(o)});
function selectCase(){const c=data.cases[$('case').value];$('method').replaceChildren();if(!c)return;c.methods.forEach((m,i)=>$('method').add(new Option(m.method+(m.success?' · 成功':' · 失败'),i)));selectMethod()}
function selectMethod(){$('frame').value=0;const m=data.cases[$('case').value]?.methods[$('method').value];$('frame').max=m?m.p.length-1:0;draw()}
function draw(){const m=data.cases[$('case').value]?.methods[$('method').value];if(!m)return;const i=+$('frame').value,axes=$('view').value.split(',').map(Number),ctx=$('canvas').getContext('2d');ctx.clearRect(0,0,700,500);function skeleton(points,color){ctx.strokeStyle=color;ctx.fillStyle=color;ctx.lineWidth=3;points.forEach((p,j)=>{const a=m.parents[j]<0?[0,0,0]:points[m.parents[j]],x=350+p[axes[0]]*230,y=320-p[axes[1]]*230;ctx.beginPath();ctx.moveTo(350+a[axes[0]]*230,320-a[axes[1]]*230);ctx.lineTo(x,y);ctx.stroke();ctx.beginPath();ctx.arc(x,y,3,0,7);ctx.fill()})}skeleton(m.ref[i],'#b3bac4');skeleton(m.p[i],'#2563eb');$('info').textContent='t='+m.time[i]+' s · MPJPE='+m.error[i]+' m · '+(m.success?'完整序列通过':'该次失败，保留执行前缀')}
$('length').onchange=table;$('case').onchange=selectCase;$('method').onchange=selectMethod;$('view').onchange=draw;$('frame').oninput=draw;$('play').onclick=()=>playing=!playing;setInterval(()=>{if(playing&&+$('frame').value<+$('frame').max){$('frame').value=+$('frame').value+1;draw()}else if(playing){playing=false}},100);table();selectCase();</script>'''
    image_names=["success_stability","tracking_error","boundary_discontinuity","boundary_window_smoothness","failure_breakdown"]
    if statistics:
        image_names.append("paired_ssr_difference")
    page=page.replace("ASSESSMENT",html.escape("\n".join(evaluation))).replace("FIGURES","".join(
        f'<p><a href="{name}.pdf">PDF</a></p><img src="{name}.png">' for name in image_names)).replace("PAYLOAD",payload)
    (destination/"report.html").write_text(page)
    artifacts={str(p.name):hashlib.sha256(p.read_bytes()).hexdigest() for p in destination.iterdir()
               if p.is_file() and p.name!="export_manifest.json"}
    (destination/"export_manifest.json").write_text(json.dumps(dict(complete=complete,rollouts=len(rows),artifacts=artifacts),indent=2)+"\n")
    root=Path(__file__).resolve().parents[2]
    record=dict(phase="complete" if complete else "incomplete_worker_stopped",rollouts=len(rows),
                planned=10000,report=str(destination/"report.html"),
                artifacts=list(artifacts),scope="Read-only result analysis; no additional simulation",
                limitations="Fixed task bank/GMT/thresholds; prefix metrics require coverage and failure counts; no universal optimality claim")
    progress=root/"experiments/main_table"
    with (progress/".progress_update.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        path=progress/"progress.json"
        data=json.loads(path.read_text())
        data["transition_study_20261022_result_delivery"]=record
        temporary=path.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(data,indent=2,ensure_ascii=False)+"\n")
        temporary.replace(path)
        with (progress/"progress.md").open("a") as stream:
            stream.write(f"\n### 实验 3 自动结果交付 — {record['phase']}\n\n"
                         f"- {len(rows)}/10000 rollout；结果目录 `{destination.relative_to(root)}`。"
                         "生成 Excel/CSV/LaTeX 主表及逐 episode/边界表、PNG/PDF 科研图、评估文本和可交互真实 FK 轨迹回放。"
                         "全部只读分析，无追加仿真；未完成时报告显著标记 incomplete，不冒充最终结果。\n")
    print(json.dumps(dict(complete=complete,rollouts=len(rows),report=str(destination/"report.html"))),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir",type=Path,required=True)
    parser.add_argument("--wait",action="store_true")
    args=parser.parse_args()
    if args.wait:
        print("Waiting for full worker to finish; no simulations will be started.",flush=True)
        lock_path=args.output_dir/"workers/0/run.lock"
        while True:
            if lock_path.exists():
                with lock_path.open("a") as lock:
                    try:
                        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
                    except BlockingIOError:
                        pass
                    else:
                        break
            time.sleep(30)
    export(args.output_dir.resolve())


if __name__=="__main__":
    main()
