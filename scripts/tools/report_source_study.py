"""Export the historical source study (protocol heterogeneous_skill_execution_20261024_v3).

HISTORICAL / INTERNAL. This renders the October-2026 single-skill library
audit, which was executed with the 23-DoF GMT controller before the paper's
29-DoF tracker set was fixed. It is NOT one of the paper's experiments and no
paper table or figure is produced from it. The paper uses only this run's
frozen asset list (``assets.json``, ``valid == true`` -> 3,102 assets:
2,950 Motion / 76 RL / 76 Generate; see ``experiments/TRAJECTORY_SCOPE_3102.md``).
The Chinese narrative below describes that historical run as executed and is
kept verbatim for provenance.

Reads frozen evidence only. It never loads a controller or advances simulation.
"""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import html
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from urllib.parse import urlparse, parse_qs
import zipfile

os.environ.setdefault("MPLCONFIGDIR", "/tmp/choreo_source_report_matplotlib")
for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[key] = "1"
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.tools.report_transition_study import parent_names, write_csv

GROUPS = ("motion", "rl", "generate")
LABELS = {"motion": "Motion", "rl": "RL Rollout", "generate": "Generate"}
COLORS = ["#2563eb", "#e68a2e", "#269b82"]
METRICS = ("mpjpe_m", "global_mpjpe_m", "velocity_error_mps")


def read(path):
    return json.loads(Path(path).read_text())


def dump(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def mean(values):
    values = [v for v in values if v is not None]
    return float(np.mean(values)) if values else None


def collect(out):
    manifest, summary, verified = [read(out / n) for n in ("manifest.json", "summary.json", "final_verification.json")]
    assert read(out / "completed.json")["completed"]
    rows = []
    for p in sorted(out.glob("workers/*/raw.jsonl")):
        rows.extend(json.loads(line) for line in p.open())
    assert len(rows) == manifest["planned_rollouts"] == len({r["trial_key"] for r in rows})
    lookup = {(a["source"], a["asset_id"]): a for a in read(out / "assets.json")}
    episodes, assets, metadata_records = [], [], []
    by_asset = defaultdict(list)
    for r in rows:
        item = {k: r.get(k) for k in ("trial_key", "source", "asset_id", "seed", "selected_tracker", "success",
                 "completed", "fall", "failure_category", "native_success", "native_failure_reason",
                 "expected_control_steps", "observed_control_steps", "coverage", "elapsed_s")}
        item.update(r["metrics"])
        item.update({"native_"+k: v for k, v in (r.get("native_metrics") or {}).items()})
        a = lookup[r["source"], r["asset_id"]]
        item["action_id"] = a.get("action_id")
        item["trace_path"] = str((out / "episodes" / r["source"] / r["asset_id"] / str(r["seed"]) / "trace.npz").resolve())
        item["episode_path"] = str(Path(item["trace_path"]).with_name("episode.json"))
        assert Path(item["trace_path"]).is_file()
        episodes.append(item)
        by_asset[r["source"], r["asset_id"]].append(item)
    import yaml
    for key, a in lookup.items():
        metadata = yaml.load((Path(a["directory"]) / "metadata.yaml").read_text(), Loader=yaml.CSafeLoader)
        metadata_records.append(dict(asset_id=key[1], source=key[0], metadata=metadata))
        source = metadata["source"]
        rs = by_asset[key]
        if a["valid"]:
            assert sorted(r["seed"] for r in rs) == sorted(manifest["seeds"])
        item = dict(source=key[0], asset_id=key[1], action_id=a.get("action_id", metadata["identity"].get("action_id")),
            valid=a["valid"], structure_error=a.get("structure_error"), selected_tracker=a.get("selected_tracker"),
            source_type=source["type"], source_adapter=source.get("adapter", ""),
            source_model=source.get("metadata", {}).get("source_model", ""), original_asset=source["original_asset"],
            original_directory=a["original_directory"], frozen_directory=a["directory"],
            original_dof=metadata["identity"]["dof"], reference_frames=a.get("frames"), fps=a.get("fps"),
            duration_s=a.get("duration_s"), trials=len(rs), successes=sum(r["success"] for r in rs),
            falls=sum(r["fall"] for r in rs), esr_percent=100*mean([r["success"] for r in rs]) if rs else None,
            fall_rate_percent=100*mean([r["fall"] for r in rs]) if rs else None)
        for metric in (*METRICS, "e_max_m", "root_velocity_error_mps", "coverage", "elapsed_s",
                       "native_foot_sliding_mean_mps", "native_joint_limit_violation_frame_ratio"):
            item[metric] = mean([r.get(metric) for r in rs])
        assets.append(item)
    sources, seeds, failures, provenance = [], [], [], []
    for group in GROUPS:
        g = summary["groups"][group]; v = verified["groups"][group]
        r = [r for r in episodes if r["source"] == group]
        item = {k:g[k] for k in ("candidates", "structure_valid", "planned_rollouts", "recorded", "esr_percent", "fall_rate_percent", "observed_falls")}
        item.update(source=group, successes=sum(x["success"] for x in r), csr=None, conversion_time_s=None,
                    **g["action_balanced_observed_prefix_metrics"])
        for k, ci in v["asset_cluster_bootstrap_ci95"].items():
            item[k+"_ci95_low"], item[k+"_ci95_high"] = ci
        item["bootstrap_warning"] = v.get("bootstrap_warning")
        sources.append(item)
        for seed in manifest["seeds"]:
            subset = [x for x in r if x["seed"] == seed]
            seeds.append(dict(source=group, seed=seed, trials=len(subset), successes=sum(x["success"] for x in subset),
                esr_percent=100*mean([x["success"] for x in subset]), falls=sum(x["fall"] for x in subset),
                **{k:mean([x.get(k) for x in subset]) for k in METRICS}))
        count = Counter(x["failure_category"] for x in r if not x["success"])
        for reason, n in count.items():
            failures.append(dict(source=group, reason=reason, count=n, percent_of_failed=100*n/sum(count.values()),
                                 percent_of_planned=100*n/len(r)))
        for adapter, n in Counter(a["source_adapter"] for a in assets if a["source"] == group).items():
            provenance.append(dict(source=group, source_adapter=adapter, stored_assets=n,
                                   note="Adapter provenance category; not a count of distinct trained models"))
        assert item["recorded"] == len(r) and item["successes"] == v["successes"]
        for metric in METRICS:
            val = mean([a[metric] for a in assets if a["source"]==group and a["valid"]])
            assert np.isclose(val,item[metric],rtol=1e-10)
    sensitivity = []
    for cutoff in (.05,.1,.15,.2,.25,.3,.35,.4,.5):
        for group in GROUPS:
            r = [r for r in episodes if r["source"]==group]
            successes = sum(x["completed"] and not x["fall"] and x["e_max_m"]<=cutoff for x in r)
            sensitivity.append(dict(source=group, threshold_m=cutoff, successes=successes, trials=len(r),
                                    esr_percent=100*successes/len(r), analysis="Retrospective sensitivity, not held-out calibration"))
            if cutoff==.3:
                assert successes==sum(x["success"] for x in r)
    return dict(manifest=manifest, verified=verified, rows=rows, episodes=episodes, assets=assets, metadata_records=metadata_records,
                sources=sources,seeds=seeds,failures=failures,provenance=provenance,sensitivity=sensitivity)


def make_figures(destination, data):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size":10,"axes.spines.top":False,"axes.spines.right":False,"pdf.fonttype":42})
    paths=[]
    def save(fig,name):
        fig.tight_layout()
        for ext in ("png","pdf","svg"):
            fig.savefig(destination/f"{name}.{ext}",dpi=300,bbox_inches="tight")
        plt.close(fig);paths.append(name)
    fig,axes=plt.subplots(1,2,figsize=(9,3.6))
    for axis,key,label in zip(axes,("esr_percent","fall_rate_percent"),("Execution success (%)","Fall rate (%)")):
        values=[r[key] for r in data["sources"]]
        axis.bar([LABELS[g] for g in GROUPS],values,color=COLORS,width=.55)
        for i,value in enumerate(values):axis.text(i,value+.7 if key=="esr_percent" else value+.04,f"{value:.2f}%",ha="center")
        axis.set_ylabel(label);axis.set_ylim(0,108 if key=="esr_percent" else max(values)*1.25+.15);axis.grid(axis="y",alpha=.15)
    save(fig,"fig01_success_and_falls")
    fig,axes=plt.subplots(1,3,figsize=(12,3.6))
    for axis,key,label in zip(axes,METRICS,("MPJPE (m)","Global MPJPE (m)","Body velocity error (m/s)")):
        values=[r[key] for r in data["sources"]]
        errors=np.array([[r[key]-r[key+"_ci95_low"] for r in data["sources"]],
                         [r[key+"_ci95_high"]-r[key] for r in data["sources"]]])
        axis.bar([LABELS[g] for g in GROUPS],values,color=COLORS,yerr=errors,capsize=4,width=.55)
        axis.set_ylabel(label);axis.grid(axis="y",alpha=.15)
    save(fig,"fig02_tracking_means_ci95")
    fig,axes=plt.subplots(1,3,figsize=(12,3.6))
    for axis,key,label in zip(axes,METRICS,("MPJPE (m)","Global MPJPE (m)","Body velocity error (m/s)")):
        vals=[np.array([a[key] for a in data["assets"] if a["source"]==g and a["valid"]]) for g in GROUPS]
        boxes=axis.boxplot(vals,labels=[LABELS[g] for g in GROUPS],patch_artist=True,showfliers=True,
                           flierprops={"markersize":2,"alpha":.3})
        for box,color in zip(boxes['boxes'],COLORS):box.set_facecolor(color);box.set_alpha(.6)
        axis.set_ylabel(label);axis.grid(axis="y",alpha=.15)
    save(fig,"fig03_asset_error_distributions")
    fig,axes=plt.subplots(1,2,figsize=(10,3.6))
    vals=[sum(r["failure_category"]==k for r in data["episodes"]) for k in ("physical","tracking")]
    axes[0].bar(["Fall / physical","Tracking threshold"],vals,color=["#e45b60","#e6aa3b"])
    for i,n in enumerate(vals):axes[0].text(i,n+5,str(n),ha="center")
    axes[0].set_ylabel("Failed rollouts (Motion cohort)")
    for group,color in zip(GROUPS,COLORS):
        values=np.sort([r['e_max_m'] for r in data['episodes'] if r['source']==group])
        axes[1].plot(values,np.arange(1,len(values)+1)/len(values),color=color,label=LABELS[group])
    axes[1].axvline(.3,color='#a94448',linestyle='--',label='Frozen candidate threshold 0.3 m')
    axes[1].set(xlabel='Maximum frame MPJPE (m)',ylabel='Empirical CDF',xlim=(0,.6));axes[1].legend(fontsize=7)
    save(fig,"fig04_failures_and_max_error")
    fig,axes=plt.subplots(1,2,figsize=(10,3.6))
    for group,color in zip(GROUPS,COLORS):
        rows=[r for r in data['seeds'] if r['source']==group]
        axes[0].plot([str(r['seed']) for r in rows],[r['esr_percent'] for r in rows],'o-',label=LABELS[group],color=color)
        rows=[r for r in data['sensitivity'] if r['source']==group]
        axes[1].plot([r['threshold_m'] for r in rows],[r['esr_percent'] for r in rows],'o-',color=color)
    axes[0].set(xlabel='Frozen execution seed',ylabel='Execution success (%)',ylim=(90,101));axes[0].legend(fontsize=8)
    axes[1].axvline(.3,color='gray',linestyle='--');axes[1].set(xlabel='Retrospective threshold (m)',ylabel='Execution success (%)',ylim=(0,103))
    save(fig,"fig05_seeds_and_posthoc_sensitivity")
    return paths


def trace_payload(out, row, max_frames=700):
    path=out/'episodes'/row['source']/row['asset_id']/str(row['seed'])/'trace.npz'
    with np.load(path,allow_pickle=False) as trace:
        actual,target=trace['executed_world_body_pos'].astype(float),trace['reference_world_body_pos'].astype(float)
        names=trace['body_names'].astype(str).tolist();dt=float(trace['dt'])
    parents=parent_names(ROOT/'assets/robots/g1/g1.xml');edges=[]
    for name in names:
        parent=parents.get(name)
        while parent not in names and parent in parents:parent=parents[parent]
        edges.append(names.index(parent) if parent in names else -1)
    relative=actual-actual[:,0:1];refrelative=target-target[:,0:1]
    error=np.linalg.norm(relative[:,1:]-refrelative[:,1:],axis=-1).mean(axis=1)
    indices=np.unique(np.linspace(0,len(actual)-1,min(max_frames,len(actual))).astype(int))
    return dict(trial_key=row['trial_key'],source=row['source'],asset_id=row['asset_id'],seed=row['seed'],
        success=bool(row['success']),failure=row.get('failure_category'),coverage=row['coverage'],
        dt=dt,body_names=names,parents=edges,time_s=(indices*dt).round(4).tolist(),
        executed=actual[indices].round(5).tolist(),reference=target[indices].round(5).tolist(),
        error_m=error[indices].round(6).tolist(),original_frames=len(actual))


def select_cases(data):
    cases=[]
    for group in GROUPS:
        candidates=sorted([a for a in data['assets'] if a['source']==group and a['valid']],key=lambda a:(a['mpjpe_m'],a['asset_id']))
        asset=candidates[len(candidates)//2]
        row=next(r for r in data['episodes'] if r['asset_id']==asset['asset_id'] and r['seed']==11)
        cases.append((f'{LABELS[group]} median asset MPJPE / seed 11',row))
    for reason in ('physical','tracking'):
        row=max((r for r in data['episodes'] if r['failure_category']==reason),key=lambda r:(r['e_max_m'],r['trial_key']))
        cases.append((f'Motion {reason} failure: largest E_max',row))
    row=max((r for r in data['episodes'] if r['source']=='generate'),key=lambda r:(r['e_max_m'],r['trial_key']))
    cases.append(('Generate: largest E_max (still passed)',row))
    return cases


def replay_figures_and_videos(out,destination,cases):
    import matplotlib.pyplot as plt
    from PIL import Image,ImageDraw,ImageFont
    payloads=[];case_rows=[]
    fig,axes=plt.subplots(2,3,figsize=(12,6.5))
    font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',16)
    for axis,(label,row) in zip(axes.flat,cases):
        payload=trace_payload(out,row);payload['selection_rule']=label;payloads.append(payload)
        axis.plot(payload['time_s'],payload['error_m'],color='#2563eb');axis.axhline(.3,color='#cc5555',linestyle='--')
        axis.set(title=label,xlabel='Reference time (s)',ylabel='Frame MPJPE (m)');axis.grid(alpha=.15)
        stem='replay_'+str(len(payloads)).zfill(2)
        dump(destination/(stem+'.json'),payload)
        p=payload
        # FK reconstruction only. One shared translation preserves global drift.
        actual=np.asarray(p['executed']);target=np.asarray(p['reference'])
        relative=actual-actual[:,0:1];refrelative=target-target[:,0:1]
        frames=np.searchsorted(p['time_s'],np.arange(0,p['time_s'][-1]+1e-8,.08)).clip(0,len(actual)-1)
        command=['ffmpeg','-y','-loglevel','error','-f','rawvideo','-pixel_format','rgb24','-video_size','960x640','-framerate','12.5','-i','-',
                 '-an','-c:v','libx264','-threads','1','-pix_fmt','yuv420p','-movflags','+faststart',str(destination/(stem+'.mp4'))]
        process=subprocess.Popen(command,stdin=subprocess.PIPE,stderr=subprocess.PIPE)
        for i in frames:
            im=Image.new('RGB',(960,640),'#f5f7fb');draw=ImageDraw.Draw(im)
            draw.text((24,18),label,fill='#172334',font=font)
            draw.text((24,48),f"{p['asset_id']} | seed {p['seed']} | {'PASS' if p['success'] else 'FAIL: '+p['failure']}",fill='#172334',font=font)
            draw.text((24,78),f"Recorded FK replay (not a new simulation) | t={p['time_s'][i]:.2f}s | MPJPE={p['error_m'][i]:.4f}m",fill='#172334',font=font)
            for offset,axes_pair,title in [(250,(0,2),'Side X/Z - root-relative'),(710,(1,2),'Front Y/Z - root-relative')]:
                draw.text((offset-180,130),title,fill='#172334',font=font)
                for points,color in [(refrelative[i],'#a0a8b6'),(relative[i],'#2563eb')]:
                    for j,parent in enumerate(p['parents']):
                        if parent<0:continue
                        xy=lambda q:(offset+q[axes_pair[0]]*240,380-q[axes_pair[1]]*240)
                        draw.line([xy(points[parent]),xy(points[j])],fill=color,width=5)
            draw.line([(35,585),(925,585)],fill='#d5dce5',width=1)
            ex=np.asarray(p['error_m']);scale=max(.35,float(ex.max())*1.1)
            pts=[(35+j/max(1,len(ex)-1)*890,585-v/scale*110) for j,v in enumerate(ex)]
            if len(pts)>1:draw.line(pts,fill='#7892b0',width=2)
            x=35+i/max(1,len(ex)-1)*890;draw.line([(x,470),(x,590)],fill='#2563eb',width=2)
            draw.text((35,608),'Gray: reference | Blue: executed | Failure prefixes end at their recorded stop',fill='#172334',font=font)
            process.stdin.write(im.tobytes())
        process.stdin.close();error=process.stderr.read();code=process.wait()
        if code:raise RuntimeError(error.decode())
        case_rows.append(dict(selection_rule=label,trial_key=row['trial_key'],source=row['source'],asset_id=row['asset_id'],
                             seed=row['seed'],success=row['success'],failure=row['failure_category'],video=stem+'.mp4',trace=stem+'.json'))
    fig.tight_layout()
    for ext in ('png','pdf','svg'):fig.savefig(destination/('fig06_recorded_case_errors.'+ext),dpi=300,bbox_inches='tight')
    plt.close(fig)
    return payloads,case_rows


def make_report(data,case_rows):
    m=data['manifest'];s=data['sources'];v=data['verified']
    blocks=[]
    def add(kind,text=None,**kw):blocks.append(dict(kind=kind,text=text,**kw))
    def table(headers,rows):add('table',headers=headers,rows=rows)
    add('title','历史内部报告：异构 SkillMotion 单技能执行（GMT，非论文实验）')
    add('p','历史内部审阅版 · 2026-10-26 · 协议 heterogeneous_skill_execution_20261024_v3。本报告早于论文的 29-DoF tracker 设定，执行器为 23-DoF GMT；论文仅引用本次冻结的 3,102 资产清单，不引用本报告的任何执行结果。')
    add('h1','1. 主要发现与研究范围')
    add('p','在冻结的 G1 SkillMotion 库中，3,103 个存量资产接受统一结构复核，3,102 个资产进入五种子独立执行，共完成 15,510 次 rollout。Motion、RL Rollout、Generate 的执行成功率分别为 95.67%、100% 和 100%。所有资产均由现有自主分配流程选择 GMT，未进行失败后换 Tracker 重试。')
    add('p','本报告覆盖原方案的“已转换资产执行能力”部分。没有重新生成全部原始候选，也没有从缺失的 AMASS/LAFAN 等原始输入重做全量转换，因此 CSR 与 Conversion Time 不可计算。存量结构复核通过率不等于转换成功率；本轮也不是实验 2 的多 Tracker 对照。')
    add('h1','2. 数据集、样本单位与来源')
    table(['来源','存量资产','结构有效','Rollout','独立种子/资产'],[[LABELS[r['source']],r['candidates'],r['structure_valid'],r['recorded'],5] for r in s])
    add('p','样本单位是具体资产 ID，不是不同策略/模型的数量，也不保证不同资产具有不同语义。正式清单合并分类库、当前主库与历史实验最终 50 个 RL 和 50 个 MDM 资产；按资产 ID 合并并优先使用主库版本，排除历史中间版本与主库重导入副本。并未按轨迹内容或共同父资源完全去重，推断范围限于这些资产。')
    add('p','新增的四个 MotionBricks 资产依据 source_model 和生成配置归入 Generate。旧 metadata 中被标记为 diffusion_generated 的 31 个 OpenHE 重定向数据集资产归入 Motion。Generate 还包含优化生成与 VLA/控制器混合链输出，不能将整组称为单一文本扩散模型。provenance.csv 和 assets.csv 保留原始标签、适配器与分类关系。')
    invalid=[a for a in data['assets'] if not a['valid']]
    table(['排除的存量资产','分组','原因'],[[a['asset_id'],a['source'],a['structure_error']] for a in invalid])
    add('p','唯一排除项是明确标注的 synthetic/placeholder fixture；其记录仍保留。后续 639 次实际执行失败全部计入分母。Motion、RL、Generate 的语义/时长/来源覆盖不同，三个来源之间不是同一任务上的配对对照。')
    add('h1','3. 冻结协议与执行设置')
    settings=[['机器人/物理环境','Unitree G1 MuJoCo；实际执行全部为 GMT'],['策略权重 SHA256','bf965da77571a5bb0dbb291b349b387a258c1b34cb86173cc7502f9ec2015755'],
        ['仓库 commit',m['git_commit']],['未提交修改','worktree.patch 与 worktree_status.txt；不能仅凭 commit 复现'],
        ['种子',', '.join(map(str,m['seeds']))],['初始化','参考首帧位姿及所保存的首帧速度；xy Root 速度叠加 N(0,0.01 m/s) 固定种子噪声'],
        ['技能范围','完整参考；无准备段、无技能间过渡、无恢复/换策略重试；末端 lookahead hold'],['并行与设备','CPU 单 worker；OMP/MKL/OPENBLAS/NUMEXPR=1；无 GPU，无训练/测试时梯度更新'],
        ['控制与仿真','GMT 控制 50 Hz，仿真 1000 Hz，decimation=20；参考输入由运行时归一化'],
        ['完成步数','ceil(((N−1)/fps)/control_dt)，与 GMT 实际 sampler 一致；每次观测步数必须等于该值'],
        ['评价链接','23 个具名铰接 body link；Root 用于定义原点而不计入 J；不做 yaw 对齐'],
        ['关节覆盖限制','运行时可读取 29 关节参考，但 GMT 投影执行其 23 关节合同；腕关节不是本次保真性指标的独立评价项'],
        ['跌倒口径','Root 高度<0.20 m 或 Root 倾角>75° 连续5个控制帧；同时保留 native fall termination。接触仅作诊断，未单独作为非法接触否决项'],
        ['超时/资源','600 s/episode；磁盘和可用内存5 GiB保留线；资源/运行时错误记录后停止，不覆盖失败'],
        ['候选误差阈值','E_max ≤ 0.3 m；未完成独立验证集校准，不能写作已验证的通用 G1 标准']]
    table(['项目','实际设置'],settings)
    add('p','所有逐次输入、checkpoint、profile、模型和源码快照均固定哈希。v1 在推进物理前遇到默认 profile 路径错误；v2 发现完成帧数统计口径偏差。两版证据独立保留，均未并入 v3。v3 重新执行整个冻结 cohort，而非只补跑失败样本。')
    add('h1','4. 指标定义与统计口径')
    for text in ['Root-relative MPJPE：r(t,j)=p(t,j)−p(t,root)，e_t=mean_j ||r_exec−r_ref||₂；MPJPE=mean_t e_t，E_max=max_t e_t。坐标轴仍为世界轴，未移除朝向误差。',
                 'G-MPJPE：mean_(t,j) ||p_exec(t,j)−p_ref(t,j)||₂，使用相同23个链接，保留 Root 整体平移误差。',
                 'Velocity Error：对 Root-relative body 位置按实际控制 Δt 做前向差分，再对 body 与时间求欧氏误差均值；单位 m/s。它不同于原 Runtime 中的 Root velocity_error。',
                 'ESR=成功 rollout/全部计划 rollout；成功要求完整执行、无跌倒、原生执行通过且 E_max≤0.3 m。FR=至少一次跌倒 rollout/全部计划 rollout。',
                 '先对每个资产的五个种子求平均，再对同来源资产求平均。误差包括失败时实际观察到的前缀；未执行帧不补零、不补参考、不外推。必须联合失败率和 coverage 阅读误差。',
                 '95% CI 使用最终核验中以资产为 cluster 的2,000次 bootstrap（保留同一资产五种子）。相同父动作/模型之间可能相关，本 CI 未进一步按父资源聚类。RL/Generate 全通过时成功率 bootstrap 退化为100%–100%，这不是对真实成功概率必为100%的证明。']:
        add('p',text)
    add('h1','5. 完整执行结果')
    table(['来源','成功/总次数','ESR %','FR %','MPJPE m','G-MPJPE m','速度误差 m/s'],[
        [LABELS[r['source']],f"{r['successes']}/{r['recorded']}",f"{r['esr_percent']:.4f}",f"{r['fall_rate_percent']:.4f}",
         f"{r['mpjpe_m']:.6f}",f"{r['global_mpjpe_m']:.6f}",f"{r['velocity_error_mps']:.6f}"] for r in s])
    for name,caption in [('fig01_success_and_falls','图1：全量执行成功率与跌倒率。注意三组样本规模与动作内容不同。'),
                         ('fig02_tracking_means_ci95','图2：按资产平均的跟踪指标及资产 cluster bootstrap 95% CI；包含失败前缀。'),
                         ('fig03_asset_error_distributions','图3：每个资产五种子均值的分布；显示离群值，不只报告总体均值。')]:add('image',caption,path=name+'.png')
    table(['来源','MPJPE 95% CI m','G-MPJPE 95% CI m','速度误差 95% CI m/s'],[
        [LABELS[g]]+[f"[{v['groups'][g]['asset_cluster_bootstrap_ci95'][k][0]:.6f}, {v['groups'][g]['asset_cluster_bootstrap_ci95'][k][1]:.6f}]" for k in METRICS] for g in GROUPS])
    add('p','Motion ESR 的资产 cluster bootstrap 95% CI 为 [94.94%, 96.33%]。RL 与 Generate 的观测结果均为380/380，但每组只有76个资产且共同策略/生成器之间可能相关，因此不能把380次视为380个独立的新技能。')
    add('h1','6. 失败、覆盖率与种子稳定性')
    table(['来源','主要失败原因','次数','失败内占比 %','全部执行占比 %'],[[r['source'],r['reason'],r['count'],f"{r['percent_of_failed']:.3f}",f"{r['percent_of_planned']:.3f}"] for r in data['failures']])
    add('p','Motion 共639次失败，其中392次跌倒/物理失败，247次完整执行但最大帧误差超限。RL与Generate本轮无失败。失败类别按主要原因互斥统计；不能据此断言跌倒试次从未同时超出跟踪阈值。失败记录、对应资产与五种子结果全部保留于 failures.csv/episodes.csv。')
    table(['来源','种子','成功/总次数','ESR %','跌倒次数'],[[LABELS[r['source']],r['seed'],f"{r['successes']}/{r['trials']}",f"{r['esr_percent']:.3f}",r['falls']] for r in data['seeds']])
    add('image','图4：失败数量与 E_max 经验分布。',path='fig04_failures_and_max_error.png')
    add('image','图5：五种子统计与事后阈值敏感性；右图使用已有轨迹重算，不是独立校准，不据其选择新阈值。',path='fig05_seeds_and_posthoc_sensitivity.png')
    add('h1','7. 实际动作可视化与可复查案例')
    add('p','网页提供全部15,510次试次的筛选与轨迹加载。灰色参考、蓝色实际；可选择侧面、正面、俯视以及Root相对/世界位置模式，拖动帧并查看误差曲线。六个离线示例和MP4由存盘的真实FK轨迹重建，不是新仿真或原始相机录像；失败按记录处终止，不补全。')
    table(['案例选择规则','资产 ID','种子','结果','视频'],[[r['selection_rule'],r['asset_id'],r['seed'],'通过' if r['success'] else r['failure'],r['video']] for r in case_rows])
    add('image','图6：上述六个实际试次的逐帧 MPJPE。案例按预先说明的排序规则选取，仅用于诊断，不是额外性能证据。',path='fig06_recorded_case_errors.png')
    add('h1','8. 可用于论文的表述')
    add('p','中文结果段（保留范围限定）：在冻结的 Unitree G1 SkillMotion 资产集合上，我们对2,950个Motion资产、76个RL rollout资产及76个生成资产分别采用五个固定执行种子进行单技能测试，共15,510次MuJoCo rollout。现有Tracker分配流程为本批资产全部选择GMT，测试过程中不进行训练或失败后策略切换。在预固定的候选 E_max≤0.3 m 成功规则下，三组执行成功率分别为95.67%、100%和100%；Root-relative MPJPE分别为0.0515、0.0220和0.0200 m。结果支持这些已转换异构资产在当前执行接口中的复用能力，但不构成三种来源在相同任务上的优劣比较。')
    add('p','English draft: We evaluated a frozen collection of 2,950 motion assets, 76 RL-rollout assets, and 76 generated assets using five fixed execution seeds per asset, yielding 15,510 single-skill MuJoCo rollouts. The existing assignment procedure selected GMT for every asset, without test-time learning or post-failure controller retries. Under the pre-fixed candidate criterion of maximum frame-wise root-relative MPJPE not exceeding 0.3 m, execution success rates were 95.67%, 100%, and 100%, respectively. Mean root-relative MPJPE values were 0.0515, 0.0220, and 0.0200 m. Errors include observed prefixes of failed executions. These results demonstrate reuse of the evaluated converted assets within the current execution interface; the unequal source cohorts do not establish superiority of one source family over another. The candidate threshold has not been independently calibrated.')
    add('p','建议论文表名：Single-Skill Execution of Existing Heterogeneous SkillMotion Assets。CSR与Conversion Time列应填“Not measured / —”，不能填100%、0或结构复核率；也不能写“六种Tracker对照”“统一生成模型优越性”“全29关节保真通过”或“真机验证”。')
    add('h1','9. 全部数据、复现与尚缺项目')
    for text in ['experiment1_all_data.xlsx：主表、全部15,510次执行、3,103个存量资产、639次失败、种子、来源适配路径及事后敏感性。CSV/JSONL提供相同结果的机器可读版本。asset_metadata_full.jsonl另保留全部原始资产元数据（包括嵌套来源、权重哈希和既有审核信息）。',
                 'episodes_full.jsonl：逐行保留原始worker记录；trace_index.csv列出全部15,510个原始trace.npz与episode.json绝对路径。轨迹仍保存在上级 episodes/，没有为了方便展示而改写或丢弃失败。',
                 '完整证据目录：'+str(Path(data['episodes'][0]['episode_path']).parents[4])+ '。报告压缩包包含全部标量数据、图表和示例，但不重复打包全部NPZ轨迹；完整目录加报告才是完整实验材料。',
                 'fig*.png/PDF/SVG：论文可导出图；main_results.tex：可直接调整的LaTeX表；report.html：交互报告；report.docx：中文Word报告。',
                 '仍需补齐：原始资源数量与未转换候选清单、实际CSR与转换计时、独立验证集阈值校准、动作/模型家族更均衡的受控比较，以及如需检验多Tracker时的独立对照。接触为诊断而非本轮独立拒绝门，不能声称完全实现原提案所有跌倒条件。']:
        add('p',text)
    add('p','原始输入与运行身份见上级 manifest.json、harness.yaml、profiles/、environment.txt、launch.json、source_snapshot/、worktree.patch 和 final_verification.json。报告生成仅做只读分析，没有追加物理试次、训练或修改冻结结果。')
    return blocks


def docx_export(destination):
    from docx import Document
    from docx.shared import Inches,Pt
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn
    doc=Document();style=doc.styles['Normal'];style.font.name='DejaVu Sans';style.font.size=Pt(10)
    style.element.rPr.rFonts.set(qn('w:eastAsia'),'Microsoft YaHei')
    for b in read(destination/'report_blocks.json'):
        kind=b['kind']
        if kind=='title':doc.add_heading(b['text'],0)
        elif kind=='h1':doc.add_heading(b['text'],1)
        elif kind=='p':doc.add_paragraph(b['text'])
        elif kind=='image':doc.add_picture(str(destination/b['path']),width=Inches(6.1));doc.add_paragraph(b['text'],style='Caption')
        elif kind=='table':
            t=doc.add_table(rows=1,cols=len(b['headers']));t.style='Light Shading Accent 1'
            for c,value in zip(t.rows[0].cells,b['headers']):c.text=str(value)
            for row in b['rows']:
                for c,value in zip(t.add_row().cells,row):c.text=str(value)
    doc.save(destination/'report.docx')


def export(out):
    destination=out/'paper_report_20261026';destination.mkdir(exist_ok=True)
    data=collect(out)
    tables={k:data[k] for k in ('episodes','assets','sources','seeds','provenance','sensitivity')}
    tables['failures']=[r for r in data['episodes'] if not r['success']]
    tables['failure_summary']=data['failures']
    tables['trace_index']=[{k:r[k] for k in ('trial_key','source','asset_id','seed','trace_path','episode_path')} for r in data['episodes']]
    for name,rows in tables.items():write_csv(destination/(name+'.csv'),rows)
    import openpyxl
    book=openpyxl.Workbook(write_only=True)
    for name,rows in tables.items():
        sheet=book.create_sheet(name);keys=list(dict.fromkeys(k for r in rows for k in r));sheet.append(keys)
        for r in rows:sheet.append([r.get(k) for k in keys])
    book.save(destination/'experiment1_all_data.xlsx')
    with (destination/'episodes_full.jsonl').open('w') as target:
        for p in sorted(out.glob('workers/*/raw.jsonl')):
            with p.open() as stream:shutil.copyfileobj(stream,target)
    with (destination/'asset_metadata_full.jsonl').open('w') as target:
        for record in data['metadata_records']:target.write(json.dumps(record,ensure_ascii=False)+'\n')
    for name in ('manifest.json','harness.yaml','environment.txt','launch.json','assets.json'):
        shutil.copyfile(out/name,destination/('run_'+name))
    shutil.copyfile(out/'profiles/gmt_g1.yaml',destination/'run_gmt_g1_profile.yaml')
    shutil.copyfile(__file__,destination/'report_generator.py')
    shutil.copyfile(Path(__file__).with_name('source_study_report.html'),destination/'report_template.html')
    figures=make_figures(destination,data)
    cases=select_cases(data);payloads,case_rows=replay_figures_and_videos(out,destination,cases)
    figures.append('fig06_recorded_case_errors');write_csv(destination/'replay_cases.csv',case_rows)
    blocks=make_report(data,case_rows);dump(destination/'report_blocks.json',blocks)
    markdown=[];prose=[]
    for b in blocks:
        if b['kind'] in ('title','h1','p'):
            markdown.append(('# ' if b['kind']=='title' else '## ' if b['kind']=='h1' else '')+b['text'])
            prose.append(f"<{'h1' if b['kind']=='title' else 'h2' if b['kind']=='h1' else 'p'}>{html.escape(b['text'])}</{'h1' if b['kind']=='title' else 'h2' if b['kind']=='h1' else 'p'}>")
        elif b['kind']=='table':
            markdown.append('| '+' | '.join(map(str,b['headers']))+' |\n| '+' | '.join(['---']*len(b['headers']))+' |\n'+'\n'.join('| '+' | '.join(str(v).replace('|','/') for v in row)+' |' for row in b['rows']))
            prose.append('<div class="tablewrap"><table><thead><tr>'+''.join('<th>'+html.escape(str(h))+'</th>' for h in b['headers'])+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+html.escape(str(v))+'</td>' for v in row)+'</tr>' for row in b['rows'])+'</tbody></table></div>')
        elif b['kind']=='image':
            markdown.append(f"![{b['text']}]({b['path']})")
            prose.append(f'<figure><img loading="lazy" src="{b["path"]}"><figcaption>{html.escape(b["text"])}</figcaption><a href="{Path(b["path"]).stem}.pdf">PDF</a> · <a href="{Path(b["path"]).stem}.svg">SVG</a></figure>')
    (destination/'report.md').write_text('\n\n'.join(markdown)+'\n')
    runtime=ROOT/'third_party/GMR/.venv/bin/python'
    subprocess.run([str(runtime),__file__,'--docx-only',str(destination)],check=True)
    latex=[r'\begin{tabular}{lrrrrrr}',r'\hline',r'Source & Assets & Success/Trials & ESR (\%) & MPJPE (m) & G-MPJPE (m) & VE (m/s) \\',r'\hline']
    for r in data['sources']:
        latex.append(f"{LABELS[r['source']]} & {r['structure_valid']} & {r['successes']}/{r['recorded']} & {r['esr_percent']:.2f} & {r['mpjpe_m']:.4f} & {r['global_mpjpe_m']:.4f} & {r['velocity_error_mps']:.4f}"+r' \\')
    latex.extend([r'\hline',r'\end{tabular}','% Existing assets; CSR not measured; failed prefixes included; threshold 0.3m not independently calibrated.'])
    (destination/'main_results.tex').write_text('\n'.join(latex)+'\n')
    from plotly.offline import get_plotlyjs
    (destination/'plotly.min.js').write_text(get_plotlyjs())
    small=[{k:r.get(k) for k in ('trial_key','source','asset_id','action_id','seed','success','fall','failure_category','mpjpe_m','global_mpjpe_m','velocity_error_mps','e_max_m','coverage')} for r in data['episodes']]
    payload=dict(sources=data['sources'],assets=data['assets'],episodes=small,cases=payloads)
    (destination/'data.js').write_text('const REPORT_DATA='+json.dumps(payload,ensure_ascii=False,allow_nan=False).replace('<','\\u003c')+';\n')
    template=(Path(__file__).with_name('source_study_report.html')).read_text()
    (destination/'report.html').write_text(template.replace('REPORT_PROSE','\n'.join(prose)))
    fields={}
    for name in tables:
        fields[name]={'rows':len(tables[name]),'csv':name+'.csv'}
    dump(destination/'data_dictionary.json',dict(tables=fields,missing_value='Empty CSV cell / JSON null = not measured; never zero',
        metric_scope='Action means over five seeds; episode metrics use observed prefixes including failures',native_prefix='native_* columns retain the runner metrics; native_velocity_error is root velocity error, not the primary body velocity metric',
        csr='Not measured; candidates and structure_valid refer to stored assets only',coverage='Observed steps / exact frozen expected steps',trajectory='trace_index.csv links all original compressed arrays; displayed replay is downsampled'))
    shutil.copyfile(out/'final_verification.json',destination/'final_verification.json')
    checks=dict(episodes=len(data['episodes']),assets=len(data['assets']),failures=len(tables['failures']),
                traces=len(tables['trace_index']),offline_replay_examples=len(case_rows),figure_sets=len(figures),
                checks=['All 15510 unique trial keys; five seeds for every valid asset','Recomputed asset-balanced means match frozen summary','Retrospective 0.3m rule exactly reproduces all stored successes','All full trace paths exist','Original frozen evidence unchanged'])
    dump(destination/'validation.json',checks)
    (destination/'README.txt').write_text('先打开 report.docx 或 report.html。\nExcel/CSV覆盖全部试次；episodes_full.jsonl为完整原始逐次记录。\n全部原始轨迹位于上级 episodes/，路径见 trace_index.csv。\n网页双击可离线浏览图表与六个案例；全部试次回放需要本地只读服务：\n'+f'python {__file__} --output-dir {out} --serve 8779\n'+
        '然后访问 http://127.0.0.1:8779/report.html 。远程机器可用IDE转发端口8779。\nMP4为已有FK轨迹重建，不是新仿真或原始录像。原始CSR/转换时间未测，0.3m阈值未独立校准。\n')
    artifacts={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in destination.iterdir() if p.is_file() and p.suffix!='.zip' and p.name!='export_manifest.json'}
    dump(destination/'export_manifest.json',dict(scope='Read-only paper report and FK replay; no new simulation',input_protocol=data['manifest']['protocol'],artifacts=artifacts,**checks))
    with zipfile.ZipFile(destination/'experiment1_report_and_tables.zip','w',zipfile.ZIP_DEFLATED,compresslevel=3) as z:
        for p in sorted(destination.iterdir()):
            if p.is_file() and p.suffix!='.zip':z.write(p,p.name)
    print(json.dumps(dict(destination=str(destination),**checks),ensure_ascii=False),flush=True)


def serve(out,port):
    destination=out/'paper_report_20261026'
    records={r['trial_key']:r for p in out.glob('workers/*/raw.jsonl') for r in (json.loads(line) for line in p.open())}
    class Handler(SimpleHTTPRequestHandler):
        def __init__(self,*args,**kwargs):super().__init__(*args,directory=str(destination),**kwargs)
        def do_GET(self):
            parsed=urlparse(self.path)
            if parsed.path=='/api/trajectory':
                trial=parse_qs(parsed.query).get('trial',[''])[0]
                if trial not in records:self.send_error(404);return
                payload=json.dumps(trace_payload(out,records[trial]),allow_nan=False).encode()
                self.send_response(200);self.send_header('Content-Type','application/json; charset=utf-8');self.send_header('Content-Length',str(len(payload)));self.end_headers();self.wfile.write(payload)
            else:super().do_GET()
    print(f'http://127.0.0.1:{port}/report.html',flush=True)
    ThreadingHTTPServer(('127.0.0.1',port),Handler).serve_forever()


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output-dir',type=Path)
    parser.add_argument('--docx-only',type=Path);parser.add_argument('--serve',type=int)
    args=parser.parse_args()
    if args.docx_only:docx_export(args.docx_only)
    elif not args.output_dir:parser.error('--output-dir required')
    elif args.serve:serve(args.output_dir.resolve(),args.serve)
    else:export(args.output_dir.resolve())
