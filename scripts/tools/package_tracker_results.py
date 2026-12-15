"""Read frozen results and export a complete offline paper report; no simulation."""
import os
os.environ['MPLCONFIGDIR'] = '/tmp/choreo_tracker_report_mpl'
for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[key] = '1'
import csv
import hashlib
import html
import json
from pathlib import Path
import shutil
import subprocess
import sys
import zipfile
from collections import Counter, defaultdict
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'outputs/experiment_results_package_20261027_v1'
BASE = ROOT / 'outputs/source_study_20261024_v3'
SUPP = ROOT / 'outputs/source_tracker_comparison_20261026_parallel_v2'
ASSIGN = ROOT / 'outputs/assignment_parallel_20261026_v1'
TRACKERS = {'GMT': BASE, 'SONIC': SUPP/'sonic_g1', 'MimicLite': SUPP/'mimiclite_g1'}
GROUPS = ['motion', 'rl', 'generate']


def read(p):
    return json.loads(p.read_text())


def dump(p, value):
    p.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+'\n')


def csv_write(p, rows):
    keys = list(dict.fromkeys(k for row in rows for k in row))
    with p.open('w', newline='', encoding='utf-8-sig') as f:
        w = csv.DictWriter(f, keys); w.writeheader(); w.writerows(rows)


def main():
    OUT.mkdir(exist_ok=True)
    for d in ['figures', 'data', 'provenance', 'experiment2', 'baseline_report']:
        (OUT/d).mkdir(exist_ok=True)
    rows, summaries, assets, full_paths = [], [], [], []
    for tracker, root in TRACKERS.items():
        assert read(root/'completed.json')['completed']
        summary = read(root/'summary.json')
        seen = set(); own = []
        with (OUT/'data'/f'{tracker}_full.jsonl').open('w') as raw:
            for p in sorted(root.glob('workers/*/raw.jsonl')):
                for line in p.open():
                    r = json.loads(line); key = r['trial_key']
                    assert key not in seen, (tracker, key)
                    seen.add(key); raw.write(line)
                    episode = root/'episodes'/r['source']/r['asset_id']/str(r['seed'])
                    assert (episode/'trace.npz').is_file()
                    a = dict(tracker=tracker, source=r['source'], asset_id=r['asset_id'], seed=r['seed'],
                             trial_key=key, success=r['success'], completed=r['completed'], fall=r['fall'],
                             failure_category=r.get('failure_category'), elapsed_s=r.get('elapsed_s'),
                             **r['metrics'], trace_path=f'trajectories/{tracker}/{r["source"]}/{r["asset_id"]}/{r["seed"]}/trace.npz')
                    rows.append(a); own.append(a); full_paths.append((tracker, episode, a['trace_path']))
        assert len(own) == 15510
        for source in GROUPS:
            rs = [r for r in own if r['source']==source]
            g = summary['groups'][source]
            assert g['complete'] and len(rs)==g['recorded']
            success = sum(r['success'] for r in rs)
            assert np.isclose(success/len(rs)*100, g['esr_percent'])
            summaries.append(dict(tracker=tracker, source=source, assets=g['structure_valid'],
                                  trials=len(rs), successes=success, esr_percent=success/len(rs)*100,
                                  falls=sum(r['fall'] for r in rs), fall_rate_percent=g['fall_rate_percent'],
                                  physical_failures=g['failure_counts'].get('physical', 0),
                                  tracking_failures=g['failure_counts'].get('tracking', 0),
                                  **g['action_balanced_observed_prefix_metrics']))
            for a in g['per_asset']:
                assets.append(dict(tracker=tracker, source=source, asset_id=a['asset_id'], **a['metrics']))
        dest = OUT/'provenance'/tracker; dest.mkdir(exist_ok=True)
        for name in ['manifest.json','assets.json','summary.json','completed.json','harness.yaml','resource_preflight.json','environment.txt','launch.json']:
            if (root/name).exists(): shutil.copy2(root/name, dest/name)
        for name in ['profiles','source_snapshot']:
            if (root/name).exists(): shutil.copytree(root/name, dest/name, dirs_exist_ok=True, ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    assert len(rows)==46530
    pairs = defaultdict(set)
    for r in rows: pairs[r['tracker']].add((r['source'],r['asset_id'],r['seed']))
    assert len(pairs['GMT'])==15510 and pairs['GMT']==pairs['SONIC']==pairs['MimicLite']
    csv_write(OUT/'data/episodes.csv',rows); csv_write(OUT/'data/source_results.csv',summaries)
    csv_write(OUT/'data/asset_metrics.csv',assets)
    total = []
    for t in TRACKERS:
        rs = [r for r in rows if r['tracker']==t]
        aa = [a for a in assets if a['tracker']==t]
        total.append(dict(tracker=t, trials=len(rs), successes=sum(r['success'] for r in rs),
                          esr_percent=100*sum(r['success'] for r in rs)/len(rs),
                          falls=sum(r['fall'] for r in rs), fall_rate_percent=100*sum(r['fall'] for r in rs)/len(rs),
                          **{m:float(np.mean([a[m] for a in aa])) for m in ['mpjpe_m','velocity_error_mps','global_mpjpe_m']}))
    csv_write(OUT/'data/overall_results.csv',total)
    seedrows = []
    for t in TRACKERS:
        for s in [11,23,37,53,71]:
            rs = [r for r in rows if r['tracker']==t and r['seed']==s]
            seedrows.append(dict(tracker=t,seed=s,trials=len(rs),esr_percent=100*np.mean([r['success'] for r in rs])))
    csv_write(OUT/'data/seed_results.csv',seedrows)
    from openpyxl import Workbook
    book = Workbook(write_only=True)
    for title, data in [('Overall',total),('By_source',summaries),('All_46530_trials',rows),('All_asset_metrics',assets),('Seeds',seedrows)]:
        sheet=book.create_sheet(title); keys=list(data[0]); sheet.append(keys)
        for row in data: sheet.append([row.get(k) for k in keys])
    book.save(OUT/'全部实验数据.xlsx')
    print('Collected 46530 matched trials; tables written', flush=True)

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size':10, 'axes.spines.top':False,'axes.spines.right':False})
    colors=['#2563eb','#e08724','#159981']; names=list(TRACKERS)
    def save(name, fig):
        fig.tight_layout()
        for ext in ['png','pdf','svg']: fig.savefig(OUT/'figures'/f'{name}.{ext}',dpi=220,bbox_inches='tight')
        plt.close(fig)
    fig, ax = plt.subplots(1,2,figsize=(11,4))
    for i,t in enumerate(names):
        rr=[r for r in summaries if r['tracker']==t]
        for j,k in enumerate(['esr_percent','fall_rate_percent']):
            x=np.arange(3)+(i-1)*.24; vals=[r[k] for r in rr]
            ax[j].bar(x,vals,.24,label=t,color=colors[i])
            for xx,yy in zip(x,vals): ax[j].text(xx,yy+.1,f'{yy:.2f}',ha='center',fontsize=8)
    for a in ax: a.set_xticks(range(3),['Motion','RL','Generate']); a.legend(fontsize=8)
    ax[0].set(ylabel='Execution success (%)',ylim=(90,102));ax[1].set(ylabel='Fall rate (%)',ylim=(0,5))
    save('fig01_success_falls',fig)
    fig, ax = plt.subplots(1,3,figsize=(13,4))
    for j,(m,label) in enumerate([('mpjpe_m','Root-relative MPJPE (m)'),('velocity_error_mps','Velocity error (m/s)'),('global_mpjpe_m','Global MPJPE (m)')]):
        for i,t in enumerate(names):
            ax[j].bar(np.arange(3)+(i-1)*.24,[r[m] for r in summaries if r['tracker']==t],.24,label=t,color=colors[i])
        ax[j].set_xticks(range(3),['Motion','RL','Generate']);ax[j].set_ylabel(label);ax[j].legend(fontsize=8)
    save('fig02_tracking',fig)
    fig, ax=plt.subplots(1,2,figsize=(11,4))
    for i,t in enumerate(names):
        values=np.sort([a['mpjpe_m'] for a in assets if a['tracker']==t]);ax[0].plot(values,np.arange(1,len(values)+1)/len(values),label=t,color=colors[i])
        rs=[r for r in rows if r['tracker']==t]; c=Counter(r['failure_category'] for r in rs if not r['success'])
        bottom=0
        for k,color in [('physical','#dc4848'),('tracking','#e5a831')]:
            ax[1].bar(t,c[k],bottom=bottom,label=k if i==0 else None,color=color);bottom+=c[k]
    ax[0].set(xlabel='Per-asset root-relative MPJPE (m)',ylabel='Empirical cumulative fraction');ax[0].legend();ax[1].set_ylabel('Failed trials');ax[1].legend()
    save('fig03_distributions_failures',fig)
    fig,ax=plt.subplots(figsize=(7,4))
    for i,t in enumerate(names):
        rr=[r for r in seedrows if r['tracker']==t];ax.plot([r['seed'] for r in rr],[r['esr_percent'] for r in rr],'o-',label=t,color=colors[i])
    ax.set(xlabel='Execution seed',ylabel='Overall execution success (%)');ax.legend();save('fig04_seed_results',fig)
    lookup={(r['tracker'],r['source'],r['asset_id'],r['seed']):r for r in rows}
    cases=[]
    for source in GROUPS:
        candidates=[r for r in rows if r['tracker']=='GMT' and r['source']==source and r['seed']==11]
        candidates.sort(key=lambda r:sum(lookup[t,source,r['asset_id'],11]['success'] for t in names))
        cases.append(candidates[0])
    fig,axes=plt.subplots(3,1,figsize=(10,9))
    for a,case in zip(axes,cases):
        for i,(t,root) in enumerate(TRACKERS.items()):
            p=root/'episodes'/case['source']/case['asset_id']/'11'/'trace.npz'
            with np.load(p) as z:
                exe=z['executed_world_body_pos']; ref=z['reference_world_body_pos']; bn=[str(n) for n in z['body_names']]
                root_idx=bn.index('pelvis') if 'pelvis' in bn else 0
                keep=[j for j in range(len(bn)) if j!=root_idx]
                err=np.linalg.norm((exe-exe[:,root_idx:root_idx+1])[:,keep]-(ref-ref[:,root_idx:root_idx+1])[:,keep],axis=-1).mean(axis=1)
                a.plot(np.arange(len(err))*float(z['dt']),err,label=t,color=colors[i])
                assert np.isclose(err.mean(),lookup[t,case['source'],case['asset_id'],11]['mpjpe_m'],rtol=1e-5,atol=1e-6)
        a.set(title=f'{case["source"]}: {case["asset_id"]}, seed 11',xlabel='Observed time (s)',ylabel='Frame MPJPE (m)');a.legend()
    save('fig05_recorded_case_errors',fig)

    assignment_summary=read(ASSIGN/'results/summary.json')
    assert assignment_summary['validation_records']==46400
    assert sum(x['recorded'] for x in assignment_summary['base'])==0
    for name in ['results','assignments.json','assignment_hashes.json','rule_comparison.json','manifest.json','study.json','migration_record.json','tasks.json']:
        p=ASSIGN/name
        if p.is_dir():shutil.copytree(p,OUT/'experiment2'/name,dirs_exist_ok=True)
        elif p.exists():shutil.copy2(p,OUT/'experiment2'/name)
    source=next((ASSIGN/'workers').glob('*/raw.jsonl'))
    assert sum(1 for line in source.open())==46400
    shutil.copy2(source,OUT/'experiment2/offline_validation_46400.jsonl')
    sens=assignment_summary['sensitivity']; stability=[]
    for s in sens:
        stability.append(dict(validation_count=s['validation_count'],stability_percent=s['assignment_stability']['mean_percent'],
                              validation_cost_s=s['validation_cost_s'],unassigned_skills_per_group=2,sequence_ssr='NOT TESTED'))
    csv_write(OUT/'experiment2/stability_status.csv',stability)
    fig,ax=plt.subplots(1,2,figsize=(10,4))
    ax[0].plot([s['validation_count'] for s in stability],[s['stability_percent'] for s in stability],'o-');ax[0].set(xlabel='Validation repeats per group',ylabel='Assignment agreement (%)')
    ax[1].bar([str(s['validation_count']) for s in stability],[s['validation_cost_s']/3600 for s in stability]);ax[1].set(xlabel='Validation repeats per group',ylabel='Sum of episode wall time (hours)')
    save('fig06_offline_assignment',fig)

    blocks=[{'kind':'title','text':'CHOREO 实验结果报告：多源动作与固定 Tracker 对照'},
            {'kind':'p','text':'整理日期：2026-10-27。实验1及SONIC/MimicLite补充测试完整结束；实验2仅离线验证结束。所有数值读取冻结结果，未重新执行策略或仿真。'},
            {'kind':'h1','text':'一、实验设置与完成情况'},
            {'kind':'p','text':'固定3,102条有效G1 SkillMotion：Motion 2,950条、RL Rollout 76条、Generate 76条。另有1条Generate合成fixture结构无效并排除，原证据保留。每条动作使用种子11、23、37、53、71；每种Tracker共15,510次，三种共46,530次。输入资产、种子和试次键已逐条配对核验；全部成功和失败均纳入。'},
            {'kind':'p','text':'GMT使用原v3结果；SONIC和MimicLite固定整次执行，不做失败后换Tracker重试。补充测试最初串行，完成386条SONIC记录后按用户要求迁移为24个CPU worker（每种12个），ONNX/数值线程各1。386条已完成记录保留；1条迁移中断尝试单列，正式分母包含其新目录完成试次。冻结模型、零测试时梯度。'},
            {'kind':'h1','text':'二、总体结果'},
            {'kind':'table','headers':['Tracker','次数','成功数','ESR %','跌倒数','FR %','MPJPE m','速度误差 m/s','全局MPJPE m'],
             'rows':[[r['tracker'],r['trials'],r['successes'],f"{r['esr_percent']:.4f}",r['falls'],f"{r['fall_rate_percent']:.4f}",f"{r['mpjpe_m']:.6f}",f"{r['velocity_error_mps']:.6f}",f"{r['global_mpjpe_m']:.6f}"] for r in total]},
            {'kind':'p','text':'SONIC在这组单动作测试中成功率最高；这不等于所有指标最优。SONIC的Motion全局MPJPE为0.6586m，高于GMT的0.4114m及MimicLite的0.2909m，提示根部全局漂移仍需关注。MimicLite总体MPJPE较低，但跌倒更多；失败前缀短会影响误差平均，必须结合成功率阅读。'},
            {'kind':'h1','text':'三、按动作来源的完整结果'},
            {'kind':'table','headers':['Tracker','来源','次数','ESR %','FR %','MPJPE m','速度误差 m/s','全局MPJPE m'],
             'rows':[[r['tracker'],r['source'],r['trials'],f"{r['esr_percent']:.4f}",f"{r['fall_rate_percent']:.4f}",f"{r['mpjpe_m']:.6f}",f"{r['velocity_error_mps']:.6f}",f"{r['global_mpjpe_m']:.6f}"] for r in summaries]}]
    for name,caption in [('fig01_success_falls','来源分组成功率与跌倒率。左图纵轴从90%起，请注意刻度。'),('fig02_tracking','根相对MPJPE、相对速度误差与全局MPJPE。'),('fig03_distributions_failures','资产均值误差分布与完整失败分类。'),('fig04_seed_results','五种子总体执行成功率。'),('fig05_recorded_case_errors','真实已保存轨迹案例；各来源选择三Tracker成功数最少的一个seed11案例，只作诊断展示，不代表随机抽样；短曲线可能来自提前终止。')]:
        blocks.append({'kind':'image','path':f'figures/{name}.png','text':caption})
    blocks += [{'kind':'h1','text':'四、指标定义与论文表述边界'},
               {'kind':'p','text':'ESR=成功试次数/计划试次数；成功同时要求完成、无跌倒及最大逐帧误差E_max≤0.3m。FR=至少一次跌倒试次数/计划试次数。0.3m仍是候选阈值，尚无独立校准证据。当前指标为单动作ESR，不能写成多技能序列SSR。'},
               {'kind':'p','text':'MPJPE使用23个共同具名G1 Body Link：先分别减去本轨迹Root位置，再平均关节L2距离和时间；Root不计入J，不做朝向对齐。相对速度由相邻帧差分计算。全局MPJPE不减Root。每动作先对五种子取均值，再对动作等权平均；总体亦对全部3,102动作等权。失败的已观测前缀保留，未观测后缀不补零。'},
               {'kind':'p','text':'三种后端的原生机器人XML、PD参数与物理频率不同：GMT 1000Hz、SONIC 500Hz、MimicLite 200Hz，控制频率均50Hz。因此这是完整执行系统对比，不能声称只改变策略权重。补充测试采用显式统一跌倒阈值：root低于0.20m或躯干倾角超过75°连续5帧；GMT沿用冻结v3记录，未重新统一回算。CSR与原始来源转换时间未测，不得由已有SkillMotion库存反推。'},
               {'kind':'h1','text':'五、实验2：离线结果与未完成事项'},
               {'kind':'p','text':'独立离线验证已完成46,400条（116动作×4Tracker×5组×20次），用于分配及V3/V5/V10/V20敏感性。基础六组多技能序列仍为0/12,000，敏感性序列也未运行。原始结果中未完成比例0.0只是占位，报告将其解释为未测试，不能引用为0% SSR。正式序列仍有物理、协议及交接准入检查。'},
               {'kind':'p','text':'保存的分配规则为success_then_tracking：优先成功率，再比较MPJPE和速度误差；规则比较采用独立组循环验证，未使用最终序列测试结果。此离线结果不能单独证明论文公式（11）的序列优势。每个验证组有2个未分配技能，当前一致率以116技能为分母，未分配标签相同可能计入一致；论文需明确该约定。验证成本是episode墙钟时间之和（并行时不同于总历时），各V嵌套前缀不能相加为总成本。'},
               {'kind':'table','headers':['每组验证次数','一致率 %','验证成本 s','序列SSR'], 'rows':[[s['validation_count'],f"{s['stability_percent']:.4f}",f"{s['validation_cost_s']:.2f}",'未测试'] for s in stability]},
               {'kind':'image','path':'figures/fig06_offline_assignment.png','text':'离线分配一致率与验证成本；增加验证次数未呈现单调提升。'},
               {'kind':'h1','text':'六、可用于论文的结果描述'},
               {'kind':'p','text':f"在3,102条固定G1动作及五个执行种子的单动作评估中，GMT、SONIC和MimicLite分别获得{total[0]['esr_percent']:.2f}%、{total[1]['esr_percent']:.2f}%和{total[2]['esr_percent']:.2f}%的执行成功率。SONIC在本评估集表现出较高成功率与较低跌倒率，但全局跟踪漂移仍存在。由于原生执行系统设置存在差异，该对比描述完整执行系统的表现，不能直接归因于策略权重或用于证明自适应Tracker分配优于固定策略。"},
               {'kind':'h1','text':'七、数据与可视化使用说明'},
               {'kind':'p','text':'先读report.docx或report.html；dashboard.html可离线切换Tracker/来源/指标。figures含PNG、PDF与SVG。全部实验数据.xlsx和data/episodes.csv包含全部46,530试次；三个_full.jsonl保留完整原始记录。trajectories包含每试次episode.json、trace.npz及补充测试native.npz；CSV的trace_path为压缩包内相对路径。experiment2包含46,400条离线JSONL和分配结果。baseline_report保留原GMT报告、六个已保存FK回放视频与交互资源，视频仅对应GMT，不冒充其他Tracker的执行视频。'}]
    dump(OUT/'report_blocks.json',blocks)
    body=[]; md=[]
    for b in blocks:
        kind=b['kind']
        if kind in ['title','h1','p']:
            tag={'title':'h1','h1':'h2','p':'p'}[kind];body.append(f'<{tag}>{html.escape(b["text"])}</{tag}>');md.append(('# ' if kind=='title' else '## ' if kind=='h1' else '')+b['text'])
        elif kind=='table':
            body.append('<table><tr>'+''.join('<th>'+html.escape(str(x))+'</th>' for x in b['headers'])+'</tr>'+''.join('<tr>'+''.join('<td>'+html.escape(str(x))+'</td>' for x in row)+'</tr>' for row in b['rows'])+'</table>')
            md += ['| '+' | '.join(b['headers'])+' |','| '+' | '.join(['---']*len(b['headers']))+' |',*['| '+' | '.join(map(str,row))+' |' for row in b['rows']]]
        else:
            body.append(f'<figure><img src="{b["path"]}"><figcaption>{html.escape(b["text"])}</figcaption></figure>');md.append(f'![{b["text"]}]({b["path"]})')
    (OUT/'report.html').write_text('<!doctype html><meta charset="utf-8"><title>CHOREO实验报告</title><style>body{max-width:1200px;margin:40px auto;font:16px/1.8 sans-serif;padding:20px;color:#172033}table{border-collapse:collapse;width:100%;font-size:14px}td,th{padding:8px;border:1px solid #ccd4df}img{max-width:100%}h2{margin-top:2em}</style><a href="dashboard.html">打开交互可视化</a>'+''.join(body))
    (OUT/'report.md').write_text('\n\n'.join(md))
    subprocess.run([str(ROOT/'third_party/GMR/.venv/bin/python'),str(ROOT/'scripts/tools/report_source_study.py'),'--docx-only',str(OUT)],check=True)
    shutil.copy2(BASE/'paper_report_20261026/plotly.min.js',OUT/'plotly.min.js')
    dashboard='''<!doctype html><meta charset="utf-8"><title>CHOREO交互结果</title><script src="plotly.min.js"></script><style>body{font:16px sans-serif;max-width:1200px;margin:30px auto;background:#f5f7fb}select{padding:8px;margin:10px}#chart{height:550px}</style><h1>CHOREO固定Tracker结果可视化</h1><a href="report.html">完整报告</a><p>46,530次完整试次；此处为单动作执行，非序列SSR。可缩放、悬停查看并下载PNG。</p><select id="source"><option value="all">所有来源分别展示</option><option>motion</option><option>rl</option><option>generate</option></select><select id="metric"><option value="esr_percent">执行成功率 %</option><option value="fall_rate_percent">跌倒率 %</option><option value="mpjpe_m">Root相对MPJPE m</option><option value="global_mpjpe_m">全局MPJPE m</option><option value="velocity_error_mps">速度误差 m/s</option></select><div id="chart"></div><script>const data=DATA;function draw(){let s=document.getElementById('source').value,m=document.getElementById('metric').value;let traces=['GMT','SONIC','MimicLite'].map(t=>{let r=data.filter(x=>x.tracker===t&&(s==='all'||x.source===s));return {name:t,type:'bar',x:r.map(x=>x.source),y:r.map(x=>x[m]),customdata:r.map(x=>[x.successes,x.trials,x.falls]),hovertemplate:'%{x}: %{y:.5f}<br>成功 %{customdata[0]}/%{customdata[1]}<br>跌倒 %{customdata[2]}<extra>%{fullData.name}</extra>'}});Plotly.newPlot('chart',traces,{barmode:'group',yaxis:{title:m,rangemode:'tozero'},margin:{t:30},paper_bgcolor:'#f5f7fb'},{responsive:true});}document.getElementById('source').onchange=draw;document.getElementById('metric').onchange=draw;draw();</script>'''
    (OUT/'dashboard.html').write_text(dashboard.replace('DATA',json.dumps(summaries)))
    tex=['% Complete single-skill results; not sequence SSR.','\\begin{tabular}{llrrrr}','Tracker & Source & ESR (\\%) & FR (\\%) & MPJPE (m) & Velocity (m/s) \\\\','\\hline']
    tex += [f"{r['tracker']} & {r['source']} & {r['esr_percent']:.2f} & {r['fall_rate_percent']:.2f} & {r['mpjpe_m']:.5f} & {r['velocity_error_mps']:.5f} \\\\" for r in summaries]
    (OUT/'main_results.tex').write_text('\n'.join(tex+['\\end{tabular}']))
    for p in (BASE/'paper_report_20261026').iterdir():
        if p.is_file() and p.suffix not in ['.zip','.sha256'] and p.name!='plotly.min.js': shutil.copy2(p,OUT/'baseline_report'/p.name)
    shutil.copy2(OUT/'plotly.min.js',OUT/'baseline_report/plotly.min.js')
    for name in ['migration.json','parallel_launch.json','pool_status.json','completed.json']:
        shutil.copy2(SUPP/name,OUT/'provenance'/name)
    shutil.copy2(Path(__file__),OUT/'report_generator.py')
    (OUT/'README.txt').write_text('先打开 report.docx（中文完整报告）或 report.html；dashboard.html 为可离线交互图表。\n全部实验数据.xlsx 包含三种Tracker全部46530次结果，data目录提供CSV及完整JSONL。\nfigures为PNG/PDF/SVG论文图；main_results.tex为LaTeX表。\ntrajectories为全部原始试次轨迹和episode记录；CSV中的trace_path可以直接定位。\nexperiment2仅离线验证完成，正式序列0/12000，不要将原始未完成表里的0.0当成结果。\nbaseline_report为既有GMT报告和6个GMT案例视频。\n模型/权重不打入包；manifest与checkpoint哈希见provenance。\n')
    validation={'source_rollouts':46530,'per_tracker':15510,'paired_keys_identical':True,'assignment_offline':46400,'sequence_base_recorded':0,'figures':6,'trace_arrays_checked_cases':9,'all_successes_and_failures_included':True}
    dump(OUT/'validation.json',validation)
    print('Report, six figures, dashboard and Excel completed; packaging trajectories',flush=True)
    package(full_paths, OUT.parent/'CHOREO_实验结果与可视化_20261027.zip')


def package(full_paths, archive):
    validation=read(OUT/'validation.json')
    manifest=[]
    def add(z,p,arc):
        digest=hashlib.sha256()
        entry=zipfile.ZipInfo(arc)
        entry.compress_type=zipfile.ZIP_STORED if p.suffix in ['.npz','.mp4'] else zipfile.ZIP_DEFLATED
        with p.open('rb') as f, z.open(entry,'w',force_zip64=True) as target:
            while block:=f.read(1024*1024):digest.update(block);target.write(block)
        manifest.append({'path':arc,'bytes':p.stat().st_size,'sha256':digest.hexdigest()})
    with zipfile.ZipFile(archive,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=1,allowZip64=True) as z:
        for p in sorted(OUT.rglob('*')):
            if p.is_file():add(z,p,str(p.relative_to(OUT)))
        for idx,(tracker,episode,trace_path) in enumerate(full_paths):
            parent=str(Path(trace_path).parent)
            for name in ['episode.json','trace.npz','native.npz','stdout.log','stderr.log']:
                p=episode/name
                if p.is_file():add(z,p,parent+'/'+name)
            if idx%5000==0:print(f'Packaged {idx}/{len(full_paths)} episodes',flush=True)
        z.writestr('file_checksums.json',json.dumps(manifest,ensure_ascii=False))
    assert len({x['path'] for x in manifest})==len(manifest)
    digest=hashlib.sha256()
    with archive.open('rb') as f:
        while block:=f.read(8*1024*1024):digest.update(block)
    archive.with_suffix('.zip.sha256').write_text(digest.hexdigest()+'  '+archive.name+'\n')
    dump(OUT/'package_receipt.json',dict(archive=str(archive),bytes=archive.stat().st_size,sha256=digest.hexdigest(),files=len(manifest)+1,validation=validation))
    print('Package complete',archive,archive.stat().st_size,flush=True)


if __name__=='__main__':
    if len(sys.argv)==3 and sys.argv[1]=='--pack-only':
        with (OUT/'data/episodes.csv').open(encoding='utf-8-sig') as f:
            records=list(csv.DictReader(f))
        full_paths=[(r['tracker'],TRACKERS[r['tracker']]/'episodes'/r['source']/r['asset_id']/r['seed'],r['trace_path']) for r in records]
        assert len(full_paths)==46530
        package(full_paths,Path(sys.argv[2]))
    else:
        main()
