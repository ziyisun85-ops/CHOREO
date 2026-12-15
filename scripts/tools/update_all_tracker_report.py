"""Extend the existing readable report with completed nine-Tracker evidence."""
from __future__ import annotations

import csv
import hashlib
import html
import json
import os
from pathlib import Path
import shutil
import subprocess
import zipfile

os.environ.setdefault('MPLCONFIGDIR','/tmp/choreo_nine_tracker_report_mpl')
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[key]='1'

ROOT=Path(__file__).resolve().parents[2]
OLD=ROOT/'outputs/experiment_results_package_20261027_lite_v1'
NEW=ROOT/'outputs/source_all_trackers_20261027_v4'
OUT=ROOT/'outputs/nine_tracker_report_20261028_v1'
NAMES={'gmt_g1':'GMT','sonic_g1':'SONIC','mimiclite_g1':'MimicLite',
       'twist2_g1':'TWIST2','opentrack_g1':'OpenTrack','from_w1_g1':'FRoM-W1 (H-ACT)',
       'holomotion_g1':'HoloMotion','protomotions_gtp_g1':'ProtoMotions GTP',
       'humanoid_gpt_g1':'Humanoid-GPT'}
ORDER=['gmt_g1','sonic_g1','mimiclite_g1','twist2_g1','opentrack_g1',
       'from_w1_g1','holomotion_g1','protomotions_gtp_g1','humanoid_gpt_g1']
SOURCES=['motion','rl','generate']
WEIGHTS={'motion':2950,'rl':76,'generate':76}


def read(path):return json.loads(path.read_text())
def write(path,data):path.write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n')


def main():
    assert read(NEW/'completed.json')['completed']
    assert read(NEW/'pool_status.json')['total_recorded']==93060
    assert not read(NEW/'pool_status.json')['failed_workers']
    summaries=read(NEW/'tracker_comparison_results.json')
    assert set(summaries)==set(ORDER)
    OUT.mkdir(exist_ok=True)
    shutil.copytree(OLD/'figures',OUT/'figures',dirs_exist_ok=True)
    shutil.copy2(OLD/'plotly.min.js',OUT/'plotly.min.js')
    (OUT/'data').mkdir(exist_ok=True)
    table=[];source_table=[];failure_table=[]
    for tracker in ORDER:
        summary=summaries[tracker]
        groups=summary['groups']
        assert all(groups[source]['complete'] for source in SOURCES)
        assert sum(groups[source]['recorded'] for source in SOURCES)==15510
        successes=0;falls=0
        for source in SOURCES:
            g=groups[source];n=g['recorded'];success=round(n*g['esr_percent']/100)
            fall=round(n*g['fall_rate_percent']/100)
            assert n==WEIGHTS[source]*5
            successes+=success;falls+=fall
            m=g['action_balanced_observed_prefix_metrics']
            source_table.append(dict(tracker=NAMES[tracker],source=source,assets=WEIGHTS[source],trials=n,
                successes=success,esr_percent=g['esr_percent'],falls=fall,fall_rate_percent=g['fall_rate_percent'],
                mpjpe_m=m['mpjpe_m'],velocity_error_mps=m['velocity_error_mps'],global_mpjpe_m=m['global_mpjpe_m']))
            for reason,count in g['failure_counts'].items():
                failure_table.append(dict(tracker=NAMES[tracker],source=source,failure_category=reason,count=count))
        means={metric:sum(WEIGHTS[s]*groups[s]['action_balanced_observed_prefix_metrics'][metric]
                          for s in SOURCES)/3102 for metric in ('mpjpe_m','velocity_error_mps','global_mpjpe_m')}
        table.append(dict(tracker=NAMES[tracker],trials=15510,successes=successes,esr_percent=100*successes/15510,
                          falls=falls,fall_rate_percent=100*falls/15510,**means))
    assert {r['tracker']:r['successes'] for r in table}=={
        'GMT':14871,'SONIC':15398,'MimicLite':14916,'TWIST2':4312,'OpenTrack':6220,
        'FRoM-W1 (H-ACT)':14439,'HoloMotion':15442,'ProtoMotions GTP':14281,'Humanoid-GPT':14556}

    def make_csv(path,items):
        with path.open('w',newline='',encoding='utf-8-sig') as file:
            writer=csv.DictWriter(file,list(items[0]));writer.writeheader();writer.writerows(items)
    make_csv(OUT/'data/overall_results.csv',table)
    make_csv(OUT/'data/by_source_results.csv',source_table)
    make_csv(OUT/'data/failure_categories.csv',failure_table)

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    colors=['#2563eb','#e18729','#269b82','#865cba','#cf5c6c','#b39d2d','#205ba0','#7f6040','#4d766b']
    labels=[NAMES[x] for x in ORDER]
    def save(fig,name):
        fig.tight_layout()
        for suffix in ('png','pdf','svg'):
            fig.savefig(OUT/'figures'/f'{name}.{suffix}',dpi=220,bbox_inches='tight')
        plt.close(fig)
    y=np.arange(9)
    fig,axes=plt.subplots(1,2,figsize=(13,5.8))
    for ax,key,title in [(axes[0],'esr_percent','Execution success rate (%)'),
                         (axes[1],'fall_rate_percent','Fall rate (%)')]:
        vals=[r[key] for r in table]
        ax.barh(y,vals,color=colors)
        ax.set_yticks(y,labels);ax.invert_yaxis();ax.set_xlabel(title)
        ax.set_xlim(0,max(vals)*1.16 if key=='fall_rate_percent' else 110)
        for index,value in enumerate(vals):ax.text(value+max(vals)*.012,index,f'{value:.2f}',va='center',fontsize=8)
    save(fig,'fig07_nine_tracker_success_and_falls')
    fig,axes=plt.subplots(1,3,figsize=(16,5.5))
    for ax,key,title in zip(axes,('mpjpe_m','velocity_error_mps','global_mpjpe_m'),
                            ('Root-relative MPJPE (m)','Velocity error (m/s)','Global MPJPE (m)')):
        vals=[r[key] for r in table];ax.barh(y,vals,color=colors)
        ax.set_yticks(y,labels);ax.invert_yaxis();ax.set_xlabel(title)
    save(fig,'fig08_nine_tracker_tracking')
    fig,axes=plt.subplots(1,3,figsize=(16,5.5))
    for ax,source in zip(axes,SOURCES):
        vals=[next(r['esr_percent'] for r in source_table if r['tracker']==name and r['source']==source) for name in labels]
        ax.barh(y,vals,color=colors);ax.set_yticks(y,labels);ax.invert_yaxis()
        ax.set(xlim=(0,110),xlabel='Execution success (%)',title=source.capitalize())
    save(fig,'fig09_nine_tracker_source_success')
    fig,ax=plt.subplots(figsize=(9,5.2))
    failure_lookup={(r['tracker'],r['failure_category']):0 for r in failure_table}
    for r in failure_table:failure_lookup[r['tracker'],r['failure_category']]+=r['count']
    bottoms=np.zeros(9)
    reasons=sorted({r['failure_category'] for r in failure_table})
    palette=['#d95f5f','#e7a639','#667ca2','#987bb2','#999999']
    for reason,color in zip(reasons,palette):
        vals=[failure_lookup.get((name,reason),0) for name in labels]
        ax.barh(y,vals,left=bottoms,label=reason,color=color);bottoms+=vals
    ax.set_yticks(y,labels);ax.invert_yaxis();ax.set_xlabel('Failed trials');ax.legend()
    save(fig,'fig10_nine_tracker_failures')
    dashboard='''<!doctype html><meta charset="utf-8"><title>九Tracker交互结果</title><script src="plotly.min.js"></script><style>body{font:16px sans-serif;max-width:1250px;margin:30px auto}select{padding:8px;margin:8px}#chart{height:650px}</style><h1>九种固定Tracker结果</h1><p>139,590次完整单动作试次；可缩放、悬停并导出图片。实验2多技能序列尚未测试。</p><select id="metric"><option value="esr_percent">执行成功率 %</option><option value="fall_rate_percent">跌倒率 %</option><option value="mpjpe_m">Root相对MPJPE m</option><option value="global_mpjpe_m">全局MPJPE m</option><option value="velocity_error_mps">速度误差 m/s</option></select><select id="source"><option value="all">全部来源，分别展示</option><option value="motion">Motion</option><option value="rl">RL</option><option value="generate">Generate</option></select><div id="chart"></div><script>const data=DATA;function draw(){let m=document.getElementById('metric').value,s=document.getElementById('source').value;let groups=s==='all'?['motion','rl','generate']:[s];Plotly.newPlot('chart',groups.map((g,i)=>({name:g,type:'bar',x:data.filter(r=>r.source===g).map(r=>r.tracker),y:data.filter(r=>r.source===g).map(r=>r[m]),hovertemplate:'%{x}: %{y:.4f}<extra>%{fullData.name}</extra>'})),{barmode:'group',xaxis:{tickangle:-35},yaxis:{title:m},margin:{b:145,t:20}}, {responsive:true});}document.getElementById('metric').onchange=draw;document.getElementById('source').onchange=draw;draw();</script>'''
    (OUT/'dashboard.html').write_text(dashboard.replace('DATA',json.dumps(source_table)))

    old=read(OLD/'report_blocks.json')
    old[0]['text']='CHOREO 实验结果报告：多源动作与九种固定 Tracker 对照'
    old[1]['text']='九种固定 Tracker 的单动作执行结果、实验2离线分配结果及可视化。完整逐次指标见本目录的Excel和CSV。'
    old[2]['text']='整理日期：2026-10-28。九种Tracker共139,590次单动作试次，每种15,510次，均已完成；实验2离线验证完成46,400条，多技能序列测试尚未执行。'
    old[4]['text']='整理日期：2026-10-28。固定3,102条有效G1 SkillMotion：Motion 2,950条、RL Rollout 76条、Generate 76条。另有1条Generate合成fixture结构无效并排除，原证据保留。每条动作使用种子11、23、37、53、71；每种Tracker共15,510次，九种共139,590次。全部成功和失败均纳入。'
    old[5]['text']='GMT采用冻结v3结果；SONIC、MimicLite及其余六种Tracker固定整次执行，同一批动作与种子逐条配对，不做失败后切换。后六种共93,060次于2026年10月28日01:16（北京时间）完成，0个失败worker。全部策略和Checkpoint冻结，测试时梯度更新为零。'
    old[7]={'kind':'table','headers':['Tracker','次数','成功数','ESR %','跌倒数','FR %','MPJPE m','速度误差 m/s','全局MPJPE m'],
       'rows':[[r['tracker'],r['trials'],r['successes'],f"{r['esr_percent']:.4f}",r['falls'],
                f"{r['fall_rate_percent']:.4f}",f"{r['mpjpe_m']:.6f}",f"{r['velocity_error_mps']:.6f}",
                f"{r['global_mpjpe_m']:.6f}"] for r in table]}
    old[8]['text']='HoloMotion的单动作执行成功率最高（99.56%），SONIC为99.28%；OpenTrack和TWIST2分别为40.10%和27.80%。成功率与跟踪误差需结合阅读：失败试次仅有已观测前缀，较短前缀可能影响平均误差。九种Tracker使用不同的原生执行设置，差异不能单独归因于策略权重。'
    old[10]={'kind':'table','headers':['Tracker','来源','次数','成功数','ESR %','跌倒数','FR %','MPJPE m','速度误差 m/s','全局MPJPE m'],
       'rows':[[r['tracker'],r['source'],r['trials'],r['successes'],f"{r['esr_percent']:.4f}",r['falls'],
                f"{r['fall_rate_percent']:.4f}",f"{r['mpjpe_m']:.6f}",f"{r['velocity_error_mps']:.6f}",
                f"{r['global_mpjpe_m']:.6f}"] for r in source_table]}
    old[11:11]=[
      {'kind':'p','text':'Motion每种Tracker有14,750次试次；RL和Generate各380次。总体结果受Motion影响较大，应同时查看分来源结果。'},
      {'kind':'image','path':'figures/fig07_nine_tracker_success_and_falls.png','text':'九种固定Tracker的单动作成功率与跌倒率。'},
      {'kind':'image','path':'figures/fig08_nine_tracker_tracking.png','text':'九种固定Tracker的动作等权跟踪误差；失败试次保留已观测前缀。'},
      {'kind':'image','path':'figures/fig09_nine_tracker_source_success.png','text':'九种Tracker按Motion、RL、Generate分组的成功率。'},
      {'kind':'image','path':'figures/fig10_nine_tracker_failures.png','text':'九种Tracker的失败类别；跌倒数与失败类别数口径不同。'},
      {'kind':'p','text':'以下原有诊断图保留前三种Tracker的分布、种子和轨迹案例，图中范围以图注为准。'}]
    for block in old:
        if block.get('kind')=='image' and block.get('path','').split('/')[-1].startswith(('fig01','fig02','fig03','fig04','fig05')):
            block['text']='GMT、SONIC、MimicLite：'+block['text']
        if block.get('text','').startswith('三种后端的原生机器人XML'):
            block['text']='九种Tracker的原生机器人模型、PD增益、物理/控制频率与终止规则存在差异，因此本报告比较完整执行路径。所有方法按共同具名Body Link及保存轨迹计算Root相对误差。GMT原v3结果未重新统一回算跌倒阈值；其他执行记录保留各自实际终止规则。FRoM-W1与H-ACT使用相同G1权重SHA256，计为一种方法；FRoM-W1和HoloMotion仍为候选离线验证状态，不代表生产路由或跨Tracker交接准入。CSR和原始来源转换耗时未测。'
        if block.get('text','').startswith('在3,102条固定G1动作'):
            block['text']='在固定3,102条G1动作和五个执行种子的单动作测试中，九种固定Tracker各执行15,510次。HoloMotion、SONIC的执行成功率分别为99.56%、99.28%，跌倒率分别为0.41%、0.72%。该结果描述各自完整执行系统在当前动作集合上的表现；原生机器人模型、PD参数、控制频率和终止规则存在差异。自适应Tracker分配的多技能序列收益仍待实验2序列测试验证。'
        if block.get('text','').startswith('本精简包包含'):
            block['text']='本目录包含Word、HTML、飞书可复制Markdown、离线交互图、10组PNG/PDF/SVG论文图、全部实验数据.xlsx及CSV。Excel和episodes.csv保留139,590次单动作试次指标；原始轨迹保存在各运行目录。GMT、SONIC/MimicLite和其余六种Tracker的结果分别来自outputs/source_study_20261024_v3、outputs/source_tracker_comparison_20261026_parallel_v2、outputs/source_all_trackers_20261027_v4。逐次CSV保留证据路径。'
    old=old[:1]+[
        {'kind':'h1','text':'一、实验目的'},
        {'kind':'p','text':'评估Motion Dataset、RL Rollout和Generate三类动作转换为统一G1 SkillMotion后，由九种固定Tracker执行时的单动作成功率、轨迹跟踪精度和跌倒情况，比较不同动作来源与执行系统的表现。'},
        {'kind':'p','text':'评估技能级Tracker分配的离线稳定性和验证成本，为固定、随机与自适应分配的多技能序列对比提供依据。多技能序列测试尚未执行，因此本报告不对自适应分配的序列收益作结论。'},
        *old[3:]]
    headings={
        '一、实验设置与完成情况':'二、实验设置与完成情况',
        '二、总体结果':'三、总体结果',
        '三、按动作来源的完整结果':'四、按动作来源的完整结果',
        '四、指标定义与论文表述边界':'五、指标定义与论文表述边界',
        '五、实验2：离线结果与未完成事项':'六、实验2：离线结果与未完成事项',
        '六、可用于论文的结果描述':'七、可用于论文的结果描述',
        '七、数据与可视化使用说明':'八、数据与可视化使用说明',
    }
    for block in old:
        if block['kind']=='h1' and block['text'] in headings:
            block['text']=headings[block['text']]
    write(OUT/'report_blocks.json',old)
    body=[];md=[]
    for b in old:
        k=b['kind']
        if k in {'title','h1','p'}:
            tag={'title':'h1','h1':'h2','p':'p'}[k]
            body.append(f'<{tag}>{html.escape(b["text"])}</{tag}>')
            md.append(('# ' if k=='title' else '## ' if k=='h1' else '')+b['text'])
        elif k=='table':
            body.append('<table><tr>'+''.join('<th>'+html.escape(str(v))+'</th>' for v in b['headers'])+'</tr>'+
                        ''.join('<tr>'+''.join('<td>'+html.escape(str(v))+'</td>' for v in row)+'</tr>' for row in b['rows'])+'</table>')
            md.append('\n'.join(['| '+' | '.join(b['headers'])+' |','| '+' | '.join(['---']*len(b['headers']))+' |',
                       *['| '+' | '.join(map(str,row))+' |' for row in b['rows']]]))
        else:
            body.append(f'<figure><img src="{b["path"]}"><figcaption>{html.escape(b["text"])}</figcaption></figure>')
            md.append(f'![{b["text"]}]({b["path"]})')
    (OUT/'report.html').write_text('<!doctype html><meta charset="utf-8"><title>CHOREO九Tracker实验报告</title>'+
        '<style>body{max-width:1180px;margin:35px auto;font:16px/1.7 sans-serif;color:#1a2330}table{border-collapse:collapse;width:100%;font-size:13px}th,td{border:1px solid #ccd4df;padding:6px}img{max-width:100%}h2{margin-top:2em}</style>'+''.join(body))
    (OUT/'feishu_可复制报告.md').write_text('\n\n'.join(md)+'\n')
    subprocess.run([str(ROOT/'third_party/GMR/.venv/bin/python'),str(ROOT/'scripts/tools/report_source_study.py'),
                    '--docx-only',str(OUT)],check=True)
    (OUT/'README.txt').write_text('report.docx为完整Word报告；feishu_可复制报告.md可全文复制到飞书；report.html可在浏览器中复制带表格的富文本。\ndashboard.html为离线交互图表；figures包含10组论文图，PNG/PDF/SVG三格式。\n全部实验数据.xlsx和data/episodes.csv保留九种Tracker全部139590次逐次指标；原始NPZ轨迹保存在原实验输出目录。\n数据为完整系统对比；实验2多技能序列未测。\n')

    from openpyxl import Workbook
    book=Workbook(write_only=True)
    for title,items in [('Overall',table),('By_source',source_table),('Failures',failure_table)]:
        sheet=book.create_sheet(title);keys=list(items[0]);sheet.append(keys)
        for item in items:sheet.append([item.get(k) for k in keys])
    fields=['tracker','source','asset_id','seed','trial_key','success','completed','fall','failure_category',
            'mpjpe_m','e_max_m','velocity_error_mps','global_mpjpe_m','elapsed_s','trace_path']
    sheet=book.create_sheet('All_139590_trials');sheet.append(fields)
    counts={name:0 for name in NAMES.values()};seen={name:set() for name in NAMES.values()}
    with (OUT/'data/episodes.csv').open('w',newline='',encoding='utf-8-sig') as file:
        writer=csv.DictWriter(file,fields);writer.writeheader()
        for p in sorted((OLD/'data').glob('episodes.csv')):
            for row in csv.DictReader(p.open(encoding='utf-8-sig')):
                tracker=row['tracker'];assert tracker in counts
                item={field:row.get(field) for field in fields}
                assert item['trial_key'] not in seen[tracker];seen[tracker].add(item['trial_key'])
                writer.writerow(item);sheet.append([item.get(field) for field in fields]);counts[tracker]+=1
        for tracker in ORDER[3:]:
            name=NAMES[tracker]
            for path in sorted((NEW/tracker).glob('workers/*/raw.jsonl')):
                for line in path.open():
                    row=json.loads(line);assert row['trial_key'] not in seen[name]
                    seen[name].add(row['trial_key'])
                    item={key:row.get(key) for key in fields}
                    item.update(tracker=name,**{key:row['metrics'].get(key) for key in
                        ('mpjpe_m','e_max_m','velocity_error_mps','global_mpjpe_m')})
                    item['trace_path']=str(NEW/tracker/'episodes'/row['source']/row['asset_id']/str(row['seed'])/'trace.npz')
                    writer.writerow(item);sheet.append([item.get(field) for field in fields]);counts[name]+=1
    assert all(value==15510 for value in counts.values()),counts
    book.save(OUT/'全部实验数据.xlsx')
    write(OUT/'validation.json',dict(trackers=9,records=sum(counts.values()),per_tracker=counts,
          new_run_complete=read(NEW/'completed.json'),failed_workers=read(NEW/'pool_status.json')['failed_workers'],
          source_table_rows=len(source_table),figures_new=4,original_figures_retained=6))
    archive=ROOT/'outputs/CHOREO_九种Tracker实验报告_精简版_20261028.zip'
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for p in sorted(OUT.rglob('*')):
            if p.is_file() and p.name not in {'receipt.json','phase_record.json'}:
                z.write(p,str(p.relative_to(OUT)))
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None
        assert {'report.docx','feishu_可复制报告.md','report.html','全部实验数据.xlsx','data/episodes.csv'}<=set(z.namelist())
    checksum=hashlib.sha256()
    with archive.open('rb') as file:
        for block in iter(lambda:file.read(1048576),b''):checksum.update(block)
    archive.with_suffix('.zip.sha256').write_text(checksum.hexdigest()+'  '+archive.name+'\n')
    write(OUT/'receipt.json',dict(archive=str(archive),bytes=archive.stat().st_size,sha256=checksum.hexdigest(),
         word=str(OUT/'report.docx'),feishu=str(OUT/'feishu_可复制报告.md'),total_trials=139590))
    print(json.dumps(read(OUT/'receipt.json'),ensure_ascii=False),flush=True)


if __name__=='__main__':main()
