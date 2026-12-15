"""Package completed transition data, a readable manuscript report and FK videos.

No rollout or policy is executed by this exporter. NPZ files are stored in ZIP64
without recompressing already compressed arrays; all episode artifacts are kept.
"""
from __future__ import annotations
import argparse
import collections
import datetime
import hashlib
import html
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import textwrap
import zipfile

ROOT=Path(__file__).resolve().parents[2]
METHODS=("direct","fixed_hermite","fixed_stand_bridge","motion_matching","choreo")
LABELS=("Direct Concatenation","Fixed Hermite","Fixed Stand Bridge","Motion Matching","Full CHOREO")


def make_docx(package):
    from docx import Document
    from docx.shared import Inches,Pt
    from docx.oxml.ns import qn
    content=json.loads((package/"report_content.json").read_text())
    document=Document()
    normal=document.styles['Normal']; normal.font.name='Calibri'; normal.font.size=Pt(10)
    normal.element.rPr.rFonts.set(qn('w:eastAsia'),'Microsoft YaHei')
    document.add_heading(content['title'],0)
    for section in content['sections']:
        document.add_heading(section['title'],1)
        for paragraph in section.get('paragraphs',[]):document.add_paragraph(paragraph)
        for table in section.get('tables',[]):
            document.add_paragraph(table['caption'])
            t=document.add_table(rows=1, cols=len(table['headers'])); t.style='Table Grid'
            for cell,value in zip(t.rows[0].cells,table['headers']):cell.text=str(value)
            for row in table['rows']:
                for cell,value in zip(t.add_row().cells,row):cell.text=str(value)
            for row in t.rows:
                for cell in row.cells:
                    for p in cell.paragraphs:
                        for run in p.runs:run.font.size=Pt(8)
        for name in section.get('figures',[]):
            document.add_picture(str(package/'results'/name),width=Inches(6.3))
            document.add_paragraph(name)
    document.save(package/'实验3_完整实验报告.docx')
    with zipfile.ZipFile(package/'实验3_完整实验报告.docx') as z:assert z.testzip() is None


def report_content(out,rows):
    import csv
    with (out/'results/main_results.csv').open() as f:summary=list(csv.DictReader(f))
    stats=json.loads((out/'paired_statistics.json').read_text())
    manifest=json.loads((out/'manifest.json').read_text())
    def row(method,length='all'):return next(x for x in summary if x['method']==method and x['length']==str(length))
    def fmt(value,n=2):return '—' if value in ('',None) else f'{float(value):.{n}f}'
    tables=[]
    tables.append(dict(caption='表1：完整序列成功率 SSR（%，每种长度每方法500次）',
        headers=['方法','L=2','L=3','L=5','L=8','总体'],rows=[[label,*[fmt(row(m,l)['SSR_pct']) for l in (2,3,5,8,'all')]] for m,label in zip(METHODS,LABELS)]))
    tables.append(dict(caption='表2：总体成功与稳定性（每方法2000次）',headers=['方法','成功数','SSR %','TSR %','跌倒数','FR %'],
        rows=[[label,row(m)['successful'],fmt(row(m)['SSR_pct']),fmt(row(m)['TSR_pct']),str(sum(r['fall'] for r in rows if r['method']==m)),fmt(row(m)['FR_pct'])] for m,label in zip(METHODS,LABELS)]))
    tables.append(dict(caption='表3：跟踪误差（逐episode均值再平均；单位m与m/s）',headers=['方法','全序列MPJPE','过渡MPJPE','全序列速度误差','过渡速度误差'],
        rows=[[label,*[fmt(row(m)[k],5) for k in ('sequence_mpjpe_m','transition_mpjpe_m','sequence_velocity_error_m_s','transition_velocity_error_m_s')]] for m,label in zip(METHODS,LABELS)]))
    tables.append(dict(caption='表4：边界不连续性（分别统计参考和实际；rad、rad/s）',headers=['方法','参考 Jq','参考 Jdq','实际 Jq','实际 Jdq'],
        rows=[[label,*[fmt(row(m)[t+'_'+k],5) for t in ('reference','executed') for k in ('position_jump_rad','velocity_jump_rad_s')]] for m,label in zip(METHODS,LABELS)]))
    tables.append(dict(caption='表5：实际执行边界窗口平滑性',headers=['方法','窗口峰值速度 rad/s','窗口平均加速度 rad/s²','窗口峰值加速度 rad/s²'],
        rows=[[label,*[fmt(row(m)['executed_'+k],4) for k in ('window_max_abs_velocity_rad_s','window_mean_abs_acceleration_rad_s2','window_max_abs_acceleration_rad_s2')]] for m,label in zip(METHODS,LABELS)]))
    tables.append(dict(caption='表6：配对主指标SSR比较（CHOREO−基线，百分点）',headers=['基线','SSR差','95% CI','Holm校正p','支持SSR优势'],
        rows=[[x['baseline'],fmt(100*x['ssr_difference']),f"[{100*x['ci95'][0]:.2f}, {100*x['ci95'][1]:.2f}]",f"{x['holm_adjusted_p']:.5g}",'是' if x['choreo_superior_on_primary_ssr'] else '否'] for x in stats['comparisons']]))
    tables.append(dict(caption='表7：过渡分母及未到达边界（每方法计划7000个）',headers=['方法','实际尝试','过渡成功','Reject','未到达'],
        rows=[[label,*[row(m)[k] for k in ('transitions_attempted','transitions_successful','transitions_rejected','transitions_not_reached')]] for m,label in zip(METHODS,LABELS)]))
    tables.append(dict(caption='表8：失败分类与观测覆盖量',headers=['方法','物理失败','过渡/跟踪失败','资源/运行时/超时','观测帧数'],
        rows=[[label,row(m)['physical_failures'],row(m)['transition_or_tracking_failures'],'/'.join(row(m)[k+'_failures'] for k in ('resource','runtime','timeout')),row(m)['observed_frames']] for m,label in zip(METHODS,LABELS)]))
    mm=next(x for x in stats['comparisons'] if x['baseline']=='motion_matching')
    reject=sum(b.get('rejected',False) for r in rows for b in r['boundaries'])
    conclusion=(f"在本实验固定序列、共享候选库和冻结GMT条件下，CHOREO总体SSR为{fmt(row('choreo')['SSR_pct'])}%，"
        f"FR为{fmt(row('choreo')['FR_pct'])}%。相对共享Bridge库的Motion Matching，SSR差为{100*mm['ssr_difference']:.2f}个百分点，"
        f"配对95% CI为[{100*mm['ci95'][0]:.2f}, {100*mm['ci95'][1]:.2f}]，Holm校正p={mm['holm_adjusted_p']:.5g}。"
        f"{'预设的SSR优势检验通过。' if mm['choreo_superior_on_primary_ssr'] else '预设的SSR优势检验未通过。'}")
    sections=[dict(title='一、结论摘要',paragraphs=[conclusion,
        '不能把结果概括为“所有指标最优”。TSR、跟踪误差和边界平滑性必须分别阅读；失败前缀的较低误差不能替代完整序列成功率。',
        f"全部10000次已结束：五方法各2000次、每种长度各100条固定序列、每序列五种子。Reject次数合计{reject}。"]),
      dict(title='二、实验设计与共享库公平性',paragraphs=[
        '比较Direct Concatenation、Fixed Hermite、Fixed Stand Bridge、Motion Matching、Full CHOREO。相同400条提示经固定词表解析为共享计划，gold_action_ids不传给方法。该实验隔离过渡执行，不能作为独立LLM或任务语义能力评测。',
        '所有方法固定GMT checkpoint、G1机器人模型、动作资产、初始准备段、跌倒口径和控制条件；不训练、不微调、测试时梯度为零。单worker CPU执行，相关计算线程各1。种子为11、23、37、53、71；在各过渡边界注入同种子确定的0–0.03m/s水平速度增量。',
        'Direct不插入控制步；Fixed Hermite使用固定24帧Hermite；Fixed Stand使用固定站立尾部最多120帧和两侧24帧插值；Motion Matching使用固定关节姿态L1距离在共享候选边界窗内检索；CHOREO采用冻结adaptive_v1自适应Blend/Bridge/Reject路由。',
        'Direct/Fixed Hermite/Fixed Stand采用static入口匹配；Motion Matching与CHOREO采用pose_search。入口匹配方式是方法定义的一部分，不能将全部差异只归于单个评分项。',
        'Motion Matching与CHOREO共享7个Bridge候选及其哈希固定的资产和边界窗：'+', '.join(manifest['candidates'])+'。共享库条件下的配对结果可回应“仅因为独享Bridge Library”的质疑，但不等同于跨库泛化证明。']),
      dict(title='三、指标与固定阈值',paragraphs=[
        'SSR分母为全部计划rollout，成功要求技能按序完成、技能跟踪通过且所有预定边界通过；FR分母同样为全部计划rollout。TSR分母仅包含实际进入过渡处理的尝试，包括Reject；未到达边界另报。',
        'MPJPE在23个关节对应Body Link原点上计算，分别减去各自Root位置，不做额外朝向对齐。Velocity Error是同一Body Link集合的相对位置有限差分之差，dt=0.02s。全序列统计排除初始化准备段；过渡窗口包含A尾部0.2s、全部插入段与B头部0.2s。',
        '边界Jq/Jdq分别统计参考和实际轨迹，相邻采样点的关节角/角速度平均绝对跳变；实际轨迹同时报告窗口峰值速度及平均/峰值加速度。',
        '目标技能首个执行采样的MAJE≤0.30rad且MPJPE≤0.15m；技能段平均MAJE≤0.30rad且平均MPJPE≤0.15m。跌倒为根高度低于0.20m或躯干倾角超过75°连续5个控制采样。接触证据保留，但非法接触没有单独作为自动跌倒判据。阈值是本实验固定口径，不应表述为已验证的通用G1标准。',
        '主指标SSR以序列为cluster，五种子保持配对；2000次按长度分层bootstrap产生95% CI，10000次配对符号随机化检验，四个基线比较采用Holm校正。其他指标是描述性结果，不冒充均已做显著性验证。']),
      dict(title='四、完整数值结果',tables=tables),
      dict(title='五、论文可用结果段落',paragraphs=[conclusion,
        f"在固定G1/GMT执行条件下，完整CHOREO在多技能序列上的SSR为{fmt(row('choreo')['SSR_pct'])}%，跌倒率为{fmt(row('choreo')['FR_pct'])}%。"
        '与直接拼接、固定插值和固定站立策略的差异见表1–6。对于使用同一Bridge候选库的Motion Matching，对照排除了库独占这一因素；结论限于该任务集、执行器和冻结实现。',
        '建议将论文核心结论写成“在共享候选库条件下改善完整序列成功率与稳定性”，不要写“所有指标最优”或“证明普遍最优”。'],figures=['success_stability.png','paired_ssr_difference.png']),
      dict(title='六、误差、平滑性与可视化',paragraphs=[
        '误差表基于实际观测前缀，失败样本可能较早终止，因此必须与帧覆盖量、SSR、FR和未到达边界数共同解读。插入Bridge会改变时长，平滑性改善也可能伴随更长的执行时间。',
        'results/report.html提供长度筛选、代表序列、五方法实际/参考轨迹交互回放；visualizations/下另提供长度2/3/5/8各一个五方法并排MP4，方便直接播放。蓝色为实际、灰色为参考；由保存的MuJoCo FK数据重建，Root居中。视频时间被压缩，屏幕标注真实仿真时刻；它不是原始机器人录像，也没有重新执行试次。',
        '代表例按任务编号选择首个完整五方法组，不按观感挑选；交互报告另显示首个方法结果不一致的组。所有其余试次仍完整提供原始数据。'],figures=['tracking_error.png','boundary_discontinuity.png','boundary_window_smoothness.png','failure_breakdown.png']),
      dict(title='七、复现证据、中断与局限',paragraphs=[
        '原始运行保存1114次后中断，确切退出原因没有记录。10月24日明确续跑时，16个当前主线文件已变化，故使用原先已保存的Python源码快照隔离运行；127个输入/源码哈希及103组动作资产核验一致。原1114条episode哈希保持不变，未完成的单个尝试另行保存，最终计划试次键无重复。',
        '全部失败保留，资源/运行时/超时与物理/过渡跟踪失败分开报告。完整轨迹用float32压缩保存，指标在转换前计算。无真机命令；该实验不能替代真实机器人验证。',
        f"本次Reject总数为{reject}。"+('没有Reject观测，不能据此单独论证Reject组件的作用。' if reject==0 else 'Reject样本包含在TSR尝试分母与SSR总分母中。'),
        '固定任务库曾用于历史开发；本次结果不应宣称全新未见基准。还需独立任务集、更多Tracker/动作库和阈值敏感性研究才能支持更广的泛化结论。',
        '包内包含全部episode目录（原始轨迹、段结果与运行证据）、逐episode/边界/接缝表、worker原始JSONL、冻结输入、源码快照、配置/权重哈希和日志。未捆绑上游checkpoint和完整动作资产库；其固定路径与哈希在manifest中，可在原项目资源环境复现。'])]
    if manifest.get('tracker_selection','gmt_g1')=='auto':
        for section in sections:
            section['paragraphs']=[p.replace('冻结GMT','统一自动分配的冻结Tracker').replace(
                '固定GMT checkpoint','固定候选Tracker checkpoint并采用相同自动分配策略').replace(
                '固定G1/GMT','固定G1/统一自动Tracker分配') for p in section.get('paragraphs',[])]
        sections[-1]['paragraphs'][0]='本次采用独立的自动Tracker分配运行目录，原有单GMT实验与下载包保留。实际Tracker路径、切换次数及交接证据需要独立报告，不因开关启用而宣称发生了切换。'
        sections[0]['paragraphs'].append('实际观测跨Tracker切换总数：'+str(sum(r.get('observed_tracker_switch_count',0) for r in rows))+'。')
    return dict(title='实验3：CHOREO过渡机制完整实验报告',sections=sections,overall=summary,statistics=stats)


def make_pdf(package,content):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    from matplotlib.font_manager import FontProperties, fontManager
    fontManager.addfont('/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf')
    font=FontProperties(family=['DejaVu Sans','Droid Sans Fallback'])
    with PdfPages(package/'实验3_完整实验报告.pdf') as pdf:
        for section in content['sections']:
            paragraphs=section.get('paragraphs',[])
            lines=[]
            for p in paragraphs:lines+=textwrap.wrap(p,54)+['']
            if not lines:lines=['数值表见下页。']
            for start in range(0,len(lines),43):
                fig=plt.figure(figsize=(8.27,11.69)); fig.text(.07,.95,section['title'],fontproperties=font,fontsize=16)
                for j,line in enumerate(lines[start:start+43]):fig.text(.07,.90-j*.019,line,fontproperties=font,fontsize=10)
                pdf.savefig(fig); plt.close(fig)
            for table in section.get('tables',[]):
                fig,ax=plt.subplots(figsize=(11.69,6)); ax.axis('off')
                ax.set_title(table['caption'],fontproperties=font,fontsize=13,pad=25)
                t=ax.table(cellText=table['rows'],colLabels=table['headers'],loc='center',cellLoc='center')
                t.auto_set_font_size(False); t.set_fontsize(8); t.scale(1,2.8)
                for cell in t.get_celld().values():cell.get_text().set_fontproperties(font); cell.get_text().set_fontsize(8)
                fig.tight_layout(); pdf.savefig(fig); plt.close(fig)
            for name in section.get('figures',[]):
                path=package/'results'/name
                if path.exists():
                    fig,ax=plt.subplots(figsize=(11.69,6)); ax.imshow(plt.imread(path)); ax.axis('off'); fig.tight_layout()
                    pdf.savefig(fig); plt.close(fig)


def make_videos(package):
    import numpy as np
    from PIL import Image,ImageDraw,ImageFont
    page=(package/'results/report.html').read_text()
    cases=json.loads(page.split('const data=',1)[1].split(';let playing=',1)[0])['cases']
    destination=package/'visualizations'; destination.mkdir()
    font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',14)
    index=[]
    for length in (2,3,5,8):
        case=next(c for c in cases if c['length']==length)
        methods={m['method']:m for m in case['methods']}
        filename=f"L{length}_{case['task_id']}_seed{case['seed']}_five_methods.mp4"
        command=['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','1600x480','-r','10','-i','-',
                 '-an','-c:v','libx264','-threads','1','-preset','fast','-crf','22','-pix_fmt','yuv420p',str(destination/filename)]
        process=subprocess.Popen(command,stdin=subprocess.PIPE)
        maximum=max(m['time'][-1] for m in methods.values())
        for frame,timepoint in enumerate(np.linspace(0,maximum,180)):
            image=Image.new('RGB',(1600,480),'white'); draw=ImageDraw.Draw(image)
            draw.text((10,10),f"Saved FK replay | L={length} | {case['task_id']} | seed={case['seed']} | time compressed",font=font,fill='black')
            for panel,(method,label) in enumerate(zip(METHODS,LABELS)):
                m=methods[method]; times=np.asarray(m['time']); i=min(int(np.searchsorted(times,timepoint)),len(times)-1)
                origin=panel*320; draw.text((origin+8,42),label,font=font,fill='black')
                draw.text((origin+8,65),f"t={times[i]:.1f}s  MPJPE={m['error'][i]:.3f}m",font=font,fill='black')
                draw.text((origin+8,88),('PASS' if m['success'] else 'FAIL')+(' | trace ended' if timepoint>times[-1] else ''),font=font,fill='green' if m['success'] else 'red')
                for points,color,width in ((m['ref'][i],'#bac1cc',3),(m['p'][i],'#2563eb',3)):
                    for j,p in enumerate(points):
                        a=points[m['parents'][j]] if m['parents'][j]>=0 else [0,0,0]
                        x,y=origin+160+p[0]*135,320-p[2]*135
                        draw.line((origin+160+a[0]*135,320-a[2]*135,x,y),fill=color,width=width)
                        draw.ellipse((x-2,y-2,x+2,y+2),fill=color)
                draw.line((origin+1,115,origin+1,460),fill='#dddddd')
            draw.text((10,455),'Blue: executed | Gray: reference | Root-relative side view | No new rollout',font=font,fill='black')
            process.stdin.write(image.tobytes())
            if frame==90:image.save(destination/(filename+'.png'))
        process.stdin.close(); assert process.wait()==0
        index.append(dict(length=length,task_id=case['task_id'],seed=case['seed'],video=filename,selection='first complete five-method group by task/seed order'))
    (destination/'selection_manifest.json').write_text(json.dumps(index,indent=2)+'\n')


def package_all(out):
    rows=[json.loads(p.read_text()) for p in sorted(out.glob('episodes/*/*/*/episode.json'))]
    tasks=json.loads((out/'tasks.json').read_text()); manifest=json.loads((out/'manifest.json').read_text())
    expected={f"{m}|{t['task_id']}|{s}" for m in METHODS for t in tasks for s in manifest['seeds']}
    assert len(rows)==10000 and {r['trial_key'] for r in rows}==expected
    assert all(n==500 for n in collections.Counter((r['method'],r['sequence_length']) for r in rows).values())
    assert json.loads((out/'results/export_manifest.json').read_text())['complete']
    package=out/'paper_package_20261026'; package.mkdir(exist_ok=False)
    shutil.copytree(out/'results',package/'results')
    content=report_content(out,rows)
    (package/'report_content.json').write_text(json.dumps(content,ensure_ascii=False,indent=2)+'\n')
    make_pdf(package,content)
    subprocess.run([str(ROOT/'third_party/GMR/.venv/bin/python'),str(Path(__file__).resolve()),'--docx',str(package)],check=True)
    make_videos(package)
    raw=package/'data'; raw.mkdir()
    with (raw/'all_10000_episodes.jsonl').open('w') as f:
        for r in rows:f.write(json.dumps(r,ensure_ascii=False)+'\n')
    for name in ('manifest.json','tasks.json','harness.yaml','skills.yaml','production_assets.json','environment.txt',
                 'summary.json','paired_statistics.json','worktree_status.txt','worktree.patch','launch.json'):
        if (out/name).exists():shutil.copyfile(out/name,raw/name)
    content_rows=''.join('<h2>'+html.escape(s['title'])+'</h2>'+''.join('<p>'+html.escape(p)+'</p>' for p in s.get('paragraphs',[]))+
        ''.join('<h3>'+html.escape(t['caption'])+'</h3><table><tr>'+''.join('<th>'+html.escape(h)+'</th>' for h in t['headers'])+'</tr>'+''.join('<tr>'+''.join('<td>'+html.escape(str(v))+'</td>' for v in row)+'</tr>' for row in t['rows'])+'</table>' for t in s.get('tables',[])) for s in content['sections'])
    (package/'实验3_完整实验报告.html').write_text('<!doctype html><meta charset="utf-8"><style>body{font:16px system-ui;max-width:1150px;margin:35px auto;line-height:1.8}table{border-collapse:collapse}td,th{border:1px solid #ccc;padding:8px}p{text-align:justify}</style><h1>'+content['title']+'</h1>'+content_rows)
    (package/'00_先读我.txt').write_text('实验3已完成10000次。\n\n先阅读：实验3_完整实验报告.pdf / .docx / .html\n交互回放：results/report.html（用浏览器打开，保持整个文件夹结构）\n直接播放视频：visualizations/*.mp4（四种长度的五方法并排实际/参考FK重建回放，不是原始录像）\nExcel：results/experiment3_results.xlsx；CSV/LaTeX和PNG/PDF图都在results。\n全部逐次记录：data/all_10000_episodes.jsonl。\n完整版还包含raw_episodes/下全部原始NPZ轨迹与逐段日志、worker原始JSONL、冻结源码及中断证据。\n模型checkpoint和动作主库不重复捆绑，其路径/SHA在manifest中。\n\n论文主张以报告中的配对统计为准；不能声称所有指标普遍最优。\n')
    def archive(path,full):
        inventory=[]
        with zipfile.ZipFile(path,'w',allowZip64=True) as z:
            def add(source,name):
                compressed=source.suffix.lower() not in {'.npz','.mp4','.png','.xlsx','.docx','.pdf','.zip'}
                z.write(source,name,compress_type=zipfile.ZIP_DEFLATED if compressed else zipfile.ZIP_STORED,compresslevel=1 if compressed else None)
                inventory.append(dict(path=name,bytes=source.stat().st_size))
            for p in sorted(package.rglob('*')):
                if p.is_file():add(p,'CHOREO_实验3/'+str(p.relative_to(package)))
            if full:
                for p in sorted((out/'episodes').rglob('*')):
                    if p.is_file():add(p,'CHOREO_实验3/raw_episodes/'+str(p.relative_to(out/'episodes')))
                for directory in ('source_snapshot','workers'):
                    for p in sorted((out/directory).rglob('*')):
                        if p.is_file() and p.name!='run.lock':add(p,'CHOREO_实验3/evidence/'+str(p.relative_to(out)))
                for p in sorted((out/'control_20261024_v1').rglob('*')):
                    if 'frozen_workspace' not in p.parts and p.is_file() and p.suffix!='.lock':
                        add(p,'CHOREO_实验3/evidence/'+str(p.relative_to(out)))
                for name in ('stdout.log','stderr.log'):
                    add(out/name,'CHOREO_实验3/evidence/'+name)
            z.writestr('CHOREO_实验3/archive_inventory.json',json.dumps(inventory,ensure_ascii=False))
        with zipfile.ZipFile(path) as z:
            assert len(z.infolist())==len(inventory)+1
            if not full:assert z.testzip() is None
        print(json.dumps({'archive':str(path),'bytes':path.stat().st_size,'entries':len(inventory)+1}),flush=True)
        return dict(path=str(path),bytes=path.stat().st_size,entries=len(inventory)+1)
    light=archive(out/'CHOREO_实验3_报告图表与全部指标数据.zip',False)
    full=archive(out/'CHOREO_实验3_完整版_含全部原始轨迹.zip',True)
    record=dict(completed=10000,light=light,full=full,raw_episode_count=len(rows),
                created_at=datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat())
    (out/'delivery_manifest_20261026.json').write_text(json.dumps(record,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(record,ensure_ascii=False),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir',type=Path)
    parser.add_argument('--docx',type=Path)
    args=parser.parse_args()
    if args.docx:make_docx(args.docx)
    else:package_all(args.output_dir.resolve())
