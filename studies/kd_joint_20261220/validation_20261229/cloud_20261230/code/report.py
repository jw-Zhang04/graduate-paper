from pathlib import Path
from weasyprint import HTML
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"results"
sty="""
@page { size:A4; margin:15.5mm 16mm 16mm; @top-left{content:'HAR     /     DISTILLATION                                   跨人知识迁移';font:8pt 'Noto Sans CJK SC';letter-spacing:1px;color:#516a7d} @top-right{content:'2026.12.30      •      f41de097';font:8pt 'DejaVu Sans';color:#516a7d} @bottom-left{content:'新用户动作识别     /     六轴教师与三轴学生';font:7.6pt 'Noto Sans CJK SC';color:#496479} @bottom-right{content:counter(page) '    /    ' counter(pages);font:8pt 'DejaVu Sans';color:#496479} }
*{box-sizing:border-box}
html{font:10.0pt/1.58 'DejaVu Sans','Noto Sans CJK SC',sans-serif;color:#18354a}
body{margin:0}
section{break-before:page;border-top:2.6pt solid #0c776e;padding-top:9pt}
section:first-of-type{break-before:auto}
sup,sub {line-height:0}
p{margin:5pt 0 7pt}
h1{font:700 19pt/1.33 'Noto Sans CJK SC';letter-spacing:-.3pt;color:#0c2c45;margin:2pt 0 9pt} 
h2{font-size:12.25pt;margin:11pt 0 4pt;color:#0c3b56;line-height:1.5}
h3{font-size:10.6pt;margin:8pt 0 2pt;color:#146960}
em{font-style:normal;color:#9e3e1c;font-weight:700}
b,strong{color:#103d50}
.top{font-weight:700;color:#05766b;letter-spacing:.6pt;font-size:8.4pt;margin:1pt 0 4pt}
.lead{font-size:11.3pt;color:#183f50;line-height:1.62;margin:6pt 0 10pt}
.box,.math{background:#edf6f4;border-left:2.6pt solid #0e8274;margin:7pt 0;padding:7pt 10pt;font-size:9.85pt;line-height:1.6}
.math{font-family:'DejaVu Sans','Noto Sans CJK SC';background:#f0f4f8;border-color:#40678a;line-height:1.8}
.amber{background:#fcf3e9;border-color:#b65323}
.src,.small{color:#456176;font-size:8.65pt;line-height:1.55;margin:5pt 0}
.src{border-top:.5pt solid #c3d3db;padding-top:6pt;margin-top:10pt}
a{color:#05675f;text-decoration:underline;text-decoration-thickness:.4pt;text-underline-offset:1pt}
table{border-collapse:collapse;width:100%;margin:6pt 0 7pt;line-height:1.5;font-size:9.25pt}
th,td{text-align:right;vertical-align:top;border-bottom:.55pt solid #D9E3E7;padding:4.2pt 4.4pt}
th{background:#153f54;color:white;font-weight:500}
td:first-child,th:first-child{text-align:left;white-space:nowrap}
tr:nth-child(even) td{background:#f4f7f8}
.txt td,.txt th{text-align:left}
.compact td,.compact th{font-size:8.55pt;padding:3.5pt 4pt}
div.row{padding:7pt 0;border-bottom:.5pt solid #d4e2e3;line-height:1.52;font-size:9.65pt}
div.row b{font-size:10.45pt;display:block;color:#0e5961;margin-bottom:2pt}
.tag{font-size:8.6pt;color:#9c421e;font-weight:700}
.ref{font:8.75pt/1.5 'DejaVu Sans','Noto Sans CJK SC';padding:5.7pt 0 5pt 22pt;text-indent:-22pt;border-bottom:.5pt solid #d4e2e3;break-inside:avoid}
.ref b{font-size:9pt}
@media screen{body{max-width:810px;margin:auto;background:#eef3f5}section{background:#fff;padding:30px 42px 45px;margin:24px auto}}
"""
pages=[]
def page(key,title,lead):
    pages.append(f'<div class="top">{len(pages)+1:02}　 /　 {key}</div><h1>{title}</h1><div class="lead">{lead}</div>')
def emit(t):pages[-1]+=t
def h(t):emit(f'<h2>{t}</h2>')
def p(t):emit(f'<p>{t}</p>')
def note(t):emit(f'<div class="small">{t}</div>')
def box(t,c=''):emit(f'<div class="box {c}">{t}</div>')
def eq(t):emit(f'<div class="math">{t}</div>')
def table(rows,css=''):
    lines=rows.strip().split('\n')
    pieces=[]
    for n,r in enumerate(lines):
        col='th' if not n else 'td'
        pieces.append('<tr>'+''.join(f'<{col}>{x.strip()}</{col}>' for x in r.strip().split('|'))+'</tr>')
    emit('<table class="'+css+'">'+''.join(pieces)+'</table>')
git='https://github.com/jw-Zhang04/graduate-paper/blob/f41de0972451281b56252a378e19c01a8b932f59/studies/kd_joint_20261220/'
def src(*items):
    emit('<div class="src">'+'　·　'.join(f'<a href="{git+p}">{label}</a>' for label,p in items)+'</div>')
def f(x,n=3):
    return f'{x:+.{n}f}'.replace('-','−')
def save():
    doc='<!DOCTYPE html><html lang="zh-CN"><head><meta charset="utf-8"><title>从六轴到三轴 · 拆开动作先验与时间信息</title><style>'+sty+'</style></head><body>'+''.join('<section>'+s+'</section>' for s in pages)+'</body></html>'
    (ROOT/'report.html').write_text(doc,encoding='utf-8')
    HTML(string=doc,base_url=str(ROOT)).write_pdf(str(ROOT/'report.pdf'))
import numpy as np
sty+="""
.tabnote{font-size:9pt;color:#435c71;margin:4pt 0 0}
.num{display:flex; gap:10pt;margin:7pt 0 9pt}
.num div{flex:1; padding:6pt 8pt;background:#e9f2f4;border-top:1.6pt solid #16786e;color:#36546a;font-size:9pt}
.num b{display:block;color:#14505a;font-size:16pt}
.ref{font-size:9.2pt;line-height:1.5}
a{color:#126e72}
"""
def read(k):return pd.read_csv(OUT/(k+'.csv'))
D=read('contrasts').set_index(['arch','contrast','ds'])
S=read('levels').set_index(['arch','loss','ds'])
A=('base','wide')
name={'base':'6.8K','wide':'25K'}
def val(a,k,d='equal'):return D.loc[a,k,d]
def ss(a,k,d='equal'):return S.loc[a,k,d]
def interval(r,m='F1',n=3):
    return f(r[m],n)+' ['+f(r[m+'_lo'],n)+', '+f(r[m+'_hi'],n)+']'
def pairs(rows,full=True):
    s=['配对差|宽度|ΔF1 [95% 人员区间]|提高人数|ΔNLL|ΔTop-2']
    for label,k in rows:
        for a in (A if full else ['base']):
            r=val(a,k)
            s.append(f'{label}|{name[a]}|{interval(r)}|{int(r.F1_positive)}/41|{f(r.NLL,5)}|{f(r.top2)}')
    table('\n'.join(s),'compact')
def celltable(rows):
    z=['目标|MOT 小|UCI 小|小模型均值|MOT 宽|UCI 宽|宽模型均值']
    for key,label in rows:
        z.append(label+'|'+'|'.join(f'{ss(a,key,d).F1:.3f}' for a in A for d in ['MOT','UCI','equal']))
    table('\n'.join(z),'compact')
def minis(rows):
    emit('<div class="num">'+''.join(f'<div><b>{a}</b>{b}</div>' for a,b in rows)+'</div>')
def view():
    page("效果图　/　读图先看零线","小模型的概率变化比首选动作变化更清楚","两库、41 名开发人员的 6.8K 模型。每行都是左侧方法减右侧方法。左图越向右，宏 F1 越高。右图越向左，原始 NLL 越低。灰线为零差异。")
    entries=[("比较基准",None),("六轴先验 − LS10","R66-LS10"),("六轴先验 − 三轴先验","R66-R33"),
        ("拆分动作先验",None),("恢复 LS 流入量 − 六轴先验","R60-R66"),("六轴先验 − 仅六轴流入","R66-R06"),
        ("配平熵后的关联余项","shape_3to6"),("时间监督",None),("同步 − 无辅助头","Sync-R66"),("同步 − 随机相位","Sync-Phase"),("同步 − 同人同动作错窗","Sync-Other"),
        ("逐窗监督",None),("完整 SF − 六轴先验","SF-R66"),("树方差 − 等强度","TreeVar-TreeUniform"),("跨人收缩 − 等强度","PersonRep-Uniform")]
    svg=['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 680 550" width="100%" style="font:12px DejaVu Sans,Noto Sans CJK SC;color:#28495a">']
    def label(x,y,t,weight=400,col='#29485a',anchor='start',size=12):
        svg.append(f'<text x="{x}" y="{y}" fill="{col}" font-size="{size}px" font-weight="{weight}" text-anchor="{anchor}">{t}</text>')
    def ln(x,y,x1,y1,color,w):svg.append(f'<line x1="{x}" y1="{y}" x2="{x1}" y2="{y1}" stroke="{color}" stroke-width="{w}"/>')
    label(9,20,'训练条件与对照',700)
    ax=[(216,413,'F1',-.68,.68,[-.6,-.3,0,.3,.6],'宏 F1 差值（点）'),(458,665,'NLL',-.036,.018,[-.03,-.02,-.01,0,.01],'原始 NLL 差值')]
    for L,R,metric,lo,hi,ticks,title in ax:
        xx=lambda t:L+(t-lo)/(hi-lo)*(R-L)
        label((L+R)/2,20,title,700,anchor='middle')
        for t in ticks:
            a=xx(t)
            ln(a,46,a,538,'#7592a4' if not t else '#dce6eb',1.6 if not t else .6)
            label(a,40,str(t).replace('-','−'),anchor='middle',size=11)
    for i,(lab,k) in enumerate(entries):
        y=62+i*31
        if k is None:
            svg.append(f'<rect x="0" y="{y-13}" width="680" height="25" fill="#e9f3f3"/>')
            label(8,y+4,lab,700,'#12655d')
            continue
        label(8,y+4,lab)
        v=val('base',k)
        for L,R,metric,lo,hi,ticks,title in ax:
            xx=lambda t:L+(t-lo)/(hi-lo)*(R-L)
            c='#00786d' if v[metric]*(1 if metric=='F1' else -1)>0 else '#b4562d'
            x=xx(v[metric]);l=xx(v[metric+'_lo']);r=xx(v[metric+'_hi'])
            assert L<=l<=x<=r<=R
            ln(l,y,r,y,c,1.65)
            for a in [l,r]:ln(a,y-3.2,a,y+3.2,c,1.3)
            svg.append(f'<circle cx="{x}" cy="{y}" r="4.2" fill="{c}" stroke="#fff" stroke-width=".85"/>')
    emit(''.join(svg)+'</svg>')
    note("圆点为两库等权均值。绿色表示指标方向改善，棕色表示恶化。误差线为固定模型下库内配对重抽人员的 95% 描述区间。各比较共享人员和训练轨迹，指标之间也有关联。")
    box("只看 F1，图中所有区间都覆盖零。原始 NLL 可以在排序几乎不变时改善。尤其是改变错类流入这一步，平均损失恶化主要发生在双方都判错的窗口，贡献 +0.00873，总变化为 +0.00977。")


def intro():
    page("结论　/　研究审查与新增配对实验","六轴教师究竟给小模型带来了什么？","保留 6.8K Prior6 作为工程候选。最有研究价值的问题，是六轴教师改善了哪些动作之间的关系，以及仅靠三轴教师能否复现这部分作用。")
    minis([('+0.527','四库小模型相对 LowKD 的 F1 增量'),('−0.112','新两库小模型去掉列偏好后的 F1 变化'),('−0.023','新两库小模型加同步任务后的 F1 变化')])
    h("最值得保留的发现")
    p("两库新增实验把动作先验拆成三部分。<b>从普通平滑换到六轴先验，类别总流入和类间关联都能降低原始 NLL。</b> 从三轴换到六轴，列总量的额外作用却很小。两次比较回答不同的问题，不能由此认定类别偏好都应消除。")
    box("主要研究产出是受控干预。可在三轴教师上只输入六轴教师的一个数，配平错类分布的平均熵，再检验六轴动作关系有多少不可替代的价值。这个对照不增加学生推理参数。")
    h("对两个外部建议的取舍")
    p("本地 GPT 提议的同步任务，确实能让三轴网络学到转动能量的局部变化。它在 6.8K 上未提高平均识别率，25K 上也没有稳定超过错窗对照。主模型暂不增加辅助头。")
    p("Gemini 建议按树间差异决定每窗收缩。这里有可检验的约束冲突。不同窗口乘不同系数会移动动作中心。本文同时实测了逐窗收缩、保持中心的分组收缩及分别匹配强度的简单缩放。")
    h("怎么读这份报告")
    table("""来源|范围|用途
GitHub f41de097|四库 112 人，原有 6 种子|审查原有结论，未重算本地成绩
新配对开发研究|MOT 24 人，UCI 17 人，两种子|检验新假说，共 16,611 个留出窗
外部文献|方法原文、数据说明、预印本|判断方法边界，不作为本项目成绩""","txt")
    note("各页 F1 和 Top-2 均为百分点，NLL 为自然对数损失，负差为改善。区间仅描述固定模型下的人员差异。新增研究使用旧开发数据和旧版 600 步教师流程，不能和四库加总或视作独立外验。")
    src(('仓库研究决策','validation_20261229/THREE_DATASETS.md'),('四阶段复盘','validation_20261229/REVIEW_20261230.md'))

    view()
    page("原始证据　/　GitHub f41de097","先把表现欠佳的指标和比较对象说清楚","四库完整表最适合交代方法的适用范围。三库表支持在保留重力信息的条件下讨论部署选择。这个范围是看过开发结果后确定的。")
    table("""比较|AICOS|KU|MotionSense|WISDM
6.8K Prior6 − LowKD，独立选参|+0.028|−0.289|+0.901|+1.469
6.8K SFixed6 − Prior6，固定 2400 步|−0.292|+0.746|−0.140|+0.105
25K SFixed6 − Prior6，固定 2400 步|−0.402|+0.581|+0.369|−0.190""","compact")
    note("表内分库数值来自原仓库。2400 步是独立完整退火的敏感性结果，原主周期为 1200 步。")
    h("KU 和 AICOS 需要不同的解释")
    p("<b>KU。</b> 与 LowKD 比，小模型的动作先验略输。固定树教师后加回逐窗差异，KU 在两个宽度和两种周期均获益。弱项出在具体监督方式。官方数据说明确认采集时省略了重力项 [12]，但一库不能识别重力的因果作用。")
    p("<b>AICOS。</b> 小模型 Prior6 与 LowKD 接近。相同中心下再加入逐窗变化，四种预算与宽度的 F1 均下降。25K 独立内选时 SFixed6 相对 Prior3 的 NLL_T 改善 0.0245。概率收益和首选错误可以并存。")
    p("<b>MotionSense 和 WISDM。</b> 两库使 6.8K Prior6 的四库均值高于 LowKD。WISDM 六轴教师相对三轴教师自身只多 0.31 点。教师增益与学生比另一种算法的增益有不同分母。")
    h("三库收口会改变读者看到的跨容量差距")
    table("""比较，独立选参宏 F1|四库|三库
小 Prior6 − 小 LowKD|+0.527|+0.799
小 Prior6 − 宽 CE|+0.099|+0.576
小 Prior6 − 宽 LowKD|−0.759|−0.105
小 Prior6 − 宽 Prior3|−0.955|−0.624""","compact")
    box("三库小模型约用同系列宽模型 27% 的参数。四库对强宽模型仍有接近 1 点差距。若要宣称实用非劣，应预先说明可容忍损失，并用配对区间检验。当前不足以声称达到主流大模型水平。","amber")
    src(('固定树教师','validation_20261229/results/fixed/contrasts.csv'),('独立选参','validation_20261229/PERFORMANCE_RESULTS.md'),('三库表','validation_20261229/THREE_DATASETS.md'))

    page("研究设计　/　完整 CNN 训练","把六轴教师的信息拆成可以互换的部分","以 MotionSense 与 UCI HAR 的旧开发记录做受控先导。对每个动作，三轴与六轴教师分别给出一行非真类分布。只替换目标，保持学生、初始化、采样、增强和优化轨迹的随机来源一致。")
    table("""项目|新增实验协议
数据|MotionSense 24 人，10,709 个评价窗。UCI HAR 仅用官方训练集内 17 名开发人，5,902 个评价窗。两库均为六类 [10,11]
隔离|各库四折，按人留出。教师预测训练窗时另排除该窗所属评分折。16 条训练流。未用 UCI 官方测试人员
教师|旧流程的 ExtraTrees，128 棵、最小叶 5、原窗拟合、增强窗评分。非真类分配基于温度 2 的概率
学生|三轴输入另派生模长与差分模长。三层一维卷积、批归一化、平均和最大池化。6,854 或 25,222 参数
优化|7311、7312 两种子。每批 96，600 步，AdamW，学习率 0.003 余弦降至 0.0003，权重衰减 0.01
计分|各人宏 F1，先均种子，再等权平均人员，最后等权平均两库。NLL 使用原始分数。动态与静态为完整混淆矩阵中相应类别 F1 的均值
不确定性|各库内有放回抽人员 10,000 次，同人两法成对，保持两库等权。未重抽模型、种子和折，也未校正多重探索""","txt compact")
    h("对照和新拟合的边界")
    p("沿用前一批同流程的 CE、LS10 人员表。三轴与六轴先验从已存归一化矩阵共同重建，全部新比较都用本轮重建端点。相对旧 T6D 的两库 F1 差为 −0.011、+0.037，旧 T3D 为 −0.026、−0.011。极小数值变化应谨慎解释。")
    box("本轮有 816 次学生训练调用，其中 32 次为获取尾段权重而回放同一端点。另有 32 份相同终点权重重估批归一化统计的评分。共 848 份新输出，4,346 行逐人逐种子成绩。它们反复使用同一批开发人员。")
    note("当前 GitHub 使用原窗加增强窗拟合树教师、不同内折和 1200／2400 步。此次结果回答旧配方下的机制问题。未改写 GitHub，未评分 InclusiveHAR，未接触新外部数据。")
    src(('当前协议','validation_20261229/README.md'),('当前教师','validation_20261229/teachers.py'),('当前目标','validation_20261229/perf3_targets.py'))


def decomposition():
    page("数学干预一　/　结构零的比例拟合","为何要把原来的 2×2 补成 3×3","用 α 表示哪一种教师提供关联，用 β 表示哪一种教师提供流入量。两者各有三种来源，0 代表普通平滑，3 代表加速度教师，6 代表加速度加陀螺仪教师。")
    h("固定的量")
    p("第 i 次训练呈现的权重为 wᵢ，真实类为 yᵢ。π 是按训练流权重归一化的真实类频率。R 为按真实类分行的错类条件分布，对角线恒为零。R⁰ 的非对角项均为 1/(K−1)。训练目标为 (1−B)eᵧ + B Rᵧ，B = 0.10(1−1/K)。")
    eq("cᵝ = πᵀ Rᵝ　　　Fᵅᵝ = diag(u) Rᵅ diag(v) <br>Fᵅᵝ 1 = π　　　1ᵀ Fᵅᵝ = cᵝ　　　Rᵅᵝ = diag(π)⁻¹ Fᵅᵝ")
    p("用迭代比例拟合求非负流量表 [1,2]。在允许的边上元素全正、目标边际可行时，所得表是相应广义 KL 投影。行列缩放保留支持集上每个偶环的交替乘积比。它不保留每行的熵、排序或逐类绝对概率。")
    table("""关联来源 ＼ 流入来源|普通平滑|三轴教师|六轴教师
普通平滑|R00 · LS10|R03|R06 · 原提议 A
三轴教师|R30|R33 · Prior3|R36
六轴教师|R60 · 原提议 B|R63|R66 · Prior6""","txt")
    h("列总量影响什么")
    p("在相同的学生参数上，softmax 交叉熵对输出层偏置的全流平均梯度差恰好是 −B(c₁−c₂)。列总量相同就消掉这一项。权重梯度还取决于输入特征与类别的交叉矩，继续训练后特征与预测也会变化。这个恒等式没有消除各小批次梯度差。")
    box("为什么普通平滑的列总量不一定均匀？排除真类后，第 j 列的流入是 (1−πⱼ)/(K−1)。直接规定每列 1/K，会在训练频率不均匀时改变对照。")
    note("R06 只消除额外的对数线性关联。结构零本身会诱导依赖，不能把它读成所有动作互相独立。检查见 design_all.csv。")

    page("数学干预一　/　识别结果","把类别流入拉平，在四个组合中都没有提高 F1","保留六轴关联、恢复 LS 的列总量，得到 R60。相对完整 Prior6，它在两库两档宽度的均值均略低。每档宽度的人员区间仍跨零。")
    celltable([('CE','硬标签 CE'),('LS10','R00'),('R03','R03'),('R06','R06 · A'),('R30','R30'),('R33','R33 · Prior3'),('R36','R36'),('R60','R60 · B'),('R63','R63'),('R66','R66 · Prior6')])
    h("两库等权的主要对照")
    pairs([('B − Prior6','R60-R66'),('A − LS10','R06-LS10'),('Prior6 − A','R66-R06')])
    p("小模型 B 相对 Prior6 在 14/41 人、4/8 折提高，宽模型为 16/41 人、3/8 折。把四个分库均值同向视作四次独立证据，会夸大确定性。")
    box("B 的 NLL 在小模型多 0.00977 [0.00515, 0.01528]，宽模型多 0.01202 [0.00713, 0.01764]。它同时丢掉了部分 Top-2 排序质量。暂停将 B 作为通用的去偏方法。","amber")
    note("每一格都是完整 CNN 拟合后按人算分。R00 与 CE 是同档原有记录。NLL 以原始概率计算，未在测试人员上拟合温度。")

    page("数学干预二　/　集中程度与具体配对","三轴教师拿到六轴教师的一个数，能解释多少？","三轴与六轴的差异可能只来自关系分布的集中程度。新增一个训练侧标量对照。它能检验六轴提供的类间关系中，有多少收益可以被同强度的三轴关系复现。")
    h("固定列总量，再改变关系的集中程度")
    eq("E₃ᵦ(γ) = 行归一化的 IPF((R³) 的逐元素 γ 次幂，π，cᵝ)<br>H(E) = −∑ᵧ πᵧ ∑ⱼ Eᵧⱼ log Eᵧⱼ　　　令 H(E₃ᵦ(γ)) = H(R⁶ᵝ)")
    p("幂只作用在非对角项上。对角线始终为零。γ=0 是给定边际的最大熵流量表，γ=1 复原三轴的关联。调 γ 保留所有可行环上对数比的相对方向。E33 只需要六轴的一个平均熵值，E36 另需六轴列总量。")
    h("为什么能用一维求根")
    p("用 F 表示给定边际的联合流量，Cᵢⱼ = log R³ᵢⱼ。缩放解最大化 H(F) + γ⟨F,C⟩。取 γ₂ &gt; γ₁ ≥ 0，把两组最优性不等式相加，得 ⟨F₂−F₁,C⟩ ≥ 0。再代回 γ₁ 的不等式，得 H(F₂)−H(F₁) ≤ −γ₁⟨F₂−F₁,C⟩ ≤ 0。")
    p("联合熵与行条件熵只相差固定的 H(π)。因此只要目标熵在搜索区间的像内即可求根。若三轴核退化为纯行列因子、熵目标不可达或结构零导致不可行，应明确记录失败。此次 32 个根都可求。")
    u=read('entropy_means')
    rows=['数据与流入|γ 均值|原三轴熵|六轴目标熵|匹配后与六轴 TV']
    for r in u.itertuples():rows.append(f'{r.ds}，{r.loss}|{r.gamma:.3f}|{r.entropy3:.4f}|{r.entropy6:.4f}|{r.tv_vs6:.4f}')
    table('\n'.join(rows))
    box("这是看到第一组 NLL 分解后追加的机制检验。配平训练加权平均行熵与列总量，只剩下相对关联的变化和行间熵重新分布等差异。不能直接把余项定义为真实物理相似性。")
    note("对任一固定 B，最终软标签的平均熵为 h(B) + B H(E)，所以该控制也匹配最终标签平均熵。原始 3×3 网格只固定 B。")

    page("数学干预二　/　按两条路径分摊","六轴相对三轴的增量主要落在概率质量上","分别先换关联、先换列总量，再对两种顺序求平均。这是给定训练干预下的代数归因。若有交互，两个顺序可以得到不同结论。")
    eq("关联项 = ½[(R63−R33) + (R66−R36)]<br>流入项 = ½[(R36−R33) + (R66−R63)]<br>进一步把关联拆成 E3β−R3β 与 R6β−E3β，分别取 β=3,6 的平均。")
    note("本页公式中的 R 和 E 指相应目标训练后得到的评价指标。对每名受试者、每个种子都满足加法恒等式。")
    rows=['对照或分项|宽度|ΔF1|ΔNLL [95% 人员区间]|ΔTop-2']
    for key,label in [('R66-LS10','六轴 − LS'),('association_0to6','其中关联'),('margin_0to6','其中流入'),('R66-R33','六轴 − 三轴'),('margin_3to6','其中流入'),('entropy_3to6','其中集中程度'),('shape_3to6','其中匹配后余项')]:
        for a in A:
            r=val(a,key)
            rows.append(f'{label}|{name[a]}|{f(r.F1)}|{interval(r,"NLL",5)}|{f(r.top2)}')
    table('\n'.join(rows),'compact')
    p("相对普通平滑，完整六轴先验在两档宽度上改善 NLL，两个组成部分均有贡献。相对三轴教师，匹配后的两条 F1 路径却反向。小模型 R63−E33 为 −0.108，R66−E36 为 +0.140。宽模型相应为 +0.201 和 −0.083。")
    box("相同边际、相同平均熵下，六轴关联在四个宽度与边际组合中的两库平均 NLL 都更低，幅度仅 0.00119–0.00248。它值得去原四库复查。小模型平均 F1 余项 +0.016，尚不足以支持提分算法。")
    note("本轮 CE 的原始 NLL 比 Prior6 更低。这里的概率优势仅针对写明的软监督对照。所有区间未校正多重比较。")


def temporal():
    page("时间监督　/　从可读性到任务增益","预测得出转动节奏，未必更会识别动作","本地 GPT 的 83 人结果给出了辅助任务可行性的线索。这里重新训练整个 CNN，用相同目标强度检验这条信息的来源。外部工作分别研究视听同步 [4] 和双传感器表示配对 [5]。")
    h("只在训练时接入一个线性头")
    p("沿卷积最后一层的 13 或 16 个位置，以 8 个采样点为间隔，取邻近 11 点角速度模平方的均值。对每窗按能量均值缩放，取 log(1+x)，减去时间均值并把均方根归一到 1。边缘只平均实际存在的点。")
    eq("L = CE(Prior6, p) + 0.05 · 1{动态动作} · meanₜ[(ĥₜ−hₜ)²]")
    p("动态标签仅用于训练。小、宽模型训练头各有 32、64 个权重，输出也按窗中心化。部署时移除。增广时两种传感器共享旋转和时间形变。所有对照使用同一损失系数、初始化与训练顺序。相同标量系数不保证梯度范数相等。")
    table("""辅助信号|保留和打破的内容
Sync 真实同步|每个时刻对应原窗口局部的转动能量
Shift 非零错位|同窗，随机选择非零循环相位，保留全部能量值
Phase 均匀相位|包括零相位在内均匀平移，消除强制反向的期望
Other 同人同动作错窗|每次呈现改配同一人同一动作的不同原窗。来源窗之间仍可能有时间重叠
Acc 仅加速度|同窗三轴加速度一阶差分的局部能量，控制一般时序正则""","txt compact")
    h("一个容易忽略的对照偏差")
    eq("当 ∑ₜ hₜ=0，E[hₜ₊ᵤ ∣ u ≠ 0] = −hₜ/(L−1)，而 E[hₜ₊ᵤ] = 0。")
    p("MOT 与 UCI 的非零错位理论平均余弦为 −1/12、−1/15。Shift 会训练头部学一点反向信号。看到负余弦后追加 Phase 使期望为零，其中约 1/L 保持原相位。它仍是带随机训练噪声的对照。")
    box("这个推导只针对中心化后、均匀抽非零循环位移的构造。原备忘录没有给出完整实现，不能反推它的负 Q² 全由这项偏差造成。","amber")

    page("时间监督　/　配对结果","同步胜过错位，仍需胜过不加辅助头","所有留出窗口都参与动作识别评分。训练结束后，另用留出动态窗口的角速度做辅助头诊断。陀螺仪没有进入部署模型，也没有参与选步。")
    rows=['宽度和数据|Q² 同步|Q² 非零错位|Q² 均匀相位|Q² 错窗|同步 ΔF1']
    for a in A:
        for d in ['MOT','UCI']:
            rows.append(name[a]+' '+d+'|'+'|'.join(f(ss(a,key,d).gyro_q2) for key in ['Sync','Shift','Phase','Other'])+'|'+f(val(a,'Sync-R66',d).F1))
    table('\n'.join(rows),'compact')
    note("Q² 为 1 减去预测序列对真实中心化、单位均方根序列的平均平方误差，零预测作参照。口径与用户提供的源侧统计模型不同，不能直接比较数值高低。")
    pairs([('同步 − Prior6','Sync-R66'),('同步 − 非零错位','Sync-Shift'),('同步 − 均匀相位','Sync-Phase'),('同步 − 错窗','Sync-Other'),('同步 − 加速度','Sync-Acc')])
    p("6.8K 对 Prior6 的新增纠正为全部窗口的 0.548%，新增破坏为 0.598%。25K 分别为 0.561% 与 0.453%。两者相减是准确率变化。宏 F1 还会受这些变化落在哪些类别上影响。")
    box("25K 对 Prior6 平均提高 0.095 点，动态类只提高 0.041，静态类提高 0.167。UCI 上同人同动作错窗甚至比真实同步高 0.247 点。共享参数带来的正则化、训练随机性均是竞争解释。")
    note("各库动态与静态类数量不一致，不能把上面两个子集差值直接平均成总差。负 Q² 并不等于学到了对动作有害的信息。")

    page("学生输入　/　同窗配对检验","去掉重力后总分下降，六轴相对优势变化很小","仅更换三轴学生的加速度视图，固定同一组人、同一窗口、先验、教师、种子与步骤。MotionSense 用 gravity + userAcceleration 对 userAcceleration，UCI 用 total_acc 对 body_acc。")
    rows=['只换学生输入|MOT ΔF1|动态|静态|UCI ΔF1|动态|静态']
    for title,k in [('CE','BodyCE-CE'),('LS10','BodyLS10-LS10'),('Prior3','BodyR33-R33'),('Prior6','BodyR66-R66'),('Prior6 + 同步','BodySync-Sync')]:
        rows.append(title+'|'+'|'.join(f(val('base',k,d)[m]) for d in ['MOT','UCI'] for m in ['F1','dynamic','static']))
    table('\n'.join(rows),'compact')
    note("差值为身体加速度减总加速度。动态类在 MOT 为上下楼、步行和慢跑，在 UCI 为步行和上下楼。静态类分别为站坐和坐站卧。")
    h("需要两次相减才能问蒸馏问题")
    eq("交互 = (Prior6 − Prior3)身体加速度 − (Prior6 − Prior3)总加速度")
    p("逐窗 RMS 归一化下，MOT 的交互为 −0.066，UCI 为 +0.129。等库平均 +0.032 [−0.355, +0.444]。两个数据集绝对 F1 大跌，六轴相对三轴的收益变化却不一致。仅凭 KU 的表现无法推出去掉重力就需要更强的蒸馏。")
    h("追加一个归一化对照")
    table("""6.8K Prior6|MOT 总加速度|MOT 身体加速度|UCI 总加速度|UCI 身体加速度
逐窗 RMS|89.909|81.917|91.867|84.757
训练折常数 RMS|90.174|80.278|91.383|82.488""","compact")
    p("替换成仅从各训练折原始窗口估出的全局 RMS，身体加速度平均再降 1.954 点，静态类降 5.040。输入与归一化的 F1 交互为 −1.844 [−3.424, −0.213]。保留绝对幅值没有挽回这批静态错误。")
    box("这是一项输入处理实验。两个库生成身体加速度的流程不同，换视图还会改变频率成分和幅度。尤其 Core Motion 提供融合后的设备运动量 [13]。学生模型只读三轴，不足以证明实际设备的陀螺仪已断电。","amber")
    note("移除重力视图的生成和归一化均未使用外测标签。原教师仍基于完整输入，实验有意限制在学生侧变化。")


def shrink():
    page("可靠度收缩　/　审查 Gemini 附件","哪些方差与跨人迁移有关？","附件把不同树对同一窗口的分歧用作逐窗收缩依据。它给出了待检验的启发式规则。应用到本项目还要先处理概率尺度与组均值两件事。")
    h("同一批人的不同树，与换人重新训练")
    p("对固定训练集内独立随机化的 M 棵树，未变换森林平均值的随机化方差是单树方差的 1/M。若把训练集也看成随机变量，则无条件方差还包含训练样本变化。多加树只会直接减小前一项 [6,7]。教师对所有人一致地预测错误时，树间分歧也可能非常低。")
    p("本轮 TreeVar 用同一 128 树教师拆出的四个 32 树子森林，分别经过温度、难度平移和组内错类投影。取四份非真类目标的逐维样本方差求和再除 4，除以完整投影目标离先验的非真类平方距离，截到 [0,1] 作为回退比例。最后混合完整概率向量。")
    note("这使分子、分母处在相同的概率尺度。非线性变换后除 4 仍是近似。组内使用同一估计先验，存在统计依赖。不能据此援引 James–Stein 的风险保证 [6]。")
    h("组均值约束为何会失效")
    eq("Pᵢ 为动作先验，Dᵢ = Sᵢ − Pᵢ，Eᵍ[D] = 0。<br>若 Tᵢ = Pᵢ + aᵢDᵢ，则 Eᵍ[T − P] = Covᵍ(a,D)。")
    p("两个等权窗口取相反残差 d 和 −d。若第一个全留、第二个回退，组均值会移动 d/2。这里的 g 是评分子折、真类与信号簇的交集。即使所有向量都合法，逐窗门控也能改变动作中心。")
    r=read('replicas_means').query("method=='TreeVar'")
    rows=['数据|平均保留系数|全部回退权重占比|平均中心 TV|每流最大 TV 的均值']
    for v in r.itertuples():rows.append(f'{v.ds}|{v.mean_keep:.3f}|{100*v.fraction_off:.2f}%|{v.meanTV:.5f}|{v.maxTV:.5f}')
    table('\n'.join(rows),'compact')
    box("TV 是组内加权平均目标移动量的一半 L1 范数。上表确认本实验中确有中心移动。仅有移动还不能判断它是否有益。")
    src(('仓库 SFixed 约束实现','validation_20261229/perf3_targets.py'))

    page("可靠度收缩　/　一个保留原约束的替代","用不同训练人员之间的可重复性决定保留量","对每个待评分训练子折，其余两个子折各自拟合一个独立的六轴树教师。两边都在相同评分窗、相同信号簇、相同先验下产生投影残差 U 和 V。")
    eq("aᵍ = clip[ 2⟨U,V⟩ᵍ / (‖U‖²ᵍ + ‖V‖²ᵍ), 0, 1 ]<br>　 = clip[ 1 − ‖U−V‖²ᵍ / (‖U‖²ᵍ + ‖V‖²ᵍ), 0, 1 ]")
    p("范数和内积按组内训练权重计算。零分母按零保留。另一份用两折联合拟合的完整森林给出最终 D。组内共享 aᵍ 使 P + aᵍD 的组均值严格保留，且目标仍在概率单纯形内。代码将该试验标为 PersonRep。")
    p("这个分数由归一化平方差直接得到。若 U、V 共享相同确定信号并带均值为零的独立噪声，两边内积的期望反映公共部分。比值未经无偏性证明。共享先验、人员异质性和各自更小的训练集都限制解释。")
    table("""对比对象|MOT|UCI
同一训练人群，两个 64 树子森林|0.755|0.747
不同训练人群，各自 128 树|0.504|0.506
组间两种分数的 Spearman 相关均值|0.666|0.645""","compact")
    note("第一、二行是训练呈现加权均值。第三行在每条训练流内按组排序，再平均各流。两种构造还改变了训练人数、树数与拟合过程，分数差不能归因于人员本身。")
    h("怎样排除只是减小监督幅度")
    eq("a常数 = √{ ∑ᵢ wᵢ aᵢ² ‖Dᵢ‖² / ∑ᵢ wᵢ ‖Dᵢ‖² }")
    box("对每种选择规则单独匹配常数。各条训练流中两者相对 P 的完整目标 RMS 相同。给定相同的学生 logits，这也匹配软目标引起的分类分数梯度差的加权 RMS。它不保证共享网络梯度或训练轨迹相同。")
    note("PersonRep 需要额外教师计算。该分支用旧配方训练源折树并重建目标，三轴学生的部署结构完全相同。")

    page("可靠度收缩　/　与各自等强度对照比较","收缩能减轻一部分损失，尚无稳定的选择优势","SF 为复用旧教师和新协议数学约束的 600 步 SFixed 式对照。Uniform 是 PersonRep 的等强度缩放，TreeUniform 是 TreeVar 的等强度缩放。")
    rows=['方法|MOT F1|UCI F1|平均 F1|原始 NLL|Top-2']
    for k,l in [('R66','Prior6'),('SF','SF'),('TreeVar','TreeVar'),('TreeUniform','TreeUniform'),('PersonRep','PersonRep'),('Uniform','Uniform')]:
        v=ss('base',k)
        rows.append(f'{l}|{ss("base",k,"MOT").F1:.3f}|{ss("base",k,"UCI").F1:.3f}|{v.F1:.3f}|{v.NLL:.5f}|{v.top2:.3f}')
    table('\n'.join(rows))
    pairs([('SF − Prior6','SF-R66'),('树方差 − SF','TreeVar-SF'),('树方差 − 等强度','TreeVar-TreeUniform'),('跨人 − SF','PersonRep-SF'),('跨人 − 等强度','PersonRep-Uniform')],False)
    h("为什么先看等强度对照")
    p("PersonRep 相对完整 SF 回升 0.219 点，相对 Uniform 只多 0.057 点。MOT 为 +0.153，UCI 为 −0.040。它没有在两个库上共同超过 Prior6。数量较少的受益者也不支持普遍改善的说法。")
    p("TreeVar 对自身等强度对照的 F1 为 MOT +0.335、UCI −0.085，NLL 分别降低 0.00451 和 0.00219。对 Prior6 仍低 0.092 个 F1 点。树方差的可追查之处落在原始概率损失。")
    box("两库 SF 相对 Prior6 的纠正率为全部窗口的 0.632%，破坏为 0.884%。NLL 减少 0.00422，其中双方都判对的窗口贡献 −0.00765，双方都错的窗口贡献 +0.00250。平均 NLL 可能掩盖错误加深。")
    note("窗口贡献按各人全部窗口归一，再按人和库平均。双方均错包括换成不同错类。此处的分组依据是两种方法的共同结果，和仓库用 CE 正误分组的统计口径不同。")


def synth():
    page("最后一项补验　/　交换组中心","树方差收益同时来自两条路径","相对等强度缩放，TreeVar 的 NLL 降低 0.00335，31/41 人、7/8 折和两枚种子同向。可它也移动了组均值。为分开两种作用，我们追加了 32 次完整训练。")
    p("令 T 为树方差目标，U 为与之等强度的统一缩放。组内逐窗为行，六个动作类别为列，含真类。用 IPF 保留一个目标的行列相对赔率，把加权列和换成另一个目标的加权列和。每个窗口的概率和保持为 1。")
    rows=['组内形状来源|组均值来源|标记|平均 F1|平均 NLL|Top-2']
    for i,j,k in [('统一缩放','原先验','TreeUniform'),('树方差','原先验','TreeCenter'),('统一缩放','漂移后','UniformShift'),('树方差','漂移后','TreeVar')]:
        r=ss('base',k)
        rows.append(f'{i}|{j}|{k}|{r.F1:.3f}|{r.NLL:.5f}|{r.top2:.3f}')
    table('\n'.join(rows))
    h("按两种交换顺序取平均")
    rows=['效应|ΔF1 与区间|ΔNLL 与区间|NLL 改善']
    for key,label in [('TreeVar-TreeUniform','总差'),('swap_center','组均值'),('swap_window','组内形状')]:
        r=val('base',key)
        rows.append(f'{label}|{interval(r)}|{interval(r,"NLL",5)}|{int(r.NLL_positive)}/41')
    table('\n'.join(rows),'compact')
    p("仅把统一缩放的组内形状换成树方差形状，保持原先验不动，NLL 差为 −0.00111 [−0.00307, +0.00080]。在已经移动的中心下做同一交换，差为 −0.00192。")
    box("按这组干预和平分交互的约定，中心移动项 −0.00183、组内形状项 −0.00152。直接把全部改善写成“选对可靠的窗口”，会遗漏一条接近同量级的作用路径。")
    p("组内形状项对 F1 在 MOT 为 +0.296，UCI 为 −0.022。中心项在两库方向也相反。当前无统一 F1 解法，且 TreeVar 的原始 NLL 0.27017 仍高于硬标签 CE 的 0.23914。")
    note("新对照使用完整向量，允许单窗真类质量变化，两库平均绝对改变各约 0.00306、0.00258。交换后不再承诺全流 RMS 精确相同。归因依赖这条定义好的交换路径，不是唯一因果分解。")

    page("其余主张　/　优化与教师训练","尾段平均、标签平滑和神经教师需要分开判断","附件把固定尾段平均列为高优先级。我们在原 600 步的完整 Prior6 轨迹上实测了最后 200 次更新的均值，另做了相同的批归一化统计刷新。")
    pairs([('尾均值 − 原终点','Tail-R66'),('刷新终点 − 原终点','EndBN-R66'),('尾均值 − 刷新终点','Tail-EndBN')])
    p("尾均值和刷新终点都使用来自训练流的相同 32 批重估统计量。原终点重放的 logits 与 R66 逐项相同。控制统计量刷新后，两档宽度 F1 的方向相反。此处用 AdamW 的固定区间平均 [8]，没有复现完整 SWAD [15] 的区间判定。也没有测试 2400 步的原生 GPU 版本。")
    h("神经教师没有在所有指标上失败")
    p("库内复盘的神经教师按 KU 与 MOT 等权，Prior6 对经典 KD6 的四个组合均值高 0.209–0.255 点。8/8 的 Top-2 下降针对 SFixed6 相对 Prior6。换教师还改动了特征、模型、拟合、预处理和温度。")
    p("仓库 neural_oof.py 的结构化概率由 softmax(z/(2Tcal)) 生成，经典软分支用原生 z/2。Tcal 允许 0.25 到 4。教师校温可能锐化也可能平滑。标签平滑与传递温度的交互有相关论文 [9]，不能预先把现有退化归结为双重平滑。")
    box("先保持同一神经教师权重，分别用 z/2 和 z/(2Tcal) 生成 Prior 与 SFixed。只在温度无法解释交互时重训 CE 教师，保持其他条件相同。LogitNorm 和快照集成分开追加，避免一次变更多个因素。")
    note("附件引用的 Jo 与 Um [14] 研究固定线性求解映射的风险增益，本文核对了预印本公开摘要。其阈值不能直接用于非线性 CNN 的宏 F1，附件的具体比例和定理编号没有作为本报告依据。")
    src(('教师概率代码','validation_20261229/neural_oof.py'),('教师交互的分库结果','validation_20261229/review_channels.csv'))

    page("建议　/　返回四库的最小检验","下一项实验优先辨别六轴信息能否被替代","保留四库低剂量 KD、Prior3、Prior6 与可调标签平滑的完整成绩。先在当前 6.8K 树教师、固定 1200 步下增加下表前四个目标。每个目标只在当前折训练流上生成，不增加部署参数。")
    table("""目标|换了什么|要回答的问题
R63|六轴关联，三轴列总量|在三轴原有类别流入下，加入六轴动作配对有用吗
R36|三轴关联，六轴列总量|只换类别接收总量有用吗
E33|三轴关系与三轴流入，匹配 R63 的平均熵|知道六轴的集中程度，是否已经足够
E36|三轴关系与六轴流入，匹配 R66 的平均熵|已有六轴边际和平均熵，关系矩阵还值多少
R60、R06|和普通平滑分别交换关联与流入|若要解释相对标签平滑的改善，再加这两格""","txt compact")
    h("操作与决策")
    p("① 代码 transfer.py 接受同一训练流的真实类、损失权重以及展开的 Prior3、Prior6。原有两端点可复用时，四个新目标 × 四库 × 四折 × 六种子为 384 份新模型输出。先用 5 类和 6 类的自检排除目标命名和权重接错。")
    p("② 主对照固定为 ½[(R63−E33)+(R66−E36)]。按库报告两条路径，避免选表现好的方向。首选动作看宏 F1，概率看原始 NLL 与仅从训练人员拟合的 NLL_T。Top-2、共同错误贡献和低于 CE 的人数只作诊断。")
    p("③ 如果匹配后只剩 NLL 改善，且校温后消失，主张收缩到分数尺度。如果配平后 F1 与 NLL 都难以重复，把贡献定位为传感器信息的受控检验。若某条路径持续领先，还要对比不用六轴、仅训练内选择三轴集中程度的方案。")
    box("先保留已有证据能够支撑的结论。简单的类条件平滑已有直接先例 [3]。可争取的贡献在于区分类别边际、整体集中程度与具体配对，解释跨人员、跨传感器条件下哪些增益值得额外训练成本。")
    note("推荐下一轮仍属开发验证。没有用未经开发的新库完成确证性实验。各项新增方法不适合作为已验证的最优模型，也没有证明为首次提出。")
    src(('固定预算实现','validation_20261229/mechanism.py'),('独立选参实现','validation_20261229/perf3_targets.py'))


def bib():
    def ref(n,authors,title,v,url,tag='PDF'):
        emit(f'<div class="ref">[{n}] {authors}. <b>{title}</b>. {v}.　<a href="{url}">{tag} ↗</a></div>')
    page("文献与来源　/　方法","哪些研究支持这些实验设计","以下文献用于界定已有思路、借用数学工具和设计反事实对照。对本报告具体组合和数据效果的判断来自开发实验。")
    ref(1,"Leo A. Goodman (1968)","The Analysis of Cross-Classified Data: Independence, Quasi-Independence, and Interactions in Contingency Tables with or without Missing Entries","Journal of the American Statistical Association, 63(324), 1091–1131","https://doi.org/10.1080/01621459.1968.10480916","DOI")
    ref(2,"Friedrich Pukelsheim (2014)","Biproportional scaling of matrices and the iterative proportional fitting procedure","Annals of Operations Research, 215, 269–283","https://www.math.uni-augsburg.de/htdocs/emeriti/pukelsheim/2014b.pdf")
    ref(3,"Stefan Wolf, Dennis Loran, Jürgen Beyerer (2024)","Knowledge-Distillation-Based Label Smoothing for Fine-Grained Open-Set Vehicle Recognition","IEEE/CVF Winter Conference on Applications of Computer Vision Workshops, RWS, §3","https://openaccess.thecvf.com/content/WACV2024W/RWS/papers/Wolf_Knowledge-Distillation-Based_Label_Smoothing_for_Fine-Grained_Open-Set_Vehicle_Recognition_WACVW_2024_paper.pdf")
    ref(4,"Bruno Korbar, Du Tran, Lorenzo Torresani (2018)","Cooperative Learning of Audio and Video Models from Self-Supervised Synchronization","Advances in Neural Information Processing Systems 31","https://proceedings.neurips.cc/paper_files/paper/2018/file/c4616f5a24a66668f11ca4fa80525dc4-Paper.pdf")
    ref(5,"Inyong Koo, Yeonju Park, Minki Jeong, Changick Kim (2023)","Contrastive Accelerometer–Gyroscope Embedding Model for Human Activity Recognition","IEEE Sensors Journal, 23(1)","https://doi.org/10.1109/JSEN.2022.3222825","DOI")
    ref(6,"Jean Hausser, Korbinian Strimmer (2009)","Entropy Inference and the James-Stein Estimator, with Application to Nonlinear Gene Association Networks","Journal of Machine Learning Research, 10, 1469–1484","https://www.jmlr.org/papers/volume10/hausser09a/hausser09a.pdf")
    ref(7,"Stefan Wager, Trevor Hastie, Bradley Efron (2014)","Confidence Intervals for Random Forests: The Jackknife and the Infinitesimal Jackknife","Journal of Machine Learning Research, 15, 1625–1651","https://jmlr.org/papers/volume15/wager14a/wager14a.pdf")
    note("文献 1 的题录对应用户给出的 DOI。比例拟合的运算依据见文献 2。文献 3 使用混淆矩阵作标签分配，文献 4、5 的监督目标和部署条件与本研究均有差异。文献 6 和 7 不证明本报告的逐窗启发式具有最优性。")

    page("文献与来源　/　优化和数据","可核查的实验依据与材料范围","文献链接可直接点击。项目代码和本次新增实验的可复算文件另见同名压缩包。")
    ref(8,"Pavel Izmailov, Dmitrii Podoprikhin, Timur Garipov, Dmitry Vetrov, Andrew Gordon Wilson (2018)","Averaging Weights Leads to Wider Optima and Better Generalization","34th Conference on Uncertainty in Artificial Intelligence, 875–884","https://raw.githubusercontent.com/mlresearch/r16/main/assets/izmailov18a/izmailov18a.pdf")
    ref(9,"Keshigeyan Chandrasegaran, Ngoc-Trung Tran, Yunqing Zhao, Ngai-Man Cheung (2022)","Revisiting Label Smoothing and Knowledge Distillation Compatibility: What was Missing?","ICML, Proceedings of Machine Learning Research 162, 2890–2916","https://proceedings.mlr.press/v162/chandrasegaran22a/chandrasegaran22a.pdf")
    ref(10,"Mohammad Malekzadeh, Richard G. Clegg, Andrea Cavallaro, Hamed Haddadi (2019)","Mobile Sensor Data Anonymization","ACM/IEEE International Conference on Internet of Things Design and Implementation, DOI 10.1145/3302505.3310068","https://arxiv.org/pdf/1810.11546","作者版 PDF")
    ref(11,"J. Reyes-Ortiz, D. Anguita, A. Ghio, L. Oneto, X. Parra (2013)","Human Activity Recognition Using Smartphones","UCI Machine Learning Repository","https://doi.org/10.24432/C54S4K","数据说明")
    ref(12,"Abdullah-Al Nahid, Niloy Sikder, Ibrahim Rafi (2021)","KU-HAR: An Open Dataset for Human Activity Recognition","Mendeley Data, v5, DOI 10.17632/45f952y38r.5","https://data.mendeley.com/datasets/45f952y38r/5","数据说明")
    ref(13,"Apple (无标年，2026-12-30 查阅)","CMMotionManager","Apple Developer Documentation, Core Motion","https://developer.apple.com/documentation/coremotion/cmmotionmanager","官方文档")
    ref(14,"Dae Ung Jo, Daeho Um (2026)","Whether to Distill Across Modalities: An Exact Gain Identity and a Decision Rule","arXiv:2612.33771, preprint，本文只使用公开摘要","https://arxiv.org/abs/2612.33771","摘要")
    ref(15,"Junbum Cha, Sanghyuk Chun, Kyungjae Lee, Han-Cheol Cho, Seunghyun Park, Yunsung Lee, Sungrae Park (2021)","SWAD: Domain Generalization by Seeking Flat Minima","Advances in Neural Information Processing Systems 34","https://arxiv.org/pdf/2102.08604","作者版 PDF")
    note('输入材料还包括 6_3_har.html、用户粘贴的本地 GPT 提案，以及旧开发包 HAR_Transfer_09ee5c70_20261229.zip 中的训练侧先验和少量基线成绩。附件中的全部文献未逐一核对。没有把外部建议的预测收益写成已验证结论。')
    src(('GitHub f41de097 开发协议','validation_20261229/README.md'),('评分说明','validation_20261229/STAGE5_SCORING.md'))

if __name__=='__main__':
    intro();decomposition();temporal();shrink();synth();bib();save()

