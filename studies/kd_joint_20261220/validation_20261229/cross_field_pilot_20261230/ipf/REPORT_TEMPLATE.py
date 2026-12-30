"""Create a compact human-readable table from the complete scored results only."""
from pathlib import Path
import argparse
import numpy as np, pandas as pd
from score_pilot import HERE,DATA,SEEDS,ROOT,NEW,CTRL
def tables(seeds):
    out=HERE/('results_'+('_'.join(map(str,seeds))))
    lev=pd.read_csv(out/'levels.csv');de=pd.read_csv(out/'deltas.csv');dc=pd.read_csv(out/'decomposition.csv')
    flow=pd.read_csv(out/'flows_summary.csv');st=pd.read_csv(out/'stability.csv');gate=pd.read_csv(out/'gates.csv')
    design=pd.read_csv(out/'design_checks.csv');dist=pd.read_csv(out/'design_distances.csv');manifest=pd.read_csv(out/'manifest.csv')
    D=[*DATA,ROOT];names={'equal_libraries':'四库等权'}
    def tbl(header,rows):
        return '\n'.join(['| '+' | '.join(header)+' |','|'+'|'.join(['---']*len(header))+'|']+['| '+' | '.join(map(str,r))+' |' for r in rows])
    def f(q,nd=3,sg=False):
        if pd.isna(q):return '缺失'
        return format(q,('+' if sg else '')+'.'+str(nd)+'f')
    def val(tab, filters, key, nd=3,sg=False):
        a=tab
        for k,v in filters.items():a=a[a[k].eq(v)]
        if len(a)!=1:return '缺失'
        return f(a.iloc[0][key],nd,sg)
    def flat(z):return z.replace('LowKD10','LowKD(.10)')
    text=['# 四个云端目标在本地源端的配对先导（未转为正式方法）','',
          '在相同三轴学生、训练流、随机种子和计算预算下，仅更换监督目标。外层 h=0 在解析标签前排除；三组内层每次用两个源折训练、另一源折评估。83人、28,631个不同窗口，不把种子或窗口计为独立被试。以下分数不是正式外部测试或阶段三择优结果。','',
          f'完成 4库 × 3源内折 × {len(seeds)}种子；种子：'+', '.join(map(str,seeds))+'。6.8K 学生（WISDM 输出五类），1200 步，强度 .10。树教师拟合/打分相对内层验证人员分离，但 mixed=1 的训练视图配方是在整个外层源池选定的，不能把这当成完全未参与选择的证据。','',
          '目标下标前者是错误类别之间的配对关联，后者是错分概率流向各类的总量。R63 保留六轴关联与三轴流入量，R36 相反；E33 和 E36 用三轴关联拟合一个全局强度，保持各自三轴/六轴流入量，使**加权平均条件熵**等于对应六轴关联目标 R63/R66，而不是逐类等熵。四臂与 R33/Prior3、R66/Prior6 都固定错误类别总质量。','',
          '## 本地实测','', '宏 F1（%）。库内先按人，再按四库等权。','',
          tbl(['目标']+[names.get(d,d) for d in D],[[flat(a)]+[val(lev,dict(ds=d,arm=a),'F1') for d in D] for a in (*CTRL,*NEW)]),'',
          '各新目标**相对 Prior6**：第一数是宏 F1 差（百分点，正为好），第二数是原生负对数似然差（NLL，负为好）。未做温度校准。','',
          tbl(['新目标']+[names.get(d,d) for d in D],[[a]+[val(de,dict(ds=d,arm=a,base='Prior6'),'F1',3,True)+' / '+val(de,dict(ds=d,arm=a,base='Prior6'),'NLL',5,True) for d in D] for a in NEW]),'',
          '同样口径，**相对 LS10**（宏 F1 差 / 原生 NLL 差）：','',
          tbl(['新目标']+[names.get(d,d) for d in D],[[a]+[val(de,dict(ds=d,arm=a,base='LS10'),'F1',3,True)+' / '+val(de,dict(ds=d,arm=a,base='LS10'),'NLL',5,True) for d in D] for a in NEW]),'',
          '等权平均相对各基线的宏 F1 差（百分点）：','',
          tbl(['新目标']+[flat(b) for b in CTRL],[[a]+[val(de,dict(ds=ROOT,arm=a,base=b),'F1',3,True) for b in CTRL] for a in NEW]),'',
          '等权平均、对 Prior6 的按人配对结果；区间是固定既有划分与种子条件下、库内按人有放回抽样 12,000 次的描述区间，不作显著性或等效性声明。纠错/误伤为各人全部窗口占比（百分点），不是 F1。','',
          tbl(['目标','F1 差 [95%]','NLL 差 [95%]','纠错','误伤','净准确率','各种子 F1 差'],
              [[a,val(de,dict(ds=ROOT,arm=a,base='Prior6'),'F1',3,True)+' ['+val(de,dict(ds=ROOT,arm=a,base='Prior6'),'F1_lo',3,True)+', '+val(de,dict(ds=ROOT,arm=a,base='Prior6'),'F1_hi',3,True)+']',
                val(de,dict(ds=ROOT,arm=a,base='Prior6'),'NLL',5,True)+' ['+val(de,dict(ds=ROOT,arm=a,base='Prior6'),'NLL_lo',5,True)+', '+val(de,dict(ds=ROOT,arm=a,base='Prior6'),'NLL_hi',5,True)+']',
                *[val(flow,dict(ds=ROOT,arm=a,base='Prior6'),m,3,m=='net_acc') for m in ['repair','damage','net_acc']],
                ' / '.join(val(st,dict(ds=ROOT,arm=a,base='Prior6',seed=s),'F1',3,True) for s in seeds)] for a in NEW]),'',
          '## 成分与边界','',
          '这里分解的是学生结果从 Prior3 到 Prior6 的有限差分，而不是教师物理信息的因果分解。每行三项加和严格等于同一评估口径下的总差。','',
          tbl(['数据集','剩余类别关联','集中程度（匹配平均熵）','流入各类的总量','Prior6−Prior3（F1 点）'],[[names.get(d,d)]+[val(dc,dict(ds=d,metric='F1'),m,3,True) for m in ['association_residual','entropy_concentration','recipient_margin','total_prior6_minus_prior3']] for d in D]),'',
          '各库内、将学生标签的其余结构固定后，原 Prior3/Prior6 错误类别条件分布的总变差，以及乘以固定错误总质量后真正作用在完整学生软标签上的总变差；数值为 0–1 概率尺度。','',
          tbl(['数据集','流入量 TV','条件矩阵 TV','完整软标签 TV'],[[d]+[f(dist[dist.ds==d][m].mean(),5) for m in ['recipient_TV','full_conditional_TV','full_soft_target_TV']] for d in DATA]),'',
          '## 完整性、复现与后续判断','',
          '- 全部四个目标均报告，包括可能不利的结果；若某内折熵控制在冻结范围找不到解，该目标整库/四库汇总不凑分母。各内折可行性见 `design_checks.csv`。',
          '- 进入更大后续验证的描述性门槛（预先写定，不是期刊证据）：等权 F1 超过 Prior6 至少 0.5 点、至少三库不退、任何单库下降不超过 1 点。过门槛：'+('、'.join(gate.loc[gate.passed==True,'arm']) or '无')+'。',
          '- 历史 Stage3 指纹包含已更改的文档；每格重新跑 Prior6。'+f'{int(manifest.prior6_replay_bitwise.sum())}/{len(manifest)} 个内折×种子与历史浮点 logits 逐位一致；最大差 {manifest.prior6_replay_absmax.max():.3g}。其余格均重新实跑所有四个基线，不将不匹配锚点作为比较对象。',
          '- 旧云端为 MOT/UCI、600步 CPU 等另一设置；未把它与这里的数值拼成四库/五库平均。当前 LowKD(.10) 是固定强度、训练损失与经典KD(.10)相同，不是公平独立调参后的 LowKD 最优。随机种子不是额外的独立受试者。',
          '- 逐库 F1/NLL、参数、修复/误伤、步行↔楼梯与坐↔站和逐动作 F1 详见同目录 CSV；两个种子合计只覆盖同一批源端人员。如要确认外推，下一步需另行冻结，不宜按本次成绩选择最佳单库或把测试集再打开调参。','']
    comp=de[(de.ds==ROOT)&(de.base=='Prior6')];bl=de[(de.ds==ROOT)&(de.base=='LS10')]
    if len(comp):
        brief=f'**实测要点：** {len(comp)}/4 个候选可计算完整四库结果。相对 Prior6，等权 F1 差介于 {comp.F1.min():+.3f} 至 {comp.F1.max():+.3f} 点；原生 NLL 差介于 {comp.NLL.min():+.5f} 至 {comp.NLL.max():+.5f}。相对固定 LS10，等权 F1 差介于 {bl.F1.min():+.3f} 至 {bl.F1.max():+.3f} 点。有 {int(gate.passed.sum())}/4 个目标达到预设扩验门槛。不能凭接近零的点估计宣称正式等效。'
        text[2:2]=[brief,'']
    if set(NEW)<=set(comp.arm):
        cf=pd.read_csv(out/'class_levels.csv').pivot(index=['ds','activity'],columns='arm',values='F1')
        A=cf.loc[('AICOS','walk')];K=cf.loc[('KU','walk')]
        flowA=float(de[(de.arm=='R63')&(de.base=='Prior6')&(de.ds=='AICOS')].iloc[0].walk_to_stairs)
        extra=['### 能解决什么，不能解决什么','',
            f'- R63 给出了一个可检验的局部线索：相对 Prior6，AICOS 的走路 F1 变化 {A.R63-A.Prior6:+.3f} 点，走路错报楼梯（占全窗）变化 {flowA:+.3f} 点；但 KU 的走路 F1 变化 {K.R63-K.Prior6:+.3f} 点，WISDM 的整体 F1 也没有随 AICOS 上升。不能把它写成普适的走路/楼梯修复。',
            '- R36 在 AICOS 与 KU 取舍相反。E33/E36 检验的是局部概率集中程度，而不是通过单一全局强度就能恢复六轴结构；整体没有稳定超过 Prior6。',
            '- 对照不同，结论也不同：R63 对固定 LS10 的四库 F1 点估计均为正，原生 NLL 平均更低；但相对 Prior6 的 F1 描述区间含零，两个种子的方向相反，相对固定 LowKD 的优势也没有确立。保留诊断，不把这一设置中的 NLL 变化解释成经过校准或固定部署性能改善。','']
        i=text.index('## 成分与边界');text[i:i]=extra
    (out/'RESULTS_CN.md').write_text('\n'.join(text),encoding='utf-8')
    return out/'RESULTS_CN.md'
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--seeds',type=int,nargs='+',default=list(SEEDS));print(tables(p.parse_args().seeds))
