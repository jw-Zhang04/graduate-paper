from pathlib import Path
from hashlib import sha256
import numpy as np,pandas as pd
D=Path(__file__).resolve().parent;read=lambda f:pd.read_csv(D/(f+'.csv'))
pe=read('person_results');ef=read('effects');re=read('replay');rev=read('reverse_effects');rob=read('robustness');dst=read('destination_effects')
assert len(re)==24 and re.argmax_flips.sum()==0 and re.max_abs.max()<1e-5
# Independent aggregation: seed and sham reductions before individual bootstrap; reject unexpected groups.
assert not pe.duplicated(['ds','h','seed','person','pair','method','endpoint']).any()
found=[]
for (ds,pair,e),sub in pe.groupby(['ds','pair','endpoint']):
 g=sub.pivot(index=['person','seed'],columns='method',values='bal_acc')
 for m in ['PV','sham']:
  x=(g.ordered-(g.PV if m=='PV' else .5*(g.sham0+g.sham1))).groupby('person').mean().to_numpy()
  old=ef.query('ds==@ds and pair==@pair and endpoint==@e and base==@m').iloc[0]
  ix=np.random.default_rng(2026303).integers(0,len(x),size=(10000,len(x))); q=np.quantile(x[ix].mean(1),[.025,.975])
  assert np.allclose([x.mean(),*q],[old.delta,old.lo,old.hi],atol=1e-7)
  found.append((ds,pair,e,m))
assert len(found)==len(ef)
summ=[]
def fmt(r):return f"{r.delta:+.2f} [{r.lo:+.2f}, {r.hi:+.2f}]"
def table(h,rows):return '\n'.join(['| '+' | '.join(h)+' |','|'+'|'.join('---' for _ in h)+'|']+['| '+' | '.join(str(v) for v in r)+' |' for r in rows])
for ds in ['AICOS','MOT','KU','WISDM']:
 r=rev.query("ds==@ds and action=='balanced' and contrast=='reversed_vs_forward' and metric=='multi_acc'").iloc[0]
 rival=rev.query("ds==@ds and action=='balanced' and contrast=='reversed_vs_forward' and metric=='rival_error'").iloc[0]
 other=rob.query("ds==@ds and measurement=='other_errors'").iloc[0]
 assert abs(r.delta+rival.delta+other.delta)<1e-7
 summ.append([ds,r.pair,int(r.n),fmt(r),fmt(rival),fmt(other)])
lines=['# 既有模型为什么把动作认错：时间顺序和末端读出','',
'**结论。** 同一段三轴加速度原样倒放，模型对困难动作的识别确实改变，而且影响高度不对称。MotionSense 最清楚：真上楼被判下楼由 10.28% 升到 73.93%，真下楼被判上楼却由 4.37% 降到 3.95%。这说明模型对波形内部时间方向敏感；它不是人体倒走实验，也没有识别某块肌肉、某个关节或某次落脚的原因。','',
'## 配对干预：错误究竟流向哪里','每段以 0、25、50、75 点作循环平移，每个起点都配对正放/倒放。两个方向保留相同样本、振幅分布和各轴功率谱。以下为倒放减正放，百分点 [逐人重抽 95% 区间]。两动作等权，每人先合并两个种子；三列总和为零。',table(['数据集','原生动作对','人','全类正确','误判为该对手','误判为第三类'],summ),'',
'KU 的多类错误增加，并不是走与上楼间互换。AICOS 的平走→下楼增加 41.14pp，WISDM 的平走→合并楼梯增加 34.44pp。WISDM 不能拆分上下楼。各真实活动与所有预测去向均见 destination_effects.csv；其中也包括静态类和跑步。','',
'## 末层还能不能找回额外顺序信息','冻结最后一层卷积图；均值/最大值是原池化，再控制通道标准差。追加每通道相隔 1/2 个输出位置的归一化差分能量，与同窗、同维、同通道联合打乱时间、其余读数相同的两个对照比较。所有探针用另外两折的训练参与者及全部原生类别拟合，同一原模型未见的人评估。不重训 CNN。']
ss=[]
for ds in ['AICOS','MOT','KU','WISDM']:
 a=ef.query("ds==@ds and primary and base=='sham' and endpoint=='all'").iloc[0]; b=ef.query("ds==@ds and primary and base=='sham' and endpoint=='pair'").iloc[0]
 ss.append([ds,a.pair,fmt(a),fmt(b)])
lines+=['',table(['数据集','动作对','全类竞争：有序减乱序','仅比较两类分数：有序减乱序'],ss),'','指定顺序统计没有显示可靠增益，所以不能把原分类错误归咎于末端池化扔掉了这两阶差分统计。原始输入倒放则改变了卷积层形成的特征，两条结果没有矛盾；零附近的区间不是严格等效证明。','',
'## 核验与边界','- 只纳入源端折 1、2、3；四库 83 人、31,024 个窗口、24 个原始 P3 权重。区间单位是人，种子、重叠窗口、相位均未当成人数。全部来自开发数据；动作对已参考过以前的错误，不是外部预注册验证，逐库区间未校正多重比较。','- 重新读本地原始信号，重现存档 24 份完整预测，类别翻转 0，logit 最大绝对误差 '+f'{re.max_abs.max():.8g}。','- 独立脚本以不同批大小从五通道卷积及原生 head 直接前向，再从各类去向重算逐人方向指标和区间；全类概率质量流守恒。逐人读出表的全部 '+str(len(found))+' 个对照效应与逐人 bootstrap 区间另行复算一致。','- 仅改变起点也会轻微影响网络；它已在配对内控制。逆序会同时影响局部斜率、跨轴相位与端点方向，不能定位某个解剖结构。加速度倒放不等于真实下楼，也未观测关节动力学或统一设备姿态。']
rr=[]
for ds in ['AICOS','MOT','KU','WISDM']:
 a=rev.query("ds==@ds and action=='balanced' and contrast=='shifted_forward_vs_original' and metric=='multi_acc'").iloc[0];b=rob.query("ds==@ds and measurement=='reverse5_minus_reverseraw_multiclass'").iloc[0]
 rr.append([ds,fmt(a),fmt(b)])
lines+=['',table(['数据集','只改正放起点 vs 原始','五通道全倒 vs 原三轴倒放后重算差分'],rr),'','第二列控制起点，第三列专查派生差分模长通道的右对齐效应。该控制是在取得倒放结果后加做，不属于首轮冻结分析。','',
'## 复现入口','先读 PROTOCOL.md、REVERSE_PROTOCOL.md、ROBUSTNESS_PROTOCOL.md。在项目既有 Python 环境，顺序运行 probe.py、reverse_test.py、destination_audit.py、verify_and_report.py。旧数据和旧权重只读。input_hashes.csv 索引输入，SHA256.csv 索引本目录（不含自身）。三张 *person*.csv 为逐人汇总，未导出原始信号或逐窗预测。']
zrows=[]
for ds in ['AICOS','MOT','KU']:
 for action in ['walk','up']:
  v=dst.query("ds==@ds and action==@action and destination=='down' and arm=='reverse_raw'").iloc[0]
  zrows.append([ds,action,f'{v.forward:.2f}%',f'{v.treated:.2f}%',fmt(v)])
lines[3:3]=['','**关键反证：倒放并非把上楼变成下楼。** 对三套含上下楼原生标签的数据，真平走倒放后也更常被判为下楼，MotionSense 上这个效应甚至大于真上楼。没有对应变化的是静坐/站立，其下楼预测变化绝对值均不超 0.21pp。这更像是若干步态在逆序后触发同一个“下楼”决策，而不是专属于楼梯方向的转换。这个全标签核查属看到首轮结果后的探索，不是额外验证数据。',table(['数据集','真实动作','正放判下楼','倒放判下楼','变化 pp [95%区间]'],zrows),'']

(D/'README_模型时间证据.md').write_text('\n'.join(lines)+'\n',encoding='utf-8-sig')
pd.DataFrame([(f.name,sha256(f.read_bytes()).hexdigest()) for f in sorted(D.iterdir()) if f.is_file() and f.name!='SHA256.csv'],columns=['filename','sha256']).to_csv(D/'SHA256.csv',index=False)
print('Verified',len(found),'effects;',len(re),'native endpoints.')

