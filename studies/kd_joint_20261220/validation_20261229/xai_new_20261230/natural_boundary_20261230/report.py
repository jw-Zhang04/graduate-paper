from pathlib import Path
import json,numpy as np,pandas as pd
D=Path(__file__).resolve().parent;R=D/'results'
def tab(head,rows):return '\n'.join(['| '+' | '.join(head)+' |','|'+'|'.join('---' for x in head)+'|']+['| '+' | '.join(map(str,x))+' |' for x in rows])
def pp(x):return f'{100*x:+.3f}'
def main():
 p=pd.read_csv(D/'frozen_pairs/pair_ledger.csv.gz');S=pd.read_csv(R/'bootstrap.csv').set_index(['scope','contrast','dataset','metric']);A=pd.read_csv(R/'absolute_person_seed.csv.gz');B=pd.read_csv(R/'person_classpair_contrasts.csv.gz');Z=pd.read_csv(R/'classpair_contrasts.csv')
 assert json.loads((R/'VERIFY.json').read_text())['exact_rank_split_reverse_both_recalc']
 H=A.groupby(['ds','person','scope','arm','seed'])[['rank','split','both','pred_flip','sign_flip']].mean().groupby(['ds','person','scope','arm']).mean();v=H.groupby(['ds','scope','arm']).mean();g=pd.read_csv(R/'gyro_permutation.csv')
 txt=['# 配对真实动作窗：自然边界诊断','','## 样本与约束','',
 '同人同设备不同真实动作的原窗配对；不读外层0，不生成插值或遮挡，不训练新模型。非结构因果反事实。07/17固定框架168个25K端点，源端距离阈值先冻结。重复使用原窗及种子不构成独立观测。','',
 tab(['库','近配对数','close数','close人数','近配对人数','近/远/随机平均距离'],[[ds,len(u[u['mode']=='near']),len(u[(u['mode']=='near')&u.close]),u[(u['mode']=='near')&u.close].person.nunique(),u.person.nunique(),'/'.join(f'{u[u["mode"]==m].distance.mean():.3f}' for m in ['near','far','random'])] for ds,u in p.groupby('ds')]),'',
 f'合计{len(p):,}配对、{len(p)*14:,}臂与种子观察；全量独立逐窗边际、rank、split、both和行标识复核通过。','','## 预定主要指标','',
 '令m=z_a−z_b。rank检查m(x_a)>m(x_b)，并列0.5；split要求m(x_a)>0>m(x_b)；both要求两个端点完整多类top1均对。均不随正温度变化。先同人平均配对、平均两seed、可用类对等权、库内人等权、三库等权；95%区间5000次固定模型的参与者重抽样，未校正多重比较。','',
 tab(['主三库close','rank %','split %','both %'],[[arm,*[f'{100*v.loc[(slice(None),"near_close",arm),m].drop(index="KU",level="ds").mean():.3f}' for m in ['rank','split','both']]] for arm in ['LS10','P3','P6','M3','M6','S3','S6']]),'',
 tab(['close对比','AICOS split','MOT split','WISDM split','KU 单列','主三库 split [95%]','主三库 rank','主三库 both'],[[k,*[pp(S.loc[('near_close',k,ds,'split')]['mean']) for ds in ['AICOS','MOT','WISDM','KU']],(lambda a:pp(a['mean'])+' ['+pp(a.lo)+', '+pp(a.hi)+']')(S.loc[('near_close',k,'main_equal','split')]),pp(S.loc[('near_close',k,'main_equal','rank')]['mean']),pp(S.loc[('near_close',k,'main_equal','both')]['mean'])] for k in ['P6-P3','M6-P6','M3-P3','S6-M6','S3-M3','axis_allocation_interaction','axis_mass_interaction','S6-LS10']]),'',
 '数值均为百分点。S6−M6的split三库皆下降（KU却上升）；同构三轴差值扣除后的轴间分配增量之差区间跨0，不能将损伤全归给陀螺仪。','',
 tab(['同一S6−M6','近规则','close','非close','远规则','随机规则'],[[m,*[pp(S.loc[(scope,'S6-M6','main_equal',m)]['mean']) for scope in ['near','near_close','near_notclose','far','random']]] for m in ['rank','split','both']]),'',
 'close和非close原人/类对覆盖有差异。下面补报在同一人同一类对均有两种子集中的对比差。','']
 sub=B[B.scope.isin(['near_close','near_notclose'])].pivot(index=['ds','person','classpair','contrast'],columns='scope',values=['rank','split','both']).dropna()
 dd=(sub.xs('near_close',axis=1,level='scope')-sub.xs('near_notclose',axis=1,level='scope')).reset_index()
 hh=dd.groupby(['ds','person','contrast'],as_index=False)[['rank','split','both']].mean();hh.to_csv(R/'close_minus_notclose_common_person_pair.csv',index=False);h=hh.groupby(['ds','contrast']).split.mean()
 txt += [tab(['对比','AICOS','MOT','WISDM','KU','主三库均值'],[[k,*[pp(h.loc[ds,k]) for ds in ['AICOS','MOT','WISDM','KU']],pp(np.mean([h.loc[ds,k] for ds in ['AICOS','MOT','WISDM']]))] for k in ['S6-M6','S3-M3','axis_allocation_interaction']]),'','同支持描述，不追加显著性主张。','','## 按动作的方向反例','',tab(['库','类对','S6−M6 rank','split','both'],[[r.ds,r.classpair,pp(r.rank),pp(r.split),pp(r.both)] for r in Z[(Z.scope=='near_close')&(Z.contrast=='S6-M6')].itertuples()]),'',
 'AICOS坐站split为正，上楼对走路为负；MOT与WISDM坐站反而下降。机制不能只解释为步态混淆。','','## 同类负控与种子','',
 tab(['库','LS10同类top1翻转%','S6同类top1翻转%','M6同类top1翻转%'],[[ds,*[f'{100*v.loc[(ds,["same_a","same_b"],a),"pred_flip"].mean():.3f}' for a in ['LS10','S6','M6']]] for ds in ['AICOS','MOT','WISDM','KU']]),'','同类控制多数来自同一记录，距离不严格匹配，不是因果干预。']
 Q=A[A.scope=='near_close'].pivot(index=['ds','person','classpair','seed'],columns='arm',values='split');z=(Q.S6-Q.M6).groupby(['ds','person','seed']).mean().unstack();a,b=z[24101],z[24102];cat=pd.DataFrame(dict(ds=z.index.get_level_values(0),person=z.index.get_level_values(1),first=a.to_numpy(),second=b.to_numpy()));cat['category']=np.select([(a>1e-10)&(b>1e-10),(a<-1e-10)&(b<-1e-10),a*b< -1e-20],['both_win','both_lose','reversal'],default='tie');cat.to_csv(R/'seed_sign_close_S6_M6_people.csv',index=False);c=cat.groupby(['ds','category']).size().unstack(fill_value=0)
 txt += [tab(['近窗S6−M6 split人数','两seed均升','均降','反向','至少一持平'],[[ds,*[int(c.loc[ds,k]) if k in c else 0 for k in ['both_win','both_lose','reversal','tie']]] for ds in c.index]),'','先按人聚合可用类对，再看两种子的符号。更细逐窗/类对见seed表。','','## 真实对应的gyro分层','',
 'MOT 8072/8072、AICOS1780/1807评估原窗有验证过同步身份的物理记录。WISDM 0/16054直接对应、禁止猜配。KU仅做分类边界单列：本轮没有原物理角速度缓存。比较同人×类对×加速度近/远 strata 内，高低gyro差的六轴分配相对三轴分配变化；两层都存在才纳入。置换2000次。',
 '',tab(['库','指标','人数','strata','高−低差(pp)','置换零区间(pp)','双侧置换p'],[[r.ds,r.metric,r.eligible_people,r.eligible_strata,pp(r.mean_high_minus_low),pp(r.null_lo)+' to '+pp(r.null_hi),f'{r.two_sided_randomization:.4f}'] for r in g.itertuples()]),'',
 'split高低方向两库相反；MOT多类both名义p未校正且AICOS反向。置换不是传感器因果干预。不能称六轴独有的边界机制已成立。','','## 复算','',
 'PROTOCOL.md在读取logits前冻结。pair.py依原06名册/物理、归一化输入重建frozen_pairs；score.py计算原07/17模型预测；verify.py独立逐配对重新计算并严格核对行身份。INPUT_CHECK_CLARIFICATION.md说明MOT历史归一化布局微差。原始数据和模型不重复打包；参考文献见PROTOCOL.md。']
 (D/'RESULTS_CN.md').write_text('\n'.join(txt)+'\n')
if __name__=='__main__':main()
