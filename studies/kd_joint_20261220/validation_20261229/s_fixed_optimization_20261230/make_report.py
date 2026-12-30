"""Build Chinese descriptive handoff and concise plots, only for a complete frozen pilot."""
from pathlib import Path
import json, numpy as np,pandas as pd
D=Path(__file__).resolve().parent; R=D/'results_full'
def table(h,rs):
 return '\n'.join(['| '+' | '.join(h)+' |','|'+'|'.join('---' for _ in h)+'|']+['| '+' | '.join(map(str,r))+' |' for r in rs])
def f(v,n=3):return f'{v:+.{n}f}'
def main():
 scope=json.loads((R/'scope.json').read_text()); assert scope['complete'] and len(scope['completed_cells'])==18 and scope['fits']==72
 abs_=pd.read_csv(R/'absolute_by_dataset.csv'); by=pd.read_csv(R/'paired_by_dataset.csv'); all_=pd.read_csv(R/'equal_library_contrasts.csv'); seed=pd.read_csv(R/'paired_by_seed.csv'); lane=pd.read_csv(R/'paired_by_lane.csv'); quad=pd.read_csv(R/'four_cells_dataset.csv')
 mid=json.loads((D/'logit_midpoint'/'summary.json').read_text()); assert mid['complete']
 g=pd.concat([pd.read_csv(p) for p in (D/'gradient_audits').glob('*.csv')]);assert len(g)==216
 records=[json.loads(p.read_text()) for p in D.glob('endpoints/*/design.json')];assert len(records)==18
 a=all_.set_index(['pair','metric']); bd=by.set_index(['ds','pair']); names=['AICOS','MOT','WISDM']; pairs=['Qhalf-S6','Qhalf-M6','Qhalf-P3','S6-M6','S6-P3','M6-P3']
 assert abs_.shape[0]==12; n=sum(scope['unique_people'].values());nw=sum(scope['unique_window_count'].values())
 txt=['# 25K SFixed6：六轴逐窗错类分配的半强度配对先导','',
 f'新训 **72** 个源端模型（18 个完整配对单元、86,400 次更新），三库 {n} 人、{nw:,} 个不同验证窗口。每个窗口用两个预定训练种子重复评分，不当成新的人或额外独立样本。训练与验证参与者不交叉，只使用源端 1/2/3 折；没有读取本轮外层 0 折。所有学生只用三轴加速度。','',
 'P3：三轴教师按真实动作的先验错类分配；M6：保留六轴教师逐窗错类总量，错类之间用按真实动作的固定比例；S6：六轴 SFixed6；Qhalf：固定 ½，目标为 (M6 + S6)/2。后三者逐窗真实类坐标和错类总量相同，受试者特征组×真类的错类边际相同。本轮四臂均为 25K，不将旧 6.8K 端点混入。','',
 '## 实际得分','', 'F1 为先按人取宏平均、同人两种子取平均、再库内等人及三库等权，单位为百分点。NLL/Brier 越小越好。NLL 未做按方法校准。','',
 table(['数据集','模型','F1','原始 NLL','Brier'],[[d,arm,f'{g0.F1_pp.mean():.3f}',f'{g0.NLL.mean():.5f}',f'{g0.Brier.mean():.5f}'] for d,dat in [(x,abs_[abs_.ds==x]) for x in names]+[('三库等权',abs_)] for arm,g0 in dat.groupby('arm')]),'',
 table(['同窗差值','AICOS F1','MOT F1','WISDM F1','三库 F1 [95%]','三库原始 NLL [95%]','F1升/降人数'],[[p,*[f(bd.loc[d,p].F1_pp) for d in names],f(a.loc[p,'F1_pp'].mean_equal_library)+' ['+f(a.loc[p,'F1_pp'].lo)+', '+f(a.loc[p,'F1_pp'].hi)+']',f(a.loc[p,'NLL'].mean_equal_library,5)+' ['+f(a.loc[p,'NLL'].lo,5)+', '+f(a.loc[p,'NLL'].hi,5)+']',f"{int(a.loc[p,'F1_pp'].people_positive)}/{int(a.loc[p,'F1_pp'].people_negative)}"] for p in pairs]),'',
 '95% 区间固定训练模型，在每库内按人配对重采样 10,000 次，三库等权。它们不是训练集、数据集或随机种子人口总体的置信区间，也未作多重比较校正。完整同人两种子、分折、类别混淆、NLL 四象限明细见 results_full。','',
 '## 全强度与半强度：随机流、反例与门槛','']
 x=by[by.pair=='Qhalf-S6']; y=by[by.pair=='Qhalf-M6']; p0='Qhalf-S6'; p1='Qhalf-M6'
 txt += [table(['预设条件','实际','是否满足'],[[lab,obs,'是' if pred else '否'] for lab,obs,pred in [('Qhalf−S6 三库平均 F1 ≥ +0.25',f(a.loc[p0,'F1_pp'].mean_equal_library),a.loc[p0,'F1_pp'].mean_equal_library>=.25),('Qhalf−S6 至少两库 F1 不下降',str(int((x.F1_pp>=0).sum()))+'/3',(x.F1_pp>=0).sum()>=2),('Qhalf−S6 各库 F1 均不低于 −0.5',f(x.F1_pp.min())+'（最小）',x.F1_pp.min()>=-.5),('Qhalf−M6 三库平均 F1 > 0',f(a.loc[p1,'F1_pp'].mean_equal_library),a.loc[p1,'F1_pp'].mean_equal_library>0),('Qhalf−M6 三库原始 NLL 不恶化 > 0.01',f(a.loc[p1,'NLL'].mean_equal_library,5),a.loc[p1,'NLL'].mean_equal_library<=.01)]]),'','预案的“相对 P3 不明显为负”没有明确非劣界值，直接报告上述差值与区间，不事后补设通过线。每库的原始 NLL 也另存于 paired_by_dataset.csv。','','### 每颗种子、每个划分方向','',table(['对比','种子25101 F1','种子25102 F1','F1正向的库内划分'],[[p,*[f(seed[(seed.pair==p)&(seed.seed==s)].F1_pp.mean()) for s in [25101,25102]],str(int((lane[lane.pair==p].F1_pp>0).sum()))+'/9'] for p in pairs[:3]]),'','### 窗口四象限','',table(['半强度相对','窗口类型','占比','对总体 ΔNLL 贡献'],[[p,k,f'{100*z.share.mean():.2f}%',f(z.signed_NLL.mean(),5)] for p in pairs[:3] for k,z in quad[quad.pair==p].groupby('cell')]),'','每个窗口按相对对照分为改对、改错、同对、同错。占比与有符号贡献按人、种子、库等权；每个对比各项贡献求和等于其总 ΔNLL。总体 F1 与这些比例不是简单线性关系。','','## 知识传递机制：线性目标不代表线性预测','',f"""训练前精确控制：全部18个单元真类坐标逐行完全相同；半强度目标最大坐标误差 {max(r['max_residual_half_error'] for r in records):.2e}，最大逐窗质量误差 {max(r['max_row_mass_diff'] for r in records):.2e}，按实际损失权重计算的组别边际误差 ≤ {max(r['actual_group_maxerror'] for r in records):.2e}。在同一初始化与同一批次下，固定6个批次 × 18 单元 × 卷积/输出层共216组测量，梯度残差范数比在 [{g.half_over_alloc.min():.6f}, {g.half_over_alloc.max():.6f}]；最大坐标偏差 {g.max_abs_error_half_relation.max():.2e}。这是训练目标设计保证的梯度性质，不是识别效果。""",'',
 '用同初始化、批次、更新预算的 M6 和 S6 终点 logits 算术平均作零新增训练参照 Zmid。由于 NLL 对 logits 凸，Zmid 对“两端各自 NLL 的平均值”的改善是数学必然，不是新知识传递。Qhalf 和 Zmid 的差描述独立训练路径与预测中点的落差。Zmid 在推理时需要两个端点，并非与单网等成本的部署基线。','',
 table(['指标','三库等权 [按人区间]'],[[k,f(v['mean'],5)+' ['+f(v['lo'],5)+', '+f(v['hi'],5)+']'] for k,v in mid['equal_library'].items()]),'',
 '按库和逐人 Zmid 对照见 logit_midpoint。不同于原始端点的模型训练轨迹，并不能单独识别陀螺仪独有的信息；若与 P3 比较也同时改变教师源、错类总量和分配方式。这里不以被观测到的成绩选择系数、不打开外层得分、不替换现有三条候选。']
 from action_diagnostic import main as action_main
 action_main()
 acts=pd.read_csv(R/'action_F1_by_dataset.csv'); gait=pd.read_csv(R/'gait_path_by_dataset.csv')
 txt+=['','## 描述性分动作诊断（不用于选参）','', '每人每种子的各类 F1 变化在各库本地类别上取算术平均，可精确复原主表宏 F1 差。AICOS/MOT 上下楼分开，WISDM 楼梯不分方向。按预先固定的 Qhalf−S6 对比，逐库列全部动作，不只报获益最大的动作。','',table(['库','动作','Qhalf−S6 F1 点'],[[r.ds,r.action,f(r.F1_change_pp)] for r in acts[acts.pair=='Qhalf-S6'].itertuples()]),'','走路误判为楼梯、楼梯误判为走路的分母分别是真走路和真楼梯窗口；每人、种子、数据集内层级聚合。离开某错误通道不一定代表改对，也可能只是错成另一类。下表所有数字是条件窗口率的百分点。','',table(['库','通道','误判率变化','改对离开','仍错离开','从正确进入','从其他错误进入'],[[r.ds,r.flow,f(r.rate_delta_pp),f(r.exit_to_correct_pp),f(r.exit_to_other_error_pp),f(r.entry_from_correct_pp),f(r.entry_from_other_error_pp)] for r in gait[gait.pair=='Qhalf-S6'].itertuples()]),'']
 from seed_concordance import main as seed_check
 cc=seed_check()
 txt+=['','## 同一个人换训练种子后，收益方向是否保留？','',table(['对比','两次均升','两次均降','方向相反','至少一次持平'],[[p,*[int(cc.get(k,pd.Series(0,index=cc.index)).loc[p]) for k in ['both_positive','both_negative','reversal','one_or_both_ties']]] for p in pairs[:3]]),'','按三库合计观察人数，非三库等权指标。F1 差绝对值不超过 1e−8 个百分点记持平。两颗种子共享参与者，不是两个独立队列。这里的反向个例不能解释为训练方法对该参与者固定有效或有害。']
 (D/'RESULTS_CN.md').write_text('\n'.join(txt)+'\n',encoding='utf8')
if __name__=='__main__':main()
