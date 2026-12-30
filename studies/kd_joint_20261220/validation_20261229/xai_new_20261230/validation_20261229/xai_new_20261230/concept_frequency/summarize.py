import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS'):os.environ[k]='1'
from pathlib import Path
import pandas as pd,numpy as np,json,sys
H=Path(__file__).resolve().parent
def frames(directory,pattern):return pd.concat([pd.read_csv(p) for p in sorted(directory.glob(pattern))],ignore_index=True)
def concept():
 d=H/'concept';o=H/'concept_summary';o.mkdir(exist_ok=True)
 a=frames(d,'*.audit.csv');assert len(a)==168 and a[['ds','h','seed','arm']].drop_duplicates().shape[0]==168
 w=frames(d,'*.windows.csv.gz');assert len(w)==14*(2698+8072+1807+16054)
 assert abs(w[['mean_abs_share','max_abs_share','bias_abs_share']].sum(1)-1).max()<1e-9
 cols=['mean_abs_share','max_abs_share','bias_abs_share','mean_signed','max_signed','bias_signed','edge_abs','outside_abs']
 p=(w.groupby(['ds','h','seed','arm','person','y'])[cols].mean().groupby(['ds','h','seed','arm','person']).mean().reset_index())
 p.to_csv(o/'per_person_seed.csv.gz',index=False)
 p.groupby(['ds','arm'])[cols].mean().reset_index().to_csv(o/'levels.csv',index=False)
 c=[('P6','P3'),('M6','P6'),('M3','P3'),('S6','M6'),('S3','M3'),('P3','LS10'),('P6','LS10'),('S6','LS10')]
 pv=p.pivot(index=['ds','h','seed','person'],columns='arm',values=cols)
 rows=[]
 for aa,bb in c+[('M6-P6','M3-P3'),('S6-M6','S3-M3')]:
  if '-' in aa:
   a1,a0=aa.split('-');b1,b0=bb.split('-');v=pv.xs(a1,axis=1,level=1)-pv.xs(a0,axis=1,level=1)-pv.xs(b1,axis=1,level=1)+pv.xs(b0,axis=1,level=1)
  else:v=pv.xs(aa,axis=1,level=1)-pv.xs(bb,axis=1,level=1)
  rows.append(v.reset_index().assign(arm=aa,reference=bb))
 out=pd.concat(rows);out.to_csv(o/'contrasts_person_seed.csv.gz',index=False)
 by=out.groupby(['ds','arm','reference'])[cols].mean();by.to_csv(o/'contrasts_by_library.csv')
 pooled=by.reset_index().query("ds!='KU'").groupby(['arm','reference'])[cols].mean();pooled.to_csv(o/'contrasts_main3_equal.csv')
 # per-library sign reversal among observed real window pairs, not independent tests
 m=frames(d,'*.motifs.csv.gz');m.to_csv(o/'all_motif_person_action_seed.csv.gz',index=False);m=m[m.motif<8].copy();m['has_motif']=m.windows_with_motif>0;m['opposite']=(m.min_signed<-1e-6)&(m.max_supported_signed>1e-6)
 g=m.groupby(['ds','arm'])[['has_motif','opposite']].sum().reset_index();g['opposite_rate']=g.opposite/g.has_motif;g.to_csv(o/'motif_opposite_sign.csv',index=False)
 # deterministic strongest sign-contradiction (descriptive; retained keys allow replay)
 m['both_magnitude']=np.minimum(-m.min_signed,m.max_supported_signed)
 m[m.opposite].sort_values('both_magnitude',ascending=False).groupby(['ds','arm']).head(2).to_csv(o/'counterexample_witnesses.csv',index=False)
 m.to_csv(o/'motif_person_action_seed.csv.gz',index=False)
 cover=frames(d,'*coverage.csv.gz');cp=cover.groupby(['ds','h','person','y'])[['coverage','half_agreement','prototype_distance']].mean().groupby(['ds','h','person']).mean().reset_index();cp.to_csv(o/'coverage_person.csv',index=False);cp.groupby('ds')[['coverage','half_agreement','prototype_distance']].mean().to_csv(o/'coverage_by_library.csv')
 a.to_csv(o/'replay_audit.csv',index=False)
 print('models',len(a),'windows',len(w),'replay max',a.logit_error.max(),'margin max',a.margin_error.max());print(pd.read_csv(o/'coverage_by_library.csv').to_string(index=False));print(pooled[['mean_abs_share','max_abs_share','bias_abs_share','edge_abs','outside_abs']]);print(g.to_string(index=False))
def frequency():
 d=H/'frequency';o=H/'frequency_summary';o.mkdir(exist_ok=True)
 a=frames(d,'*.audit.csv');p=frames(d,'MOT_*.csv.gz');w=p.pivot(index=['ds','h','seed','arm','person','y','native'],columns='band',values=['ig','ig_fraction','margin_drop','scale_only_drop','unrenormalized_drop','eligible','ig_closed','all_empirical_gates'])
 score=w['margin_drop'].to_numpy(dtype=float);ig=w['ig'].to_numpy(dtype=float);ix=ig.argmax(1);v=w.reset_index()[['ds','h','seed','arm','person','y','native']].copy();v.columns=v.columns.get_level_values(0)
 v['selected_minus_uniform']=score[np.arange(len(v)),ix]-score.mean(1);v['correct_top']=(ix==score.argmax(1)).astype(int);v['selected_scale_only_drop']=w['scale_only_drop'].to_numpy(dtype=float)[np.arange(len(v)),ix];v['selected_unrenorm_drop']=w['unrenormalized_drop'].to_numpy(dtype=float)[np.arange(len(v)),ix];v['ig_closed']=w['ig_closed'][0].to_numpy(bool);v['eligible']=w['eligible'][0].to_numpy(bool);v['envelope']=w['all_empirical_gates'][0].to_numpy(bool)
 v['spearman']=pd.DataFrame(ig).rank(axis=1).corrwith(pd.DataFrame(score).rank(axis=1),axis=1).to_numpy();v['selected_negative']=(v.selected_minus_uniform<0).astype(int);v['normalized_selected_gain']=v.selected_minus_uniform.to_numpy()/np.maximum(abs(score).sum(1),1e-12);v['actual_top_tie']=(score==score.max(1,keepdims=True)).sum(1)>1;v['ig_top_tie']=(ig==ig.max(1,keepdims=True)).sum(1)>1
 v.to_csv(o/'query_faithfulness.csv.gz',index=False);p.to_csv(o/'band_query.csv.gz',index=False);a.to_csv(o/'replay_audit.csv',index=False)
 metrics=['selected_minus_uniform','normalized_selected_gain','actual_top_tie','ig_top_tie','correct_top','selected_scale_only_drop','selected_unrenorm_drop','spearman','selected_negative','ig_closed','eligible','envelope'];pools=[];pp=[]
 for name,q in [('all_eligible',v[v.eligible]),('closed_eligible',v[v.eligible & v.ig_closed]),('closed_eligible_all_envelope',v[v.eligible & v.ig_closed & v.envelope])]:
  person=q.groupby(['ds','h','seed','arm','person','y'])[metrics].mean().groupby(['ds','h','seed','arm','person']).mean().reset_index();person['scope']=name;pp.append(person)
  mean=person.groupby(['ds','arm'])[metrics].mean().reset_index();mean['scope']=name;mean['rows']=len(q);pools.append(mean)
 allp=pd.concat(pp);allp.to_csv(o/'person_seed.csv.gz',index=False);pd.concat(pools).to_csv(o/'faithfulness_by_library.csv',index=False)
 # matched all-7 model query intersections for valid paired contrasts
 cp=v[['ds','h','seed','person','y','native','eligible','ig_closed','envelope']].groupby(['ds','h','seed','person','y','native'])[['eligible','ig_closed','envelope']].all().reset_index()
 q=v.merge(cp,on=['ds','h','seed','person','y','native'],suffixes=('','_all7'));rows=[]
 for name,mask in [('all7_closed_eligible',q.eligible_all7&q.ig_closed_all7),('all7_closed_eligible_envelope',q.eligible_all7&q.ig_closed_all7&q.envelope_all7)]:
  person=q[mask].groupby(['ds','h','seed','person','y','arm'])[metrics].mean().groupby(['ds','h','seed','person','arm']).mean().unstack('arm')
  if len(person)==0:continue
  for aa,bb in [('P6','P3'),('M6','P6'),('M3','P3'),('S6','M6'),('S3','M3'),('P3','LS10'),('P6','LS10'),('S6','LS10')]:
   val=person.xs(aa,axis=1,level=1)-person.xs(bb,axis=1,level=1);rows.append(val.reset_index().assign(scope=name,arm=aa,reference=bb))
 if rows:
  qd=pd.concat(rows);qd.to_csv(o/'paired_contrast_person_seed.csv.gz',index=False);qd.groupby(['ds','scope','arm','reference'])[metrics].mean().to_csv(o/'paired_contrast_by_library.csv')
 p.groupby(['ds','h','seed','arm','person','y','band'])[['ig_fraction','margin_drop','scale_only_drop','unrenormalized_drop']].mean().reset_index().to_csv(o/'band_person_action.csv.gz',index=False)
 print('freq models',len(a),'windows*models',len(v),'bands',len(p));print(pd.concat(pools).to_string(index=False))
if __name__=='__main__':globals()[sys.argv[1]]()
