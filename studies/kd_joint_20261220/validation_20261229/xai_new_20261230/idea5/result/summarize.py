
import pandas as pd,numpy as np,json,sys,hashlib
from pathlib import Path
D=Path(__file__).resolve().parent; F=D/'full'
A=pd.read_csv(F/'person_scores.csv.gz'); QA=pd.read_csv(F/'cell_qa.csv'); C=pd.read_csv(F/'train_person_action_attribution.csv.gz')
assert len(QA)==18 and len(QA[['ds','lane','seed']].drop_duplicates())==18
assert set(QA.seed)=={25101,25102} and QA.val_original.sum()==25933*2
assert sum(QA.groupby('ds').val_persons.sum())==140
null=A.predictor.str.startswith('null'); keys=['ds','lane','seed','person','actual']
columns=['centered_r','raw_r','sign_concordance'];N=A[null].groupby(keys,as_index=False)[columns].mean().assign(predictor='null_avg')
B=pd.concat([A[~null],N],ignore_index=True)
coverage=B.groupby(['actual','predictor']).centered_r.agg(['count','size']).reset_index()
B.to_csv(F/'person_summary.csv',index=False)
pers=B.groupby(['ds','person','actual','predictor'],as_index=False)[columns].mean()
ds=pers.groupby(['ds','actual','predictor'],as_index=False)[columns].mean()
ds.to_csv(F/'library_scores.csv',index=False)
overall=ds.groupby(['actual','predictor'],as_index=False)[columns].mean().assign(ds='main_equal')
overall.to_csv(F/'main_scores.csv',index=False)
seed=B.groupby(['ds','seed','actual','predictor'],as_index=False)[columns].mean()
seed.to_csv(F/'seed_scores.csv',index=False)
pairs=[]
rng=np.random.default_rng(20261230)
for outcome in ['S6-M6','Qhalf-M6']:
 P=pers[pers.actual==outcome].pivot(index=['ds','person'],columns='predictor',values='centered_r')
 for comparator in ['null_avg','S3-M3','M6-P6','M3-P3','anchor_margin']:
  v=(P['S6-M6']-P[comparator]).dropna()
  for scope in ['AICOS','MOT','WISDM','main_equal']:
   libs=['AICOS','MOT','WISDM'] if scope=='main_equal' else [scope]
   boot=0;est=0
   for d in libs:
    x=v.loc[d].values;assert len(x)>0
    boot+=x[rng.integers(0,len(x),(10000,len(x)))].mean(1)/len(libs);est+=np.mean(x)/len(libs)
   xx=v.loc[libs]
   pairs.append(dict(actual=outcome,predictor='S6-M6',base=comparator,scope=scope,mean=est,lo=np.quantile(boot,.025),hi=np.quantile(boot,.975),people=int(len(xx)),positive=int((xx>0).sum()),negative=int((xx<0).sum())))
R=pd.DataFrame(pairs);R.to_csv(F/'paired_correlation_deltas.csv',index=False)
npers=A[null].groupby(['ds','person','actual','predictor'],as_index=False)[columns].mean()
nullmain=npers.groupby(['ds','actual','predictor'],as_index=False)[columns].mean().groupby(['actual','predictor'],as_index=False)[columns].mean()
nullmain.to_csv(F/'null_rank_distribution.csv',index=False)
qa=dict(expected_cells=18,observed_cells=len(QA),unique_people=int(A[['ds','person']].drop_duplicates().shape[0]),unique_val_windows=int(QA.val_original.sum()/2),normalized_input_receipt='full/input_receipts.csv',maximum_replay_abs_error=float(QA.replay_logits_max_error.max()),max_static_ce_fd_error=max(QA[c].max() for c in QA if c.startswith('fd_ce_error')),max_margin_fd_error=max(QA[c].max() for c in QA if c.startswith('fd_margin_error')),max_real_group_weighted_mean_error=float(QA.real_group_weighted_mean_error.max()),max_null_mean_error=float(QA.null_weighted_mean_error.max()),max_null_energy_error=float(QA.null_centered_energy_abs_error.max()),minimum_null_moved_mass=float(QA.null_min_moved_mass.min()),max_half_head_error=float(QA.allocation_half_head_error.max()),comparators_coverage=coverage.to_dict('records'))
(F/'overall_qa.json').write_text(json.dumps(qa,indent=2))
print('MAIN',overall.to_string(index=False))
print('COMPARATORS',R[R.scope=='main_equal'].to_string(index=False))
print('S6 BY LIB',ds[(ds.actual=='S6-M6')&ds.predictor.isin(['S6-M6','null_avg','S3-M3','anchor_margin'])].to_string(index=False))
print('QA',json.dumps({k:v for k,v in qa.items() if k!='comparators_coverage'}))
for o in ['S6-M6','Qhalf-M6']:
 v=overall[(overall.actual==o)&(overall.predictor=='S6-M6')].centered_r.iloc[0];q=nullmain[nullmain.actual==o].centered_r
 print(o,'null_over_real',int((q>=v).sum()),len(q),'range',q.min(),q.max())
