import numpy as np,pandas as pd,zipfile,io,json,hashlib
from pathlib import Path
R=Path('idea5/result/full');P=pd.read_csv(R/'person_scores.csv.gz');C=pd.read_csv(R/'cell_qa.csv'); K=['ds','lane','seed','actual','person']
assert len(C)==18 and C.val_original.sum()==25933*2 and set(C.seed)=={25101,25102} and C.val_persons.sum()==140
assert not P.duplicated(K+['predictor']).any()
assert P.groupby(K).size().eq(105).all() and P.centered_r.notna().all()
assert P[['ds','person']].drop_duplicates().shape[0]==70
fresh=zipfile.ZipFile('idea5/HAR25K_SFixed6_paired_72_ALL_20261230.zip')
for c in C.itertuples():
 path=f'endpoints/{c.ds}_{c.lane}_s{c.seed}/';q=pd.read_csv(io.BytesIO(fresh.read(path+'query_original_windows.csv')));t=pd.read_csv(io.BytesIO(fresh.read(path+'train_original_windows.csv')))
 assert len(q)==c.val_original and q.person.nunique()==c.val_persons and len(t)==c.source_train_original and t.person.nunique()==c.source_persons and set(t.person).isdisjoint(q.person)
 r=P[(P.ds==c.ds)&(P.lane==c.lane)&(P.seed==c.seed)];assert set(r.person)==set(q.person)
 # ensure stable people set for both outcomes, 99 nulls each.
 assert len(r)==c.val_persons*210
null=P[P.predictor.str.match(r'null\d+$')];assert len(null)==140*2*99
M=['centered_r','raw_r','sign_concordance']
nr=null.groupby(K)[M].agg(lambda a:a.to_numpy().sum()/99).reset_index().assign(predictor='null_avg')
ref=pd.concat([P[~P.predictor.str.startswith('null')][K+['predictor']+M],nr[K+['predictor']+M]],ignore_index=True)
exp=pd.read_csv(R/'person_summary.csv').set_index(K+['predictor']).sort_index();test=ref.set_index(K+['predictor']).sort_index()
assert exp.index.equals(test.index);np.testing.assert_allclose(exp[M],test[M],rtol=0,atol=1e-12)
pers=ref.groupby(['ds','person','actual','predictor'])[M].mean().reset_index()
libs=pers.groupby(['ds','actual','predictor'])[M].mean();v=pd.read_csv(R/'library_scores.csv').set_index(libs.index.names).sort_index();np.testing.assert_allclose(libs,v[M],rtol=0,atol=1e-12)
total=libs.groupby(['actual','predictor']).mean();orig=pd.read_csv(R/'main_scores.csv').set_index(total.index.names).sort_index();np.testing.assert_allclose(total,orig[M],rtol=0,atol=1e-12)
nm=null.groupby(['ds','person','actual','predictor'])[M].mean().groupby(['ds','actual','predictor']).mean().groupby(['actual','predictor']).mean()
nn=pd.read_csv(R/'null_rank_distribution.csv').set_index(nm.index.names).sort_index();np.testing.assert_allclose(nm,nn[M],rtol=0,atol=1e-12)
d=pd.read_csv(R/'paired_correlation_deltas.csv');rng=np.random.default_rng(20261230)
err=0.
for e in d.itertuples():
 pv=pers[pers.actual==e.actual].pivot(index=['ds','person'],columns='predictor',values='centered_r')
 delta=pv[e.predictor]-pv[e.base]
 libs=['AICOS','MOT','WISDM'] if e.scope=='main_equal' else [e.scope]
 a=[delta.loc[lib].dropna().to_numpy() for lib in libs];ar=np.concatenate(a)
 assert len(ar)==e.people and sum(ar>0)==e.positive and sum(ar<0)==e.negative
 bs=sum(r[rng.integers(len(r),size=(10000,len(r)))].mean(1)/len(a) for r in a)
 err=max(err,abs(e.mean-np.mean([r.mean() for r in a])),abs(e.lo-np.quantile(bs,.025)),abs(e.hi-np.quantile(bs,.975)))
assert err<1e-12
z=zipfile.ZipFile('idea5/HAR_Idea5_frozen_supervision_residual_attribution.zip');assert z.testzip() is None
for name in ['person_scores.csv.gz','person_summary.csv','library_scores.csv','main_scores.csv','paired_correlation_deltas.csv','cell_qa.csv','null_rank_distribution.csv']:
  paths=[n for n in z.namelist() if n.endswith('/'+name)];assert len(paths)==1 and z.read(paths[0])==(R/name).read_bytes()
for outcome in ['S6-M6','Qhalf-M6']:
 print(outcome,'real',total.loc[(outcome,'S6-M6'),'centered_r'],'null_avg',total.loc[(outcome,'null_avg'),'centered_r'],'null_exceeds_real',int((nm.loc[outcome].centered_r>=total.loc[(outcome,'S6-M6'),'centered_r']).sum()))
print(json.dumps(dict(cells=len(C),people=70,unique_windows=25933,person_outcome_predictor_rows=len(P),null_rows=len(null),nulls_per_person_seed_outcome=99,n_bootstrap_rows=len(d),max_bootstrap_err=err,package_sha=hashlib.sha256(Path('idea5/HAR_Idea5_frozen_supervision_residual_attribution.zip').read_bytes()).hexdigest())))
