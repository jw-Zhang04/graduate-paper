"""Cross-check prior 25K P/M/S paired source experiments with target and initial-gradient magnitudes. No fitting."""
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import spearmanr
import json, hashlib, argparse
ap=argparse.ArgumentParser();ap.add_argument('--source-dir',type=Path,default=Path(__file__).resolve().parent.parent/'deliverable');ap.add_argument('--out',type=Path,default=Path(__file__).resolve().parent);args=ap.parse_args()
ROOT=args.source_dir.resolve();OUT=args.out.resolve();OUT.mkdir(parents=True,exist_ok=True)
chapters=[ROOT/'07_pms_supervision',ROOT/'17_pms_remaining_libraries']
paths=[p for ch in chapters for p in (ch/'diagnostics').glob('*target_geometry.csv')]
geo=pd.concat([pd.read_csv(p) for p in paths],ignore_index=True).rename(columns={'dataset':'ds'})
assert len(paths)==24 and len(geo)==48
keys=['ds','axis','seed','lane']; assert not geo.duplicated(keys).any()
gpaths=[p for ch in chapters for p in (ch/'diagnostics').glob('*shared_init_grad.csv')]
grad=pd.concat([pd.read_csv(p) for p in gpaths],ignore_index=True)
assert len(grad)==48*6*2 and not grad.duplicated(keys+['zero_based_batch','scope']).any()
grad['alloc_mass_ratio']=grad.alloc_delta_norm/grad.mass_delta_norm
grad['alloc_base_ratio']=grad.alloc_delta_norm/grad.base_grad_norm
grad['mass_base_ratio']=grad.mass_delta_norm/grad.base_grad_norm
# These are six fixed diagnostic batches at common initialization, not a trajectory.
G=grad.groupby(keys+['scope'])[['alloc_mass_ratio','alloc_base_ratio','mass_base_ratio','delta_mass_alloc_cos']].mean().unstack('scope')
G.columns=['_'.join(x) for x in G.columns];G=G.reset_index()
scorefiles=[ch/'results_three_lanes'/'absolute_person_seed.csv' for ch in chapters]
s=pd.concat([pd.read_csv(p) for p in scorefiles],ignore_index=True)
assert not s.duplicated(['ds','seed','person','arm']).any()
s['lane']=s.validation_fold.map({1:'T23_V1',2:'T13_V2',3:'T12_V3'})
assert s.lane.notna().all()
ss=s.groupby(['ds','seed','lane','arm'])[['macroF1_pp','NLL_nats']].mean().unstack('arm')
rows=[]
for (ds,seed,lane),r in ss.iterrows():
 for a in [3,6]:
  def delta(metric,lhs,rhs): return r[(metric,f'{lhs}{a}')]-r[(metric,f'{rhs}{a}')]
  rows.append(dict(ds=ds,seed=seed,lane=lane,axis=a,dF1_SM=delta('macroF1_pp','S','M'),dNLL_SM=delta('NLL_nats','S','M'),dF1_MP=delta('macroF1_pp','M','P'),dNLL_MP=delta('NLL_nats','M','P')))
frame=geo.merge(G,on=keys,validate='one_to_one').merge(pd.DataFrame(rows),on=keys,validate='one_to_one')
assert len(frame)==48
frame['KLalloc_share']=frame.KLalloc/frame.KLtotal
frame['L2alloc_mass_ratio']=np.sqrt(frame.eA/frame.eM)
frame['fisher_alloc_mass_ratio']=np.sqrt(frame.chiA/frame.chiM)
cols=['KLalloc_share','L2alloc_mass_ratio','fisher_alloc_mass_ratio','alloc_mass_ratio_conv','alloc_mass_ratio_head','alloc_base_ratio_conv','alloc_base_ratio_head','delta_mass_alloc_cos_conv','delta_mass_alloc_cos_head','dF1_SM','dNLL_SM','dF1_MP','dNLL_MP']
frame.to_csv(OUT/'paired_cells.csv',index=False)
lib=frame.groupby(['ds','axis'])[cols].mean().reset_index();lib.to_csv(OUT/'library_means.csv',index=False)
# Associations are descriptive across already-shared people and teachers; compute within-library ranks, not p-values.
metrics=['KLalloc_share','L2alloc_mass_ratio','fisher_alloc_mass_ratio','alloc_mass_ratio_conv','alloc_mass_ratio_head','alloc_base_ratio_conv','alloc_base_ratio_head','delta_mass_alloc_cos_conv','delta_mass_alloc_cos_head']
res=[]
for a in [3,6]:
 for scope,df in [('main3',frame[(frame.ds!='KU')&(frame.axis==a)]),('all4',frame[frame.axis==a])]:
  for m in metrics:
   for y in ['dF1_SM','dNLL_SM']:
    sp=float(spearmanr(df[m],df[y]).statistic)
    rn=df.groupby('ds')[[m,y]].rank(); within=float(spearmanr(rn[m],rn[y]).statistic)
    loo={d:float(spearmanr(df.loc[df.ds!=d,m],df.loc[df.ds!=d,y]).statistic) for d in sorted(df.ds.unique())}
    res.append(dict(axis=a,scope=scope,metric=m,outcome=y,cells=len(df),pooled_rho=sp,within_library_rank_rho=within,leave_one_library_min=min(loo.values()),leave_one_library_max=max(loo.values())))
pd.DataFrame(res).to_csv(OUT/'descriptive_associations.csv',index=False)
# Use equal-library summaries for headline signs. Count matched-lane sign changes, not independent replications.
a6=frame[frame.axis==6]; a3=frame[frame.axis==3]
a6m=a6[a6.ds!='KU']; a3m=a3[a3.ds!='KU']; summary={}
for name,df in [('main3_axis6',a6m),('main3_axis3',a3m),('KU_axis6',a6[a6.ds=='KU'])]:
 summary[name]={'n_cells':len(df),'equal_library_means':df.groupby('ds')[cols].mean().mean().to_dict(),'S_minus_M_f1_positive':int((df.dF1_SM>0).sum()),'S_minus_M_nll_negative':int((df.dNLL_SM<0).sum()),'cases_alloc_fisher_gt_mass':int((df.fisher_alloc_mass_ratio>1).sum()),'cases_alloc_grad_conv_gt_mass':int((df.alloc_mass_ratio_conv>1).sum()),'cases_alloc_grad_head_gt_mass':int((df.alloc_mass_ratio_head>1).sum())}
# Separately replicate the original person-balanced estimand; never call lane means the headline F1.
pp=s.groupby(['ds','person','arm'])[['macroF1_pp','NLL_nats']].mean().unstack('arm'); person_rows=[]
for (ds,person),row in pp.iterrows():
 for a in (3,6):
  person_rows.append(dict(ds=ds,person=person,axis=a,dF1_SM=row[('macroF1_pp',f'S{a}')]-row[('macroF1_pp',f'M{a}')],dNLL_SM=row[('NLL_nats',f'S{a}')]-row[('NLL_nats',f'M{a}')]))
person=pd.DataFrame(person_rows);person.to_csv(OUT/'person_balanced_sm.csv',index=False);m6=person[(person.ds!='KU')&(person.axis==6)]; summary['main3_axis6']['person_balanced_F1']=float(m6.groupby('ds').dF1_SM.mean().mean());summary['main3_axis6']['person_balanced_NLL']=float(m6.groupby('ds').dNLL_SM.mean().mean());assert abs(summary['main3_axis6']['person_balanced_F1']+.7042)<.001
# Counterexample and post-hoc removal of single strongest adverse cell; no significance claims.
worst=a6m.dF1_SM.idxmin(); drop=[]
for k in ['alloc_mass_ratio_conv','alloc_mass_ratio_head','mass_base_ratio_conv','alloc_base_ratio_conv','mass_base_ratio_head','alloc_base_ratio_head']:
 drop.append(dict(metric=k,rho_full=float(spearmanr(a6m[k],a6m.dF1_SM).statistic),rho_without_worst=float(spearmanr(a6m.drop(worst)[k],a6m.drop(worst).dF1_SM).statistic)))
pd.DataFrame(drop).to_csv(OUT/'worst_cell_and_denominator_sensitivity.csv',index=False)
summary['worst_cell']=a6m.loc[worst,keys+['dF1_SM','dNLL_SM']].to_dict()
summary['source_sha256']={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(paths+gpaths+scorefiles)}
(OUT/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf8')
print(lib.to_string(index=False)); print(json.dumps({k:v for k,v in summary.items() if k!='source_sha256'},indent=2))
