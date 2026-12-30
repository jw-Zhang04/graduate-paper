"""Exploratory after main tables: error vs matched correct at similar winning margin.
No new labels, fits, model selection. Fixed thresholds before computing this diagnostic.
"""
from certificate import *
x=pd.read_csv(here/'certificates.csv.gz');out=[]
# Same library/lane/arm/training seed/predicted class; nearest correct by |margin|; no same participant required.
# Reuse allowed; ensure a different physical person to avoid transductive same-person comparisons.
for key,g in x.groupby(['ds','h','arm','seed','pred']):
 c=g[g.correct.eq(1)].sort_values('native')
 for i,e in g[g.correct.eq(0)].iterrows():
  r=c[c.person!=e.person];q=(r.margin-e.margin).abs()
  if not len(q) or q.min()>.05:continue
  m=r.loc[q.idxmin()];out.append(dict(ds=e.ds,person=e.person,arm=e.arm,seed=e.seed,native=e.native,correct_person=m.person,correct_native=m.native,err_minus_correct_k=e.k-m.k,abs_margin_delta=abs(e.margin-m.margin)))
f=pd.DataFrame(out);base=x[x.correct.eq(0)].groupby('ds').size();a=f.groupby('ds').size();u=f.groupby(['ds','person'])[['err_minus_correct_k','abs_margin_delta']].mean().groupby('ds').mean();u['error_rows']=base;u['matched_error_rows']=a;u['fraction']=a/base;u['people_matched']=f.groupby('ds').person.nunique();u.to_csv(here/'exploratory_margin_match.csv');print(u.to_string())
