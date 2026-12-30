"""Independent check of frozen input IDs, all prediction pack receipts, and raw score calculus."""
from pathlib import Path
import zipfile,io,hashlib,json
import numpy as np,pandas as pd
from pair import D,S,L,sh
def main():
 p=pd.read_csv(D/'frozen_pairs/pair_ledger.csv.gz').reset_index(names='pairid')
 s=pd.read_csv(D/'results/pair_scores.csv.gz')
 t=s.merge(p[['pairid','i','j','a','b','y_i','y_j']],on='pairid',validate='many_to_one')
 assert len(s)==len(p)*14 and len(t)==len(s) and not s.duplicated(['pairid','seed','arm']).any()
 assert (s.groupby('pairid').size()==14).all()
 for ds in L:
  e=pd.read_csv(S/f'{ds}_eval_source_rows.csv.gz');z=zipfile.ZipFile(D.parent/('HAR07_full.zip' if ds in ('MOT','KU') else 'HAR17_full.zip'))
  dsq=p[p.ds==ds]
  np.testing.assert_array_equal(e.iloc[dsq.i].manifest_row,dsq.id_i);np.testing.assert_array_equal(e.iloc[dsq.j].manifest_row,dsq.id_j)
  for path in z.namelist():
   if '/endpoints/' not in path or not path.split('/')[-2].startswith(ds+'_') or not path.endswith('/all_source_validation_logits.npz'):continue
   lane,fold,ss=path.split('/')[-2].split('_')[1:];h=int(fold[-1]);seed=int(ss[1:]);v=e[e.fold==h]
   with np.load(io.BytesIO(z.read(path)),allow_pickle=False) as a:
    for k,l in [('person','person'),('y','y'),('native_eval_row','manifest_row'),('paired_row','paired_row')]:np.testing.assert_array_equal(a[k],v[l])
    for arm in ['P3','P6','M3','M6','S3','S6','LS10']:
     u=t[(t.ds==ds)&(t.seed==seed)&(t.arm==arm)&t.i.isin(v.index)]
     i=v.index.get_indexer(u.i);j=v.index.get_indexer(u.j);assert min(i.min(),j.min())>=0
     zz=a[arm].astype(float);w=zz[i];q=zz[j];ix=np.arange(len(i));m=w[ix,u.a]-w[ix,u.b];n=q[ix,u.a]-q[ix,u.b]
     np.testing.assert_allclose(u.margin_i,m,rtol=1e-9,atol=1e-10);np.testing.assert_allclose(u.margin_j,n,rtol=1e-9,atol=1e-10)
     for k,exp in [('rank',(m>n).astype(float)+.5*(m==n)),('split',(m>0)&(n<0)),('reverse',(m<0)&(n>0)),('both',(w.argmax(1)==u.y_i)&(q.argmax(1)==u.y_j))]:np.testing.assert_array_equal(u[k],exp)
  print(ds,'IDENTITY_AND_METRICS_RECALC_OK')
 # verify exact paired aggregation identity from absolute rows, not raw windows as iid.
 a=pd.read_csv(D/'results/absolute_person_seed.csv.gz');h=a.groupby(['ds','person','classpair','scope','arm']).split.mean().unstack()
 ref=((h.S6-h.M6)-(h.S3-h.M3)).sort_index()
 r=pd.read_csv(D/'results/person_classpair_contrasts.csv.gz').query("contrast=='axis_allocation_interaction'").set_index(['ds','person','classpair','scope']).split.sort_index()
 np.testing.assert_allclose(ref,r,rtol=0,atol=1e-10)
 print('VERIFIED_ROWS',len(t),'pairs',len(p))
 (D/'results/VERIFY.json').write_text(json.dumps(dict(pairs=len(p),pair_arm_seed_rows=len(t),all_row_identifiers_match=True,exact_rank_split_reverse_both_recalc=True,all_margin_recalc=True,interaction_aggregation_recalc=True,verified_pair_score_sha256=sh(D/'results/pair_scores.csv.gz')),indent=2))
if __name__=='__main__':main()
