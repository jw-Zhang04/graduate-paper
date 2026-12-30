"""Diagnostic only: Qhalf versus convex average of paired M6 and S6 logits.
Requires all 18 matched cells by default; --partial explicitly marks incomplete coverage.
Uses source-validation participants, no temperature fit or selection.
"""
import argparse, hashlib, io, json, pathlib, zipfile, csv
import numpy as np

def logsoftmax(z):
 m=z.max(1,keepdims=True); return z-m-np.log(np.exp(z-m).sum(1,keepdims=True))
def f1(y,p,k):
 c=np.bincount(k*y+p,minlength=k*k).reshape(k,k); assert (c.sum(1)>0).all(); return 200*np.mean(np.diag(c)/(c.sum(0)+c.sum(1)))
def readcell(buf,design):
 z=np.load(io.BytesIO(buf),allow_pickle=False); y=z['y']; pp=z['person']; ids=z['original_window_id']; assert len(set(ids))==len(ids)
 assert design['same_true_class_exact'] and design['max_residual_half_error']<1e-7 and design['outer_h0_opened']==False
 m,s,q=[z[a].astype('float64') for a in ('M6','S6','Qhalf')]; mid=(m+s)/2; k=m.shape[1]
 assert all(a.shape==(len(y),k) and np.isfinite(a).all() for a in (m,s,q,mid))
 l={a:logsoftmax(v) for a,v in [('M6',m),('S6',s),('Qhalf',q),('Zmid',mid)]}; n={a:-v[np.arange(len(y)),y] for a,v in l.items()}; pred={a:v.argmax(1) for a,v in l.items()}
 bh=np.log(np.exp((l['M6']+l['S6'])/2).sum(1)); mix=n['Zmid']-(n['M6']+n['S6'])/2
 np.testing.assert_allclose(mix,bh,atol=1e-12,rtol=0); assert mix.max()<1e-12
 out=[]
 for p in np.unique(pp):
  i=pp==p; f={a:f1(y[i],v[i],k) for a,v in pred.items()}; change=n['Qhalf'][i]-n['Zmid'][i]
  out.append(dict(ds=design['ds'],lane=design['lane'],seed=design['seed'],person=int(p),windows=int(i.sum()),Qhalf_F1=f['Qhalf'],Zmid_F1=f['Zmid'],M6_F1=f['M6'],S6_F1=f['S6'],Qhalf_minus_Zmid_F1=f['Qhalf']-f['Zmid'],Qhalf_minus_Zmid_NLL=float(change.mean()),Zmid_inevitable_mix_NLL=float(mix[i].mean()),argmax_disagreement_pp=float(100*(pred['Qhalf'][i]!=pred['Zmid'][i]).mean()),Qhalf_correction_pp=float(100*((pred['Qhalf'][i]==y[i])&(pred['Zmid'][i]!=y[i])).mean()),Qhalf_damage_pp=float(100*((pred['Qhalf'][i]!=y[i])&(pred['Zmid'][i]==y[i])).mean())))
 return out

def main():
 ap=argparse.ArgumentParser(); ap.add_argument('source',type=pathlib.Path); ap.add_argument('out',type=pathlib.Path); ap.add_argument('--partial',action='store_true'); args=ap.parse_args(); rows=[]; cells=set()
 if args.source.is_file():
  z=zipfile.ZipFile(args.source); files=[x for x in z.namelist() if x.endswith('/COMPLETE.json')]; read=z.read
 else:
  files=[str(x.relative_to(args.source)) for x in args.source.glob('endpoints/*/COMPLETE.json')]; read=lambda p:(args.source/p).read_bytes()
 for f in sorted(files):
  base=f.rsplit('/',1)[0]; h=json.loads(read(f)); d=json.loads(read(base+'/design.json')); buf=read(base+'/validation_logits.npz'); assert h['models']==4 and h['updates']==4800 and hashlib.sha256(buf).hexdigest()==h['logits_sha256']; c=(d['ds'],d['lane'],d['seed']); assert c not in cells; cells.add(c); rows+=readcell(buf,d)
 expected={(d,l,s) for d in ('AICOS','MOT','WISDM') for l in ('T12_V3','T13_V2','T23_V1') for s in (25101,25102)}
 assert cells<=expected and (cells==expected or args.partial); assert rows
 args.out.mkdir(parents=True,exist_ok=False)
 with (args.out/'person_seed.csv').open('w') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
 key=['Qhalf_minus_Zmid_F1','Qhalf_minus_Zmid_NLL','Zmid_inevitable_mix_NLL','argmax_disagreement_pp','Qhalf_correction_pp','Qhalf_damage_pp']; grouped={}
 for r in rows: grouped.setdefault((r['ds'],r['person']),[]).append([r[k] for k in key]);
 byds={}
 for (d,p),rr in grouped.items(): byds.setdefault(d,[]).append(np.mean(rr,axis=0))
 rng=np.random.default_rng(20261230); boot=np.mean([np.array(rr)[rng.integers(len(rr),size=(10000,len(rr)))].mean(axis=1) for rr in byds.values()],axis=0); means=np.mean([np.mean(rr,axis=0) for rr in byds.values()],axis=0)
 summary={'completed_cells':len(cells),'expected_cells':len(expected),'complete':cells==expected,'missing_cells':sorted(expected-cells),'persons':{d:len(rr) for d,rr in byds.items()},'equal_library':{k:dict(mean=float(means[j]),lo=float(np.quantile(boot[:,j],.025)),hi=float(np.quantile(boot[:,j],.975))) for j,k in enumerate(key)}, 'by_dataset':{d:dict(zip(key,np.mean(rr,axis=0).tolist())) for d,rr in byds.items()},'interpretation':'Zmid NLL Jensen/Bhattacharyya advantage is mathematically unavoidable, not evidence of knowledge; Qhalf−Zmid residual is only nonlinearity of paired training trajectory, not gyro-specific causal evidence. Bootstrap conditional on fitted models.'}
 (args.out/'summary.json').write_text(json.dumps(summary,indent=2)); print(json.dumps({k:summary[k] for k in ('completed_cells','expected_cells','complete','persons')},indent=2))
if __name__=='__main__':main()
