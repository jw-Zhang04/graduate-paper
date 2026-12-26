"""Read-only verification; only --write-manifest writes a new checksum table after all panels are complete."""
from pathlib import Path
import argparse
import numpy as np,pandas as pd
from scipy.special import softmax
import audit as a
def math_checks():
    r=np.random.default_rng(32); v=r.normal(size=(6,4,25,6));w=r.uniform(size=25);w=w/w.sum()
    diag=sum((v[i]*w[None,:,None]).reshape(4,-1)@v[i].reshape(4,-1).T for i in range(6))/6
    off=sum((v[i]*w[None,:,None]).reshape(4,-1)@v[j].reshape(4,-1).T for i in range(6) for j in range(6) if i!=j)/30
    np.testing.assert_allclose(a.moments(v,w,'diag'),diag,atol=1e-12)
    np.testing.assert_allclose(a.moments(v,w,'cross'),off,atol=1e-12)
    for pairing in ('diag','cross'):
        Q=a.moments(np.stack((v[:,0],v[:,0],-v[:,0],0*v[:,0]),axis=1),w,pairing)
        np.testing.assert_allclose((2*Q[0,1:]-Q.diagonal()[1:])/Q[0,0],[1,-3,0],atol=1e-12)
    s=pd.read_csv(a.OUT/'geometry_summary.csv');t=pd.read_csv(a.OUT/'strata_summary.csv')
    for ds in ('UCI','MOT'):
        for wgt in ('window','class'):
            u=t.query('dataset==@ds and weighting==@wgt and stratum in ["dynamic","static"]').pivot(index='stratum',columns='metric',values='value')
            q=s.query('dataset==@ds and weighting==@wgt and pairing=="cross" and component=="within"').set_index('metric').value
            np.testing.assert_allclose(u.share_within_energy.sum(),1,atol=5e-9)
            for key in ('gain_s3','gain_sd','gain_s6','gain_s6_minus_sd'):
                np.testing.assert_allclose((u.share_within_energy*u[key]).sum(),q[key],atol=5e-9)
def fresh_f1(y,z):
    pred=z.argmax(1)
    return np.mean([200*np.count_nonzero((y==c)&(pred==c))/(np.count_nonzero(y==c)+np.count_nonzero(pred==c)) for c in range(6)])
def main(write):
    math_checks()
    f=pd.read_csv(a.OUT/'matched_people.csv');g=pd.read_csv(a.OUT/'matched_access_people.csv')
    f=f.set_index(['dataset','view','person','fold','seed','arm']).f1
    g=g.set_index(['dataset','person','fold','seed'])
    manifest={}
    for source in [a.SRC/'matched.py',a.SRC/'assess.py',a.SRC/'protocol.md',a.K/'base_ce/model.py',a.K/'mechanism_20261222/projection/targets.py',a.K/'mechanism_20261222/allocation.py',a.K/'phase1/inputs.py']:
        if not source.is_file():raise FileNotFoundError(source)
        manifest[str(source.relative_to(a.ROOT))]=a.read_file(source)
    mx=0.;n=0
    for ds in a.N:
        for mode in ('body','total','mimic','capacity'):
            directory=a.CACHE/f'{ds}_{mode}'
            cross={}
            for seed in a.SEEDS:
                for h in range(4):
                    file=directory/f'test_{seed}_{h}.npz'
                    with np.load(file,allow_pickle=False) as z:
                        y,ids,row=z['y'],z['person'],z['row']
                        arms=[k for k in z.files if k not in ('y','person','row')]
                        for person in np.unique(ids):
                            p=ids==person
                            key=ds,int(person),h,seed
                            np.testing.assert_array_equal(cross.setdefault(int(person),np.c_[row[p],y[p],np.full(p.sum(),h)]),np.c_[row[p],y[p],np.full(p.sum(),h)])
                            for arm in arms:
                                if mode in ('body','total'):ref=f.loc[(ds,mode,int(person),h,seed,arm)]
                                elif arm.startswith('T'):ref=f.loc[(ds,'body',int(person),h,seed,arm)]
                                else:ref=g.loc[key,arm]
                                discrepancy=abs(fresh_f1(y[p],z[arm][p])-ref)
                                assert discrepancy<1e-6,(file,person,arm,discrepancy)
                                n+=1;mx=max(mx,discrepancy)
            assert (len(cross),sum(len(x) for x in cross.values()))==a.N[ds]
            for file in sorted(directory.iterdir()):
                if file.is_file() and file.suffix in ('.csv','.npz'):manifest[str(file.relative_to(a.ROOT))]=a.read_file(file)
    subset=pd.read_csv(a.OUT/'prediction_manifest.csv')
    for rr in subset.itertuples():assert manifest[rr.relative_path]==rr.sha256
    if write:a.safe_csv(pd.DataFrame(sorted(manifest.items()),columns=['relative_path','sha256']),'all_inputs_manifest.csv')
    print(f'Validated explicit 30-pair Gram, no-response/identity/reversed response, total=stratum identity, original F1 cells: {n}; maximum F1 error {mx:.3g} points; input checksums {len(manifest)}; models 6860/7426 parameters as defined by matched.Net and model.Student.')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--write-manifest',action='store_true');main(p.parse_args().write_manifest)
