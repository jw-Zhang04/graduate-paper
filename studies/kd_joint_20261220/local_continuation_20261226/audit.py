"""Independent development-only audit. python -B audit.py; python -B audit.py --original
Reads existing predictions, never trains or opens an external/test dataset."""
from pathlib import Path
import argparse, importlib.util, json, hashlib, platform, sys
import numpy as np, pandas as pd
from scipy.special import softmax

HERE=Path(__file__).resolve().parent
K=HERE.parent
SRC=K/'journal_20261226/matched_cnn'
ROOT=K.parents[1]
CACHE=ROOT/'archives/HAR_20261226/matched_cnn'
SEEDS=(9101,9102,9103,9201,9202,9203)
N={'UCI':(17,5902),'MOT':(24,10709)}
ARMS=('s3','sd','s6')
OUT=HERE/'outputs'
def read_file(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
def safe_csv(frame,name):
    path=OUT/name
    if path.exists(): raise FileExistsError(f'Refusing to replace {path}; use a new --out directory')
    frame.to_csv(path,index=False,float_format='%.10g')
def getrows(ds):
    out={}; hashes={}
    for s in SEEDS:
        for h in range(4):
            paths={mode:CACHE/f'{ds}_{mode}'/f'test_{s}_{h}.npz' for mode in ('body','mimic','capacity')}
            arrays={}
            for mode,path in paths.items():
                hashes[str(path.relative_to(ROOT))]=read_file(path)
                with np.load(path,allow_pickle=False) as z: arrays[mode]={k:z[k] for k in z.files}
            main,mim,cap=[arrays[k] for k in ('body','mimic','capacity')]
            for name in ('row','person','y','Tcnn3','Tcnn6'):
                for b in (cap,main): np.testing.assert_array_equal(mim[name],b[name])
            T=np.array(mim['Tcnn6'],float)-mim['Tcnn3']
            assert np.abs(T.sum(1)).max()<1e-6 and np.isfinite(T).all()
            vals=[T]
            for arm in ARMS:
                z=cap if arm=='sd' else mim
                v=softmax(z[arm+'t6'].astype(float),axis=1)-softmax(z[arm+'t3'].astype(float),axis=1)
                assert np.isfinite(v).all() and np.abs(v.sum(1)).max()<1e-12
                vals.append(v)
            for uid in np.unique(mim['person']):
                take=mim['person']==uid
                row=mim['row'][take]; y=mim['y'][take]; assert len(set(row))==len(row) and set(y)==set(range(6))
                rec=out.setdefault(int(uid),dict(fold=h,row=row,y=y,byseed={}))
                assert rec['fold']==h and s not in rec['byseed']
                np.testing.assert_array_equal(row,rec['row']); np.testing.assert_array_equal(y,rec['y'])
                rec['byseed'][s]=np.stack([v[take] for v in vals])
    assert (len(out),sum(len(b['y']) for b in out.values()))==N[ds]
    assert len(np.unique(np.concatenate([v['row'] for v in out.values()])))==N[ds][1]
    for rec in out.values():
        assert set(rec['byseed'])==set(SEEDS)
        rec['v']=np.stack([rec['byseed'][s] for s in SEEDS])
        rec['means']=np.stack([rec['v'][:,:,rec['y']==c].mean(2) for c in range(6)],axis=2)
    return out,hashes
def moments(v,w,kind):
    # seed x source(T,D3,Ddiff,D6) x window-or-class x prob component
    n=len(v)
    same=np.einsum('sanc,sbnc,n->ab',v,v,w,optimize=True)/n
    if kind=='diag': return same
    summed=v.sum(axis=0)
    return (np.einsum('anc,bnc,n->ab',summed,summed,w,optimize=True)-n*same)/(n*(n-1))
def atoms(people,ds):
    rows=[]
    for weighting in ('window','class'):
        def mass(rec):
            y=rec['y']
            return np.bincount(y,minlength=6)/len(y) if weighting=='window' else np.ones(6)/6
        classw=sum(mass(rec) for rec in people.values())
        global_m=sum(rec['means']*mass(rec)[None,None,:,None] for rec in people.values())/classw[None,None,:,None]
        for uid,rec in people.items():
            v,m,y=rec['v'],rec['means'],rec['y']
            weights=mass(rec)
            rw=weights[y]/np.bincount(y)[y]
            for repeat in ('diag','cross'):
                def calc(x,w):return moments(x,w,repeat)
                spaces={'all':calc(v,rw),'group':calc(m,weights),'within':calc(v-m[:,:,y],rw),
                        'class_shared':calc(global_m,weights),'person_class_offset':calc(m-global_m,weights)}
                np.testing.assert_allclose(spaces['all'],spaces['group']+spaces['within'],atol=1e-12)
                for space,Q in spaces.items():
                    assert np.isfinite(Q).all() and np.max(abs(Q-Q.T))<1e-10
                    row=dict(dataset=ds,weighting=weighting,pairing=repeat,component=space,person=uid,fold=rec['fold'],tt=Q[0,0])
                    for j,a in enumerate(ARMS,1):
                        row['td_'+a]=Q[0,j]; row['dd_'+a]=Q[j,j]
                    rows.append(row)
    return pd.DataFrame(rows)
def summarize_geometry(p):
    rows=[]
    for (ds,w,rep),g in p.groupby(['dataset','weighting','pairing']):
        fields=['tt']+['td_'+a for a in ARMS]+['dd_'+a for a in ARMS]
        qs={k:t.sort_values('person')[fields].to_numpy() for k,t in g.groupby('component')}
        n=len(qs['all']); inds=np.random.default_rng(20261226).integers(n,size=(10000,n))
        np.testing.assert_allclose(qs['class_shared'].mean(0)+qs['person_class_offset'].mean(0),qs['group'].mean(0),atol=1e-12)
        ba=qs['all'][inds].mean(1)
        for component,q in qs.items():
            b=q[inds].mean(1); point=q.mean(0)
            def div(a,b):return np.divide(a,b,out=np.full_like(np.asarray(a,dtype=float),np.nan),where=b>1e-12)
            def add(key,res,boot):
                finite=boot[np.isfinite(boot)]
                if len(finite)<.99*len(boot): lo=hi=np.nan
                else: lo,hi=np.quantile(finite,[.025,.975])
                rows.append(dict(dataset=ds,weighting=w,pairing=rep,component=component,metric=key,value=res,lo=lo,hi=hi,people=n,valid_boot=len(finite)))
            add('teacher_energy',point[0],b[:,0])
            add('share_all',div(point[0],qs['all'].mean(0)[0]),div(b[:,0],ba[:,0]))
            improvements,boots={},{}
            for j,a in enumerate(ARMS,1):
                num=2*point[j]-point[j+3]; bn=2*b[:,j]-b[:,j+3]
                improvements[a]=num; boots[a]=bn
                add('gain_'+a,div(num,point[0]),div(bn,b[:,0]))
                add('alignment_slope_'+a,div(point[j],point[0]),div(b[:,j],b[:,0]))
            for a1,a0 in [('s6','sd'),('s6','s3'),('sd','s3')]:
                add('gain_'+a1+'_minus_'+a0,div(improvements[a1]-improvements[a0],point[0]),div(boots[a1]-boots[a0],b[:,0]))
    return pd.DataFrame(rows)
def original():
    spec=importlib.util.spec_from_file_location('orig_assess',SRC/'assess.py'); orig=importlib.util.module_from_spec(spec);spec.loader.exec_module(orig)
    panels=[]; mask=[]
    for ds in ('UCI','MOT'):
        complete={}
        for view in ('body','total'):
            folder=CACHE/f'{ds}_{view}'
            present=[(s,h) for s in SEEDS for h in range(4) if (folder/f'test_{s}_{h}.npz').is_file()]
            mask.append(dict(dataset=ds,view=view,n=len(present),expected=24))
            if len(present)==24:
                labels,t=orig.collect(ds,view); complete[view]=labels; panels.append(t)
        if len(complete)==2:
            for u in complete['body']: np.testing.assert_array_equal(complete['body'][u],complete['total'][u])
    tables=orig.summarize(*(pd.concat(z,ignore_index=True) for z in zip(*panels)))
    access,margins,acts=[pd.concat(z,ignore_index=True) for z in zip(*(orig.mimic(ds) for ds in ('UCI','MOT')))]
    tables.update(access_people=access,access=orig.access_results(access),access_actions=acts,
                  access_effects=orig.estimate(access.assign(view='body'),access=True),
                  margins=margins.groupby(['dataset','arm'])[['target_margin','above_ls']].mean().reset_index(),
                  available=pd.DataFrame(mask))
    for n,t in tables.items():safe_csv(t,'matched_'+n+'.csv')
    print(pd.DataFrame(mask).to_string(index=False))
    print(tables['access_effects'].query("contrast in ['target_s3','target_sd','target_s6','matched_interaction','s3t6_vs_ls']").round(4).to_string(index=False))
def main():
    global OUT
    p=argparse.ArgumentParser();p.add_argument('--original',action='store_true');p.add_argument('--out',type=Path,default=OUT)
    args=p.parse_args();OUT=args.out.resolve();OUT.mkdir(parents=True,exist_ok=True)
    if args.original:return original()
    allp=[];manifest={}
    for ds in ('UCI','MOT'):
        people,hashes=getrows(ds);manifest.update(hashes);allp.append(atoms(people,ds))
    panel=pd.concat(allp,ignore_index=True);summary=summarize_geometry(panel)
    safe_csv(panel,'geometry_people.csv');safe_csv(summary,'geometry_summary.csv')
    safe_csv(pd.DataFrame(sorted(manifest.items()),columns=['relative_path','sha256']),'prediction_manifest.csv')
    print(summary.query("pairing=='cross' and weighting=='window' and component=='within' and metric in ['share_all','gain_s3','gain_sd','gain_s6','gain_s6_minus_sd']").round(4).to_string(index=False))
if __name__=='__main__':main()