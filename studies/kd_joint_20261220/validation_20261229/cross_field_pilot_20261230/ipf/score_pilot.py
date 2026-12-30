"""Independent scoring from raw held-source logits. Never scores a partial seed."""
from pathlib import Path
from itertools import product
import argparse, hashlib, json
import numpy as np
import pandas as pd
from scipy.special import logsumexp
from sklearn.metrics import f1_score
HERE=Path(__file__).resolve().parent;VAL=HERE.parent.parent
DATA=('AICOS','KU','MOT','WISDM'); PAIRS=(((1,2),3),((1,3),2),((2,3),1))
SEEDS=(24101,24102);NEW=('R63','R36','E33','E36');CTRL=('LS10','Prior3','Prior6','LowKD10')
LABEL={'AICOS':'walk run up down sit stand','MOT':'down up walk run stand sit','KU':'down up walk run stand sit','WISDM':'walk run stairs sit stand'}
NPEOPLE=dict(AICOS=16,KU=13,MOT=18,WISDM=36);NWINS=dict(AICOS=1807,KU=2698,MOT=8072,WISDM=16054)
ROOT='equal_libraries'; BM=12000
def h(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def sample(a,b,labels):
    za=a.astype('d');y=b.astype(int);p=za.argmax(1);n=len(y);k=len(labels)
    cm=np.bincount(y*k+p,minlength=k*k).reshape(k,k); den=cm.sum(1)+cm.sum(0)
    assert (cm.sum(1)>0).all()
    cf1=200*np.diag(cm)/den
    np.testing.assert_allclose(cf1.mean(),100*f1_score(y,p,average='macro',labels=np.arange(k)),rtol=0,atol=6e-13)
    ln=za-logsumexp(za,axis=1)[:,None];brier=((np.exp(ln)-np.eye(k)[y])**2).sum(1)
    w=labels.index('walk');st=[i for i,v in enumerate(labels) if v in ('up','down','stairs')]
    sit=labels.index('sit');stand=labels.index('stand')
    return dict(F1=float(cf1.mean()),NLL=-ln[np.arange(n),y].mean(),acc=100*(y==p).mean(),
      Brier=brier.mean(),class_balanced_Brier=np.mean([brier[y==i].mean() for i in range(k)]),
      walk_to_stairs=100*((y==w)&np.isin(p,st)).mean(),stairs_to_walk=100*(np.isin(y,st)&(p==w)).mean(),
      sit_stand_error=100*(((y==sit)&(p==stand))|((y==stand)&(p==sit))).mean()),cf1,p
def bootstrap(vs,tag):
    rng=np.random.default_rng(30122026+tag)
    means=np.stack([v[rng.integers(0,len(v),(BM,len(v)))].mean(1) for v in vs]).mean(0)
    return np.quantile(means,[.025,.975])
def score(seeds):
    cols=['F1','NLL','acc','Brier','class_balanced_Brier','walk_to_stairs','stairs_to_walk','sit_stand_error']
    out=HERE/('results_'+('_'.join(map(str,seeds))))
    required=[(d,p,v,s) for s,d,(p,v) in product(seeds,DATA,PAIRS)]
    manifest=[];todo=[]
    # Verify that each planned cell has a complete commit before opening any prediction.
    for ds,p,v,s in required:
        name=f'{ds}_T{p[0]}{p[1]}_V{v}_s{s}';
        lane=HERE/'corrections'/'MOT_native_layout' if ds=='MOT' else HERE
        file=lane/'shards'/(name+'.npz');rcpt=file.with_suffix('.json')
        if not rcpt.is_file() or not file.is_file():raise RuntimeError(f'Cannot score partial seed: {name}')
        rr=json.loads(rcpt.read_text('utf-8'))
        assert rr['file_sha256']==h(file) and rr['design_sha256']==h(lane/'designs'/(name+'.npz'))
        assert rr['runner_digest']==json.loads((lane/'frozen_implementation.json').read_text())['pilot_digest']
        if ds=='MOT' and rr['prior6_replay_absmax']>2e-5:raise RuntimeError('MOT native-layout correction not verified against historical anchor; no scoring')
        assert list(p)==rr['pair'] and rr['v']==v and rr['seed']==s and rr['ds']==ds
        assert not set(rr['train_people'])&set(rr['held_people'])
        assert set(rr['new_arms'])|set(rr['missing'])==set(NEW)
        todo.append((ds,p,v,s,file,rr))
        manifest.append(dict(ds=ds,v=v,seed=s,file=file.relative_to(HERE).as_posix(),runner_digest=rr['runner_digest'],n_arms=len(rr['new_arms']),missing=','.join(rr['missing']),
           prior6_replay_absmax=rr['prior6_replay_absmax'],prior6_replay_bitwise=rr['prior6_replay_bitwise'],
           reused_anchors=','.join(a for a,b in rr['controls_reused'].items() if b),sha256=rr['file_sha256']))
    per=[];classrec=[];flows=[]; mathdiag=[];seen={}; designid=[]
    for ds,p,v,s,file,rr in todo:
        L=LABEL[ds].split()
        mpath=file.parent.parent/'designs'/file.name
        with np.load(mpath,allow_pickle=False) as f:
            pi=f['pi'];A=f['R33'];B=f['R66'];M6=f['R36'];A6=f['R63'];u=(1-np.eye(len(pi)))/(len(pi)-1)
            tv=lambda x,y: .5*pi@abs(x-y).sum(1)
            designid.append(dict(ds=ds,held_fold=v,seed=s,recipient_TV=.5*abs(pi@A-pi@B).sum(),
                                 full_conditional_TV=tv(A,B),full_soft_target_TV=.1*(1-1/len(pi))*tv(A,B),
                                 association_residual_TV=.5*(tv(f['E33'],A6)+tv(f['E36'],B)) if 'E33' in f and 'E36' in f else np.nan,
                                 odds_only_noE_TV=.5*(tv(A,A6)+tv(M6,B)),max_pi_minus_window=abs(pi-np.array(rr['naive_window_pi'])).max()))
        for key,entry in rr['math'].items():
            mathdiag.append(dict(ds=ds,held_fold=v,seed=s,arm=key,**entry))
        with np.load(file,allow_pickle=False) as f:
            assert (f['ds'].item(),int(f['v']),int(f['seed']))==(ds,v,s)
            np.testing.assert_array_equal(f['pair'],p); idx=f['window_index'];who=f['person'];Y=f['y'];n=len(who)
            assert len(idx)==n and np.all(np.diff(idx)>0)
            arm=(*CTRL,*rr['new_arms'])
            Z={a:f[a] for a in arm};assert all(z.shape==(n,len(L)) and np.isfinite(z).all() for z in Z.values())
        seen.setdefault((ds,s),[]).extend(idx.tolist())
        for ident in np.unique(who):
            take=who==ident;y=Y[take];prds={}; key=dict(ds=ds,v=v,seed=s,person=ident,n=len(y))
            for a,z in Z.items():
                metrics,cf,pa=sample(z[take],y,L);prds[a]=pa;per.append(dict(**key,arm=a,**metrics))
                classrec+= [dict(**key,arm=a,activity=l,F1=x) for l,x in zip(L,cf)]
            for a in NEW:
                if a not in prds:continue
                for b in CTRL:
                    u=prds[a]==y;w=prds[b]==y
                    rec=100*(u&~w).mean();dmg=100*(~u&w).mean()
                    assert abs(rec-dmg-100*(u.mean()-w.mean()))<1e-12
                    flows.append(dict(**key,arm=a,base=b,repair=rec,damage=dmg,net_acc=rec-dmg))
    for (d,s),indices in seen.items():np.testing.assert_array_equal(np.sort(indices),np.arange(NWINS[d]))
    out.mkdir(exist_ok=True)
    pd.DataFrame(manifest).to_csv(out/'manifest.csv',index=False)
    c=pd.DataFrame(classrec);fr=pd.DataFrame(flows);z=pd.DataFrame(per)
    c.to_csv(out/'class_person_seed.csv.gz',index=False);fr.to_csv(out/'flows_person_seed.csv.gz',index=False);z.to_csv(out/'scores_person_seed.csv.gz',index=False)
    pd.DataFrame(mathdiag).to_csv(out/'design_checks.csv',index=False);pd.DataFrame(designid).to_csv(out/'design_distances.csv',index=False)
    overall=[];diff=[];fd=[];cl=[];dcomp=[];gates=[];stab=[]
    # For any arm-comparison report the complete library only; retain all observed (partial) person tables above.
    for a in (*CTRL,*NEW):
        good={}
        for ds in DATA:
            part=z[(z.ds==ds)&(z.arm==a)]
            complete=(len(part)==NPEOPLE[ds]*len(seeds) and part.groupby('person').seed.nunique().eq(len(seeds)).all() and part.groupby('seed').n.sum().eq(NWINS[ds]).all())
            row=dict(ds=ds,arm=a,complete=complete,observed_person_seeds=len(part),expected_person_seeds=NPEOPLE[ds]*len(seeds))
            if complete:
                pp=part.groupby('person')[cols].mean();good[ds]=pp
                row.update(pp.mean().to_dict())
                cc=c[(c.ds==ds)&(c.arm==a)].groupby(['person','activity']).F1.mean().groupby('activity').mean()
                cl.extend(dict(ds=ds,arm=a,activity=i,F1=vv) for i,vv in cc.items())
            overall.append(row)
        if len(good)==len(DATA):overall.append(dict(ds=ROOT,arm=a,complete=True,
            observed_person_seeds=sum(map(len,good.values()))*len(seeds),expected_person_seeds=83*len(seeds),
            **pd.DataFrame([pp.mean() for pp in good.values()]).mean().to_dict()))
        if a not in NEW:continue
        for b in CTRL:
            complete_deltas={};seedrows={}
            for ds,pp in good.items():
                ref=z[(z.ds==ds)&(z.arm==b)].groupby('person')[cols].mean()
                delta=pp-ref
                assert not delta.isna().any().any()
                ff=fr[(fr.ds==ds)&(fr.arm==a)&(fr.base==b)].groupby('person')[['repair','damage','net_acc']].mean().mean()
                complete_deltas[ds]=delta;fd.append(dict(ds=ds,arm=a,base=b,**ff))
                extras={}
                for j,m in enumerate(['F1','NLL']):
                    low,high=bootstrap([delta[m].to_numpy()],j);extras[m+'_lo']=low;extras[m+'_hi']=high
                diff.append(dict(ds=ds,arm=a,base=b,persons=len(delta),F1_npositive=int((delta.F1>0).sum()),**extras,**delta.mean().to_dict()))
                aa=z[(z.ds==ds)&(z.arm==a)].groupby('seed').F1.mean();bb=z[(z.ds==ds)&(z.arm==b)].groupby('seed').F1.mean()
                seedrows[ds]=aa-bb
                for se,f1 in seedrows[ds].items():stab.append(dict(ds=ds,arm=a,base=b,seed=se,F1=f1))
            if len(complete_deltas)!=len(DATA):continue
            q=pd.DataFrame([d.mean() for d in complete_deltas.values()])
            fbar=q.mean()
            extras={}
            for j,m in enumerate(['F1','NLL']):
                low,high=bootstrap([d[m].to_numpy() for d in complete_deltas.values()],j);extras[m+'_lo']=low;extras[m+'_hi']=high
            diff.append(dict(ds=ROOT,arm=a,base=b,persons=83,F1_npositive=sum((d.F1>0).sum() for d in complete_deltas.values()),**extras,**fbar.to_dict()))
            ff=pd.DataFrame([r for r in fd if r['arm']==a and r['base']==b and r['ds']!=ROOT])
            fd.append(dict(ds=ROOT,arm=a,base=b,**ff[['repair','damage','net_acc']].mean().to_dict()))
            for se,f1 in pd.DataFrame(seedrows).mean(1).items():stab.append(dict(ds=ROOT,arm=a,base=b,seed=se,F1=f1))
            if b=='Prior6':gates.append(dict(arm=a,mean_gain=fbar.F1,n_lib_nonnegative=int((q.F1>=0).sum()),worst_lib=q.F1.min(),passed=bool(fbar.F1>=.5 and (q.F1>=0).sum()>=3 and q.F1.min()>=-1)))
    sumtab=pd.DataFrame(overall);combo=pd.DataFrame(diff)
    for ds in (*DATA,ROOT):
        sub=sumtab[(sumtab.ds==ds)&(sumtab.complete==True)].set_index('arm')
        if not {'Prior3','Prior6',*NEW}<=set(sub.index):continue
        for m in cols:
            a=sub[m];res=.5*((a.R63-a.E33)+(a.Prior6-a.E36));shape=.5*((a.E33-a.Prior3)+(a.E36-a.R36));dest=.5*((a.R36-a.Prior3)+(a.Prior6-a.R63));total=a.Prior6-a.Prior3
            assert abs(res+shape+dest-total)<5e-13
            dcomp.append(dict(ds=ds,metric=m,association_residual=res,entropy_concentration=shape,recipient_margin=dest,total_prior6_minus_prior3=total))
    for name,tab in dict(levels=sumtab,deltas=combo,flows_summary=pd.DataFrame(fd),class_levels=pd.DataFrame(cl),decomposition=pd.DataFrame(dcomp),gates=pd.DataFrame(gates),stability=pd.DataFrame(stab)).items():
        tab.to_csv(out/(name+'.csv'),index=False,float_format='%.10g')
    return out
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--seeds',nargs='+',type=int,choices=SEEDS,default=list(SEEDS));args=p.parse_args()
    if len(set(args.seeds))!=len(args.seeds):raise ValueError('duplicate seed')
    print(score(args.seeds),flush=True)
