"""Second wave. Do not borrow any continuous activity run from past source lists."""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from itertools import repeat
from pathlib import Path
from zipfile import ZipFile
import re
import sys

F=Path(__file__).resolve().parent
sys.path.insert(0,str(F.parent))
from intake import (CACHE, ROOT, PREV, np, pd, prepare, fetch, members, combinations, MAG, MFCC,
                    label_context, freeze_table, platform_map)

DEST=ROOT/'followup'


def previous():
    fields=['person','timestamp','bout']
    old=pd.concat([pd.read_csv(ROOT/'exclusions.csv')[fields],
                   pd.read_csv(ROOT/'fresh'/'candidates.csv')[fields]],ignore_index=True)
    assert len(old)==4691 and not old.duplicated(['person','timestamp']).any()
    return old


def choose(d,rng):
    fixed=[]
    for label in d.groupby('mapped').size().sort_values(kind='stable').index:
        group=d[d.mapped==label]
        n=0
        for bout in rng.permutation(group.bout.unique()):
            v=group.loc[group.bout==bout,'timestamp'].to_numpy()
            if len(fixed): v=v[np.abs(v[:,None]-fixed).min(axis=1)>=600]
            if len(v):
                fixed.append(int(rng.choice(v)))
                n+=1
                if n==5: break
    return d.set_index('timestamp').loc[sorted(fixed)].reset_index()


def select():
    old=previous()
    ref=pd.read_csv(PREV/'manifest.csv')
    ids=dict(zip(ref.label,ref.class_id))
    labels=combinations(CACHE); platforms=platform_map(CACHE)
    rng=np.random.default_rng(121217)
    with ZipFile(CACHE/'partition.zip') as z:
        folds={uid:int(re.search(r'fold_(\d+)',n)[1]) for n in z.namelist()
               if '_test_' in n for uid in z.read(n).decode().split()}
    parts=[]; stats=[]
    with ZipFile(CACHE/'features.zip') as a, ZipFile(CACHE/'original_labels.zip') as b, ZipFile(CACHE/'locations.zip') as c:
        sig,lab,gps=map(members,(a,b,c))
        for p,uid in enumerate(sorted(sig),1):
            if uid not in gps: continue
            s=pd.read_csv(a.open(sig[uid]),compression='gzip',usecols=['timestamp',MAG,MFCC])
            r=pd.read_csv(b.open(lab[uid]),compression='gzip')
            r.columns=r.columns.str.removeprefix('original_label:')
            t=label_context(r,labels)[['timestamp','mapped','bout','multi_rule']]
            g=pd.read_csv(c.open(gps[uid]),compression='gzip',usecols=['timestamp','latitude'])
            pres=old[old.person==p]
            np.testing.assert_array_equal(t.set_index('timestamp').loc[pres.timestamp,'bout'],pres.bout)
            d=t.merge(s,validate='1:1').merge(g,validate='1:1').dropna().sort_values('timestamp')
            fresh=d[~d.bout.isin(pres.bout)].copy()
            times=fresh.timestamp.to_numpy()
            blocked=np.sort(pres.timestamp.to_numpy())
            keep=np.searchsorted(blocked,times-600,side='right')==np.searchsorted(blocked,times+600)
            valid=fresh[keep]
            z=choose(valid,rng)
            stats.append([p,len(d),len(fresh),len(valid),valid.bout.nunique(),len(z)])
            if len(z):
                parts.append(z.assign(person=p,uid=uid,fold=folds[uid],platform=platforms[uid]))
    d=pd.concat(parts,ignore_index=True).rename(columns={'mapped':'label'})
    d['class_id']=d.label.map(ids)
    d['record']=np.arange(len(d))
    assert not d.class_id.isna().any()
    assert not d.duplicated(['person','bout']).any() and not len(d.merge(old,on=['person','bout']))
    assert d.groupby('person').timestamp.diff().min()>=600 and d.groupby(['person','label']).size().max()<=5
    for p,q in d.groupby('person'):
        assert np.abs(q.timestamp.to_numpy()[:,None]-old.loc[old.person==p,'timestamp'].to_numpy()).min()>=600
    DEST.mkdir(exist_ok=True)
    freeze_table(DEST/'candidates.csv',d)
    flow=pd.DataFrame(stats,columns='person eligible other_bout time_guard bouts chosen'.split())
    freeze_table(F/'flow.csv',flow)
    print(flow.drop(columns='person').sum())
    print('N',len(d),d.person.nunique(),d.label.nunique())
    print(pd.crosstab(d.label,d.fold).to_string())


def extract(n):
    d=pd.read_csv(DEST/'candidates.csv')
    with ProcessPoolExecutor(max_workers=n,initializer=prepare.initialize,initargs=(CACHE,)) as pool:
        out=list(pool.map(prepare.process,repeat(CACHE),d.to_dict('records'),repeat(DEST),chunksize=3))
    d['qc']=[v[0] for v in out]
    assert not (d.qc=='join').any()
    freeze_table(DEST/'qc.csv',pd.concat([d,pd.DataFrame([v[1] for v in out])],axis=1))
    freeze_table(F/'qc.csv',d.groupby(['platform','qc']).size().rename('records').reset_index())
    good=d.query("qc=='ok'").copy().reset_index(drop=True)
    freeze_table(F/'test.csv',good[['record','person','fold','label','class_id','platform','multi_rule']])
    a,g,_=[np.asarray(v,np.float32) for v in zip(*(out[i][2] for i in good.record))]
    assert np.isfinite(a).all() and np.isfinite(g).all()
    np.savez_compressed(DEST/'features.npz',acc=a,natural=g,record=good.record.to_numpy(),
                        latitude=good.latitude.to_numpy(np.float32))
    comparisons=[]
    for desc,path in [('dev',PREV/'dev.npz'),('expanded_part',ROOT/'archive'/'features.npz'),
                      ('wave1',ROOT/'fresh'/'features.npz'),('oldtest',PREV/'locked.npz'),
                      ('transfer',PREV/'transfer'/'natural.npz')]:
        with np.load(path) as v:
            for field,wave,earlier in [('motion',a[:,1],v['acc'][:,1]),('audio',g,v['natural'])]:
                z=np.concatenate([earlier,wave]).reshape(-1,wave.shape[-1])
                idx=np.unique(z,axis=0,return_inverse=True)[1].ravel()
                cut=len(earlier)*3
                comparisons.append([desc,field,len(wave)*3,cut,int(np.isin(idx[cut:],idx[:cut]).sum())])
    freeze_table(F/'checked.csv',pd.DataFrame(comparisons,columns='source field new_windows previous_windows identical'.split()))
    print('QC',d.qc.value_counts().to_dict(),'N',len(good),good.person.nunique(),good.label.nunique())
    print(pd.crosstab(good.label,good.fold).to_string())
    print(comparisons)


if __name__=='__main__':
    a=ArgumentParser()
    a.add_argument('step',choices=['select','fetch','extract'])
    a.add_argument('--jobs',type=int,default=5)
    args=a.parse_args()
    if args.step=='select': select()
    elif args.step=='fetch': fetch(CACHE,args.jobs,DEST)
    else: extract(args.jobs)
