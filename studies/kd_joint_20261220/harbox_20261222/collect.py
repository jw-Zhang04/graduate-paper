"""Verify the locked HARBox runs and reduce the local training files to replayable tables."""
import json
from itertools import combinations
import numpy as np
import pandas as pd
from scipy.special import logsumexp
from prepare import CACHE,OUT,CLASSES

FOLDS=range(4)
SEEDS=(9101,9102,9103,9201,9202,9203)
PANELS=('deep','tree')
POINTS=(150,300,450,600,900,1200)
K=len(CLASSES)
ARMS=['CE']+[p+a+w for p in PANELS for a in 'EP' for w in ('25','50')]
SHUFFLES=[f'R{i}' for i in range(23)]
PAIR_ARMS=['E','V','A',*SHUFFLES]


def validate(d):
    # Independently reconstruct each choice and check all 24 completion records first.
    inn=pd.read_csv(OUT/'inner.csv.gz')
    assert inn.person.map(d.groupby('person').fold.first()).eq(inn.v).all()
    assert (inn.h!=inn.v).all() and inn.groupby(['h','arm','step']).size().eq(69*3).all()
    selected=pd.read_csv(OUT/'selected.csv')
    assert len(selected)==36 and set(selected.arm)==set(ARMS)
    for row in selected.itertuples():
        tab=inn[(inn.h==row.h)&(inn.arm==row.arm)].groupby('step')[['F1','NLL']].mean()
        assert set(tab.index)==set(POINTS)
        assert min(tab.index,key=lambda n:(-tab.F1[n],tab.NLL[n],n))==row.step
    ledger=pd.read_csv(OUT/'teachers.csv',dtype={'held':str})
    assert set(ledger.held)=={''.join(map(str,x)) for n in (2,3) for x in combinations(FOLDS,n)}
    for record in ledger.itertuples():
        excluded=d.fold.isin(map(int,record.held))
        assert set(map(int,record.fit.split()))==set(d.person[~excluded])
        assert set(map(int,record.excluded.split()))==set(d.person[excluded])
        assert record.n==(~excluded).sum()
    logs=[]
    for h in FOLDS:
        for seed in SEEDS:
            path=CACHE/'outer'/f'fold{h}_{seed}'
            info=json.loads(path.with_suffix('.json').read_text())
            assert info['outer'] and (info['h'],info['seed'])==(h,seed)
            assert set(info['fit_people'])==set(d.person[d.fold!=h])
            assert info['test_windows']==(d.fold==h).sum() and info['min_count']>0
            assert info['view_error']<2e-5
            assert all(v<2e-7 for key,v in info.items() if '_proj_' in key or '_allocation' in key)
            for ext in ('.response.csv','.scales.csv','.opponents.csv','.input.npz','.pt','.npz'):
                assert path.with_suffix(ext).exists()
            if h==0 and seed==SEEDS[0]:
                for label in ('hard','soft25','mechanism_deep','mechanism_tree'):
                    assert info[label]['matches_eager']
            logs.append(info)
    (OUT/'checks.json').write_text(json.dumps(logs,indent=2)+'\n',encoding='utf8')


def score(t,z):
    y=t.y.to_numpy()
    pp,person=np.unique(t.person,return_inverse=True)
    assert z.shape==(len(t),K) and np.isfinite(z).all()
    a=z.argmax(1)
    cm=np.bincount(K*K*person+K*y+a,minlength=K*K*len(pp)).reshape(-1,K,K)
    n=cm.sum((1,2))
    assert cm.sum(2).min()>0
    hit=cm.diagonal(axis1=1,axis2=2)
    f=200*(hit/(cm.sum(1)+cm.sum(2))).mean(1)
    loss=logsumexp(z.astype(float),axis=1)-z[np.arange(len(y)),y]
    return pd.DataFrame(dict(person=pp,n=n,F1=f,NLL=np.bincount(person,weights=loss)/n,acc=100*hit.sum(1)/n))


def collect():
    d=pd.read_csv(OUT/'windows.csv.gz')
    validate(d)
    pieces={fn:[] for fn in ['scales','response','opponents']}
    decisions,rows={},[]
    for h in FOLDS:
        test,fit=d[d.fold==h],d[d.fold!=h]
        for seed in SEEDS:
            stem=f'fold{h}_{seed}'
            path=CACHE/'outer'/stem
            for fn,frames in pieces.items():
                frame=pd.read_csv(path.with_suffix('.'+fn+'.csv'))
                assert (frame.h==h).all() and (frame.seed==seed).all() and set(frame.panel)==set(PANELS)
                frames.append(frame)
            opp=pieces['opponents'][-1].set_index('panel')
            with np.load(path.with_suffix('.npz')) as file:
                expected={f'{arm}_{n}' for arm in ARMS for n in POINTS}
                expected.update('fit_'+f'{arm}_{n}' for arm in ARMS for n in (300,600,1200))
                for p in PANELS:
                    expected.update(f'{p}{a}_600' for a in ['V','A',*SHUFFLES])
                    if opp.loc[p,'moved']>0:
                        expected.add(f'{p}X_600')
                assert expected==set(file.files)
                for k in file.files:
                    z=file[k]
                    training=k.startswith('fit_')
                    arm,n=k.removeprefix('fit_').split('_')
                    if not training:
                        decisions[stem+'_'+k]=z.argmax(1).astype(np.uint8)
                    rows.append(score(fit if training else test,z).assign(
                        h=h,seed=seed,arm=arm,step=int(n),split='fit' if training else 'test'))
        print('collected',h,flush=True)
    results=pd.concat(rows,ignore_index=True)
    assert not results.duplicated(['split','h','seed','arm','step','person']).any()
    results.to_csv(OUT/'scores.csv.gz',index=False)
    np.savez_compressed(OUT/'decisions.npz',**decisions)
    for name,frames in pieces.items():
        data=pd.concat(frames,ignore_index=True)
        if name=='response':
            assert not data.duplicated(['panel','h','seed','arm']).any()
            assert data.groupby(['panel','h','seed']).arm.agg(lambda x:set(PAIR_ARMS)<=set(x)).all()
        data.to_csv(OUT/(name+'.csv'),index=False)
    print('score rows',len(results),'decision arrays',len(decisions))


if __name__=='__main__':
    collect()
