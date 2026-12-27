"""Historical contrasts sharing the same teacher difficulty. Does the common center matter?"""
import sys
import numpy as np
import pandas as pd
from score import K, HERE, LABELS, ACTIONS, read, weights

PROJ = K/'mechanism_20261222/projection'
sys.path.insert(0,str(PROJ))
import analyze as old

OUT=HERE/'review'
PAIRS=[('P','PI'),('G','I'),('P','G'),('PI','I'),('P2','C'),('P2','Fold')]


def ranks(y,z,names):
    # For five-action coverage take the best-ranked native label for each action.
    remap=np.array([ACTIONS.index(a if a in ACTIONS else 'stairs') for a in names])
    r=1+(z>z[np.arange(len(y)),y,None]).sum(1)
    assert np.array_equal(r==1,z.argmax(1)==y)
    a=remap[y]
    coarse=np.stack([z[:,remap==i].max(1) for i in range(5)],axis=1)
    rc=1+(coarse>coarse[np.arange(len(y)),a,None]).sum(1)
    act=[100*(r[a==i]<=2).mean() for i in range(5)]
    return [100*(r==1).mean(),100*(r<=2).mean(),100*(rc<=2).mean(),r.mean(),*act]


def historical(panel):
    ds={'strong':'MOT','deep':'WISDM'}.get(panel,panel)
    if ds=='AICOS':
        ev=pd.read_csv(K/'independent_20261222/results/evaluation.csv')
        bank=old.read_logits(PROJ.parent/'correction/AICOS.npz',['P'],ev)
    else:
        ev=old.ref.windows(ds)
        bank=old.ref.predictions(ev,panel)
    arms={a for pair in PAIRS for a in pair}
    bank.update(old.read_logits(PROJ/(panel+'.npz'),arms-set(bank),ev))
    for p,ii in ev.groupby('person').indices.items():
        y=ev.y.values[ii]
        for arm in arms:
            for s,z in zip(old.SEEDS,bank[arm][:,ii,:]):
                nll=(np.logaddexp.reduce(z.astype(float),axis=1)-z[np.arange(len(y)),y]).mean()
                yield (panel,p,s,arm,nll,*ranks(y,z,LABELS[ds].split()))


def contrast(data,title,pairs):
    per=data.set_index(['ds','person','h','seed','arm'])
    for l,r in pairs:
        delta=per.xs(l,level='arm')-per.xs(r,level='arm')
        mean=delta.groupby('ds').mean()
        draws=[]
        for ds,d in delta.groupby('ds'):
            counts=d.reset_index().groupby('h').person.nunique().to_numpy()
            w=weights({'strong':'MOT','deep':'WISDM'}.get(ds,ds),counts)
            draws.append(w@d.groupby(['h','seed']).mean().values)
        lo,hi=np.quantile(np.mean(draws,axis=0),[.025,.975],axis=0)
        for j,c in enumerate(delta):
            yield dict(panel=title,pair=l+'-'+r,metric=c,delta=mean[c].mean(),lo=lo[j],hi=hi[j],
                       positive_folds=(delta[c].groupby(['ds','h']).mean()>1e-9).sum(),**mean[c].to_dict())


if __name__=='__main__':
    keys=['ds','person','seed','arm']
    metrics=['acc','top2','five_top2','rank',*ACTIONS]
    panel=pd.read_csv(PROJ/'people.csv.gz').rename(columns={'panel':'ds'})
    data=pd.DataFrame([v for ds in (*LABELS,'deep','strong') for v in historical(ds)],columns=keys+['loss',*metrics])
    hist=data.merge(panel[keys+['h','F1','NLL','accuracy']],on=keys,validate='1:1')
    assert len(hist)==len(data)
    np.testing.assert_allclose(hist.pop('loss'),hist.NLL,atol=1e-7,rtol=0)
    np.testing.assert_allclose(hist.pop('accuracy'),hist.acc,atol=1e-7,rtol=0)
    output=[]
    for title,mask in [('original_tree',hist.ds.isin(LABELS)),('original_deep',~hist.ds.isin(LABELS))]:
        output.extend(contrast(hist[mask],title,PAIRS))
    common=[]
    for ds,names in LABELS.items():
        for held,s,bank in read('common',ds):
            for p,ii in held.groupby('person').indices.items():
                for arm in ['Mass','Fold','P2','Signal','Residual','KD25']:
                    common.append((ds,p,s,arm,held.h.iat[0],*ranks(held.y.values[ii],bank[arm][ii],names.split())))
    gpu=pd.DataFrame(common,columns=keys+['h',*metrics])
    scores=pd.read_csv(HERE/'scores/common_people.csv.gz')
    gpu.groupby(['ds','arm'])[metrics].mean().to_csv(OUT/'common_ranks.csv')
    ref=scores.set_index(keys+['h']).acc
    np.testing.assert_allclose(gpu.acc,ref.loc[gpu.set_index(keys+['h']).index],atol=1e-7,rtol=0)
    gpu=gpu.merge(scores[keys+['h','F1','NLL']],on=keys+['h'],validate='1:1')
    assert len(gpu)==len(common)
    output.extend(contrast(gpu,'matched_gpu',[('Fold','Mass'),('P2','Fold'),('P2','Mass'),
                                                ('Residual','Mass'),('Signal','Mass'),('Mass','KD25')]))
    result=pd.DataFrame(output)
    OUT.mkdir(exist_ok=True)
    result.to_csv(OUT/'centers.csv',index=False,float_format='%.11g')
    print(result.query("metric=='top2'").round(3).to_string(index=False))
