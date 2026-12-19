"""Recompute choices with person weights and route each outer fold only once."""
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from nested import HERE,F,SEEDS,METHODS,PEOPLE,plan,freeze,threadpool_limits
from paired import counts,draws,estimate

FINAL = np.arange(9901,9931)
K = 20


def verify(y, p):
    y = np.repeat(y,3)
    return np.array([[100*f1_score(y,v.ravel(),average='macro'),100*np.mean(v.ravel()==y)] for v in p])


def select(d,r,w):
    c = pd.read_csv(HERE/'choices.csv').set_index('outer')
    with np.load(HERE/'inner.npz') as z:
        for key,val in [('record',d.record), ('person',d.person), ('methods',METHODS), ('seeds',SEEDS)]:
            np.testing.assert_array_equal(z[key], val)
        p = z['pred']
    assert p.shape==(15,2,len(SEEDS),600,3)
    picked = []
    for a in PEOPLE:
        keep = r[f'o{a}_v0'].to_numpy()==0
        assert (p[a-1][:,:,~keep]==-1).all()
        msk = np.arange(1,16)!=a
        weight = w[:,msk]
        assert np.all(weight.sum(1)>0)
        metric = []
        for name,q in zip(METHODS,p[a-1]):
            q = q[:,keep]
            tp,den = counts(d[keep],q,K)[1:]
            sim = draws(tp,den,weight)
            ref = verify(d.class_id.to_numpy()[keep],q)
            np.testing.assert_allclose(sim[0],ref.mean(0))
            np.testing.assert_allclose(sim[0],[c.loc[a,name+'_f1'],c.loc[a,name+'_acc']])
            metric.append(sim[:,0])
        selection = (metric[1]>metric[0]).astype(int)
        assert c.loc[a,'selected']==METHODS[selection[0]]
        picked.append(selection)
    result = np.stack(picked,axis=1)
    return result


def evaluate(d,r,w,sel):
    with np.load(F/'outer.npz') as z:
        for key,val in [('record',d.record), ('fold',d.person-1), ('methods',METHODS), ('seeds',FINAL)]:
            np.testing.assert_array_equal(z[key],val)
        p=z['pred']
    assert p.shape==(2,len(FINAL),600,3) and not set(SEEDS)&set(FINAL)
    tp_den = [counts(d,q,K)[1:] for q in p]
    stats = {}
    rows,individual,per_seed = [],[],[]
    for name,dec in [('nested',sel),('raw',np.zeros_like(sel)),('center',np.ones_like(sel))]:
        sim = estimate(*(sum((w*(dec==m))@tp_den[m][j].reshape(15,-1) for m in range(2))
                        .reshape(len(w),len(FINAL),K) for j in range(2))).mean(axis=1)
        pred = np.full_like(p[0],-1)
        for a in PEOPLE:
            test=r[f'o{a}_v0'].to_numpy()==2
            mid=dec[0,a-1]
            pred[:,test]=p[mid][:,test]
            individual.append([name,a,METHODS[mid],*estimate(*(v[a-1] for v in tp_den[mid])).mean(0),
                               int((dec[1:,a-1]==0).sum())])
        assert pred.min()>=0
        ref=verify(d.class_id.to_numpy(),pred)
        np.testing.assert_allclose(sim[0],ref.mean(0))
        for s,v in zip(FINAL,ref): per_seed.append([name,s,*v])
        stats[name]=sim
    for a,b in [('nested','raw'),('nested','center'),('raw','center')]:
        stats[a+'-'+b] = stats[a]-stats[b]
    for name,sim in stats.items():
        for j,metric in enumerate(['macro_f1','accuracy']):
            v=sim[1:,j]
            rows.append([name,metric,sim[0,j],*np.quantile(v,[.025,.975]),
                         int((v>1e-10).sum()),int((v< -1e-10).sum()),int((abs(v)<=1e-10).sum())])
    result = pd.DataFrame(rows,columns='method metric score lo hi positive negative zero'.split())
    freeze('scores.csv',result)
    freeze('people.csv',pd.DataFrame(individual,columns='method person selected macro_f1 accuracy raw_draws'.split()))
    freeze('seeds.csv',pd.DataFrame(per_seed,columns='method seed macro_f1 accuracy'.split()))
    print('Inner and outer scores verified against sklearn')
    print(result.round(4).to_string(index=False))


if __name__ == '__main__':
    with threadpool_limits(1):
        d,r = plan()
        w = np.vstack([np.ones(15),np.random.default_rng(14460).multinomial(15,np.ones(15)/15,2000)])
        choices = select(d,r,w)
        evaluate(d,r,w,choices)
