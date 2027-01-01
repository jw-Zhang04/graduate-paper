"""Peak-centred proxy on MotionSense. No force, heel-strike or anatomical labels."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from scipy.ndimage import convolve1d
from thigh import D, OUT, G, ACT, load
from residual_probe import natural
from residual_model import summarize

STORE = OUT/'impact'
SPAN = 8


def centre(r):
    s = convolve1d(r,[.25,.5,.25],axis=1)
    local = (s>np.roll(s,1,axis=1)) & (s>np.roll(s,-1,axis=1))
    local[:,:10]=local[:,-10:]=False
    assert local.any(1).all()
    c = np.argmax(np.where(local,s,-np.inf),axis=1)
    return c


def profile(r,c,n):
    win = r[np.arange(len(r))[:,None],c[:,None]+np.arange(-n,n+1)]
    z = win-win.mean(1,keepdims=True)
    return win,z/np.linalg.norm(z,axis=1,keepdims=True)


def similarity(t,z):
    # Cosine similarity to the mean shape of down in other people (equal people).
    s = np.empty((len(t),2))
    for h in range(4):
        train = t[(t.fold!=h)&(t.y==0)]
        test = t.fold.values==h
        assert set(train.person).isdisjoint(t.person[test])
        template = np.mean([z[part.index].mean(0) for _,part in train.groupby('person')],axis=0)
        template /= np.linalg.norm(template)
        s[test] = np.stack([z[test]@template,z[test,::-1]@template],axis=1)
    return s.T


def within(t,signals,margin):
    # Centre ranks within recording to avoid mixing trial and person effects.
    vals = pd.DataFrame(signals).assign(margin=margin)
    group = [t.person,t.y,t.trial]
    z = vals.groupby(group).rank(pct=True)
    z -= z.groupby(group).transform('mean')
    out=[]
    for (person,y),sub in t.groupby(['person','y']):
        local = z.loc[sub.index]
        corr = local.corr()['margin'].drop('margin').to_dict()
        out.append(dict(person=person,action=ACT[y],**corr))
    return out


def main():
    STORE.mkdir(parents=True,exist_ok=True)
    t,g,w,a = load()
    x = g-a/G
    nat = natural(t)
    tables=[];shapes=[];ranks=[];traces=[]
    for channel,r in [('norm',np.linalg.norm(x,axis=2)-1),('vertical',-(a*g).sum(2)/G)]:
        c = centre(r)
        np.testing.assert_array_equal(c,99-centre(r[:,::-1]))
        for n in (5,SPAN,10):
            raw,z = profile(r,c,n)
            # Difference of the two sides, after normalizing the local shape.
            asym = (z[:,n+1:]-z[:,:n][:,::-1]).mean(1)*np.sqrt(2*n+1)
            sim,rev = similarity(t,z)
            np.testing.assert_allclose([sim,rev],similarity(t,z[:,::-1]),atol=1e-12)
            amp = raw[:,n]
            values = dict(peak_g=amp,asym=asym,sim=sim,rev=rev,closer=rev-sim,
                         closer_pct=100.*(rev>sim))
            agg = t[['person','y']].assign(**values).groupby(['person','y']).mean().reset_index()
            agg['action']=agg.pop('y').map(dict(enumerate(ACT)))
            tables.append(agg.assign(channel=channel,span=n))
            if n!=SPAN:continue
            ranks.extend([dict(channel=channel,**row) for row in within(t,dict(sim=sim,peak_g=amp,asym=asym),nat.margin)])
            for (person,y),sub in t.groupby(['person','y']):
                ids = sub.index.to_numpy()
                i = ids[np.argsort(sim[ids])]
                lo,hi = i[:len(i)//3],i[-(len(i)//3):]
                def diff(v):return np.asarray(v)[hi].mean()-np.asarray(v)[lo].mean()
                traces.append(dict(person=person,channel=channel,action=ACT[y],hi_low_down=diff(nat.CE),
                    hi_low_margin=diff(nat.margin),hi_low_peak=diff(amp)))
                for lag,val in zip(np.arange(-n,n+1),z[ids].mean(0)):
                    shapes.append(dict(person=person,action=ACT[y],channel=channel,lag_ms=lag*20,shape=val))
            t.assign(anchor=c,**values).to_csv(STORE/(channel+'.csv'),index=False)
    summary=summarize(pd.concat(tables),['channel','span','action'],'impact_peak')
    summarize(pd.DataFrame(traces),['channel','action'],'impact_natural')
    summarize(pd.DataFrame(ranks),['channel','action'],'impact_ranks')
    pd.DataFrame(shapes).groupby(['channel','action','lag_ms']).mean(numeric_only=True)[['shape']].to_csv(D/'impact_shape.csv')
    print(summary[summary.span==SPAN].pivot(index=['channel','action'],columns='field',values='mean').round(3))


if __name__=='__main__':
    main()
