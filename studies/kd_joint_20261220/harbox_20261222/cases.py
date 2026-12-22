"""Two descriptive checks after seeing HARBox results. No exclusions or re-selection."""
import numpy as np
import pandas as pd
from scipy.special import log_softmax
from prepare import OUT,CACHE,CLASSES
from collect import SEEDS

walk,typing=CLASSES.index('Walk'),CLASSES.index('typing')
d=pd.read_csv(OUT/'windows.csv.gz')
acc=np.load(CACHE/'six.npy')[:,:,:3].astype(float)
d['relative_motion']=np.sqrt(acc.var(1).sum(1)/(acc**2).mean(1).sum(1))
pick=pd.read_csv(OUT/'selected.csv').set_index(['h','arm']).step
rows=[]
for h,t in d.groupby('fold'):
    y=t.y.to_numpy()
    for s in SEEDS:
        with np.load(CACHE/'outer'/f'fold{h}_{s}.npz') as f:
            ce,kd=[log_softmax(f[f'{a}_{pick.loc[h,a]}'].astype(float),1) for a in ('CE','deepE25')]
            before,after=[f['tree'+k+'50_600'].argmax(1) for k in ('P','E')]
        for u,i in t.groupby('person').indices.items():
            ok=ce[i].argmax(1)==y[i]
            new=kd[i].argmax(1)==y[i]
            penalties=ce[i,y[i]]-kd[i,y[i]]
            terms={name:penalties[m].sum()/len(i) for name,m in (
                ('both_right',ok&new),('both_wrong',~ok&~new),('fixed',~ok&new),('harmed',ok&~new))}
            assert abs(sum(terms.values())-penalties.mean())<1e-10
            wrong=i[~ok&~new]
            j=i[y[i]==walk]
            a,b=after[j],before[j]
            loss=(b==walk)&(a==typing)
            gain=(b==typing)&(a==walk)
            other=(a!=walk)&(b!=walk)
            rows.append(dict(h=h,seed=s,person=u,n=len(i),delta_nll=penalties.mean(),**terms,
                wrong=len(wrong),ce_conf=np.exp(ce[wrong].max(1)).sum(),kd_conf=np.exp(kd[wrong].max(1)).sum(),
                walk_n=len(j),motion=np.median(t.relative_motion.to_numpy()[j]),
                correct_change=int((a==walk).sum()-(b==walk).sum()),lost=loss.sum(),recovered=gain.sum(),
                other_in=(other&(a==typing)&(b!=typing)).sum(),other_out=(other&(b==typing)&(a!=typing)).sum(),
                typing_change=int((a==typing).sum()-(b==typing).sum())))
r=pd.DataFrame(rows)
assert len(r)==92*6 and (r.typing_change==r.lost-r.recovered+r.other_in-r.other_out).all()
w=r.groupby('person').motion.first()
r['quartile']=r.person.map(pd.qcut(w,4,labels=False)+1)
scores=pd.read_csv(OUT/'scores.csv.gz').query("split=='test'").merge(pick.reset_index())
ix=['h','seed','person']
v=scores.pivot(index=ix,columns='arm',values='NLL')
np.testing.assert_allclose(r.set_index(ix).delta_nll.sort_index(),v.deepE25-v.CE,atol=1e-10,rtol=0)
event=pd.read_csv(OUT/'events.csv.gz').query("panel=='tree' and pair=='E-P' and truth=='Walk'")
np.testing.assert_array_equal(r.set_index(ix).correct_change.sort_index(),event.set_index(ix).net.sort_index())
r.to_csv(OUT/'cases.csv.gz',index=False)
print(r.groupby('quartile')[['walk_n','correct_change','typing_change','lost','recovered']].sum())
print(r[['delta_nll','both_wrong','both_right','fixed','harmed']].mean())
