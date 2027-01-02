"""AICOS sensitivity with fixed training and per-person scoring."""
import numpy as np
import pandas as pd

NEXUS='SamsungGalaxyNexus-13_Leg'


def devices(t,methods,ref):
    def measure(f,part,device='all'):
        for method in methods:
            people=[]
            for (p,s),g in f.groupby(['person','seed']):
                cm=np.bincount(6*g.y+g[method],minlength=36).reshape(6,6)
                n=cm.sum(1)
                assert n[2]
                f1=np.mean(200*cm.diagonal()/(n+cm.sum(0))) if n.min()>0 else np.nan
                people.append([p,s,f1,*(100*cm[2]/n[2])])
            m=pd.DataFrame(people,columns=['person','seed','F1','to_walk','to_run','up','to_down','to_sit','to_stand'])
            m=m.groupby('person').mean().drop(columns='seed')
            if m.F1.isna().any():m['F1']=np.nan
            results.append(dict(subset=part,device=device,method=method,n=len(m),up_windows=len(f[f.y==2])//t.seed.nunique(),**m.mean()))
    results=[]
    measure(t,'all')
    for key,g in t.groupby('device'):
        measure(g[g.person.isin(g.person[g.y==2])],'device',key)
        a=t[t.device!=key]
        persons=a.groupby('person').y.nunique()
        use=persons[persons==6].index
        measure(a[a.person.isin(use)],'omit',key)
        measure(t[t.person.isin(use)],'full_same_people',key)
    u=t[t.y==2].copy()
    u['nexus']=u.device==NEXUS
    both=u.groupby(['person','trial']).nexus.transform('nunique')==2
    paired=u[both]
    for phone,g in paired.groupby('nexus'):
        measure(g,'paired_up',NEXUS if phone else 'other')
    a=pd.DataFrame(results)
    for c in ['F1','up','to_walk']:
        a['d_'+c]=a[c]-a.set_index(['subset','device','method'])[c].xs(ref,level='method').reindex(
            pd.MultiIndex.from_frame(a[['subset','device']])).values
    return a
