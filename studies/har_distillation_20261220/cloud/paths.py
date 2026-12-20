"""Break test NLL differences into five mutually exclusive decision outcomes. All components use original weights."""
from pathlib import Path
import numpy as np,pandas as pd
P=Path(__file__).parent
def run():
    a=np.load(P/'natural_targets.npz');b=np.load(P/'natural_predictions.npz')
    y=a['y'].repeat(2);u=a['u'].repeat(2)
    p=dict(zip(b['names'],b['p']))
    rec=[]
    for src in ['acc','wide']:
        for arch in ['linear','rbf']:
            for sm in ['center','rms']:
                for t in [1,2]:
                    r,c=[p['|'.join([arch,sm,src,m,m,str(t)])].astype(float) for m in ['rms','center']]
                    r/=r.sum(1,keepdims=True);c/=c.sum(1,keepdims=True)
                    shift=np.log(np.maximum(c[np.arange(990),y],1e-12))-np.log(np.maximum(r[np.arange(990),y],1e-12))
                    w=1./(14*np.bincount(u)[u]);fr=r.argmax(1);fc=c.argmax(1)
                    for nm,sel in [('same_right',(fr==y)&(fc==y)),('same_wrong',(fr==fc)&(fr!=y)),('changed_gain',(fc!=y)&(fr==y)),('changed_loss',(fc==y)&(fr!=y)),('changed_other',(fr!=fc)&(fr!=y)&(fc!=y))]:
                        rec.append([src,arch,sm,t,nm,sel.sum(),w[sel].sum(),w[sel]@shift[sel]])
    df=pd.DataFrame(rec,columns='source model input T group count weight contribution'.split())
    df.to_csv(P/'natural_paths.csv',index=False)
    ix=['source','model','input','T']
    gg=df.groupby(ix).sum(numeric_only=True)
    base=pd.read_csv(P/'natural_contrasts.csv').query('model!="teacher"').set_index(ix).loc[gg.index]
    assert (gg['count']==990).all() and np.allclose(gg.weight,1) and np.allclose(gg.contribution,base.NLL_d)
    print(df.groupby('group')[['count','weight','contribution']].mean())
    c=pd.read_csv(P/'natural_classes.csv')
    static=c.class_index.isin([7,8,9])
    b=c[static].groupby(ix).difference.mean()
    e=c[~static].groupby(ix).difference.mean()
    table=pd.concat([b,e,.25*b+.75*e],axis=1)
    table.columns=['static_mean','remaining_mean','macro_delta']
    table.to_csv(P/'natural_class_groups.csv')
if __name__=='__main__':run()

