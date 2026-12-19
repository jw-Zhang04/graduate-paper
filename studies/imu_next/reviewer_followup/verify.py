"""Rebuild the first-seed centering contrasts without the experiment's prediction or scoring functions."""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import f1_score

P=Path(__file__).resolve().parent
M=P.parent/'partial_choice_20261212'
U=P.parent/'generalization_20261212/usc'
cache=M.parents[4]/'data/ExtraSensory_intake'
ref=pd.read_csv(P/'cells.csv')
for name in ('phone','usc'):
    z=np.load(P/f'{name}_leaf1.npz')
    if name=='phone':
        d=pd.read_csv(M/'records.csv').query("part=='dev'")
        rows=pd.read_csv(M/'roles.csv').query('direction==0')
        r=np.stack([pd.Index(d.record).get_indexer(rows[j]) for j in 'ABC'],axis=1).reshape(3,-1,3)
        path=cache/M.name
        a=np.load(path/'dev.npz')
        acc=[a['acc'][:,1],np.load(path/'reviewer_actions.npz')['features'][0]]
        sound=np.load(path/'width/dev.npz')['audio'][:2]
        moved=a['shifts'][:,3]
        fixed=np.tile(a['latitude'][:,None,None],(1,3,1))
        arr=[np.load(P.parent/'stat_review/reverse.npz')['pred'][:,:,1],z['pred'][:,:,1]]
        K=15
    else:
        d=pd.read_csv(U/'files.csv').query("part=='dev' and include==1").reset_index(drop=True)
        rng=np.random.default_rng(14422)
        q=np.stack([rng.permutation(v) for v in d.groupby(['person','class_id']).indices.values()])
        r=np.stack([np.roll(q,j,axis=1) for j in range(3)])
        a=np.load(cache/'generalization_20261212/usc.npz')
        acc=a['x'][:2,d.record,:,:32]
        sound=a['x'][::2,d.record,:,32:]
        moved=a['shifted'][d.record]
        fixed=np.empty((len(d),3,0),np.float32)
        arr=[z['pred'][:,:,i] for i in (0,1)]
        K=12
    np.testing.assert_array_equal(z['record'],d.record)
    y=d.class_id.to_numpy()
    for i in [0,1]:
        first=arr[i][:,0]
        out=np.full_like(first,-1)
        for a,b,c in r.transpose(0,2,1):
            for donor in (a,b):
                for w in [0,1]:
                    joined=sound[w,c].copy()
                    joined[:,1]=sound[w,donor,1]
                    train=np.concatenate([acc[i][c],joined,fixed[c]],axis=2)
                    model=ExtraTreesClassifier(n_estimators=128,max_features='sqrt',criterion='entropy',
                         random_state=int(z['seeds'][0]),class_weight='balanced',n_jobs=1)
                    model.fit(train.reshape(len(c)*3,-1),y[c].repeat(3))
                    for side,t in enumerate([a,b]):
                        for j in ([2] if w else [0,1]):
                            audio=moved[t] if j==1 else sound[w,t][:,::2]
                            data=np.concatenate([acc[i][t][:,::2],audio,fixed[t][:,::2]],axis=2)
                            out[side,int(np.array_equal(t,donor)),j,t]=model.predict(data.reshape(len(c)*2,-1)).reshape(-1,2)
        np.testing.assert_array_equal(out,first)
    f=np.array([100*f1_score(y.repeat(2),v,average='macro',labels=range(K),zero_division=0)
                for v in np.stack(arr).reshape(-1,len(y)*2)]).reshape(2,2,-1,2,3).mean((1,2))
    val=f[0,1]-f[0,0]-f[1,1]+f[1,0]
    block=ref[(ref.study==name)&ref.contrast.str.contains('-center')]
    np.testing.assert_allclose(val,block.H,rtol=0,atol=1e-8)
    print(name,'first seed decisions matched',2*out.size,'all-seed H',val)
    def gain(pred):
        correct=(pred==y[:,None]).mean((0,1,-1))
        return correct[1]-correct[0]
    effect=100*(gain(arr[0])-gain(arr[1]))
    user=pd.DataFrame(effect.T,columns=['natural','shift','wide']).groupby(d.person.to_numpy()).mean()
    print('accuracy by person, negative counts', (user.round(8)<0).sum().to_numpy())
    user.rename_axis('person').to_csv(P/f'{name}_people.csv')

data=np.load(P/'natural.npz')
records=pd.read_csv(M/'records.csv')
cells=pd.read_csv(P/'natural_cells.csv')
for field,part in [('development','dev'),('held','locked')]:
    table=records[records.part==part]
    pred=data[field]
    y=table.class_id.to_numpy().repeat(pred.shape[-1])
    f=np.array([100*f1_score(y,v,average='macro',labels=range(15),zero_division=0)
                for v in pred.reshape(-1,len(y))]).reshape(pred.shape[:-2])
    if field=='development':
        f=f.mean(2)
        g=f[0]-f[1]
        e=g[1,:,0]-g[0,:,0]-g[1,:,1]+g[0,:,1]
        print('natural E negative seeds',(e<0).sum(),'range',e.min(),e.max())
        np.testing.assert_allclose(f.mean(2).reshape(2,-1).T,cells[cells.view!='unseen'][['g','center']])
    else:
        np.testing.assert_allclose(f.mean(-1).T,cells[cells.view=='unseen'][['g','center']])
print('verified natural scores')
