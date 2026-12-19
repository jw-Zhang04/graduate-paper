"""Fixed B motion and four sound inputs per training-only RBF SVC fit."""
import argparse
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from threadpoolctl import threadpool_limits
from split import DATA, F, FIHI, PHONE, manifest

NAMES={'phone':['native','common_g'],'fihi':['raw','center']}
K={'phone':15,'fihi':20}


def features(name,d):
    if name=='phone':
        with np.load(DATA/'ExtraSensory_intake'/PHONE.name/'dev.npz') as z:
            np.testing.assert_array_equal(z['record'],d.record)
            x=z['acc'][:,:2].transpose(1,0,2,3)
            sound=z['natural']
            lat=z['latitude']
            shifts=z['shifts']
            np.testing.assert_array_equal(shifts[:,0],sound[:,[0,2]])
            np.testing.assert_array_equal(shifts[:,4,0],sound[:,1])
            moved=shifts[:,3]
    else:
        with np.load(DATA/'FiHi_v2'/'features.npz') as z:
            np.testing.assert_array_equal(z['record'],d.record)
            np.testing.assert_array_equal(z['keys'][:,:2],d[['person','class_id']])
            x=np.stack([z['raw'],z['center']])
            sound,moved=z['sound'],z['shift']
            lat=None
    return x,sound,moved,lat


def predict(name,d,roles):
    x,sound,moved,lat=features(name,d)
    lookup=pd.Index(d.record)
    y=d.class_id.to_numpy()
    arms=np.stack([sound[:,[0,2]],moved])
    pred=np.full((roles.direction.nunique(),2,2,2,len(d),2),-1,dtype=np.int8)
    audit=[]
    for (direction,r),frame in roles.groupby(['direction','round']):
        a,b=(lookup.get_indexer(frame[c]) for c in ['A','B'])
        tr=a*3+1
        if name=='phone':
            c=lookup.get_indexer(frame.C)*3
            tr=np.column_stack([tr,c,c+1,c+2]).ravel()
        person=d.person.to_numpy()
        assert not np.intersect1d(b,tr//3).size
        assert np.array_equal(y[a],y[b]) and np.array_equal(person[a],person[b])
        assert np.array_equal(np.intersect1d(a*3+1,tr),np.sort(a*3+1))
        assert len(tr)==(776 if name=='phone' else 300)
        audio=np.stack([arms[:,a],arms[:,b]])
        for u,method in enumerate(NAMES[name]):
            train_parts=[x[u,tr//3,tr%3],sound[tr//3,tr%3]]
            motion=x[u,b][:,[0,2]]
            parts=[np.broadcast_to(motion,(2,2)+motion.shape),audio]
            if lat is not None:
                train_parts.append(lat[tr//3,None])
                parts.append(np.broadcast_to(lat[b,None,None],audio.shape[:-1]+(1,)))
            train=np.concatenate(train_parts,axis=-1).astype(float)
            tests=np.concatenate(parts,axis=-1)
            width=train.shape[1]
            assert width==(119 if name=='phone' else 336)
            scale=StandardScaler()
            tx=scale.fit_transform(train)
            model=SVC(C=1,kernel='rbf',gamma='scale',class_weight='balanced').fit(tx,y[tr//3])
            assert model.fit_status_==0 and scale.n_samples_seen_==len(tr)
            assert len(model.classes_)==K[name]
            out=model.predict(scale.transform(tests.reshape(-1,width).astype(float)))
            target=pred[direction,u]
            assert (target[:,:,b]==-1).all()
            target[:,:,b]=out.reshape(2,2,len(b),2)
            audit.append([name,direction,r,method,len(tr),len(b),len(model.support_),len(out)])
    assert pred.min()>=0 and pred.max()<K[name]
    np.savez_compressed(F/(name+'.npz'),pred=pred,record=d.record.to_numpy(),
                        methods=NAMES[name],cells=['BA','BB'],positions=[0,83 if name=='phone' else 299])
    return audit


def weights(name,d):
    groups=d.drop_duplicates('person').sort_values('person')
    rng=np.random.default_rng(2718 if name=='phone' else 14459)
    w=np.ones((2001,len(groups)))
    for f in range(5 if name=='phone' else 1):
        mask=groups.fold.values==f if name=='phone' else np.ones(len(groups),bool)
        n=mask.sum()
        w[1:,mask]=rng.multinomial(n,np.ones(n)/n,2000)
    return np.repeat(np.searchsorted(groups.person,d.person),2),w


def scores(y,p,k,pi,w):
    # Aggregate TP and denominator within each participant, then pool before scoring.
    n=len(w.T)
    def count(cls,hit):
        return np.bincount((pi*k+cls)[hit],minlength=n*k).reshape(n,k)
    full=np.ones(len(y),bool)
    actual=count(y,full)
    rows=[]
    for q in p.reshape(-1,len(y)):
        num=w@count(y,q==y)
        den=w@(actual+count(q,full))
        rows.append((200*num/np.maximum(den,1)).mean(axis=1))
    return np.array(rows).reshape(*p.shape[:-2],len(w)).mean(axis=0)


def changes(values):
    gap=values[0]-values[1]
    delta=gap[:,1]-gap[:,0]
    return delta[0]-delta[1]


def reference(name,d,roles,y,pi,w):
    if name=='phone':
        with np.load(PHONE/'diagnostics'/'crossed_trees128.npz') as z:
            np.testing.assert_array_equal(z['levels'][[0,3]],[0,83])
            np.testing.assert_array_equal(z['cells'][2:],['BA','BB'])
            p=np.take(z['pred'][:,:,:,2:], [0,3], axis=4)
        q=pd.read_csv(PHONE/'diagnostics'/'crossed_contrasts.csv')
        ref=q.query("mode=='trees128' and metric=='macro_f1' and contrast=='B_motion'").estimate.item()
    else:
        with np.load(FIHI/'movement.npz') as z:
            np.testing.assert_array_equal(z['record'],d.record)
            np.testing.assert_array_equal(z['donor'],roles.set_index('B').loc[d.record,'A'])
            np.testing.assert_array_equal(z['roles'][[2,1]],['BA','BB'])
            p=z['pred'][[2,1]].transpose(3,1,0,2,4,5)[None]
        q=pd.read_csv(FIHI/'move_effects.csv')
        ref=q.query("contrast=='fixed_B' and metric=='macro_f1'").change.item()
    val=changes(scores(y,p,K[name],pi,w[:1]).mean(axis=0)).item()
    np.testing.assert_allclose(val,ref,rtol=0,atol=1e-7)
    return val


def summarize(name,d,roles):
    pi,w=weights(name,d)
    y=np.repeat(d.class_id.to_numpy(),2)
    k=K[name]
    with np.load(F/(name+'.npz')) as z:
        np.testing.assert_array_equal(z['record'],d.record)
        p=z['pred']
    values=scores(y,p,k,pi,w)
    for j in [0,1,2000]:
        check=[100*f1_score(y,q,labels=np.arange(k),average='macro',zero_division=0,sample_weight=w[j,pi])
               for q in p.reshape(-1,len(y))]
        np.testing.assert_allclose(np.reshape(check,(-1,2,2,2)).mean(0),values[...,j],atol=1e-10)
    forest=reference(name,d,roles,y,pi,w)
    rows=[]
    for j,cell in enumerate(['BA','BB']):
        for i,h in enumerate([0,83 if name=='phone' else 299]):
            a,b=values[:,j,i,0]
            rows.append([name,cell,h,*NAMES[name],a,b,a-b])
    s=changes(values)
    delta=values[0,:,1,0]-values[1,:,1,0]-values[0,:,0,0]+values[1,:,0,0]
    return rows,[name,forest,*delta,s[0],*np.quantile(s[1:],[.025,.975])]


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--score-only',action='store_true')
    args=parser.parse_args()
    plans=list(manifest())
    if not args.score_only:
        audit=[]
        for plan in plans:
            audit.extend(predict(*plan))
        pd.DataFrame(audit,columns='dataset direction round method train_windows B_records support_vectors decisions'.split()).to_csv(F/'fits.csv',index=False)
    cells=[]; results=[]
    for plan in plans:
        rows,vals=summarize(*plan)
        cells.extend(rows)
        results.append(vals)
    for data,file,cols in [(cells,'cells','dataset cell position first second first_F1 second_F1 gap'),
                           (results,'results','dataset forest_replayed delta_BA delta_BB S p025 p975')]:
        frame=pd.DataFrame(data,columns=cols.split())
        print(frame.round(4).to_string(index=False))
        frame.to_csv(F/(file+'.csv'),index=False,float_format='%.12g')


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
