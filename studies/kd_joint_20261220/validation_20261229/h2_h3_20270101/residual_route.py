"""Trial 1 never supplies a supervised training example in this exploratory diagnostic."""
from residual_probe import desc,block
from residual_model import ROOT,summarize
from thigh import load,G
from check import np,pd,weights,lin,auc

def run():
    t,g,w,a=load()
    t['end']=t.groupby(['person','trial']).cumcount(ascending=False)
    tables=[];blocks=[];parts=[]
    for split in ['earlier','later']:
        with np.load(ROOT/(split+'.npz')) as f:
            ids=f['ids']
            sub=t.iloc[ids].reset_index(drop=True)
            y=f['target'];rot=f['rigid']
        def encode(x):return block(desc(x,g[ids,10:-10]))
        full=encode(y)
        arm={'dynamic':full,'rot_res':np.c_[encode(rot),encode(y-rot)]}
        # Tri-axial student-input signal only, no separate gravity estimate.
        raw=g[ids]-a[ids]/G
        x=raw-raw.mean(1,keepdims=True)
        mag=np.linalg.norm(x,axis=2)
        dm=np.diff(mag,axis=1)
        power=(abs(np.fft.rfft(x*np.hanning(100)[None,:,None],axis=1))**2).sum(2)[:,1:]
        power/=power.sum(1,keepdims=True)
        rms=np.sqrt(np.mean(mag**2,axis=1))
        arm['acc']=np.c_[np.log(rms),mag.max(1)/rms,mag.std(1)/rms,
                           np.sqrt((dm**2).mean(1))/rms,(dm**3).sum(1)/np.sum(abs(dm)**3,axis=1),
                           power[:,:3].sum(1),power[:,3:6].sum(1),power[:,6:12].sum(1),power[:,12:].sum(1)]
        blocks.append(arm)
        parts.append(sub.assign(split=split))
    sub=pd.concat(parts,ignore_index=True)
    arm={k:np.vstack([b[k] for b in blocks]) for k in blocks[0]}
    for h in range(4):
        fit=sub.fold.ne(h)&sub.trial.isin([2,7,8])
        test=sub.fold.eq(h)&sub.y.isin([0,2])
        assert set(sub.person[fit]).isdisjoint(sub.person[test]) and not sub.trial[fit].eq(1).any()
        omega=weights(sub.person.values[fit],sub.y.values[fit])
        z=sub[test].copy()
        for name,b in arm.items():
            m,beta=lin(b[fit],omega,np.where(sub.y.values[fit]==2,1.,-1.))
            z[name]=(b[test]-m)@beta
        tables.append(z)
    tab=pd.concat(tables,ignore_index=True)
    assert len(tab)==3838 and not tab.duplicated(['person','trial','start']).any()
    rows=[]
    for person,d in tab.groupby('person'):
        for name in arm:
            for trial in [1,2]:
                ref=d[d.trial.isin([trial,7,8])]
                group=d[d.trial==trial]
                late=group[group.end<3][name].values
                rest=group[group.end>=3][name].values
                late_rate=100*(late>0).mean()
                rest_rate=100*(rest>0).mean()
                rows.append(dict(person=person,method=name,trial=trial,
                        auc=auc(ref[name].values,ref.y.values==2),
                        called_walk=100*(ref[name][ref.y==2]>0).mean(),
                        late_rate=late_rate,rest_rate=rest_rate,rate_diff=late_rate-rest_rate,
                        late_score=late.mean(),rest_score=rest.mean(),diff=late.mean()-rest.mean()))
    d=pd.DataFrame(rows)
    ix=['person','method']
    paired=d.query('trial==1').set_index(ix)-d.query('trial==2').set_index(ix)
    out=summarize(pd.concat([d,paired.reset_index().assign(trial='gap')]),['method','trial'],'residual_route')
    print(out.query("field in ('auc','late_rate','rest_rate','rate_diff','diff')").round(3).to_string(index=False))
if __name__=='__main__':run()
