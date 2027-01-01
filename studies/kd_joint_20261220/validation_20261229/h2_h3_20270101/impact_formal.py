"""Post-hoc check of the 80 ms effect on the locked 9101 training replay."""
import subprocess
from impact_replay import np,pd,io,G,load,torch,Student,forward,V,OUT,D,probes,evaluation,summarize
from validation_20261229.collection_check import LABELS
from impact_lag import descriptors
from impact import within



def data(ds):
    ev=evaluation(ds)
    if ds=='AICOS':
        folder='studies/kd_joint_20261220/independent_20261222/results'
        arc=V.parents[2]/'archives/HAR_20261222_local/experiment_data/independent_20261222.tar.zst'
        with np.load(io.BytesIO(subprocess.check_output(['tar.exe','-xOf',str(arc),folder+'/signals.npz']))) as z:
            x=z['acc'].astype(float)/G
        t=ev.reset_index().rename(columns={'trial':'task','name':'trial'})
        origin=t.groupby('trial').start_ns.transform('min')
        t['start']=(t.start_ns-origin)//20000000
        assert np.array_equal(t.start*20000000,t.start_ns-origin)
    else:
        t,g,_,a=load()
        x=g-a/G
        keys=['person','trial','start','y']
        t=t.merge(ev.reset_index()[keys+['index']],on=keys,how='left',sort=False,validate='1:1')
    labels=LABELS[ds]
    assert len(t)==len(x) and t['index'].notna().all()
    t['action']=np.array(labels)[t.y]
    keep=t.action.isin(['walk','up','down']).values
    t=t[keep].reset_index(drop=True)
    t['loc']=ev.groupby('fold').cumcount().values[t['index']]
    return t,x[keep],labels


def signals(t,x):
    m=np.linalg.norm(x,axis=2,keepdims=True)
    u=x/m
    # Physical directions of the measured acceleration vector, not gyroscope axes.
    turn=(np.diff(u,axis=1)**2).sum(2)
    pair=(m[:,1:]*m[:,:-1])[:,:,0]
    def lag(d):
        return (pair[:,4+d:95+d]*turn[:,4:95]).mean(1)
    odd=(lag(-4)-lag(4))/(lag(-4)+lag(4))
    return descriptors(x)|dict(odd=odd)


def natural_stats(ds,t,x,labels):
    # Within each recording use ranks to compare real walked windows with the model.
    y=t.y.to_numpy()
    margin=np.zeros(len(y))
    down=labels.index('down')
    for h in range(4):
        s=t[t.fold==h]
        for seed in (9101,9102,9103,9201,9202,9203):
            with np.load(V/f'runs/fixed/{ds}_{h}_{seed}_1200_w1.npz') as z:
                for key in ['person','y']: np.testing.assert_array_equal(z[key][s['loc']],s[key])
                logits=z['CE'][s['loc']]
                margin[s.index]+=(logits[:,down]-np.delete(logits,down,axis=1).max(1))/6
    motion=signals(t,x)
    np.testing.assert_allclose(motion['odd'],-signals(t,x[:,::-1])['odd'],atol=1e-9)
    # within() expects the MotionSense class order.
    rec=t.assign(y=t.action.map({'down':0,'up':1,'walk':2}))
    scores=within(rec,motion,margin)
    table=pd.DataFrame(motion).assign(person=t.person,action=t.action)
    return (pd.DataFrame(scores).drop(columns='low_half_pct').assign(ds=ds),  # constant in four AICOS person-action cells
            table.groupby(['person','action']).mean().reset_index().assign(ds=ds))


def neighbours(t,x):
    keys=['person','trial','y','start']
    seq=pd.MultiIndex.from_frame(t[keys])
    prev,nxt=[seq.get_indexer(pd.MultiIndex.from_frame(t.assign(start=t.start+k)[keys])) for k in (-100,100)]
    use=np.flatnonzero((prev>=0)&(nxt>=0))
    s=t.iloc[use]
    assert len(s) and s.person.nunique()==t.person.nunique()
    waves=np.concatenate([x[prev[use],-4:],x[use],x[nxt[use],:4]],axis=1)
    m=np.linalg.norm(waves,axis=2,keepdims=True)
    direction=waves[:,4:-4]/m[:,4:-4]
    shifted=probes(x[use])
    fields={k:shifted[k] for k in ['real','reverse','local','moved','undo','undo_moved']}
    for name,view in [('past',slice(0,100)),('future',slice(8,108))]:
        fields[name]=m[:,view]*direction
        fields[name+'_sync']=waves[:,view]
    return s,fields


def run(ds):
    t,x,labels=data(ds)
    rows=[];audit=[]
    for h in range(4):
        part=t[t.fold==h]
        sub,waves=neighbours(part,x[part.index])
        keys=list(waves)
        data_in=np.concatenate(list(waves.values()))
        for w in (1,2):
            stem=OUT/'pms'/f'{ds}_{h}_9101'
            models=torch.load(str(stem)+f'_w{w}.pt',weights_only=True,map_location='cpu')
            assert len(models)==6
            with np.load(str(stem)+'.npz') as mids, np.load(V/f'runs/fixed/{ds}_{h}_9101_1200_w{w}.npz') as old:
                for arm,state in models.items():
                    net=Student('motion',6,width=w).eval()
                    net.load_state_dict(state)
                    ref=mids[f'{arm}_w{w}'] if arm.startswith('M') else old[arm]
                    ref=ref[sub['loc']]
                    z=forward(net,data_in).reshape(len(keys),len(sub),6)
                    diff=abs(z[0]-ref).max()
                    flips=(z[0].argmax(1)!=ref.argmax(1)).sum()
                    assert flips==0 and diff<.001,(ds,h,arm,w,diff,flips)
                    audit.append(dict(ds=ds,h=h,width=w,arm=arm,error=diff,flips=flips,n=len(sub)))
                    calls=pd.DataFrame(dict(zip(keys,100.*(z.argmax(2)==labels.index('down')))))
                    calls['past_excess']=calls.past-calls.past_sync
                    calls['future_excess']=calls.future-calls.future_sync
                    calls['lag_diff']=calls.past_excess-calls.future_excess
                    calls['local_excess']=calls.local-calls.moved
                    calls['restore_excess']=calls.undo_moved-calls.undo
                    calls['reverse_effect']=calls.reverse-calls.real
                    people=calls.groupby([sub.person.values,sub.action.values]).mean()
                    rows.append(people.rename_axis(['person','action']).reset_index().assign(ds=ds,width=w,arm=arm))
        print(ds,h,len(sub),flush=True)
    return pd.concat(rows),pd.DataFrame(audit)


if __name__=='__main__':
    tables=[natural_stats(ds,*data(ds)) for ds in ('AICOS','MOT')]
    for seq,name in zip(zip(*tables),('impact_association','impact_distribution')):
        summarize(pd.concat(seq),['ds','action'],name)
    a,b=zip(*(run(d) for d in ['AICOS','MOT']))
    pd.concat(b).to_csv(D/'impact_formal_audit.csv',index=False)
    summarize(pd.concat(a),['ds','width','arm','action'],'impact_formal')
