"""Follow-up to the magnitude/time-shift surprise. No cyclic seam, real adjacent samples."""
from impact_replay import np, pd, torch, main, summarize, D, ACT, G, load
from impact import natural, within


def descriptors(x):
    m=np.linalg.norm(x,axis=2)
    u=x/m[:,:,None]
    turn=np.sum(np.diff(u,axis=1)**2,axis=2)
    r=m[:,1:]*m[:,:-1]
    spatial=r*turn
    delta=np.sum(np.diff(x,axis=1)**2,axis=2)
    np.testing.assert_allclose(delta,spatial+np.diff(m,axis=1)**2,atol=1e-10)
    return dict(coupling=spatial.mean(1)/(r.mean(1)*turn.mean(1)),low_g=m.min(1),
                low_half_pct=100*(m<.5).mean(1),step_rms=np.sqrt(delta.mean(1)),
                angular_fraction=spatial.sum(1)/delta.sum(1))


def tensor(x):
    u=torch.tensor(x.transpose(0,2,1).copy(),dtype=torch.float32)
    u/=u.square().mean((1,2),keepdim=True).sqrt()
    return torch.cat([u,u.norm(dim=1,keepdim=True),
              torch.nn.functional.pad(u.diff(dim=2).norm(dim=1,keepdim=True),(1,0))],1)


@torch.inference_mode()
def measure(net,x,sub,reference,meta,audit):
    # Compare against a synchronous shift from the very same continuous recording.
    index=pd.MultiIndex.from_frame(sub[['person','trial','start']])
    idx=[index.get_indexer(pd.MultiIndex.from_frame(sub.assign(start=sub.start+k)[['person','trial','start']]))
         for k in [-100,100]]
    use=np.flatnonzero((idx[0]>=0)&(idx[1]>=0))
    assert len(use) and (sub.iloc[use].groupby('person').y.nunique()==3).all()
    both=np.concatenate([x[idx[0][use],-8:],x[use],x[idx[1][use],:8]],axis=1)
    m=np.linalg.norm(both,axis=2,keepdims=True)
    u=both/m
    base=tensor(x[use])
    def run(v):
        vals=[]
        for a in v.split(256):
            b=net.conv(a)
            vals.append(net.head(torch.cat([b.mean(2),b.amax(2)],1)))
        return torch.cat(vals).numpy()
    z=run(base)
    err=abs(z-reference[use]).max()
    flips=(z.argmax(1)!=reference[use].argmax(1)).sum()
    assert flips==0 and err<1e-3
    audit.append(meta|dict(err=err,flips=flips,n=len(use)))
    frames=[]
    for lag in (-8,-4,-2,-1,0,1,2,4,8):
        view=slice(8+lag,108+lag)
        off=m[:,view]*u[:,8:108]
        mag=tensor(off)
        sync=tensor(both[:,view])
        restore=mag.clone()
        restore[:,4]=base[:,4]
        isolated=base.clone()
        isolated[:,4]=mag[:,4]
        arr=np.stack([run(q) for q in (mag,sync,restore,isolated)])
        if not lag: np.testing.assert_allclose(arr[0],z,atol=1e-4)
        for key,val in [('down_pct',100.*(arr.argmax(2)==0)),('margin',arr[:,:,0]-arr[:,:,1:].max(2))]:
            frame=pd.DataFrame(dict(zip(['shift','sync','restore','delta_only'],val)))
            frame['excess']=frame['shift']-frame['sync']
            frame['delta_effect']=frame['shift']-frame['restore']
            frame['rms_ratio']=descriptors(off)['step_rms']/descriptors(x[use])['step_rms']
            s=sub.iloc[use]
            frame=frame.assign(person=s.person.values,action=np.array(ACT)[s.y],measure=key+f'_{lag}',**meta)
            frames.append(frame.groupby([*meta,'person','measure','action']).mean().reset_index())
    return pd.concat(frames)


if __name__=='__main__':
    t,g,_,a=load()
    vals=descriptors(g-a/G)
    tab=pd.DataFrame(vals).assign(person=t.person,action=np.array(ACT)[t.y])
    summarize(tab.groupby(['person','action']).mean().reset_index(),['action'],'lag_signals')
    summarize(pd.DataFrame(within(t,vals,natural(t).margin)),['action'],'lag_natural')
    main(measure,'lag_response',('CE',))
