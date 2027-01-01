"""Is the 80 ms statistic just phone rotation or a change of vector length?"""
from lag_marker import odd,score,data,auc,np,pd,summarize,D
from impact_formal import neighbours
from residual_model import increment,turn,DT,load,G


def main():
    paired=[];actions=[];perturb=[];interior=[]
    for ds in ('AICOS','MOT'):
        t,x,labels=data(ds)
        m=np.linalg.norm(x,axis=2)
        u=x/m[:,:,None]
        energy=lambda q:(q*q).sum(2)
        lengths=np.diff(m,axis=1)**2
        vals={'native':odd(x,4),'radial':score(m,lengths,4),
              'full_step':score(m,energy(np.diff(x,axis=1)),4)}
        if ds=='MOT':
            old,g,w,a=load()
            np.testing.assert_array_equal(old[['person','trial','start']].values,t[['person','trial','start']].values)
            np.testing.assert_allclose(x,g-a/G)
            off=pd.read_csv(D/'residual_offsets.csv').set_index('fold').offset_samples.loc[t.fold].values
            step=increment(w)+np.clip(off[:,None,None],-.5,.5)*DT*np.diff(w,axis=1)
            # Carry the earlier direction into the later frame. No long-horizon integration.
            u0=turn(step,u[:,:-1])
            vals['aligned']=score(m,energy(u[:,1:]-u0),4)
            rot=energy(u0-u[:,:-1])
            gravity=energy(np.diff(g,axis=1))
            vals['rot_with_mag']=score(m,rot,4)
            vals['gravity_with_mag']=score(m,gravity,4)
            vals['gyro_with_mag']=score(m,energy(step),4)
            # Preserve both time series; break their pairing within the same trial.
            ix=np.arange(len(t))
            for j in t.groupby(['person','trial']).indices.values():
                assert len(j)>1
                ix[j]=np.roll(j,len(j)//2)
            assert (ix!=np.arange(len(t))).all()
            vals['rot_swapped']=score(m,rot[ix],4)
            vals['gravity_swapped']=score(m,gravity[ix],4)
            vals['gyro_swapped']=score(m,energy(step)[ix],4)
            vals['midpoint']=score(m,energy(u[:,1:]-turn(increment(w,False),u[:,:-1])),4)
        clip=3 if ds=='MOT' else 1
        keep=np.zeros(len(t),dtype=bool)
        for _,r in t.groupby(['person','action','trial']):
            keep[r.sort_values('start').index[clip:-clip]]=True
        for p,part in t.groupby('person'):
            by={key:s.index.to_numpy() for key,s in part.groupby('action')}
            for name,signal in vals.items():
                for act,j in by.items():
                    actions.append(dict(ds=ds,person=p,method=name,action=act,value=signal[j].mean()))
                for act in ['walk','up']:
                    ia,ib=by[act],by['down']
                    ix=np.r_[ia,ib]
                    def a(z):return auc(z[ix],np.arange(len(ix))<len(ia))
                    paired.append(dict(ds=ds,person=p,method=name,pair=act+'_down',
                         gap=signal[ia].mean()-signal[ib].mean(),auc=a(signal),delta=a(signal)-a(vals['native'])))
                    i,j=ia[keep[ia]],ib[keep[ib]]
                    if len(i) and len(j):
                        z=signal[np.r_[i,j]]
                        interior.append(dict(ds=ds,person=p,method=name,pair=act+'_down',trim=clip,
                            gap=signal[i].mean()-signal[j].mean(),auc=auc(z,np.arange(len(z))<len(i))))
        sub,waves=neighbours(t,x)
        scores={name:odd(wave,4) for name,wave in waves.items()}
        np.testing.assert_allclose(scores['real'],-scores['reverse'],atol=1e-9)
        scores['lag_diff']=(scores['past']-scores['past_sync'])-(scores['future']-scores['future_sync'])
        s=pd.DataFrame(scores).assign(person=sub.person.values,action=sub.action.values)
        perturb.append(s.groupby(['person','action']).mean().reset_index().assign(ds=ds))
    summarize(pd.DataFrame(actions),['ds','method','action'],'marker_reference')
    summarize(pd.DataFrame(paired),['ds','method','pair'],'marker_reference_pairs')
    summarize(pd.DataFrame(interior),['ds','method','pair','trim'],'marker_interior')
    summarize(pd.concat(perturb),['ds','action'],'marker_perturb')


if __name__=='__main__':
    main()
