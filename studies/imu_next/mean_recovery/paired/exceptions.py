"""Exploratory high-sharing decomposition. No new fits or model selection."""
from fit_pairs import P,np,pd
from explain import G,dev,weights,interval
from analyze import predictions

def rate(num,den):
    return np.divide(num,den,out=np.full(np.shape(num),np.nan),where=den!=0)

def pct(x):
    return np.nanpercentile(x[1:],[2.5,97.5])

def investigate(ds):
    mobile=ds=='phone'
    d=dev if mobile else pd.read_csv(G/'usc/files.csv').query("include==1 and part=='dev'").drop(columns='fold').reset_index(drop=True)
    w=weights(d,2718 if mobile else 14459)
    labels=d.groupby('class_id').label.first().tolist() if mobile else ['forward','left','right','upstairs','downstairs','run','jump','sit','stand','sleep','elevator up','elevator down']
    motion,pred,seeds=predictions(ds,5,d)
    y=d.class_id.to_numpy()[:,None]
    truth=motion==y
    A=~truth[:,:,0]&truth[:,:,2]
    B=~truth[:,:,0]&~truth[:,:,2]
    hit=pred[:,:,:,:,1]==y
    old,new=hit[:,:,0,0],hit[:,:,0,1]
    diff=hit[:,:,:,1].astype(int)-hit[:,:,:,0]
    def rates(ix,s=slice(None)):
        def total(arr):return arr[:,s,ix].sum()
        vals=[]
        for group in (A,B):
            n=total(group)
            base=total(group & old)
            gain=total(group & ~old & new)
            loss=total(group & old & ~new)
            vals.extend([n,base,gain,loss])
        return np.array(vals,dtype=float)
    def parts(v):
        # Last dimension A/B x (all, already correct, repaired, broken)
        n,b,g,l=np.moveaxis(v.reshape(*v.shape[:-1],2,4),-1,0)
        q=rate(n-b,n)
        r=rate(g,n-b)
        t=rate(l,b)
        def gap(a):return a[...,0]-a[...,1]
        def avg(a):return a.mean(-1)
        out=np.stack([gap(rate(g-l,n)),gap(q)*(avg(r)+avg(t)),avg(q)*gap(r),-(1-avg(q))*gap(t)],axis=-1)*100
        finite=np.isfinite(out).all(-1)
        np.testing.assert_allclose(out[finite,0],out[finite,1:].sum(-1),atol=1e-10)
        return out
    ids=d.groupby('person').indices
    v=np.stack([rates(ix) for ix in ids.values()])
    stat=parts(w@v)
    assert np.isfinite(stat).all()
    for i,key in enumerate(['net','starting_room','repair','breakage']):
        components.append([ds,key,stat[0,i],*pct(stat[:,i])])
    ref=pd.read_csv(P/'tests.csv').set_index(['group','contrast'])
    np.testing.assert_allclose(stat[0,0],ref.loc[(ds+'_leaf5','net_shift'),'estimate'])
    left=parts(v.sum(0)-v)[:,0]
    both=parts(v)[:,0]
    rms0,rms1=hit[:,:,1,0],hit[:,:,1,1]
    def conditional(state0,state1):
        return np.array([[state0[:,:,ix].size,state0[:,:,ix].sum(),
                (~state0[:,:,ix]&state1[:,:,ix]).sum(),(state0[:,:,ix]&~state1[:,:,ix]).sum()]
                for ix in ids.values()])
    # Same decomposition as A minus B, here centered minus RMS over every window.
    hm=np.column_stack([conditional(old,new),conditional(rms0,rms1)])
    for key,inputs in [('net',v),('minus_H',hm)]:
        values=parts(inputs)
        for who,c,part in zip(ids,inputs,values):
            a,b=c.reshape(2,4)
            cases_parts.append([ds,key,who,*part,rate(a[1],a[0]),rate(b[1],b[0]),rate(a[2],a[0]-a[1]),rate(b[2],b[0]-b[1])])
    half=[parts(np.stack([rates(ix,sl) for ix in ids.values()]))[:,0] for sl in (slice(0,len(seeds)//2),slice(len(seeds)//2,None))]
    def person_average(arr):
        return np.array([100*arr[:,:,ix].mean() for ix in ids.values()])
    mot=person_average(truth[:,:,2].astype(int)-truth[:,:,0])
    H=person_average(diff[:,:,1]-diff[:,:,0])
    np.testing.assert_allclose(parts(hm)[:,0],-H,atol=1e-10)
    h0,h1=[person_average(block) for block in np.split(diff[:,:,1]-diff[:,:,0],2,axis=1)]
    np.testing.assert_allclose((h0+h1)/2,H,atol=1e-10)
    for key,vals in [('motion_direction',mot),('minus_H',-H),('net',both)]:
        valid=np.isfinite(vals)
        pos=vals>1e-9
        neg=vals< -1e-9
        prevalence=100*rate(w@pos.astype(float),w@valid.astype(float))
        means=rate(w@np.nan_to_num(vals),w@valid.astype(float))
        majority.append([ds,key,len(vals),valid.sum(),pos.sum(),valid.sum()-pos.sum()-neg.sum(),neg.sum(),
            prevalence[0],*pct(prevalence),means[0],*pct(means),np.nanmedian(vals)])
    for i,person in enumerate(ids):
        persons.append([ds,person,mot[i],H[i],h0[i],h1[i],both[i],half[0][i],half[1][i],left[i],*v[i]])
        group=ids[person]
        for c in np.unique(d.class_id.to_numpy()[group]):
            ix=group[d.class_id.to_numpy()[group]==c]
            z=rates(ix)
            r=z.reshape(2,4)
            contribution=rate(r[:,2]-r[:,3],v[i,::4])*100
            dh=100*(diff[:,:,1,ix]-diff[:,:,0,ix]).mean()
            cells.append([ds,person,labels[c],dh,contribution[0]-contribution[1],*z])
    classes=[]
    for c,ix in d.groupby('class_id').indices.items():
        def F(p):
            positive=p==c
            actual=np.broadcast_to(y==c,p.shape[-2:])
            tp=(positive&actual).sum((-1,-2))
            return (200*tp/np.maximum(1,positive.sum((-1,-2))+actual.sum())).mean()
        def D(m):return F(pred[:,:,m,1,1])-F(pred[:,:,m,0,1])
        one=rates(ix)
        z=parts(np.stack([one,v.sum(0)-one]))
        h=D(1)-D(0)
        classes.append(h)
        breakdown.append([ds,c,labels[c],d.iloc[ix].person.nunique(),F(motion[:,:,2])-F(motion[:,:,0]),
                          D(0),D(1),h,z[0,0],z[1,0],*one])
    np.testing.assert_allclose(np.mean(classes),ref.loc[(ds+'_leaf5','H'),'estimate'],atol=1e-9)

if __name__=='__main__':
    persons,majority,components,breakdown,cells,cases_parts=[],[],[],[],[],[]
    for ds in ['phone','usc']:investigate(ds)
    counts=' A_n A_base A_gain A_loss B_n B_base B_gain B_loss'
    for file,rows,names in [('majority',majority,'dataset measure total eligible positive tie negative pct lo_pct hi_pct mean lo_mean hi_mean median'),
                            ('individual',persons,'dataset person motion_change H H_first H_last net first_half last_half omit_net'+counts),
                            ('cases',cells,'dataset person label H contribution'+counts),
                            ('person_parts',cases_parts,'dataset metric person delta room repair damage base1 base2 repaired1 repaired2'),
                            ('components',components,'dataset term estimate lo hi'),
                            ('classes',breakdown,'dataset class_id label people motion_change D_center D_rms H net omit_net'+counts)]:
        d=pd.DataFrame(rows,columns=names.split())
        d.to_csv(P/(file+'.csv'),index=False)
        if file in ('components','majority'):print(d.round(2).to_string(index=False))
