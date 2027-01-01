"""Diagnostic only. Conditions are matched on exactly the same later-half windows."""
from thigh import np,pd,D,OUT,load,designs,filter_wave

def main():
    t,g,w,a=load()
    sel=t.y.values<2
    t=t[sel].reset_index(drop=True)
    y=filter_wave(a[sel],6).reshape(len(t),-1)
    rec=t.groupby(['person','trial'])
    idx=rec.cumcount().values
    cut=rec.y.transform('size').values//2
    first=idx<cut
    p=t.person.values
    j=t.trial.values
    k=t.y.values
    h=t.fold.values
    base_w=1/t.groupby(['person','y']).y.transform('size').values
    rows=[]
    window_rows=[]
    for model,x in designs(g[sel],w[sel],6):
        if model not in ['rigid','vector']:continue
        x=x.reshape(len(t),-1,x.shape[-1])
        gram=x.transpose(0,2,1)@x
        prod=(x.transpose(0,2,1)@y[...,None])[...,0]
        for (pid,trial),ix in rec.indices.items():
            assert np.all(np.diff(t.start.values[ix])==100)
            test=ix[~first[ix]]
            cases={'held_people':h!=h[ix[0]],
                   'held_people_same_action':(h!=h[ix[0]])&(k==k[ix[0]]),
                   'same_person_opposite_action':(p==pid)&(k!=k[ix[0]]),
                   'same_person_other_session':(p==pid)&(k==k[ix[0]])&(j!=trial),
                   'same_session_first_half':(p==pid)&(j==trial)&first}
            for key,sel_fit in cases.items():
                train=np.flatnonzero(sel_fit)
                assert len(train) and not np.intersect1d(train,test).size
                wt=base_w[train]
                b=np.linalg.lstsq(np.einsum('i,ijk->jk',wt,gram[train]),wt@prod[train],rcond=None)[0]
                residual=y[test]-x[test]@b
                if key=='same_session_first_half' and model=='vector':
                    window_rows.append(t.iloc[test][['person','y','trial','start','fold']].assign(
                        fit=1-np.sum(residual**2,axis=1)/np.sum(y[test]**2,axis=1),
                        rms=np.sqrt(np.sum(y[test]**2,axis=1)/80)))
                err=np.sum(residual**2)
                ref=np.sum(y[test]**2)
                rows.append(dict(person=pid,trial=trial,action=k[ix[0]],method=key,model=model,
                             n=len(test),fit_n=len(train),length=np.linalg.norm(b),ref=ref,err=err))
    pd.concat(window_rows).to_csv(OUT/'thigh_later.csv',index=False)
    df=pd.DataFrame(rows)
    df.to_csv(OUT/'thigh_transfer_details.csv',index=False)
    df=df.groupby(['model','method','person','action'])[['err','ref','n']].sum()
    df['skill']=100*(1-df.err/df.ref)
    person=df.groupby(['model','method','person']).skill.mean().unstack('method')
    rng=np.random.default_rng(3001)
    wt=rng.multinomial(24,np.ones(24)/24,10000)/24
    out=[]
    for model,s in person.groupby('model'):
        for arm in s.columns:
            v=s[arm].values
            diff=v-s.held_people.values
            lo,hi=np.quantile(wt@v,[.025,.975])
            l,r=np.quantile(wt@diff,[.025,.975])
            out.append(dict(model=model,method=arm,windows=int(df.loc[(model,arm),'n'].sum()),
                skill=v.mean(),lo=lo,hi=hi,better_zero=(v>0).sum(),
                vs_held=diff.mean(),vs_lo=l,vs_hi=r))
    out=pd.DataFrame(out)
    assert out.windows.nunique()==1
    out.to_csv(D/'thigh_transfer.csv',index=False,float_format='%.8g')
    print(out.round(3).to_string(index=False))
if __name__=='__main__':main()
