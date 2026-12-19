"""Separate negative controls, outer policy audit and person-level checks."""
from sweep import P,M,G,D,read,np,pd,dev,us,pred,counts,f1_score

def memory():
    rows=[]
    def one(panel,arm,d,y,folds,q,k):
        n,r=y.shape
        assert r==len(d) and q.shape==folds.shape==(n,2,r*3)
        overlap=np.ptp(folds.reshape(n,2,r,3),axis=-1)>0
        assert not overlap[:,1].any() and overlap[:,0].any(axis=1).all()
        y=y.repeat(3,axis=1)
        scores=np.array([[100*f1_score(t,a,labels=range(k),average='macro',zero_division=0) for a in pair] for t,pair in zip(y,q)])
        delta=scores[:,0]-scores[:,1]
        rows.append([panel,arm,r,n,100*overlap[:,0].mean(),*scores.mean(0),delta.mean(),*counts(delta)])
    h=read(G/'p1/history_roles.csv').query('add_to_diagnostic')
    for i,t in enumerate([dev,pd.concat([dev,h],ignore_index=True)]):
        z=np.load(D/f'pseudo{i}.npz')
        np.testing.assert_array_equal(z['record'],t.record)
        for j,model in enumerate(z['arms']):
            one('phone_base_ext'+str(i),model,t,z['labels'],z['folds'],z['pred'][:,j],15)
    z=np.load(G/'capacity/predictions.npz')
    np.testing.assert_array_equal(z['record'],dev.record)
    for j,w in enumerate(z['widths']):
        for i,model in enumerate(z['models']):
            one('phone_width'+str(w),model,dev,z['tags'][:,1],z['folds'],z['pred'][:,:,j,1,i],15)
    z=np.load(G/'usc/splits.npz')
    np.testing.assert_array_equal(z['record'],us.record)
    for i,model in enumerate(z['columns'][4:],4):
        one('usc',model,us,z['shuffle'],z['folds'][:2].transpose(1,0,2),z['pred'][:2,:,i].swapaxes(0,1).reshape(30,2,-1),12)
    df=pd.DataFrame(rows,columns='design model recordings seeds pct_row_cross row record M positive tie negative'.split())
    ref=read(D/'pseudo.csv').sort_values(['expanded','model'])
    np.testing.assert_allclose(df[:10].sort_values(['design','model'])[['row','record','M']],ref[['row','record','M']])
    np.testing.assert_allclose(df.iloc[-1][['row','record']].astype(float),[74.05,6.89],atol=.005)
    df.to_csv(P/'memory.csv',index=False)

def policy():
    root=D/'paired'
    z=np.load(root/'routes.npz')
    users=z['people']
    np.testing.assert_array_equal(users,np.unique(dev.person))
    rows=[]
    for fold in range(5):
        d=dev[dev.fold!=fold]
        x=pred(root/f'inner{fold}.npz',d)
        w=z['weights'][:,np.isin(users,d.person)]
        assert x.shape==(2,20,2,2,len(d),2) and np.all(w[0]==1)
        scores=rescored(d,x,15,w)[0].mean((2,3))
        np.testing.assert_array_equal(scores.argmax(1),z['chosen'][fold])
        for j,view in enumerate(['natural','shift']):
            gap=scores[:,0,j]-scores[:,1,j]
            rows.append([fold,view,*scores[0,:,j],gap[0],gap[1:].min(),(gap[1:]==0).sum(),(gap[1:]<0).sum()])
    out=pd.DataFrame(rows,columns='fold view rms center gap minimum_resampled_gap ties center_wins'.split())
    np.testing.assert_allclose(out[['rms','center','gap']],read(root/'choices.csv')[['rms','center','gap']])
    out.to_csv(P/'choice.csv',index=False)

def participants():
    detail=read(P/'person.csv').pivot(index='person',columns='contrast',values='accuracy')
    diag=read(P/'diagnostic/people.csv')
    paired=read(D/'paired/individual.csv')
    out=[]
    for label in ['phone','USC']:
        ds=label.lower()
        a=paired[paired.dataset==ds].set_index('person')
        f=diag[diag.dataset==ds].set_index('person').reindex(a.index)
        np.testing.assert_allclose(f.g5_f5,a.net,atol=1e-9)
        gain=detail.loc[a.index,[f'{label}_H_leaf{leaf}_rms-center_high' for leaf in [1,5]]]
        np.testing.assert_allclose(gain.iloc[:,1],a.H,atol=1e-9)
        b=pd.DataFrame(dict(dataset=ds,leaf1_extra=-gain.iloc[:,0],leaf5_extra=-a.H,
              leaf1_AB=f.g1_f1,leaf5_AB=a.net,first_half_extra=-a.H_first,last_half_extra=-a.H_last))
        out.append(b.reset_index())
    pd.concat(out).to_csv(P/'linked.csv',index=False)

def rescored(d,x,k,w):
    # Last two axes identify recording and window. Last leading axis groups positions or arms.
    p=x.reshape(-1,len(d)*x.shape[-1]).astype(int)
    y=d.class_id.to_numpy().repeat(x.shape[-1])
    per=np.unique(d.person,return_inverse=True)[1].repeat(x.shape[-1])
    assert w.shape[1]==per.max()+1 and np.all(w[0]==1)
    ix=(per+np.arange(len(p))[:,None]*w.shape[1])*k
    def hist(idx):
        bins=np.bincount(idx.ravel(),minlength=len(p)*w.shape[1]*k)
        return bins.reshape(len(p),w.shape[1],k).swapaxes(0,1).reshape(w.shape[1],-1)
    tp=hist((ix+p)[p==y])
    den=hist(ix+y)+hist(ix+p)
    def batch(a):
        num=(a@tp).reshape(-1,*x.shape[:-2],k)
        total=(a@den).reshape(num.shape)
        return np.stack([(200*num/np.maximum(total,1)).mean(-1),200*num.sum(-1)/total.sum(-1)])
    return np.concatenate([batch(a) for a in np.array_split(w,32)],axis=1)

def intervals():
    output=[]
    def report(family,names,values):
        v=np.column_stack(values)
        width=np.quantile(np.max(np.abs(v[1:]-v[0]),axis=1),.95)
        for name,col in zip(names,v.T):
            output.append([family,name,col[0],*np.quantile(col[1:],[.025,.975]),col[0]-width,col[0]+width])
    ref=read(P/'effects.csv').set_index('contrast')
    paired=D/'paired'
    z=np.load(paired/'routes.npz')
    for ds,t,k in [('phone',dev,15),('USC',us,12)]:
        if ds=='phone':w=z['weights']
        else:w=np.vstack([np.ones(14),np.random.default_rng(14459).multinomial(14,[1/14]*14,2000)])
        x=pred(paired/(ds.lower()+'.npz'),t)[:,:,:2]
        f=rescored(t,x,k,w)[0].mean((1,2))
        h=(f[:,1,1]-f[:,1,0])-(f[:,0,1]-f[:,0,0])
        np.testing.assert_allclose(h[0],ref.loc[[ds+'_H_leaf5_rms-center_'+v for v in ['original','high']],'macro_f1'])
        report(ds,['H_original','H_high','H_high_minus_original'],[h[:,0],h[:,1],h[:,1]-h[:,0]])
    new=read(M/'transfer/tests.csv').query("status!='new_person'")
    from sweep import test
    b=pred(D/'outer1.npz',pd.concat([test,new]))[:,1,:2]
    names=[]
    values=[]
    for name,t,q in [('locked',test,b[:,:,:512]),('transfer',new,b[:,:,512:])]:
        w=z['weights'][:,np.isin(z['people'],t.person)]
        f=rescored(t,q,15,w).mean(2)
        gain=f[:,:,1]-f[:,:,0]
        for metric,a in zip(['macro_f1','pooled_accuracy'],gain):
            np.testing.assert_allclose(a[0],ref.loc[name+'_expanded_rms_leaf5-leaf1',metric])
            names.append(name+'_'+metric)
            values.append(a)
    report('RMS_leaf5_minus_leaf1',names,values)
    pd.DataFrame(output,columns='family contrast estimate lo hi joint_lo joint_hi'.split()).to_csv(P/'intervals.csv',index=False)

def omit_pairs():
    """Descriptive stress test. Exclude true activities and rescore the remaining labels, no refit."""
    from itertools import combinations
    output=[]
    labels=read(D/'paired/classes.csv')
    ref=read(P/'person.csv')
    for ds,t,k in [('phone',dev,15),('usc',us,12)]:
        names=labels[labels.dataset==ds].sort_values('class_id')
        x=pred(D/'paired'/(ds+'.npz'),t)[:,:,:2,:,1].reshape(-1,2,2,len(t)*2).astype(int)
        y=t.class_id.to_numpy().repeat(2)
        subjects,i=np.unique(t.person,return_inverse=True)
        ind=i.repeat(2)
        # Confusion counts by true label and predicted label.
        m=x.reshape(-1,len(y))
        cm=np.bincount((np.arange(len(m))[:,None]*k*k+y*k+m).ravel(),
                       minlength=len(m)*k*k).reshape(-1,2,2,k,k)
        def H(q):
            return ((q[:,1,1]-q[:,1,0])-(q[:,0,1]-q[:,0,0])).mean(0)
        personal=100*H((x==y).astype(float))
        def score(excluded):
            keep=~np.isin(np.arange(k),excluded)
            c=cm[...,keep,:]
            denom=c.sum(-1)+c[...,keep].sum(-2)
            f=200*np.diagonal(c[...,keep],axis1=-2,axis2=-1)/np.maximum(1,denom)
            use=keep[y]
            n=np.bincount(ind[use],minlength=len(subjects))
            gain=np.bincount(ind[use],weights=personal[use],minlength=len(subjects))/np.maximum(1,n)
            return H(f),gain[n>0]
        full,acc=score([])
        np.testing.assert_allclose(full,names.H,atol=1e-9)
        tag=('phone' if ds=='phone' else 'USC')+'_H_leaf5_rms-center_high'
        np.testing.assert_allclose(acc,ref.loc[ref.contrast==tag].sort_values('person').accuracy,atol=1e-9)
        for pair in combinations(range(k),2):
            f,g=score(pair)
            output.append([ds,*names.label.iloc[list(pair)],full[list(pair)].sum()/k,f.mean(),
                           len(g),*counts(g)])
    pd.DataFrame(output,columns='dataset omitted_1 omitted_2 full_contribution H_remaining people rms_more tie center_more'.split()).to_csv(P/'omit_pairs.csv',index=False)

def posture():
    """Partition changes in correct sit/stand decisions by the class of the wrong answer."""
    x=D/'paired/usc.npz'
    labels=read(D/'paired/classes.csv').query("dataset=='usc'").set_index('class_id').label
    assert labels[7]=='sit' and labels[8]=='stand'
    motions=pred(x,us,'motion')
    fused=pred(x,us)
    transitions=[('motion_direction',motions[:,:,0],motions[:,:,2])]
    for i,method in enumerate(['center','rms']):
        transitions.append((method+'_own',fused[:,:,i,0,1],fused[:,:,i,1,1]))
    output=[]
    errors=[]
    for target in (7,8):
        other=15-target
        mask=us.class_id.to_numpy()==target
        for name,old,new in transitions:
            a,b=old[:,:,mask],new[:,:,mask]
            hit=(b==target)&(a!=target)
            loss=(b!=target)&(a==target)
            mutual=int((hit&(a==other)).sum())-int((loss&(b==other)).sum())
            gain=int(hit.sum())-int(loss.sum())
            delta=np.bincount(a[hit].astype(int),minlength=12)-np.bincount(b[loss].astype(int),minlength=12)
            assert delta.sum()==gain and delta[other]==mutual
            errors.extend([[labels[target],name,labels[j],v] for j,v in enumerate(delta) if j!=target])
            g=((b==target).astype(int)-(a==target)).mean((0,1,3))
            signs=pd.Series(g).groupby(us.person.to_numpy()[mask]).mean()
            assert gain==int((b==target).sum())-int((a==target).sum())
            output.append([labels[target],name,mask.sum(),a.size,(a!=target).sum(),hit.sum(),loss.sum(),
                           mutual,gain-mutual,100*gain/a.size,*counts(signs)])
    table=pd.DataFrame(output,columns='truth contrast recordings decisions initial_errors repaired harmed net_other_posture net_rest delta_recall p_pos p_tie p_neg'.split())
    parts=[]
    for target,t in table.groupby('truth'):
        g=t.set_index('contrast').loc[['center_own','rms_own']]
        q=g.initial_errors/g.decisions
        r=g.repaired/g.initial_errors
        b=g.harmed/(g.decisions-g.initial_errors)
        change=lambda x:x.iloc[0]-x.iloc[1]
        values=100*np.array([(r.mean()+b.mean())*change(q),q.mean()*change(r),-(1-q.mean())*change(b)])
        np.testing.assert_allclose(values.sum(),change(g.delta_recall))
        parts.append([target,*values,values.sum()])
    pd.DataFrame(parts,columns='truth room repair damage extra_recall'.split()).to_csv(P/'posture_parts.csv',index=False)
    table.to_csv(P/'posture.csv',index=False)
    pd.DataFrame(errors,columns='truth contrast wrong_label net_repairs'.split()).to_csv(P/'posture_errors.csv',index=False)

if __name__=='__main__':
    memory()
    policy()
    participants()
    intervals()
    omit_pairs()
    posture()
