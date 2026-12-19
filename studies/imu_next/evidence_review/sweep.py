"""Recalculate contrasts from hard decisions. Each estimand keeps its own cohort and order."""
from cohorts import P,M,G,R,D,read,np,pd
from sklearn.metrics import f1_score

rows,people,classes=[],[],[]
def pred(f,d,key='pred'):
    with np.load(f) as z:
        if 'record' in z:np.testing.assert_array_equal(z['record'],d.record)
        return z[key]

def counts(x):
    x=np.round(x,9)
    return [int((x>0).sum()),int((x==0).sum()),int((x<0).sum())]

def summarize(name,d,k,terms,reference=None):
    """Terms are (signed coefficient, prediction with last axes seed, record, window)."""
    users,ix=np.unique(d.person,return_inverse=True)
    byclass=np.zeros(k)
    recall=np.zeros(k)
    byuser=np.zeros(len(users))
    loo=byuser.copy()
    seedgap=0
    assert d.class_id.between(0,k-1).all()
    assert abs(sum(c for c,_ in terms))<1e-10
    shape=terms[0][1].shape
    for c,q in terms:
        assert q.shape==shape and q.shape[-2]==len(d) and q.min()>=0 and q.max()<k
        n,slots=q.shape[-3],q.shape[-1]
        assert n in [1,20,30,40,42],(name,q.shape)
        y=np.repeat(d.class_id.to_numpy(),slots).astype(int)
        person=np.repeat(ix,slots)
        u=len(users)
        m=q.reshape(-1,len(y)).astype(int)
        key=k*(person+np.arange(len(m))[:,None]*u)
        def hist(x):
            return np.bincount(x.ravel(),minlength=len(m)*u*k).reshape(-1,u,k)
        correct=m==y
        tp=hist((key+m)[correct])
        den=hist(key+m)+hist(key+y)
        a,b=tp.sum(1),den.sum(1)
        f=200*a/np.maximum(b,1)
        np.testing.assert_allclose(f[0],100*f1_score(y,m[0],labels=np.arange(k),average=None,zero_division=0),atol=1e-9)
        byclass+=c*f.mean(0)
        recall+=c*100*a.mean(0)/np.maximum(1,np.bincount(y,minlength=k))
        byuser+=c*100*tp.sum(-1).mean(0)/np.bincount(person)
        loo+=c*(200*(a[:,None]-tp)/np.maximum(b[:,None]-den,1)).mean((0,2))
        seedgap=seedgap+c*f.reshape(-1,n,k).mean((0,2))
    assert np.isclose(byclass.mean(),seedgap.mean())
    if reference is not None:assert abs(byclass.mean()-reference)<.011,(name,byclass.mean(),reference)
    valid=np.bincount(d.class_id,minlength=k)>0
    freq=np.bincount(d.class_id,minlength=k)/len(d)
    pooled=freq@recall
    np.testing.assert_allclose(pooled,np.average(byuser,weights=np.bincount(ix)),atol=1e-9)
    rows.append([name,len(d),slots,u,k,valid.sum(),n,byclass.mean(),byuser.mean(),np.median(byuser),
                 *counts(byuser),*counts(byclass[valid]),*counts(seedgap),loo.min(),loo.max(),pooled,recall.mean()])
    people.extend([[name,user,a,l] for user,a,l in zip(users,byuser,loo)])
    classes.extend([[name,i,int((d.class_id==i).sum()),v,v/k,recall[i],freq[i]*recall[i]] for i,v in enumerate(byclass)])

def diff(name,d,k,a,b,ref=None):
    summarize(name,d,k,[(1,a),(-1,b)],ref)

def interaction(name,d,k,x,ref=None):
    # x [method, condition, ..., seed, record, window]. Method gap in condition 1 minus gap in 0.
    summarize(name,d,k,[(1,x[0,1]),(-1,x[1,1]),(-1,x[0,0]),(1,x[1,0])],ref)

def net(name,d,k,x,ref=None):
    # x [method, source, position, ..., seed, record, window]. Change for source 0 minus source 1.
    summarize(name,d,k,[(sign,x[i,j,h]) for i in range(2) for j in range(2) for h in range(2)
                        for sign in [(-1)**(i+j+1-h)]],ref)

allrec=read(M/'records.csv')
dev,test=[allrec[allrec.part==x].reset_index(drop=True) for x in ['dev','locked']]
fi=read(G/'fihi/records.csv')
us_all=read(G/'usc/files.csv').query('include==1')
us=us_all.query("part=='dev'").reset_index(drop=True)
fresh=read(G/'fresh.csv')
repeat=read(G/'followup/test.csv')

def source():
    x=pred(M/'diagnostics/crossed_trees128.npz',dev).transpose(2,3,4,0,1,5,6)[:,:,[0,3]]
    net('phone_E_native-g',dev,15,x[:,[0,3]],3.74)
    net('phone_S_native-g',dev,15,x[:,2:],8.41)
    y=pred(G/'fihi/movement.npz',fi).swapaxes(0,1)
    net('FiHi_E_raw-center',fi,20,y[:,:2],-16.26)
    net('FiHi_S_raw-center',fi,20,y[:,[2,1]],-15.15)
    for key,t,k in [('phone',dev,15),('fihi',fi,20)]:
        y=pred(G/f'p0/cross/{key}.npz',t).transpose(1,2,3,0,4,5)
        net(key+'_S_SVC',t,k,y[:,:,:,:,None],4.60 if key=='phone' else 2.24)
    y=pred(G/'p1/diagnostic.npz',dev).transpose(2,3,4,0,1,5,6)
    net('phone_S_expanded',dev,15,y,6.03)
    y=pred(G/'usc/move.npz',us).transpose(1,3,4,2,0,5,6)
    net('USC_E_raw-center',us,12,y,-6.11)
    y=pred(M/'width/predictions/inner_-1.npz',dev).transpose(2,4,0,1,3,5,6)
    net('phone_E_width_native-g',dev,15,y[:2,:,:2],3.40)
    y=pred(R/'natural.npz',dev,'development').transpose(0,4,1,2,3,5,6)
    net('phone_E_width_g-center',dev,15,y,-10.20)
    z=pred(P.parent/'stat_review/reverse.npz',dev)
    for label,t,k,pairs in [('phone',dev,15,[(0,1,'native-g'),(1,3,'g-center'),(2,3,'rms-center')]),('USC',us,12,[(0,1,'raw-center'),(2,1,'rms-center')])]:
        a=pred(R/('phone_leaf1.npz' if k==15 else 'usc_leaf1.npz'),t)
        if k==15:a=np.concatenate([z,a],axis=2)
        for i,l,pair in pairs:
            for j,cond in enumerate(['original','high','wide']):
                x=a[:,:,:,:,j][:,:,[i,l]].transpose(2,3,0,1,4,5)
                interaction(f'{label}_H_leaf1_{pair}_{cond}',t,k,x)
        b=pred(D/'paired'/('phone.npz' if k==15 else 'usc.npz'),t)
        # RMS minus centered, high minus original, own minus other.
        net(label+'_H_leaf5_high-original',t,k,b[:,:,:2].transpose(2,4,3,0,1,5,6)[::-1,::-1],
            -3.46 if k==15 else -2.88)
        for j,cond in enumerate(['original','high']):
            x=b[:,:,:,:,j][:,:,[1,0]].transpose(2,3,0,1,4,5)
            interaction(f'{label}_H_leaf5_rms-center_{cond}',t,k,x,(-4.57 if k==15 else -2.88) if j else None)
        mot=pred(D/'paired'/('phone.npz' if k==15 else 'usc.npz'),t,'motion')
        diff(label+'_direction_motion',t,k,mot[:,:,2],mot[:,:,0])
    for e in [0,1]:
        a=pred(D/f'diag{e}.npz',dev)
        for i,m in enumerate(['leaf1','leaf5','split']):
            for j,v in enumerate(['original','high']):
                interaction(f'phone_H_{m}_rms-center_{v}_20_ext{e}',dev,15,a[:,1:,i,:,:,j].transpose(1,3,2,0,4,5))

def external():
    file=G/'p0/phone/outer.npz'
    x=pred(file,test)
    diff('locked_unseen_g-native',test,15,x[1],x[0],.43)
    diff('locked_unseen_inner-native',test,15,pred(file,test,'selected'),x[0],.66)
    a=pred(G/'p0/phone/coverage.npz',test)
    b=pred(G/'p1/outer.npz',test)
    diff('locked_unseen_expand_native',test,15,b[0],x[0],5.10)
    diff('locked_unseen_expand_g',test,15,a,x[1],4.47)
    diff('locked_unseen_expanded_g-shuffle',test,15,a,b[1])
    v=pred(M/'predictions/outer_-1.npz',test)[0]
    diff('locked_known_g-native',test,15,v[1],v[0],.62)
    bridge=pred(M/'transfer/bridge.npz',test,'old_pred')
    meta=read(M/'transfer/tests.csv')
    use=meta.status.to_numpy()!='new_person'
    new=meta[use].reset_index(drop=True)
    assert len(new)==412
    tran=pred(M/'transfer/regular.npz',meta)[:,:,:,use,:]
    for i,m in enumerate(['known','unseen']):
        diff(f'bridge_{m}_g-native',test,15,bridge[i,:,0],bridge[i,:,1],[.79,.42][i])
        diff(f'transfer_{m}_g-native',new,15,tran[i,:,0],tran[i,:,1],[-1.60,-.15][i])
        diff(f'transfer_{m}_g-shuffle',new,15,tran[i,:,0],tran[i,:,2])
    both=pd.concat([test,new],ignore_index=True)
    a,b=[pred(D/f'outer{i}.npz',both) for i in [0,1]]
    routes=np.load(D/'paired/routes.npz')
    np.testing.assert_array_equal(routes['methods'],['rms','center'])
    assert routes['chosen'].shape==(5,2001,2) and not np.any(routes['chosen'])
    for j,(name,t,index) in enumerate([('locked',test,slice(512)),('transfer',new,slice(512,None))]):
        v=b[:,:,:,index,:]
        rms=v[:,1,1]
        scores=[100*f1_score(np.repeat(t.class_id,3),p.ravel(),labels=np.arange(15),average='macro',zero_division=0) for p in rms]
        assert abs(np.mean(scores)-[23.44,21.81][j])<.005
        diff(name+'_expanded_leaf5_rms-center',t,15,v[:,1,1],v[:,2,1],[-.52,.72][j])
        for mid,method in enumerate(['base','rms','center']):
            diff(name+'_expanded_'+method+'_leaf5-leaf1',t,15,v[:,mid,1],v[:,mid,0])
        diff(name+'_expanded_base_split-leaf1',t,15,v[:,0,2],v[:,0,0])
        diff(name+'_base_leaf1_expansion',t,15,v[:,0,0],a[:,0,0,index,:])
    q=pred(G/'fihi/outer.npz',fi)
    diff('FiHi_unseen_raw-center',fi,20,*q,3.53)
    u=pred(G/'pred_unseen.npz',fresh)
    v=pred(G/'pred_expanded.npz',fresh)
    w=pred(G/'followup/repeat.npz',repeat)
    combined=pd.concat([fresh,repeat],ignore_index=True)
    balance=pred(G/'phone_balance/predictions.npz',combined)[0]
    for j,(tag,t,y,ext,ids,index) in enumerate([('fresh',fresh,u,v[0],[10,5,6],slice(500)),('repeat',repeat,w,w[4],[1,3,5],slice(500,None))]):
        tuned,spread,shuffle=ids
        diff(tag+'_tuned-leaf1',t,15,y[tuned],y[0],[-.58,.79][j])
        diff(tag+'_spread-single',t,15,y[spread],y[spread-1])
        diff(tag+'_leaf1_expansion',t,15,ext,y[0])
        diff(tag+'_leaf1-shuffle',t,15,y[0],y[shuffle])
        diff(tag+'_broad-concentrated',t,15,balance[1,0,:,index,:],balance[0,0,:,index,:])
    ut=us_all.query("part=='test'").reset_index(drop=True)
    for tag,k,raw,ref in [('usc',12,us_all,10.34),('utd',27,read(G/'sampling/events.csv'),7.37)]:
        t=pd.concat([raw[raw.part==part] for part in ['dev','test']],ignore_index=True)
        mask=t.part.to_numpy()=='test'
        q=pred(G/f'balance/{tag}_pred.npz',t)
        diff(tag+'_all_six-mixed_pairs',t[mask],k,q[3][:,mask],q[2][:,mask],ref)
    for m,y in zip(['known','unseen'],pred(G/'usc/main_predictions.npz',ut)):
        for i,l,pair in [(0,6,'leaf1-shuffle'),(5,4,'spread-single'),(1,0,'leaf5-leaf1')]:
            diff('USC_'+m+'_'+pair,ut,12,y[i],y[l])

def historical():
    arch=np.load(P.parent/'acoustic_reuse_20261210/predictions.npz')
    t=pd.DataFrame(dict(person=arch['person'],class_id=arch['truth']))
    for name,x in zip(arch['models'],arch['predictions']):
        same=np.stack([x[...,7,:],x[...,1,:]],axis=1)
        foreign=np.stack([x[...,10,:],x[...,8,:]],axis=1)
        net('acoustic_'+name,t,15,np.stack([same,foreign],axis=1)[...,None],6.31 if name=='extra8' else 3.59)
    root=M/'uci_control'
    for j,tag in enumerate(['train','test']):
        z=np.load(root/f'{tag}_all.npz')
        d=pd.DataFrame(dict(person=z['subject'],class_id=z['labels'][0,0]))
        def fetch(file):
            with np.load(file) as a:
                np.testing.assert_array_equal(a['first_row'],z['first_row'])
                assert (a['labels'][0]==d.class_id.to_numpy()).all()
                return a['pred'][0,1]
        h0,h1=[fetch(root/f'{tag}_half{h}.npz') for h in [0,1]]
        mix=np.concatenate([fetch(root/f'mixed_{tag}_{s}.npz') for s in ['01','21']],axis=-3)
        for name,p in [('all',fetch(root/f'{tag}_all.npz')),('unseen_chain',np.where(z['half']==1,h0,h1)),('mixed',mix)]:
            q=np.moveaxis(p[...,::-1,:],-2,1)[...,None]
            interaction(f'UCI_{tag}_{name}',d,6,q,{'all':[-7.92,-4.59],'mixed':[-.48,-1.78]}.get(name,[None,None])[j])

def export():
    a=pd.DataFrame(rows,columns='contrast recordings slots people classes present seeds macro_f1 mean_person median_person p_pos p_tie p_neg c_pos c_tie c_neg seed_pos seed_tie seed_neg omit_min omit_max pooled_accuracy macro_recall'.split())
    assert a.contrast.is_unique
    for col,base in [('p','people'),('c','present'),('seed','seeds')]:
        assert (a[[col+'_'+s for s in ['pos','tie','neg']]].sum(axis=1)==a[base]).all()
    a.to_csv(P/'effects.csv',index=False)
    for key,data,header in [('person',people,'contrast person accuracy omit_f1'),('class',classes,'contrast class_id recordings f1 contribution recall accuracy_contribution')]:
        pd.DataFrame(data,columns=header.split()).to_csv(P/(key+'.csv'),index=False)
    print(len(rows),'contrasts',len(people),'person entries',len(classes),'class entries')

if __name__=='__main__':
    source()
    external()
    historical()
    export()
