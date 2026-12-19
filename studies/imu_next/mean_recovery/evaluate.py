"""Paired person-level uncertainty for the fixed P1 configurations and sham."""
from explain import P,G,score,weights,interval,together,COLUMNS,dev,np,pd
from robust import tables,ARMS,METHODS,N
from models import scores

def control():
    rows=[]
    detail=[]
    levels=[]
    for name in ['phone','usc']:
        d=dev if name=='phone' else pd.read_csv(G/'usc/files.csv').query("include==1 and part=='dev'").drop(columns='fold').reset_index(drop=True)
        w=weights(d,2718 if name=='phone' else 14459)
        orig=np.load(P/f'{name}.npz')
        other=np.load(P/f'sham_{name}.npz')
        for key in ('seeds','record'):np.testing.assert_array_equal(orig[key],other[key])
        data=[]
        for src in [orig,other]:
            motion,pred=src['motion'],src['pred']
            if src is orig:motion,pred=motion[:,:,3],pred[:,:,3]
            a=score(d,motion,w,d.class_id.nunique()).mean(1)
            f=score(d,pred[:,:,:,1],w,d.class_id.nunique()).mean(1)
            data.append(np.stack([a,f[:,:,1]-f[:,:,0]],axis=-1))
        diff=data[0]-data[1]
        center=score(d,orig['pred'][:,:,2,:,1],w,d.class_id.nunique()).mean((1,2))
        null=score(d,other['pred'][:,:,:,1],w,d.class_id.nunique()).mean((1,2))
        levels.append([name,*data[1][0].mean(0),*null[0]])
        rows+=together(name+'_posthoc',{'sham_minus_center_D':np.diff(null-center,axis=1)[:,0],
                    'sham_minus_center_other':null[:,0]-center[:,0],'sham_minus_center_own':null[:,1]-center[:,1]})
        rows+=together(name,dict(zip(['motion','D_shift'],diff.mean(1).T)))
        for i in range(4):
            m=np.arange(diff.shape[1])%4==i
            detail.append([name,i,int(m.sum()),*data[1][0,m].mean(0),*diff[0,m].mean(0)])
    save(rows,COLUMNS,'control')
    save(levels,'dataset motion D_shift other own','sham_scores')
    save(detail,'dataset permutation seeds sham_motion sham_D_shift motion_delta D_shift_delta','permutation')

def load(stage,ext,record):
    z=np.load(P/f'{stage}{ext}.npz')
    np.testing.assert_array_equal(z['arms'],ARMS)
    np.testing.assert_array_equal(z['record'],record)
    np.testing.assert_array_equal(z['seeds'],np.arange(N)+{'diag':101,'outer':1101,'pseudo':5101}[stage])
    if stage!='pseudo':np.testing.assert_array_equal(z['methods'],METHODS)
    return z

def save(rows,names,path):
    df=pd.DataFrame(rows,columns=names.split() if type(names)==str else names)
    df.to_csv(P/(path+'.csv'),index=False)
    print(path,df.shape,flush=True)

def diag():
    w=weights(dev,2718)
    rows=[]
    h={}
    for ext in [0,1]:
        pred=load('diag',ext,dev.record)['pred']
        for i,model in enumerate(ARMS):
            f=score(dev,pred[:,:,i],w).mean((1,3))
            D=f[:,:,1]-f[:,:,0]
            for j,condition in enumerate(['natural','shift']):
                h[ext,model,j]=D[:,1,j]-D[:,2,j]
                rows.append([ext,model,condition,*f[0,:,:,j].ravel(),*D[0,:,j],h[ext,model,j][0],*interval(h[ext,model,j])])
    save(rows,'expanded model view base_other base_own rms_other rms_own center_other center_own D_base D_rms D_center H lo hi','sensitivity')
    primary={}
    for i,view in enumerate(['natural','shift']):
        b=h[1,'leaf1',i]
        primary['expand_'+view]=b-h[0,'leaf1',i]
        for m in ['leaf5','split']:primary[m+'_'+view]=h[1,m,i]-b
    save(together('phone',primary),COLUMNS,'sensitivity_tests')

def held():
    dev0,test,hist,transfer=tables()
    transfer=transfer.query("status!='new_person'").reset_index(drop=True)
    ids=pd.concat([test,transfer]).record
    blocks=[load('outer',e,ids)['pred'] for e in [0,1]]
    rows=[]
    tests=[]
    detail=[]
    for name,d,mask in [('main',test,slice(0,512)),('second',transfer,slice(512,None))]:
        w=weights(d,2718)
        values={}
        y=d.class_id.to_numpy()
        for e,block in enumerate(blocks):
            for i,m in enumerate(ARMS):
                p=block[:,:,i,mask]
                f=score(d,p,w).mean(1)
                values[e,m]=f[:,0]
                for j,method in enumerate(METHODS):
                    v=f[:,j]
                    a=p[:,j]==y[:,None]
                    cells=scores(y.repeat(3),p[:,j].reshape(N,-1),15)
                    np.testing.assert_allclose(cells[:,0].mean(),v[0])
                    rows.append([name,e,m,method,v[0],*interval(v),cells[:,0].std(ddof=1),100*a.mean()])
                    if not j:
                        detail.extend([[name,e,m,person,100*a[:,idx].mean()] for person,idx in d.groupby('person').indices.items()])
        b=values[1,'leaf1']
        tests+=together(name,{'leaf5_vs_expanded':values[1,'leaf5']-b,'split_vs_expanded':values[1,'split']-b,
            'expansion':b-values[0,'leaf1'],'split_vs_original':values[1,'split']-values[0,'leaf1']})
    save(rows,'batch expanded model method macro_f1 lo hi seed_sd accuracy','held')
    save(detail,'batch expanded model person accuracy','people')
    save(tests,COLUMNS,'held_tests')

def pseudo():
    d,_,h,_=tables()
    rows=[]
    for ext in [0,1]:
        df=pd.concat([d,h[h.add_to_diagnostic]],ignore_index=True) if ext else d
        z=load('pseudo',ext,df.record)
        p=z['pred']
        for ix in df.groupby('person').indices.values():
            assert (np.sort(z['labels'][:,ix])==np.sort(df.class_id.to_numpy()[ix])).all()
        for i,(y,seed) in enumerate(zip(z['labels'],z['seeds'])):
            val=scores(y.repeat(3),p[i],15)[:,:,0]
            for j,m in enumerate(ARMS):rows.append([ext,m,seed,*val[j],val[j,0]-val[j,1]])
    save(rows,'expanded model seed row record M','pseudo_seeds')
    df=pd.read_csv(P/'pseudo_seeds.csv')
    df.groupby(['expanded','model']).agg(row=('row','mean'),record=('record','mean'),M=('M','mean'),sd=('M','std')).to_csv(P/'pseudo.csv')

if __name__=='__main__':
    import sys
    for stage in sys.argv[1:] or ['control','diag','held','pseudo']:
        {'control':control,'diag':diag,'held':held,'pseudo':pseudo}[stage]()
