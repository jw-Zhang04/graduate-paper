"""Same-window direction rescue and alternative-error group; people are the sampling units."""
from fit_pairs import P,METHODS,np,pd
from explain import G,score,weights,dev,person,together,COLUMNS,interval

def predictions(ds,leaf,d):
    z=np.load((P if leaf==5 else P.parent)/f'{ds}.npz')
    np.testing.assert_array_equal(z['record'],d.record)
    if leaf==5:
        np.testing.assert_array_equal(z['methods'],METHODS)
        return z['motion'],z['pred'],z['seeds']
    perm=np.load(P.parent/f'sham_{ds}.npz')
    for key in ['record','seeds']:np.testing.assert_array_equal(z[key],perm[key])
    def both(key):
        return np.concatenate([z[key][:,:,[2,1,3]],perm[key][:,:,None]],axis=2)
    return both('motion'),both('pred')[:,:,:,:,:2],z['seeds']

def run(ds,leaf):
    mobile=ds=='phone'
    d=dev if mobile else pd.read_csv(G/'usc/files.csv').query("include==1 and part=='dev'").drop(columns='fold').reset_index(drop=True)
    w=weights(d,2718 if mobile else 14459)
    k=d.class_id.nunique()
    motion,pred,seeds=predictions(ds,leaf,d)
    np.testing.assert_array_equal(seeds,np.arange(101,141) if mobile else np.arange(7201,7231))
    mo=score(d,motion,w,k).mean((1,2))
    f=score(d,pred,w,k).mean((1,2))
    D=f[:,:,1]-f[:,:,0]
    tag=[ds,leaf]
    for i,m in enumerate(METHODS):
        for j,v in enumerate(['natural','shift']):
            levels.append([*tag,m,v,mo[0,i],*f[0,i,:,j],D[0,i,j]])
    contrasts={'motion_dir':mo[:,2]-mo[:,0],'D_dir':D[:,2,1]-D[:,0,1],'H':D[:,1,1]-D[:,0,1]}
    y=d.class_id.to_numpy()[:,None]
    miss=motion[:,:,0]!=y
    recovered=motion[:,:,2]==y
    people=np.unique(d.person)
    def by_person(mask):
        return np.bincount(person(d),weights=mask.sum(axis=(0,1,3)),minlength=len(people)).astype(int)
    for j,v in enumerate(['natural','shift']):
        old=pred[:,:,0,0,j]==y
        new=pred[:,:,0,1,j]==y
        quantities=[]
        for a,group in [('A',miss & recovered),('B',miss & ~recovered)]:
            counts=np.stack([by_person(group & z) for z in [miss,old,~old & new,old & ~new]],axis=1)
            n,base,gain,loss=(w@counts).T
            assert n.min()>0 and (base+gain<=n).all() and (loss<=base).all()
            net=100*(gain-loss)/n
            np.testing.assert_array_equal(w@by_person(group & new),base+gain-loss)
            persons.append(pd.DataFrame(dict(dataset=ds,leaf=leaf,view=v,group=a,person=people,
                n=counts[:,0],base=counts[:,1],gain=counts[:,2],loss=counts[:,3])))
            rates.append([*tag,v,a,(counts[:,0]>0).sum(),group.any((0,1)).sum(),*counts.sum(0),
                          100*base[0]/n[0],100*gain[0]/n[0],100*loss[0]/n[0],net[0],100*gain[0]/(n[0]-base[0])])
            quantities.append((net,counts))
        (A,ca),(B,cb)=quantities
        assert ca[:,0].sum()+cb[:,0].sum()==miss.sum()
        contrasts['net_'+v]=A-B
        keep=(ca[:,0]>0)&(cb[:,0]>0)
        def personal(c):return 100*(c[keep,2]-c[keep,3])/c[keep,0]
        delta=personal(ca)-personal(cb)
        per.append([*tag,v,len(delta),(delta>0).sum(),(delta==0).sum(),(delta<0).sum(),delta.mean(),np.median(delta)])
        for s,seed in enumerate(seeds):
            def gain(group):
                return 100*(new[:,s][group].mean()-old[:,s][group].mean())
            gap=gain(miss[:,s]&recovered[:,s])-gain(miss[:,s]&~recovered[:,s])
            byseed.append([*tag,v,seed,gap])
    contrasts['net_change']=contrasts['net_shift']-contrasts['net_natural']
    tests.extend(together(f'{ds}_leaf{leaf}',contrasts))
    print(ds,leaf,{key:round(x[0],2) for key,x in contrasts.items()},flush=True)

if __name__=='__main__':
    levels,tests,rates,persons,per,byseed=[],[],[],[],[],[]
    for ds in ['phone','usc']:
        for leaf in [5,1]:run(ds,leaf)
    for file,rows,cols in [
        ('levels',levels,'dataset leaf method view motion other own D'),
        ('changes',rates,'dataset leaf view group people unique_windows n base gain loss base_pct gain_pct loss_pct net_pct among_wrong_pct'),
        ('tests',tests,' '.join(COLUMNS)),
        ('personal_sign',per,'dataset leaf view n higher equal lower mean median'),
        ('seed_differences',byseed,'dataset leaf view seed net_difference')]:
        pd.DataFrame(rows,columns=cols.split()).to_csv(P/(file+'.csv'),index=False)
    pd.concat(persons).to_csv(P/'by_person.csv',index=False)
