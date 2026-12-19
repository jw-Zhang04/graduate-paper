"""Score additional natural pairing and model-specific centering effects."""
from report import P,ALG,weights,dev,test,read,np,pd,group,cells,compare,summary,score

if __name__=='__main__':
    w=weights(dev,2718)
    effects={}
    for name in ALG[1:]:
        a,ma,sa=read(P/f'phone_{name}.npz',dev)
        b,mb,sb=read(P/f'extra_{name}.npz',dev)
        assert ma==['native','g'] and mb==['center']
        np.testing.assert_array_equal(sa,sb)
        h=group(name,dev,w,15,np.concatenate([a[:,:,1:],b],axis=2),['g','center'],sa,[('g','center')])
        for k in ['natural','shift']:effects[name+'_'+k]=h['g-center_'+k]
    compare('added_capacity',effects)
    z=np.load(P/'natural.npz')
    np.testing.assert_array_equal(z['dev'],dev.record)
    np.testing.assert_array_equal(z['test'],test.record)
    f=score(dev,z['development'],w).mean((3,4))
    o=score(test,z['held'],w).mean(3)
    gaps=f[:,0]-f[:,1]
    changes=gaps[:,1]-gaps[:,0]
    rows=[]
    v={}
    for i,width in enumerate([84,168]):
        for j,view in enumerate(['A','B','unseen']):
            vals=f[:,:,i,j] if j<2 else o[:,:,i]
            gap=vals[:,0]-vals[:,1]
            rows.append([width,view,*vals[0],gap[0]])
            if j==2:v[view+str(width)]=gap
    v.update(A_change=changes[:,0],B_change=changes[:,1],E=changes[:,0]-changes[:,1])
    compare('natural',v)
    pd.DataFrame(rows,columns='width view g center gap'.split()).to_csv(P/'natural_cells.csv',index=False)
    pd.DataFrame(cells,columns=pd.read_csv(P/'cells.csv').columns).to_csv(P/'additional_cells.csv',index=False)
    pd.DataFrame(summary,columns=pd.read_csv(P/'paired.csv').columns).to_csv(P/'additional_paired.csv',index=False)
