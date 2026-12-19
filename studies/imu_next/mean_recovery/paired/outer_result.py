"""Score the frozen routes only. Resample the same users jointly in selection and evaluation."""
from fit_pairs import P,np,pd
from robust import tables
from explain import together,COLUMNS,score
from mathcheck import counts,metric

if __name__=='__main__':
    dev,main,hist,tr=tables()
    second=tr.query("status!='new_person'").reset_index(drop=True)
    z=np.load(P.parent/'outer1.npz')
    np.testing.assert_array_equal(z['record'],pd.concat([main,second]).record)
    np.testing.assert_array_equal(z['seeds'],np.arange(1101,1121))
    rt=np.load(P/'routes.npz')
    np.testing.assert_array_equal(z['methods'][1:],rt['methods'])
    assert z['arms'][1]=='leaf5'
    choice,w,people=rt['chosen'],rt['weights'],rt['people']
    assert choice.shape==(5,len(w),2)
    assert pd.concat([dev,main,second,hist]).groupby('person').fold.nunique().max()==1
    assert set(second.person)<=set(main.person)==set(people)
    rows=[]
    contrasts={}
    both=z['pred'][:,1:,1].swapaxes(0,1)
    for batch,d,sl in [('main',main,slice(0,512)),('second',second,slice(512,None))]:
        p=both[:,:,sl]
        ids=d.groupby('person').fold.first()
        sel=np.isin(people,ids.index)
        np.testing.assert_array_equal(people[sel],ids.index)
        cm=counts(d,p,15)
        sums=np.zeros((len(w),2,len(p[0]),15,2))
        check=np.full_like(p,-1)
        for f in range(5):
            ix=ids.to_numpy()==f
            histo=(w[:,sel][:,ix]@cm[ix].reshape(ix.sum(),-1)).reshape(len(w),*cm.shape[1:])
            sums+=histo[np.arange(len(w))[:,None],choice[f]]
            mask=d.fold.to_numpy()==f
            for policy,idx in enumerate(choice[f,0]):
                check[policy][:,mask]=p[idx][:,mask]
        values=metric(sums).mean(axis=2)
        ref=score(d,check,w[:1,sel]).mean(2)
        np.testing.assert_allclose(values[0],ref[0])
        L=values[:,0]-values[:,1]
        contrasts[batch]=L
        rows.append([batch,len(d),len(ids),*values[0],L[0],(check[0]!=check[1]).sum(),check[0].size,
                    ((choice[:,1:,0]!=choice[:,1:,1]).any(axis=0)).mean()])
    a=pd.DataFrame(rows,columns='batch recordings people natural shift L different decisions bootstrap_any_switch'.split())
    b=pd.DataFrame(together('selection',contrasts),columns=COLUMNS)
    print(a.to_string(index=False),b.to_string(index=False),sep='\n')
    a.to_csv(P/'outer.csv',index=False)
    b.to_csv(P/'outer_tests.csv',index=False)
