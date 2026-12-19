"""Post-hoc same user, class, evaluation side and seed."""
from fit_pairs import P,np,pd
from explain import G,dev,weights,person,together,COLUMNS
from analyze import predictions

def matched(ds):
    mobile=ds=='phone'
    d=dev if mobile else pd.read_csv(G/'usc/files.csv').query("include==1 and part=='dev'").drop(columns='fold').reset_index(drop=True)
    w=weights(d,2718 if mobile else 14459)
    mot,pred,seeds=predictions(ds,5,d)
    y=d.class_id.to_numpy()[:,None]
    miss=mot[:,:,0]!=y
    ok=mot[:,:,2]==y
    ix=np.stack(list(d.groupby(['person','class_id']).indices.values()))
    assert ix.shape==(len(d)//3,3)
    owner=person(d)[ix[:,0]]
    def aggregate(arr):return arr[:,:,ix,:].sum((-1,-2))
    def users(values):return np.bincount(owner,weights=values.sum((0,1)),minlength=w.shape[1])
    A=miss&ok
    B=miss&~ok
    a,b=aggregate(A),aggregate(B)
    pairs=users(a*b)
    keep=pairs>0
    assert (w@pairs).min()>0
    effects={}
    for j,v in enumerate(['natural','shift']):
        change=(pred[:,:,0,1,j]==y).astype(int)-(pred[:,:,0,0,j]==y)
        gainA=users(aggregate(change*A)*b)
        gainB=users(aggregate(change*B)*a)
        effects[v]=100*(w@(gainA-gainB))/(w@pairs)
        individual=(gainA-gainB)[keep]/pairs[keep]
        details.append([ds,v,len(individual),(individual>0).sum(),(individual==0).sum(),(individual<0).sum(),
            int(pairs.sum()),int((a*(b>0)).sum()),int(A.sum()),int((b*(a>0)).sum()),int(B.sum()),
            100*gainA.sum()/pairs.sum(),100*gainB.sum()/pairs.sum(),effects[v][0]])
    effects['change']=effects['shift']-effects['natural']
    return together(ds,effects)

if __name__=='__main__':
    details=[]
    tests=pd.DataFrame(matched('phone')+matched('usc'),columns=COLUMNS)
    table=pd.DataFrame(details,columns='dataset view people higher equal lower pairs A_used A_total B_used B_total A_net B_net delta'.split())
    print(table.round(3).to_string(index=False),tests.round(3).to_string(index=False),sep='\n')
    tests.to_csv(P/'matched_tests.csv',index=False)
    table.to_csv(P/'matched.csv',index=False)
