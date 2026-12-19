"""Descriptive class contribution to expansion and phone rotation. Keep all predictions."""
from robust import tables,P,np,pd
from math import isclose
from sklearn.metrics import f1_score

def per_class(d,p):
    y=d.class_id.to_numpy().repeat(p.shape[-1])
    a=[100*f1_score(y,v,labels=range(15),average=None,zero_division=0) for v in p.reshape(-1,len(y))]
    return np.asarray(a).reshape(*p.shape[:-2],15)

if __name__=='__main__':
    dev,test,h,tr=tables()
    label=dev.groupby('class_id').label.first()
    z=np.load(P/'rotation_phone.npz')
    np.testing.assert_array_equal(z['record'],dev.record)
    f=per_class(dev,z['pred']).mean((1,3))
    rot=pd.DataFrame({'label':label,'seen':(f[1,1:]-f[0,1:]).mean(0),'unseen':f[1,0]-f[0,0],
                      'folds':dev.groupby('class_id').fold.nunique()})
    ref=pd.read_csv(P/'rotation_tests.csv').query("group=='phone'").set_index('contrast')
    for key in ['seen','unseen']:
        assert isclose(rot[key].mean(),ref.loc['direction_'+key,'estimate'])
    print(rot[rot.folds>1][['seen','unseen']].mean())
    rot.to_csv(P/'direction_classes.csv')
    p=[np.load(P/f'outer{e}.npz')['pred'][:,0,0] for e in (0,1)]
    tests=pd.read_csv(P/'held_tests.csv').query("contrast=='expansion'").set_index('group')
    out=[]
    for batch,d,s in [('main',test,slice(0,512)),('second',tr[tr.status!='new_person'],slice(512,None))]:
        a,b=[per_class(d,x[:,s]).mean(0) for x in p]
        assert isclose((b-a).mean(),tests.loc[batch,'estimate'])
        out.append(pd.DataFrame({'batch':batch,'label':label,'people':d.groupby('class_id').person.nunique(),
                                 'records':d.groupby('class_id').size(),'original':a,'expanded':b,'change':b-a}))
    pd.concat(out).to_csv(P/'expansion_classes.csv')
