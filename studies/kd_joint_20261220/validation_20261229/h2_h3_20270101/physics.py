"""Rigid phone kinematics. Convention: R maps phone coordinates to the initial frame."""
from check import V,D,R,zipfile,np,pd,auc
from motion import spectrum
from validation_20261229.collection_check import evaluation
from scipy.spatial.transform import Rotation

def rotate(w):
    step=Rotation.from_rotvec(((w[:,:-1]+w[:,1:])*.01).reshape(-1,3)).as_matrix()
    step=step.reshape(len(w),-1,3,3)
    r=np.empty((len(w),100,3,3))
    r[:,0]=np.eye(3)
    for j in range(99):r[:,j+1]=r[:,j]@step[:,j]
    np.testing.assert_allclose(np.linalg.det(r),1,atol=1e-9)
    return r

def band(x):
    pw=(abs(spectrum(x.transpose(0,2,1)))**2).sum(1)
    return pw[:,1:4].sum(1)/pw[:,1:].sum(1)

def angle(x,y):
    return np.degrees(np.arccos(np.clip((x*y).sum(-1)/
                   (np.linalg.norm(x,axis=-1)*np.linalg.norm(y,axis=-1)),-1,1)))

def main():
    t=evaluation('MOT').query('y in (0,1)').reset_index(drop=True)
    g,w,u=[np.empty((len(t),100,3)) for _ in range(3)]
    with zipfile.ZipFile(V.parents[2]/'data/MotionSense_A_DeviceMotion.zip') as z:
        for (p,y,j),s in t.groupby(['person','y','trial']):
            act=['dws','ups'][y]
            f=pd.read_csv(z.open(f'A_DeviceMotion_data/{act}_{j}/sub_{p}.csv'))
            ids=s.start.to_numpy()[:,None]+np.arange(100)
            for name,x in [('gravity',g),('rotationRate',w),('userAcceleration',u)]:
                x[s.index]=f[[name+'.'+a for a in 'xyz']].to_numpy()[ids]
    r=rotate(w)
    pred=np.einsum('ntji,nj->nti',r,g[:,0])
    delayed=np.einsum('ntji,nj->nti',rotate(np.roll(w,25,axis=1)),g[:,0])
    stabilized=np.einsum('ntij,ntj->nti',r,g+u)
    np.testing.assert_allclose(np.linalg.norm(stabilized,axis=2),np.linalg.norm(g+u,axis=2))
    errors={'gyro':angle(pred,g),'static':angle(g[:,:1],g),'shift':angle(delayed,g)}
    # Exclude the initialization sample. Compare scores in precisely the original direction.
    cues={'original':band(g+u),'gravity':band(g),'gyro_gravity':band(pred),
          'linear_body':band(u),'stabilized':band(stabilized),
          'linear_stabilized':band(np.einsum('ntij,ntj->nti',r,u))}
    stats=[]
    for p,s in t.groupby('person'):
        m=s.y.values==1
        def keep(key,v,area=np.nan):
            stats.append(dict(person=p,key=key,up=v[m].mean(),down=v[~m].mean(),
                             delta=v[m].mean()-v[~m].mean(),both=(v[m].mean()+v[~m].mean())/2,auc=area))
        for key,x in errors.items():keep(key+'_deg',x[s.index,1:].mean(1))
        for key,x in cues.items():keep(key,100*x[s.index],auc(x[s.index],m))
        keep('removed_gap',100*(cues['original']-cues['stabilized'])[s.index])
    d=pd.DataFrame(stats)
    d.to_csv(R/'physics_person.csv',index=False)
    z=d.groupby('key').mean().drop(columns='person')
    wt=np.random.default_rng(3001).multinomial(24,np.ones(24)/24,10000)/24
    for key,s in d.groupby('key'):
        for field in ('delta','both'):
            z.loc[key,[field+'_lo',field+'_hi']]=np.quantile(wt@s[field].values,[.025,.975])
        z.loc[key,'up_gt_down']=(s.delta>0).sum()
    assert abs(z.loc['original','delta']-23.4276)<.001
    z.to_csv(D/'physics.csv')
    print(z.round(3).to_string())
if __name__=='__main__':main()
