"""Hip -> swinging segment -> pocket IMU. See THIGH.md. Run with the project Python."""
from pathlib import Path
from zipfile import ZipFile
import sys
import numpy as np
import pandas as pd
from scipy.signal import firwin
from scipy.ndimage import convolve1d

D = Path(__file__).resolve().parent
V = D.parent
sys.path.insert(0, str(V.parent))
from validation_20261229.collection_check import evaluation

OUT = V/'runs'/D.name
G = 9.80665
FS = 50
ACT = ['down', 'up', 'walk']

def planar(hip_dd, theta, omega, alpha, radius, speed=0., accel=0., phi=0., phi_rate=0.):
    """Sagittal plane (forward, up). Radius includes sliding; phi is phone tilt relative to thigh.
    Inputs are SI and radians, arrays with a time axis. Outputs are device channels in g and rad/s.
    """
    er = np.stack([np.sin(theta), -np.cos(theta)], -1)
    et = np.stack([np.cos(theta), np.sin(theta)], -1)
    a = (hip_dd + (accel-radius*omega**2)[...,None]*er
         + (radius*alpha+2*speed*omega)[...,None]*et)
    b = theta+phi
    co,si = np.cos(b),np.sin(b)
    def phone(v):
        return np.stack([co*v[...,0]+si*v[...,1], -si*v[...,0]+co*v[...,1]],-1)
    return a, phone(np.array([0.,-1.])), -phone(a)/G, omega+phi_rate

def load():
    t = evaluation('MOT').query('y in (0,1,2)').reset_index(drop=True)
    assert len(t)==5105 and t.groupby('person').fold.nunique().eq(1).all()
    g,w,u=[np.empty((len(t),100,3)) for _ in range(3)]
    with ZipFile(V.parents[2]/'data/MotionSense_A_DeviceMotion.zip') as z:
        for (p,y,j),s in t.groupby(['person','y','trial']):
            act=['dws','ups','wlk'][y]
            f=pd.read_csv(z.open(f'A_DeviceMotion_data/{act}_{j}/sub_{p}.csv'))
            ids=s.start.to_numpy()[:,None]+np.arange(100)
            for name,x in [('gravity',g),('rotationRate',w),('userAcceleration',u)]:
                x[s.index]=f[[name+'.'+a for a in 'xyz']].to_numpy()[ids]
    np.testing.assert_allclose(np.linalg.norm(g,axis=-1),1,atol=1.e-4)
    return t,g,w,-G*u

def terms(w,d,fs=FS):
    alpha=np.gradient(w,1/fs,axis=1)
    return np.cross(alpha,d),np.cross(w,np.cross(w,d))

def verify():
    # Independent finite differences of the simulated phone position, with sliding and tilt.
    h=.0001
    t=np.arange(0,2,h)
    theta=.4*np.sin(6*t)
    om=2.4*np.cos(6*t)
    r=.2+.01*np.sin(10*t)
    hip=np.c_[t,.03*np.cos(12*t)]
    hip_dd=np.c_[0*t,-4.32*np.cos(12*t)]
    pos=hip+np.c_[r*np.sin(theta),-r*np.cos(theta)]
    a,g,u,gyro=planar(hip_dd,theta,om,-36*theta,r,.1*np.cos(10*t),-np.sin(10*t),
                      .05*np.sin(5*t),.25*np.cos(5*t))
    np.testing.assert_allclose(a[1:-1],np.diff(pos,n=2,axis=0)/h**2,atol=2e-6)
    np.testing.assert_allclose(np.linalg.norm(u,axis=1)*G,np.linalg.norm(a,axis=1))
    np.testing.assert_allclose(np.gradient(g,h,axis=0)[1:-1],
                               (gyro[:,None]*np.c_[g[:,1],-g[:,0]])[1:-1],atol=2e-6)
    # In the rigid, fixed-hip limit, 3-D cross products must recover the known length.
    _,_,u,_=planar(hip_dd*0,theta,om,-36*theta,.2)
    tang,cent=terms(np.c_[0*t,0*t,om][None],np.array([0.,-1.,0.]),1/h)
    pred=(tang+cent)[0,1:-1,:2]
    np.testing.assert_allclose(.2*pred,-G*u[1:-1],atol=3e-7)
    # Non-identifiability: a different lever plus compensating hip acceleration gives the same channels.
    a2,*_=planar(hip_dd*0,theta,om,-36*theta,.3)
    a1,*_=planar(hip_dd*0,theta,om,-36*theta,.2)
    _,_,other,_=planar(a1-a2,theta,om,-36*theta,.3)
    np.testing.assert_allclose(other,u,atol=1e-12)

def filter_wave(x,hz):
    if hz:
        x=convolve1d(x,firwin(17,hz,fs=FS),axis=1)
    return x[:,10:-10]

def designs(g,w,hz):
    d=g.mean(1,keepdims=True)
    d=d/np.linalg.norm(d,axis=2,keepdims=True)
    tang,cent=terms(w,d)
    def col(x):return filter_wave(x,hz)[...,None]
    t,c=col(tang),col(cent)
    yield 'rigid',t+c
    yield 'tangential',t
    yield 'centripetal',c
    yield 'separate',np.concatenate((t,c),axis=3)
    # Best single axis by angular energy; its sign cancels in the projection.
    n=np.linalg.eigh(w.transpose(0,2,1)@w)[1][:,:,-1:]
    one=(w@n)@n.transpose(0,2,1)
    yield 'hinge',col(sum(terms(one,d)))
    yield 'vector',np.concatenate([col(sum(terms(w,e))) for e in np.eye(3)],axis=3)
    # Move entire feature time series after filtering, avoiding derivative spikes at the wrap.
    yield 'shift_refit',np.roll(t+c,25,axis=1)

def fit(t,x,y,tag,hz,save,params):
    # Normal equations implement equal training-person and equal activity weights.
    X=x.reshape(len(t),-1,x.shape[-1])
    Y=y.reshape(len(t),-1)
    A=X.transpose(0,2,1)@X
    b=(X.transpose(0,2,1)@Y[...,None])[...,0]
    scale=1/t.groupby(['person','y']).y.transform('size').to_numpy()
    pred=np.empty_like(Y)
    for h in range(4):
        train=((t.fold!=h)&(t.y<2)).to_numpy()
        test=(t.fold==h).to_numpy()
        assert set(t.person[train]).isdisjoint(t.person[test]) and t.person[train].nunique()==18
        wt=scale*train
        beta=np.linalg.lstsq(np.einsum('i,ijk->jk',wt,A),wt@b,rcond=None)[0]
        params.append(dict(hz=hz,model=tag,fold=h,coeff_m=' '.join(f'{v:.8f}' for v in beta),
                           length_m=np.linalg.norm(beta) if tag=='vector' else (beta[0] if len(beta)==1 else np.nan)))
        pred[test]=X[test]@beta
    def record(name,z):
        err=np.sum((Y-z)**2,axis=1)
        ref=np.sum(Y**2,axis=1)
        match=np.sum(Y*z,axis=1)
        save.append(t[['person','y','trial','start','fold']].assign(model=name,hz=hz,
                    error=err,reference=ref,dot=match,power=np.sum(z*z,axis=1)))
    record(tag,pred)
    if tag=='rigid':
        record('shift_same',np.roll(pred.reshape(y.shape),25,axis=1).reshape(Y.shape))

def summarize(windows):
    people=windows.groupby(['hz','model','person','y'])[['error','reference','dot','power']].mean().reset_index()
    people['skill']=100*(1-people.error/people.reference)
    people['cos']=people['dot']/np.sqrt(people.power*people.reference)
    people['rmse']=np.sqrt(people.error/80)
    people['rms0']=np.sqrt(people.reference/80)
    people['action']=people.y.map(dict(enumerate(ACT)))
    people=people[['hz','model','person','action','skill','cos','rmse','rms0']]
    both=people[people.action!='walk'].groupby(['hz','model','person']).mean(numeric_only=True).reset_index()
    people=pd.concat([people,both.assign(action='stairs')])
    people.to_csv(OUT/'thigh_people.csv',index=False)
    wt=np.random.default_rng(3001).multinomial(24,np.ones(24)/24,10000)/24
    rows=[]
    for (hz,act),block in people.groupby(['hz','action']):
        base=block[block.model=='rigid'].set_index('person').sort_index()
        for tag,s in block.groupby('model'):
            v=s.set_index('person').sort_index()
            assert v.index.equals(base.index) and len(v)==24
            lo,hi=np.quantile(wt@v.skill.values,[.025,.975])
            diff=base.skill-v.skill
            l,r=np.quantile(wt@diff.values,[.025,.975])
            rows.append(dict(hz=hz,action=act,model=tag,skill=v.skill.mean(),lo=lo,hi=hi,
                better_zero=(v.skill>0).sum(),cos=v['cos'].mean(),rmse=v.rmse.mean(),rms0=v.rms0.mean(),
                rigid_minus=diff.mean(),diff_lo=l,diff_hi=r))
    out=pd.DataFrame(rows)
    out.to_csv(D/'thigh_results.csv',index=False,float_format='%.8g')
    print(out.query("hz==6 and (model=='rigid' or action=='stairs')").round(3).to_string(index=False))
    print(out.query("model=='rigid'").pivot(index='hz',columns='action',values='skill').round(2))

def main():
    verify()
    t,g,w,y=load()
    OUT.mkdir(exist_ok=True,parents=True)
    saved,params=[],[]
    for hz in (6,3,9,0):
        for tag,x in designs(g,w,hz):
            fit(t,x,filter_wave(y,hz),tag,hz,saved,params)
    params=pd.DataFrame(params)
    params.to_csv(D/'thigh_parameters.csv',index=False)
    print(params.query('hz==6').pivot(index='model',columns='fold',values='coeff_m').to_string())
    windows=pd.concat(saved,ignore_index=True)
    assert len(windows)==5105*8*4 and not windows.isna().any().any()
    windows[windows.hz==6].to_csv(OUT/'thigh_windows.csv.gz',index=False)
    summarize(windows)
if __name__=='__main__':main()
