"""Frozen single calibration supplement. CPU only. Load only verified first-party weights, in restricted weights-only mode."""
from __future__ import annotations
import audit as a
import numpy as np,pandas as pd
import torch,sys,io,hashlib,json
from torch import nn
from torch.nn import functional as F
from zipfile import ZipFile
from pathlib import Path
from scipy.special import logsumexp
from scipy.optimize import minimize_scalar
torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
def enhance(x):
    return torch.cat([x,x.norm(dim=1,keepdim=True),F.pad(x.diff(dim=2).norm(dim=1,keepdim=True),(1,0))],1)
class Net(nn.Module):
    def __init__(self):
        super().__init__();layers=[]
        for j,(na,nb) in enumerate(zip((5,16,24),(16,24,32))):
            k=7 if not j else 5;layers.extend([nn.Conv1d(na,nb,k,2,k//2,bias=False),nn.BatchNorm1d(nb),nn.ReLU()])
        self.conv=nn.Sequential(*layers); self.head=nn.Linear(64,6);self.za=nn.Parameter(torch.zeros(6))
    def forward(self,x,z,mask=None):
        v=self.conv(enhance(x));h=torch.cat((v.mean(2),v.amax(2)),1)
        if mask is not None:h=h*mask
        return self.head(h)+self.za*z
def aug(x):
    b,_,t=x.shape;axis=F.normalize(torch.randn(b,3,1),dim=1)
    theta=torch.empty(b,1,1).uniform_(-torch.pi/18,torch.pi/18);c=theta.cos()
    x=x*c+torch.linalg.cross(axis,x,dim=1)*theta.sin()+axis*(axis*x).sum(1,True)*(1-c)
    center=(t-1)/2;pos=(torch.arange(t)-center)*torch.empty(b,1).uniform_(.9,1.1)
    pos+=center+torch.empty(b,1).uniform_(-5,5);pos=(t-1-(t-1-pos.abs()).abs()).unsqueeze(1)
    lo=pos.long().clamp(0,t-2).expand_as(x);return torch.lerp(x.gather(2,lo),x.gather(2,lo+1),pos-lo)
def prep(x):
    x=x.astype('f');mag=np.sqrt(np.square(x,dtype=np.float64).mean((1,2)));n=torch.from_numpy((x/mag[:,None,None]).transpose(0,2,1).copy()).float()
    return n,np.log(mag)
def asz(l,m,s):return torch.from_numpy(((l-m)/s).astype('f')[:,None])
@torch.no_grad()
def pred(net,n,z):
    net.eval();return torch.cat([net(x,v) for x,v in zip(n.split(512),z.split(512))]).numpy()
def train_inner(n,logmag,p,y,tr,cal,h):
    w=a.wf(p[tr],y[tr]);m=np.average(logmag[tr],weights=w);s=np.sqrt(np.average((logmag[tr]-m)**2,weights=w))
    z=asz(logmag,m,s);seed=9101;B,S=96,600
    torch.manual_seed(101*seed+h);net=Net();net.train();opt=torch.optim.AdamW(net.parameters(),lr=.003,weight_decay=.01)
    rng=np.random.default_rng([239,seed,h]);ixs=np.concatenate([rng.permutation(len(tr)) for _ in range((B*S-1)//len(tr)+1)])[:B*S].reshape(S,B)
    assert len(np.unique(ixs))==len(tr)
    q=torch.from_numpy((.9*np.eye(6,dtype='f')[y[tr]]+.1/6).astype('f'));ww=torch.from_numpy(w.astype('f'))
    torch.manual_seed(173*seed+h)
    for j,ii in enumerate(ixs):
        ind=tr[ii];xa=aug(n[ind]);mask=F.dropout(torch.ones(B,64),.15);bw=ww[ii];bw=bw/bw.sum()
        opt.param_groups[0]['lr']=.0003+.00135*(1+np.cos(np.pi*j/S));opt.zero_grad(set_to_none=True)
        zz=net(xa,z[ind],mask);obj=(-F.log_softmax(zz,1)*q[ii]).sum(1).dot(bw);obj.backward();opt.step()
    assert net.conv[1].num_batches_tracked.item()==600
    return pred(net,n[cal],z[cal])
def deltas(E,O,R,y,p,tr,ev):
    ii=tr[y[tr]<3]; out={}
    for name,mat in [('rms',E[:,:1]),('even',E),('arrow',np.c_[E,O]),('abs',np.c_[E,abs(O)]),('random',np.c_[E,R])]:
        out[name]=a.logistic(mat[ii],y[ii],p[ii],mat[ev])
    out['rev']=a.logistic(np.c_[E,O][ii],y[ii],p[ii],np.c_[E[ev],-O[ev]])
    return {m:out[m]-out['even'] for m in ('arrow','abs','random')} | {'even':out['even']-out['rms'],'odd_contrast':out['arrow']-out['rev']}
def main():
    source=Path(sys.argv[1]);sha=hashlib.sha256(source.read_bytes()).hexdigest();assert sha=='cf83ff978538eb9bb11de1fead99e7c57958d959c7e38dfd9944169563f4a2f8'
    torch.serialization.add_safe_globals([(np.core.multiarray.scalar,'numpy._core.multiarray.scalar'),np.dtype,type(np.dtype('float64')),type(np.dtype('float32'))])
    rows=[];calibration=[];align=[]; replay=[];prefix='mechanism_method_research/results/'
    with ZipFile(source) as z:
        for ds in ('MOT','UCI'):
            dat,x,ev=a.getdata(ds); n,logmag=prep(x);p=dat.person.to_numpy();y=dat.y.to_numpy();f=dat.fold.to_numpy();r=dat.row.to_numpy()
            batches=[a.features(x[k:k+256]) for k in range(0,len(x),256)];E=np.concatenate([v[0] for v in batches]);O=np.concatenate([v[1] for v in batches]);R=O*np.random.default_rng(94262026).choice([-1.,1.],len(y))[:,None]
            for h in range(4):
                g=(h+1)%4;tr=np.flatnonzero((f!=h)&(f!=g));cal=ev[f[ev]==g];v=ev[f[ev]==h]; outertr=np.flatnonzero(f!=h)
                tset,cset,vset=[set(p[i]) for i in (tr,cal,v)];assert tset.isdisjoint(cset|vset) and cset.isdisjoint(vset)
                inn=train_inner(n,logmag,p,y,tr,cal,h); dcal=deltas(E,O,R,y,p,tr,cal);dd=deltas(E,O,R,y,p,outertr,v)
                pick=(y[cal]<3)&(inn.argmax(1)<3); yc=y[cal][pick];w=a.wf(p[cal][pick],yc); zz=inn[pick,:3].astype(float);b={}
                for key in ('arrow','abs','random','even'):
                    u=dcal[key][pick]
                    def loss(t):
                        s=zz+t*u;return np.average(logsumexp(s,axis=1)-s[np.arange(len(s)),yc],weights=w)
                    sol=minimize_scalar(loss,bounds=(0,1),method='bounded',options={'xatol':1e-10}); b[key]=min([0.,sol.x,1.],key=loss)
                    calibration.append(dict(ds=ds,fold=h,cal_fold=g,arm=key,beta=b[key],train_people=sorted(tset),cal_people=sorted(cset),held_people=sorted(vset),n=len(yc),loss_baseline=loss(0.),loss_cal=loss(b[key])))
                for seed in a.SEEDS:
                    tag=f'{ds}_h{h}_s{seed}'; pack=torch.load(io.BytesIO(z.read(prefix+tag+'_states.pt')),weights_only=True,map_location='cpu')
                    net=Net();net.load_state_dict(pack['states']['LS10'],strict=True);nt=n[v];zt=asz(logmag[v],pack['mean'],pack['sd']);z0=pred(net,nt,zt)
                    with np.load(io.BytesIO(z.read(prefix+tag+'.npz')),allow_pickle=False) as fz:
                        np.testing.assert_array_equal(fz['row'],r[v]);np.testing.assert_array_equal(fz['y'],y[v]);np.testing.assert_array_equal(fz['person'],p[v]);ref=fz['LS10']; gap=np.max(abs(z0-ref));assert gap<2.e-4; np.testing.assert_array_equal(z0.argmax(1),ref.argmax(1))
                    zrev=pred(net,nt.flip(-1),zt); cz=dd['odd_contrast'];cx=cz-cz.mean(1,keepdims=True)
                    shift=(z0[:,:3]-zrev[:,:3]).astype(float)
                    for s in range(1,8):
                        nx=nt.roll(s,dims=-1);shift+=pred(net,nx,zt)[:,:3]-pred(net,nx.flip(-1),zt)[:,:3]
                    shift/=8
                    for j in sorted(vset):
                        take=(p[v]==j)&(y[v]<3);ww=a.wf(p[v][take],y[v][take]);yd=y[v][take];orig=z0.argmax(1)[take];rev=zrev.argmax(1)[take]
                        for version,ct in [('native',(z0-zrev)[:,:3]),('8_phase',shift)]:
                            u=ct[take]-ct[take].mean(1,keepdims=True);t=cx[take];w0=ww/ww.sum()
                            ab=np.sum(w0[:,None]*u*t);aa=np.sum(w0[:,None]*t*t);bb=np.sum(w0[:,None]*u*u)
                            align.append(dict(ds=ds,fold=h,seed=seed,phase=version,person=j,cos=ab/np.sqrt(aa*bb),uu=bb,tt=aa,ut=ab,hard_acc_original=100*np.average(orig==yd,weights=ww),hard_acc_reversed=100*np.average(rev==yd,weights=ww),hard_flip=100*np.average(orig!=rev,weights=ww)))
                    replay.append(dict(ds=ds,fold=h,seed=seed,maxgap=gap))
                    with np.load(a.CACHE/f'{ds}_body/test_{seed}_{h}.npz',allow_pickle=False) as ff: zzm=ff['ls'];np.testing.assert_array_equal(ff['row'],r[v])
                    for family,zz in [('OAID_LS',z0),('matched_LS',zzm)]:
                        bas=zz.argmax(1);lock=bas<3; arms={'LS10':np.zeros_like(dd['arrow'])}
                        for k in b: arms['cal_'+k]=b[k]*dd[k]
                        for k,vv in arms.items():
                            seq=bas.copy();seq[lock]=(zz[lock,:3]+vv[lock]).argmax(1);assert np.array_equal(seq<3,bas<3) and np.array_equal(seq[~lock],bas[~lock])
                            for j in sorted(vset):
                                mask=p[v]==j;rows.append(dict(ds=ds,fold=h,seed=seed,person=j,family=family,method=k,**a.metrics(y[v][mask],seq[mask],ds)))
                print(ds,h,b,'complete',flush=True)
    scores=pd.DataFrame(rows);df=scores.groupby(['ds','person','family','method']).mean(numeric_only=True).reset_index();out=[]
    for (ds,f),g in df.groupby(['ds','family']):
        t=g.pivot(index='person',columns='method',values=['f1','hard','walk_stair','stair_walk'])
        for key in t.columns.levels[0]:
            for name in ['cal_arrow','cal_abs','cal_random','cal_even']:
                out.append(dict(ds=ds,family=f,metric=key,method=name,**a.reportdiff(t[key,name]-t[key,'LS10'])))
    at=pd.DataFrame(align);ar=[]
    for (ds,ph),gg in at.groupby(['ds','phase']):
        vv=gg.groupby('person').mean(numeric_only=True)
        for k in ('cos','hard_acc_original','hard_acc_reversed','hard_flip'):
            ar.append(dict(ds=ds,phase=ph,metric=k,**a.reportdiff(vv[k])))
        ar.append(dict(ds=ds,phase=ph,metric='hard_acc_forward_minus_rev',**a.reportdiff(vv.hard_acc_original-vv.hard_acc_reversed)))
    for name,g in [('nested_people',scores),('nested_outer_summary',pd.DataFrame(out)),('nested_calibration',pd.DataFrame(calibration)),('replay_check',pd.DataFrame(replay)),('cnn_arrow_people',at),('cnn_arrow_summary',pd.DataFrame(ar))]:g.to_csv(a.OUT/(name+'.csv'),index=False)
    print(pd.DataFrame(out).query("method=='cal_arrow'").round(3).to_string(index=False));print(pd.DataFrame(ar).round(3).to_string(index=False))
if __name__=='__main__':main()
