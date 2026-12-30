"""Fixed T=1 sensitivity; inverse per-member prior temperature-2 softening, no new teacher fitting."""
import numpy as np,pandas as pd
from project import m,Proj,phi_features,weights,H,REP,OUT,SEEDS,FOLDS,read_npz
from assess_family import signal_components,bootstrap,draw,ci,moments,values,N
def uns(q):
 r=q*q;return r/r.sum(1,keepdims=True)
def main():
 collected=[]
 for ds,(n,nt,split) in N.items():
  d,x,ev=m.dataset(ds,'body');phi=phi_features(x[ev,:,:3]);index=pd.Series(np.arange(len(ev)),index=d.row.to_numpy()[ev])
  for h in FOLDS:
   train=[j for j in FOLDS if j!=h];pairs={}
   for seed in SEEDS:
    r=read_npz(REP/ds/f'replay_{seed}.npz')
    rows=np.concatenate([r[f'fold{j}_row'] for j in train]);p=np.concatenate([r[f'fold{j}_person'] for j in train]);y=np.concatenate([r[f'fold{j}_y'] for j in train])
    hp,hy,hr=[r[f'fold{h}_{k}'] for k in ('person','y','row')];assert set(p).isdisjoint(hp)
    w=weights(p,y);tr=index.loc[rows].to_numpy();he=index.loc[hr].to_numpy()
    trainD={};heldD={}
    for f in ('tree','cnn'):
     trainD[f]=np.concatenate([uns(r[f'h{j}_j{h}_{f}6'])-uns(r[f'h{j}_j{h}_{f}3']) for j in train])
     heldD[f]=np.mean([uns(r[f'h{h}_j{j}_{f}6'])-uns(r[f'h{h}_j{j}_{f}3']) for j in train],axis=0)
    target=np.c_[trainD['tree']@H,trainD['cnn']@H];v=Proj(phi[tr],target,w).predict(phi[he])
    pt=v[:,:5]@H.T;pc=v[:,5:]@H.T
    rms={k:np.sqrt(np.average((v*v).sum(1),weights=w)) for k,v in trainD.items()}
    pairs[seed]=(hp,hy,hr,heldD,pt,pc,rms)
   for person in np.unique(hp):
    use=hp==person;yy=hy[use]
    for s in SEEDS:
     for k,arr in enumerate((hp,hy,hr)):np.testing.assert_array_equal(pairs[s][k],arr)
    delta={k:np.stack([pairs[s][3][k][use] for s in SEEDS]) for k in ('tree','cnn')}
    pt=np.stack([pairs[s][4][use] for s in SEEDS]);pc=np.stack([pairs[s][5][use] for s in SEEDS])
    ratio=np.array([pairs[s][6]['cnn']/pairs[s][6]['tree'] for s in SEEDS])[:,None,None]
    for name,a,b in [('TREE_to_TREE',delta['tree'],pt),('CNN_to_CNN',delta['cnn'],pc),
                     ('TREE_to_CNN_energy',delta['cnn'],pt*ratio),('CNN_to_TREE_energy',delta['tree'],pc/ratio)]:
     for comp,g in signal_components(a,b,yy,split,'class').items():
      collected.append((ds,name,comp,int(person),h,g))
 rows=[]
 for ds in N:
  nn=N[ds][0];draws=draw(nn)
  for name in ['TREE_to_TREE','CNN_to_CNN','TREE_to_CNN_energy','CNN_to_TREE_energy']:
   for comp in ('all','group','within','dynamic','dynamic_within','static','static_within'):
    q=sorted([r for r in collected if r[:3]==(ds,name,comp)],key=lambda r:r[3])
    G=np.stack([r[-1] for r in q]);assert G.shape==(nn,6,6,3)
    for style in ('diag','cross','seedmean'):
     est,boot,cb=bootstrap(G,style,draws,combined=True)
     for j,metric in enumerate(('gain','cosine','best_scale_gain','teacher_energy','prediction_energy','reduction')):
      pl,ph=ci(boot[:,j]);cl,ch=ci(cb[:,j]);rows.append(dict(ds=ds,pair=name,component=comp,style=style,metric=metric,mean=est[j],person_lo=pl,person_hi=ph,person_seed_lo=cl,person_seed_hi=ch,people_pos=int((values(moments(G,style))[:,0]>0).sum())))
 t=pd.DataFrame(rows);dest=OUT/'T1_summary.csv';assert not dest.exists();t.to_csv(dest,index=False,float_format='%.10g')
 print(t.query("style=='cross' and metric=='gain' and component in ['all','within']").round(4).to_string(index=False))
if __name__=='__main__':main()
