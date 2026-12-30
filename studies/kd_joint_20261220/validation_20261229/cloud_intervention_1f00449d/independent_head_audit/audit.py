import zipfile,io,json,hashlib,argparse
from pathlib import Path
import numpy as np,pandas as pd
from scipy.special import logsumexp, softmax
from scipy.stats import rankdata
from sklearn.metrics import f1_score
ap=argparse.ArgumentParser();ap.add_argument('--zip',default=r'C:\Users\ASUS\Downloads\HAR_Intervention_1f00449d.zip');ap.add_argument('--out',type=Path,default=Path(__file__).resolve().parent);args=ap.parse_args();p=Path(args.zip);outdir=args.out;outdir.mkdir(parents=True,exist_ok=True)
rows=[];baseline=[];bounds=[];nunch=0;nflip=0;swapped=0;entropyerr=0;trueclassswaps=0;labelchecks=0
with zipfile.ZipFile(p) as Z:
 root='investigation/results/'
 def npz(name):return np.load(io.BytesIO(Z.read(root+name+'.npz')),allow_pickle=False)
 def csv(name):return pd.read_csv(io.BytesIO(Z.read(root+name+'.csv')))
 for ds in ['AICOS','MOT','WISDM','KU']:
  for fold in [1,2,3]:
   s=f'{ds}_{fold}';r=npz('runs/'+s);y=r['y'];u=r['subject'];i,j,a,b=[int(csv('runs/'+s)[n][0]) for n in 'ijab'];K=r['P3'].shape[1]
   assert len({i,j,a,b})==4
   for seed in [36101,36102]:
    sx=s+'_'+str(seed);z=npz('runs/'+sx+'_P6')['logits'].astype(float)
    d=npz('frozen/'+sx);plus=d['Plus'];minus=d['Minus']
    t=[npz('runs/'+sx+'_'+arm)['logits'].astype(float) for arm in ['Plus','Minus']]
    for arm in ['Plus','Minus']:
      fun,norm,nit=d[arm+'_meta']; bounds.append(norm**2/.002)
    pred=z.argmax(1);copies=[];masks=[];
    code=(pred==i).astype(int)-(pred==j).astype(int);true_margin=z[:,i]-z[:,j]
    def rankauc(v,w):return 100*(rankdata(np.r_[v,w])[:len(v)].sum()-len(v)*(len(v)+1)/2)/(len(v)*len(w))
    for person in np.unique(u):
     x=(u==person)&(y==i);w=(u==person)&(y==j)
     baseline.append({'ds':ds,'seed':seed,'person':person,'code_auc':rankauc(code[x],code[w]),'true_auc':rankauc(true_margin[x],true_margin[w]),'ij_top1':50*((pred[x]==i).mean()+(pred[w]==j).mean()),'same_pred_pairs_pct':100*(pred[x,None]==pred[w]).mean()})
    for sg in [1,-1]:
     zz=z.copy();chg=(z[:,a]-z[:,b])*sg*((pred==i).astype(int)-(pred==j).astype(int))<0
     zz[chg,a]=z[chg,b];zz[chg,b]=z[chg,a];copies.append(zz);masks.append(chg)
     assert np.array_equal(zz.argmax(1),pred) and np.array_equal(np.sort(zz,1),np.sort(z,1))
     entropyerr=max(entropyerr,np.max(abs((logsumexp(z,1)-(softmax(z,1)*z).sum(1))-(logsumexp(zz,1)-(softmax(zz,1)*zz).sum(1)))))
     nunch+=len(y);swapped+=chg.sum();trueclassswaps+=(chg&((y==a)|(y==b))).sum()
    for kind,(P,Q) in [('full',t),('frozen',(plus,minus)),('shadow',copies)]:
     for person in np.unique(u):
      m=u==person; yy=y[m]
      def met(X):
       mx=X[:,a]-X[:,b];v=mx[yy==i];w=mx[yy==j];s0=rankdata(np.r_[v,w]);auc=100*(s0[:len(v)].sum()-len(v)*(len(v)+1)/2)/(len(v)*len(w))
       prob=softmax(X,1); yn=logsumexp(X,1)-X[np.arange(len(yy)),yy]
       return np.array([v.mean()-w.mean(),auc,100*f1_score(yy,X.argmax(1),labels=np.arange(K),average='macro'),yn.mean(),((prob-np.eye(K)[yy])**2).sum(1).mean(),np.std(mx)])
      pp=met(P[m]);qq=met(Q[m]);rec=dict(ds=ds,fold=fold,seed=seed,person=person,kind=kind,H=pp[0]-qq[0],auc=pp[1]-qq[1],F1=pp[2]-qq[2],NLL=pp[3]-qq[3],Brier=pp[4]-qq[4],H_standardized=pp[0]/pp[5]-qq[0]/qq[5],aucPlus=pp[1],aucMinus=qq[1],acc=100*((P[m].argmax(1)==yy).mean()-(Q[m].argmax(1)==yy).mean()),changed=100*(P[m].argmax(1)!=Q[m].argmax(1)).mean())
      rows.append(rec)
 df=pd.DataFrame(rows)
 cols=['H','auc','F1','NLL','Brier','H_standardized','aucPlus','aucMinus','acc','changed']
 person=df.groupby(['kind','ds','person'])[cols].mean()
 out=person.groupby(['kind','ds']).mean();main=out.drop('KU',level=1).groupby(level=0).mean()
 print('main average',main.to_string())
 print('libs',out[['H','auc','F1','NLL','changed']].to_string())
 print('n windows x two shadows',nunch,'swapped',swapped,'true class swaps',trueclassswaps,'max entropy err',entropyerr,'bound max',max(bounds))
 print('people H & F1 sign',person.drop('KU',level=1).groupby('kind')[['H','F1']].agg([lambda x:(x>1e-9).sum(),lambda x:(x< -1e-9).sum()]).to_string())
 print('within-person correlations by kind',person.drop('KU',level=1).groupby('kind').apply(lambda a:pd.Series({'HF1':a.H.corr(a.F1),'aucF1':a.auc.corr(a.F1)})).to_string())

# Compact summary (person-seed averaged, library equal-weight) and provenance only.
B=pd.DataFrame(baseline).groupby(['ds','person']).mean(numeric_only=True).groupby('ds').mean().drop(columns='seed')
B.loc['main']=B.drop('KU').mean()
pd.concat([out.reset_index(),main.reset_index().assign(ds='main')],ignore_index=True).to_csv(outdir/'head_summary.csv',index=False)
B.to_csv(outdir/'top1_code_summary.csv')
receipt={'source':str(p),'source_sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'source_bytes':p.stat().st_size,'endpoints':24,'double_shadow_window_records':int(nunch),'swapped':int(swapped),'true_class_swaps':int(trueclassswaps),'max_entropy_error':float(entropyerr),'reported_meta_suboptimality_max':float(max(bounds)),'meta_bound_conditional':'L2=.001 all coefficients including intercept, assumes saved norm is exact; no head weights/train features saved; no independent gradient replay','aggregation':'mean seeds within person, mean people within library, equal AICOS/MOT/WISDM','note':'posthoc shadow uses only P6 predicted top1; true labels evaluation only; argmax and logit multisets exact; NLL/Brier change','no_training':True,'no_weights_or_logits_extracted':True}
(outdir/'receipt.json').write_text(json.dumps(receipt,ensure_ascii=False,indent=2),encoding='utf8')
