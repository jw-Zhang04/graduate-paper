from certificate import *
def save(x,n):x.to_csv(here/n,index=False,float_format='%.9g')
def agg():
 A=pd.concat(map(pd.read_csv,sorted((here/'cells').glob('*.audit.csv'))),ignore_index=True);assert len(A)==168;save(A,'input_replay_audit.csv')
 X=pd.concat(map(pd.read_csv,sorted((here/'cells').glob('*.csv.gz'))),ignore_index=True)
 assert len(X)==25872 and X.cert.eq(1).all() and X.k.between(1,64).all() and X.gap.ge(0).all() and X.cert_margin.gt(tau).all() and X.witness_margin.le(tau).all() and X.groupby(['ds','person','native','seed']).arm.nunique().eq(7).all()
 save(X,'certificates.csv.gz');stats=['k','lower','gap','margin','random_success'];R=X.groupby(['ds','person','seed','arm','correct'])[stats].mean().reset_index();R['n']=X.groupby(['ds','person','seed','arm','correct']).size().to_numpy();save(R,'person_seed_correctness.csv')
 person=X.groupby(['ds','person','arm'])[stats].mean();by=person.groupby(['ds','arm']).mean().reset_index();save(by,'by_dataset_arm.csv');print(by.groupby(by.ds.replace({'AICOS':'MAIN','MOT':'MAIN','WISDM':'MAIN'}))[stats].mean())
 B=X.set_index(['ds','person','native','seed','arm']);P=B.k.unstack();Q=B.correct.unstack();labs={'M3-P3':('M3','P3'),'S3-M3':('S3','M3'),'M6-P6':('M6','P6'),'S6-M6':('S6','M6'),'P6-P3':('P6','P3'),'M6-M3':('M6','M3'),'S6-S3':('S6','S3'),**{a+'-LS10':(a,'LS10') for a in arms if a!='LS10'}}
 def report(vals):
  g=vals.groupby(['ds','person']).mean()
  result=[]
  for scope,sets in [('MAIN',['AICOS','MOT','WISDM']),('KU',['KU'])]+[(i,[i]) for i in ('AICOS','MOT','WISDM')]:
   arrays=[g.xs(ds,level='ds').dropna().to_numpy() if ds in g.index.get_level_values('ds') else [] for ds in sets]
   if not all(len(a) for a in arrays):continue
   rng=np.random.default_rng(20261230);dist=np.mean([np.mean(rng.choice(a,size=(3000,len(a)),replace=True),1) for a in arrays],0)
   result.append(dict(scope=scope,people=sum(map(len,arrays)),window_seed_rows=len(vals[vals.index.get_level_values('ds').isin(sets)]),delta=np.mean([np.mean(a) for a in arrays]),lo=np.quantile(dist,.025),hi=np.quantile(dist,.975)))
  return result
 effects=[]
 for name,(u,v) in labs.items():
  for st,mask in [('all',np.ones(len(P),bool)),('both_correct',(Q[u]==1)&(Q[v]==1)),('both_wrong',(Q[u]==0)&(Q[v]==0)),('discordant',Q[u]!=Q[v])]:
   effects.extend(dict(contrast=name,stratum=st,**a) for a in report((P[u]-P[v])[mask]))
 for name,a in [('axis_interaction_M_P',(P.M6-P.P6)-(P.M3-P.P3)),('axis_interaction_S_M',(P.S6-P.M6)-(P.S3-P.M3))]:effects.extend(dict(contrast=name,stratum='all',**b) for b in report(a))
 eff=pd.DataFrame(effects);save(eff,'paired_contrasts.csv');print(eff[(eff.scope=='MAIN')&(eff.stratum=='all')].to_string(index=False))
 # Correctness descriptive across strata within observed subject, model and seed. Equal person by library.
 row=[]
 for ds,g in X.groupby('ds'):
  for cr,z in g.groupby('correct'):
   row.append(dict(ds=ds,correct=cr,n=len(z),people=z.person.nunique(),**z.groupby('person')[stats].mean().mean().to_dict()))
 save(pd.DataFrame(row),'correctness_descriptive.csv')
 print(pd.DataFrame(row).to_string(index=False))
 # Recompute whole-head witness using joint donor pairs, without using d/lo to obtain direct logit margin.
 witness=[]
 for ds in ('AICOS','MOT','WISDM','KU'):
  z=zipfile.ZipFile(root/(('HAR07' if ds in ('KU','MOT') else 'HAR17')+'_full.zip')); pr=z.namelist()[0].split('/')[0]+'/'; source=norm/'deliverable/06_static_recipient_probe/source'
  td,ed=[pd.read_csv(source/f'{ds}_{s}_source_rows.csv.gz') for s in ('train','eval')];xx,yy=[np.load(norm/f'work/static_probe/{ds}_{s}.npy',mmap_mode='r') for s in ('t','e')];h=1;T=td[td.fold!=h];E=ed[ed.fold==h];nd=pick(ds,'d',T,8);nqs=pick(ds,'q',E,4);q=int(nqs[0]);rowid=int(ed.loc[q,'manifest_row']);tag=f'{ds}_T23_V1_s24101'
  for arm in arms:
   s=X.query('ds==@ds and arm==@arm and h==1 and seed==24101 and native==@rowid').iloc[0];st=read_state(z.read(pr+f'endpoints/{tag}/{arm}.pt'))['state_dict'];F,_=forward(np.concatenate((xx[nd],yy[nqs])),st);D=F[:len(nd)+1].astype('d').reshape(-1,2,64);V=D[-1];W=st['head.weight'].astype('d');b=st['head.bias'].astype('d');c,j=int(s.pred),int(s.witness_rival);cd=(W[c]-W[j]).reshape(2,64);sel=np.argmin((D*cd).sum(1),axis=0);mask=int(s['mask'],16);free=[]
   for channel in range(64):
    if (mask&(1<<channel)) and channel!=s['drop']:sel[channel]=len(D)-1
    else:free.append(channel)
   mix=np.stack([D[sq,:,k] for k,sq in enumerate(sel)],axis=1);score=W@mix.ravel()+b; actual=score[c]-score[j];assert abs(actual-s.witness_margin)<1e-7 and score.argmax()!=c,(ds,arm,actual,s.witness_margin,c,score.argmax())
   witness.append(dict(ds=ds,seed=24101,arm=arm,h=1,native=rowid,c=c,rival=j,k=int(s.k),removed_channel=int(s['drop']),margin_before=s.cert_margin,margin_after=actual,adversarial_pred=int(score.argmax()),donor_native_rows_by_channel=[int(td.loc[nd[ix]].manifest_row) if ix<len(nd) else 'query' for ix in sel]))
 (here/'witnesses.json').write_text(json.dumps(witness,indent=1));print('witnesses',len(witness),'worst_replay',A.maxerr.max(),'range_k',X.k.min(),X.k.max());print('k summary',X.groupby('ds').quantile(.5,numeric_only=True).k.to_dict())
if __name__=='__main__':agg()
