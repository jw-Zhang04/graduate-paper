"""Independent recomputation from stored window-level scores and cross-task contrast."""
from common import *
from sklearn.metrics import roc_auc_score
def checks():
    main=pd.read_csv(D/'direction_detail.csv')
    cond=pd.read_csv(D/'extra_detail.csv')
    orig=pd.read_csv(D/'separation_detail.csv',keep_default_na=False).replace({'null':'orthogonal'}).query("arm=='P3'")
    p=pd.read_csv(D/'probe_predictions.csv.gz')
    probe=pd.read_csv(D/'probe_detail.csv')
    tr=pd.read_csv(D/'control_training.csv')
    assert len(tr)==72 and tr.P3_replay_max_error.max()==0
    sr=pd.read_csv(D/'inference_checks.csv')
    assert len(sr)==192 and sr.replay_flips.max()==0 and (sr.max_abs_error<1e-5).all()
    dirs=[];log=[];recs=[]
    for ds in DS:
        names=LABELS[ds].split();t,x=get(ds);j=('stairs' if ds=='WISDM' else 'down')
        pair='walk-'+j
        for h in FOLDS:
            u=t[t.fold==h].reset_index(drop=True)
            chk=np.load(D/'separation_predictions'/f'{ds}_{h}.npz')
            assert np.array_equal(chk['rows'],u.row.values)
            for seed in SEEDS:
                for arm in ('P3','P6','CE','M3','M6','S3a','S6a','LS10'):
                    f=D/'predictions'/f'{ds}_{h}_{seed}_{arm}.npz'
                    z=np.load(f)['z'];pred=z.argmax(-1)
                    lab=u.assign(act=np.array(names)[u.y.values],fwd=(pred[0]==names.index(j))*100.,back=(pred[1]==names.index(j))*100.)
                    sums=lab.groupby(['person','act'])[['fwd','back']].mean().sort_index()
                    q=main[(main.ds==ds)&(main.h==h)&(main.seed==seed)&(main.arm==arm)].set_index(['person','act']).sort_index()
                    assert sums.index.equals(q.index)
                    dirs.append(float(abs(sums.values-q[['fwd','back']].values).max()))
                for pid in u.person.unique():
                    ix=chk['person']==pid;y=chk['is_actual'][ix]
                    for source,space in [('full','full'),('null','orthogonal'),('row','row')]:
                        scores=chk[f'{seed}_P3_{source}'][ix]
                        v=roc_auc_score(y,scores)*100
                        b=cond[(cond.ds==ds)&(cond.seed==seed)&(cond.task=='reverse')&(cond.person==pid)&(cond.space==space)]
                        assert len(b)==1
                        rec=orig[(orig.ds==ds)&(orig.seed==seed)&(orig.person==pid)&(orig.space==space)]
                        assert len(rec)==1
                        log.append(max(abs(v-b.auc.iat[0]),abs(v-rec.auc.iat[0])))
        for (pp,pi),g in p[p.ds==ds].groupby(['pair','person']):
            expected=probe[(probe.ds==ds)&(probe.person==pi)&(probe.pair==pp)]
            y=g.act.values==pp.split('-')[1]
            for m in ['AD','AG','ADO','AGO','ADO_G','AD_abs']:
                r=g[m].values
                b=50*((r[y]>=.5).mean()+(r[~y]<.5).mean())
                if max(abs(b-expected[m].iat[0]),abs(100*roc_auc_score(y,r)-expected[m+'_auc'].iat[0]))>2e-5:print('diff',ds,pi,pp,m,b,expected[m].iat[0],100*roc_auc_score(y,r),expected[m+'_auc'].iat[0],flush=True)
                recs.append(max(abs(b-expected[m].iat[0]),abs(100*roc_auc_score(y,r)-expected[m+'_auc'].iat[0])))
    print('precision',max(dirs),max(log),max(recs),flush=True)
    assert max(dirs+log+recs)<2e-5
    pd.DataFrame([['inference_groups',len(dirs),max(dirs)],['separation_auc',len(log),max(log)],['physical_ba_auc',len(recs),max(recs)]],columns=['check','n','max_abs_pp_error']).to_csv(D/'checks.csv',index=False)
    q=cond.pivot(index=['ds','pair','seed','h','person'],columns=['space','task'],values='auc').dropna()
    d=q.index.to_frame(index=False)
    for mode in ['reverse','natural']:
        d[mode]=(q['full',mode]-q['row',mode]).values
    d['delta']=d.reverse-d.natural
    for mode in ['reverse','natural']:
        d['row_over_random_'+mode]=(q['row',mode]-q['random_kminus1',mode]).values
    d['selectivity']=d.row_over_random_natural-d.row_over_random_reverse
    summarise(d,['ds','pair'],'joint_tasks')
    # Feedback check: grouping by device retains participant as the unit.
    f=pd.read_csv(D/'aicos_support.csv');assert f.people_fit.min()>=2
    r=pd.read_csv(D/'probe.csv')
    for ds,pair,gap in [('AICOS','walk-down',8.88),('MOT','up-down',-4.26),('KU','walk-up',17.18),('WISDM','walk-stairs',11.10)]:
        row=r[(r.ds==ds)&(r.pair==pair)&(r.measure=='original')]
        assert abs(row['mean'].iat[0]-gap)<.0051
    print('passed',len(dirs),len(log),len(recs))
if __name__=='__main__':checks()
