"""Explain what changes an inner decision without reusing any test labels to make it."""
from intake import HERE, PREV, ROOT, K
from models import CHOICES,TUNE,FINAL,threadpool_limits,scores,np,pd
from design import meta
from paired import counts,draw_weights,draws
from score import predictions


def check(src,d,path,k,usc=False):
    inner=pd.read_csv(path/'inner_scores.csv').query('training==@src')
    original=pd.read_csv(path/'selected.csv').query('training==@src')
    out=[]; comparison=[]
    with np.load(path/'inner_predictions.npz') as arrays:
        np.testing.assert_array_equal(TUNE,arrays['seeds'])
        for panel,sub in inner.groupby('outer'):
            predictions=[]
            for name in CHOICES:
                p=arrays[f'{src}_{panel}_{name}']
                use=(p>=0).all(0).reshape(-1,3)
                assert np.all(use==use[:,0:1])
                mask=use[:,0]
                assert np.all(p[:,~use.ravel()]==-1)
                if panel>=0: np.testing.assert_array_equal(mask,d.fold!=panel)
                else:
                    with np.load(HERE/'design.npz') as z:
                        np.testing.assert_array_equal(np.flatnonzero(mask),z['time_valid'])
                predictions.append(p[:,use.ravel()].reshape(len(TUNE),-1,3))
            people=d[mask].reset_index(drop=True)
            weights=draw_weights(people,stratified=not usc)
            estimate=[]; simulations=[]
            for name,p in zip(CHOICES,predictions):
                s=scores(np.repeat(people.class_id.to_numpy(),3),p.reshape(len(p),-1),k)
                row=sub[sub.candidate==name].iloc[0]
                np.testing.assert_allclose(s.mean(0),[row.macro_f1,row.accuracy],atol=1e-7)
                estimate.append(s.mean(0))
                _,t,b=counts(people,p,k)
                simulations.append(draws(t,b,weights))
            point=np.stack(estimate)
            bydraw=np.stack(simulations)
            pick=point[:,0].argmax()
            guard=np.where(point[:,1]>=point[0,1],point[:,0],-np.inf).argmax()
            assert CHOICES[pick]==original[original.outer==panel].selected.iat[0]
            rechoose=bydraw[:,:,0].argmax(0)
            runner=np.argsort(-point[:,0],kind='stable')[1]
            th=bydraw[pick,:,0]-bydraw[runner,:,0]
            comparison.append([src,panel,CHOICES[pick],CHOICES[runner],point[pick,0]-point[runner,0],
                point[pick,1]-point[runner,1],np.mean(rechoose==pick)*100,*np.quantile(th,[.025,.975]),CHOICES[guard]])
            for i,name in enumerate(CHOICES):
                out.append([src,panel,name,len(people),people.person.nunique(),*point[i],
                            int((rechoose==i).sum()),float(np.mean(rechoose==i)*100)])
    return out,comparison


def decompose():
    d=pd.read_csv(HERE/'fresh.csv')
    models=predictions(d,'unseen')
    choices=pd.read_csv(HERE/'selected.csv').query("training=='dev'").set_index('outer')
    accuracy=[]; classes=[]
    for panel,g in d.groupby('fold'):
        y=np.repeat(g.class_id.to_numpy(),3)
        loss=lambda name: (models[name][:,g.index].reshape(len(FINAL),-1)==y)*100.
        base=loss('leaf1')
        selector=loss('tuned')
        np.testing.assert_array_equal(selector,loss(choices.loc[panel,'selected']))
        diff=selector-base
        accuracy.append([panel,len(g),g.person.nunique(),choices.loc[panel,'selected'],base.mean(),
                        selector.mean(),diff.mean(),diff.mean()*len(g)/len(d),np.sum(diff.mean(1)<0)])
        for c,label in g.groupby('class_id').label.first().items():
            use=y==c
            classes.append([panel,c,label,g[g.class_id==c].person.nunique(),use.sum()//3,
                         diff[:,use].mean(),diff[:,use].mean()*use.sum()/(3*len(d))])
    a=pd.DataFrame(accuracy,columns='outer records people choice acc_base acc_selected delta contribution seeds_declined'.split())
    b=pd.DataFrame(classes,columns='outer class_id label people records accuracy_delta contribution'.split())
    effect=pd.read_csv(HERE/'unseen_effects.csv').query("comparison=='capacity' & metric=='accuracy'").change.iat[0]
    np.testing.assert_allclose([a.contribution.sum(),b.contribution.sum()],effect)
    a.to_csv(HERE/'capacity_folds.csv',index=False,float_format='%.10g')
    b.to_csv(HERE/'capacity_classes.csv',index=False,float_format='%.10g')
    print(a.round(3).to_string(index=False))


def training_groups():
    raw=pd.read_csv(PREV/'manifest.csv').query("part=='dev'")
    ext=pd.read_csv(ROOT/'archive'/'qc.csv').query("qc=='ok'")
    fresh=pd.read_csv(ROOT/'fresh'/'qc.csv').query("qc=='ok'")
    rows=[]
    for name,d in [('dev',raw),('expanded',pd.concat([raw,ext],ignore_index=True))]:
        for f in (-1,0,1,2,3,4):
            sample=d[d.fold!=f]; target=fresh[(fresh.fold==f)|(f==-1)]
            g=sample.groupby(['person','label']).bout.nunique()
            same=target.merge(sample[['person','bout']].drop_duplicates(),on=['person','bout'])
            if f>=0: assert len(same)==0 and set(target.person).isdisjoint(sample.person)
            rows.append([name,f,len(sample),sample.person.nunique(),len(g),g.sum(),
                         (g==1).sum(),(g==2).sum(),(g>=3).sum(),len(same)])
    out=pd.DataFrame(rows,columns='training fold_excluded records people groups bouts one_bout two_bouts three_plus shared_with_test'.split())
    out.to_csv(HERE/'training_groups.csv',index=False)
    print(out.query('fold_excluded==-1').to_string(index=False))


def run():
    d=meta('dev')
    u=HERE/'usc'
    usc=pd.read_csv(u/'files.csv').query("include==1 & part=='dev'").reset_index(drop=True)
    ext=pd.concat([d,pd.read_csv(HERE/'archive.csv')],ignore_index=True)
    a=[]; b=[]
    for name,table in [('dev',d),('expanded',ext),('time',d),('usc',usc)]:
        x,y=check(name,table,u if name=='usc' else HERE,12 if name=='usc' else K,name=='usc')
        a.extend(x);b.extend(y)
    for nm,rows,cols in [('inner_reselection',a,'source outer candidate records people f1 acc wins percent'),
        ('inner_margin',b,'source outer selected runner_up f1_margin accuracy_margin win_percent paired_lo paired_hi accuracy_guard')]:
        t=pd.DataFrame(rows,columns=cols.split())
        t.to_csv(HERE/(nm+'.csv'),index=False,float_format='%.10g')
        if nm=='inner_margin': print(t.round(3).to_string(index=False))
    decompose()
    training_groups()


if __name__=='__main__':
    with threadpool_limits(limits=1): run()
