"""Independent release-level exclusions, time checks and exact feature comparisons."""
from zipfile import ZipFile
import re

from intake import HERE, PREV, CACHE, ROOT, np, pd, members, combinations
from develop import training, inputs
from design import meta


def exclusions():
    entries=[]
    for path in [CACHE/'attoumi_sample.csv',PREV/'candidates.csv',PREV/'group_holdout'/'members.csv',
                 PREV/'transfer'/'candidates.csv',PREV/'prospective'/'members.csv']:
        entries.append(pd.read_csv(path)[['uid','timestamp']])
    prev=pd.concat(entries)
    opening=pd.read_csv(CACHE/'selected.csv')
    with ZipFile(CACHE/'partition.zip') as z:
        fold={uid:int(re.search(r'fold_(\d+)',n)[1]) for n in z.namelist()
              if '_test_' in n for uid in z.read(n).decode().split()}
    raw=pd.read_csv(PREV/'manifest.csv')
    dev=raw[raw.part=='dev']
    arch=pd.read_csv(ROOT/'archive'/'candidates.csv')
    new=pd.read_csv(ROOT/'fresh'/'candidates.csv')
    labels=combinations(CACHE)
    checks=[]; totals=0
    with ZipFile(CACHE/'original_labels.zip') as src, ZipFile(CACHE/'features.zip') as signals:
        labs,files=map(members,(src,signals))
        for p,uid in enumerate(sorted(files),1):
            times=pd.read_csv(signals.open(files[uid]),usecols=['timestamp'],compression='gzip')
            used=set(times.iloc[opening.loc[opening.person_order==p,'feature_row']].timestamp)
            used.update(prev[prev.uid==uid].timestamp)
            totals+=len(used)
            old=np.array(sorted(used))
            for s in [new,arch,dev]:
                d=s[s.person==p]
                assert (d.uid==uid).all() and (d.fold==fold[uid]).all()
            now=new[new.person==p]
            if not len(now): continue
            x=now.timestamp.to_numpy()
            assert (np.searchsorted(old,x-600,side='right')==np.searchsorted(old,x+600)).all()
            assert (np.diff(np.sort(x))>=600).all()
            rawlabels=pd.read_csv(src.open(labs[uid]),compression='gzip').sort_values('timestamp')
            rawlabels.columns=rawlabels.columns.str.removeprefix('original_label:')
            mapped=np.zeros(len(rawlabels),int)
            for i,(terms,activity) in enumerate(labels.items(),1):
                hit=np.logical_and.reduce([rawlabels[key].to_numpy()==1 for key in terms])
                mapped[hit]=i
            ts=rawlabels.timestamp.to_numpy()
            names=np.array(['']+list(labels.values()))
            cut=np.r_[True,(np.diff(ts)>90)|(mapped[1:]!=mapped[:-1])|(mapped[1:]==0)]
            groups=np.cumsum(cut)
            idx=np.searchsorted(ts,x)
            assert np.array_equal(ts[idx],x) and np.array_equal(names[mapped[idx]],now.label.to_numpy())
            assert np.unique(groups[idx]).size==len(x)
            np.testing.assert_array_equal(~np.isin(groups[idx],groups[np.searchsorted(ts,old)]),now.clean_bout)
            earlier=dev[dev.person==p].timestamp.to_numpy()
            if len(earlier):
                assert not np.isin(groups[idx],groups[np.searchsorted(ts,earlier)]).any()
                diff=x[:,None]-earlier
                assert np.abs(diff).min()>=3600
                np.testing.assert_array_equal((diff>=3600).all(axis=1),now.forward)
                assert (now.status!='new_person').all()
            else:
                assert now.forward.sum()==0 and (now.status=='new_person').all()
            checks.append([p,len(x),int(now.forward.sum()),len(used),now.clean_bout.sum()])
    assert totals==4126 and sum(v[1] for v in checks)==len(new)
    pd.DataFrame(checks,columns='person candidates forward old_records other_bout'.split()).to_csv(
        HERE/'source_check.csv',index=False)
    print('Checked source lists and full timelines',totals,len(new),len(checks))


def compare():
    dev,x,ext,xe=training()
    held=meta('locked')
    test=pd.read_csv(HERE/'fresh.csv')
    tx=inputs(ROOT/'fresh'/'features.npz',test)
    transfer=pd.read_csv(HERE.parent/'partial_choice_20261212'/'transfer'/'tests.csv')
    ty=inputs(PREV/'transfer'/'natural.npz',transfer)
    sets=[('dev',x),('archive',xe[len(x):]),('locked',inputs(PREV/'locked.npz',held)),('old_transfer',ty)]
    rows=[]
    for source,features in sets:
        for name,subset in [('motion',slice(0,66)),('audio',slice(66,118)),('joint',slice(0,118))]:
            q=features[:,:,subset].reshape(len(features)*3,-1)
            t=tx[:,:,subset].reshape(len(test)*3,-1)
            codes=np.unique(np.vstack([q,t]),axis=0,return_inverse=True)[1].reshape(-1)
            matches=np.isin(codes[len(q):],codes[:len(q)])
            rows.append([source,name,len(q),len(t),matches.sum()])
    out=pd.DataFrame(rows,columns='previous field previous_windows new_windows identical'.split())
    out.to_csv(HERE/'source_matches.csv',index=False)
    assert out.query("field=='joint'").identical.sum()==0
    print(out.to_string(index=False))
    rows=[]
    for key,d in [('dev',dev),('expanded',ext),('forward',dev)]:
        for f in (range(5) if key!='forward' else [-1]):
            train=d[d.fold!=f]
            te=test[test.fold==f] if f>=0 else test[test.forward==1]
            if f>=0:
                assert not set(train.person)&set(te.person)
            else:
                assert set(te.person).issubset(train.person)
            for c,label in d.groupby('class_id').label.first().items():
                a=train[train.class_id==c]
                b=te[te.class_id==c]
                rows.append([key,f,c,label,len(a),a.person.nunique(),len(b),b.person.nunique()])
    out=pd.DataFrame(rows,columns='source outer class_id label train_records train_people test_records test_people'.split())
    out.to_csv(HERE/'outer_support.csv',index=False)
    print('Missing training support')
    print(out.query('train_records == 0').to_string(index=False))


if __name__=='__main__':
    exclusions()
    compare()
