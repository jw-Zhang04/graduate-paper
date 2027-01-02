"""Describe where teacher and current student disagree on the fixed Prior6 trajectory."""
from source_trees import D, RUN, OUT, cases, LABELS, N, np, pd


def top_ten(score):
    cut = np.partition(score,-10,axis=1)[:,[-10]]
    above, tied = score>cut, score==cut
    mass = above + tied*((10-above.sum(1))/tied.sum(1))[:,None]
    np.testing.assert_allclose(mass.sum(1),10.)
    return mass


def summarize():
    rows, actions = [],[]
    for ds,h,seed,stem in cases():
        with np.load(RUN/f'tree_{ds}_{h}.npz') as f, np.load(OUT/f'{stem}_inputs.npz') as inp:
            ids = inp['ids'].reshape(N,96)
            y = f['y'][ids]
            p = f['q'][ids]
            t = np.take_along_axis(p,y[:,:,None],axis=2)[:,:,0]
            tc = p.argmax(2)==y
        with np.load(RUN/f'{stem}.npz') as f:
            s,correct,w = f['trace'].reshape(N,96,3).transpose(2,0,1)
        assert np.all((s>=0)&(s<=1)) and np.all((correct==0)|(correct==1))
        assert not np.any((s>.5)&(correct==0)) and not np.any((s<1/p.shape[2]-1e-6)&(correct==1))
        err = correct==0
        target = tc & err
        for j,name in enumerate(LABELS[ds]):
            mask = y==j
            actions.append([ds,h,seed,name,100*t[mask].mean(),100*tc[mask].mean(),100*err[mask].mean(),
                            100*target[mask].mean()])
        for name,g in [('All',None),('TopVote',p.max(2)),('Window',t),('TruthGap',1-t),
                       ('Student',1-s),('Joint',t*(1-s))]:
            take = np.ones_like(s) if g is None else top_ten(g)
            rows.append([ds,h,seed,name,100*(take*tc).sum()/take.sum(),100*(take*err).sum()/take.sum(),
                         100*(take*target).sum()/take.sum(),100*(take*target).sum()/target.sum(),
                         100*(take*target).sum()/(take*err).sum()])
    data = pd.DataFrame(rows,columns=['ds','fold','seed','score','tree_correct','student_wrong',
                                     'tree_right_student_wrong','coverage','tree_right_given_student_wrong'])
    assert data.notna().all().all()
    data.to_csv(RUN/'teaching_folds.csv',index=False)
    table = data.groupby(['ds','score']).mean().drop(columns=['seed','fold'])
    table.to_csv(D/'teaching.csv',float_format='%.6f')
    print(table.round(2).to_string())
    a = pd.DataFrame(actions,columns=['ds','fold','seed','action','true_vote','tree_correct',
                                      'student_wrong','tree_right_student_wrong'])
    a.groupby(['ds','action']).mean().drop(columns=['seed','fold']).to_csv(D/'training_actions.csv',float_format='%.6f')


if __name__=='__main__':
    summarize()
