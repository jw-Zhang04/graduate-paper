"""Score all prespecified fold assignments without treating re-use as independent tests."""
from refit import R,HERE,ROTATIONS,NAMES,FINAL,np,pd,scores,K
from bridge import waves


def data():
    reference=waves()
    # On the official development folds, the accuracy condition always
    # retained the original model.
    check=pd.read_csv(HERE/'inner_margin.csv').query("source=='dev'")
    assert check.accuracy_guard.eq('leaf1').all() and len(check)==5
    for i,(d,methods) in enumerate(reference):
        methods['guard']=methods['leaf1']
        yield i,'official',d,methods,d.fold.to_numpy()
    selected=pd.read_csv(R/'chosen.csv')
    people=pd.read_csv(R/'people.csv').set_index('person')
    with np.load(R/'predictions.npz') as z:
        np.testing.assert_array_equal(z['panels'],list(ROTATIONS))
        np.testing.assert_array_equal(z['first'],reference[0][0].record)
        np.testing.assert_array_equal(z['second'],reference[1][0].record)
        np.testing.assert_array_equal(z['seeds'],FINAL)
        assert z['models'].tolist()==list(NAMES)
        p=z['pred']
        cut=len(z['first'])
    for m,q in zip(ROTATIONS,p):
        rows=selected[selected.training==f'rotation{m}'].set_index('outer')
        assert set(rows.index)==set(range(5))
        for i,(d,_) in enumerate(reference):
            use=slice(None,cut) if i==0 else slice(cut,None)
            methods={name:arr[:,use] for name,arr in zip(NAMES,q)}
            f=d.person.map(people[str(m)]).to_numpy()
            for policy,col in [('tuned','selected'),('guard','guard')]:
                val=np.full_like(methods['leaf1'],-1)
                for panel in rows.index:
                    idx=f==panel
                    val[:,idx]=methods[rows.loc[panel,col]][:,idx]
                assert (val>=0).all()
                methods[policy]=val
            yield i,str(m),d,methods,f


def main():
    pairs={'capacity':('tuned','leaf1'),'guarded':('guard','leaf1'),'guard_vs_tuned':('guard','tuned'),
           'diversity':('spread','single'),'more_data':('extra_leaf1','leaf1')}
    all_metrics=[]; per_panel=[]; summary=[]
    for i,name,d,methods,folds in data():
        y=np.repeat(d.class_id.to_numpy(),3)
        totals={b:scores(y,p.reshape(len(FINAL),-1),K) for b,p in methods.items()}
        for model,z in totals.items():
            all_metrics.append([i+1,name,model,*z.mean(0)])
        for key,(left,right) in pairs.items():
            comp=totals[left]-totals[right]
            summary.append([i+1,name,key,*comp.mean(0),*(comp>1e-10).sum(0)])
            for panel in range(5):
                mask=folds==panel
                a=methods[left][:,mask]
                b=methods[right][:,mask]
                t=d.class_id.to_numpy()[mask]
                acc=((a==t[None,:,None]).mean()-(b==t[None,:,None]).mean())*100
                per_panel.append([i+1,name,key,panel,int(mask.sum()),len(np.unique(t)),
                                  acc,acc*mask.mean()])
    for name,rows,columns in [('scores',all_metrics,'wave split model macro_f1 accuracy'),
        ('by_fold',per_panel,'wave split comparison fold records classes accuracy_change contribution'),
        ('effects',summary,'wave split comparison macro_f1 accuracy f1_positive acc_positive')]:
        table=pd.DataFrame(rows,columns=columns.split())
        table.to_csv(R/(name+'.csv'),index=False,float_format='%.10g')
        if name=='effects':
            for key in ('macro_f1','accuracy'):
                print(table.pivot(index=['wave','split'],columns='comparison',values=key).round(3))


if __name__=='__main__': main()
