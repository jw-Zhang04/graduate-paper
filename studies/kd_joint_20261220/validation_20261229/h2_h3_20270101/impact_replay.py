"""Test global and local reversals separately. Interventions are digital stress tests."""
from contextlib import ExitStack
from impact import D, OUT, G, ACT, load, SPAN, centre
from residual_intervene import forward, Student, torch, np, pd, Path, io, zipfile
from residual_model import summarize
from thigh import V
from validation_20261229.collection_check import evaluation


def probes(x):
    length=np.linalg.norm(x,axis=2,keepdims=True)
    direction=x/length
    rev=x[:,::-1]
    c=centre(length[:,:,0]-1)
    rows=np.arange(len(x))[:,None]
    offset=np.arange(-SPAN,SPAN+1)
    j=c[:,None]+offset
    # Taper only the odd component. The endpoints of each patch remain unchanged.
    taper=np.hanning(2*SPAN+1)[None,:,None]
    change=np.zeros_like(x)
    patch=x[rows,j]
    change[rows,j]=taper*(patch[:,::-1]-patch)
    shifted=np.roll(change,25,axis=1)
    shifted[c>=50]=np.roll(change[c>=50],-25,axis=1)
    np.testing.assert_allclose(change.sum(1),0,atol=1e-12)
    np.testing.assert_allclose((change*change).sum((1,2)),(shifted*shifted).sum((1,2)))
    assert not np.any(change*shifted)
    # Reverse the magnitude envelope or the vector direction, preserving total energy.
    waves=dict(real=x,reverse=rev,local=x+change,moved=x+shifted,
               undo=(x+change)[:,::-1],undo_moved=(x+shifted)[:,::-1],
               mag=direction*length[:,::-1],orient=direction[:,::-1]*length,
               offset=direction*np.roll(length,25,axis=1),roll=np.roll(x,25,axis=1))
    np.testing.assert_allclose(waves['mag'][:,::-1],waves['orient'])
    for name in ('mag','orient','offset','roll'):
        np.testing.assert_allclose((waves[name]**2).sum((1,2)),(x*x).sum((1,2)))
    return waves


def measure(net,x,sub,reference,meta,audit):
    waves=probes(x)
    out=forward(net,np.concatenate(list(waves.values()))).reshape(len(waves),len(x),6)
    diff=abs(out[0]-reference).max()
    flips=(out[0].argmax(1)!=reference.argmax(1)).sum()
    assert diff<.001 and flips==0,(meta,diff,flips)
    audit.append(meta|dict(n=len(x),err=diff,flips=flips))
    calls=100.*(out.argmax(2)==0)
    margins=out[:,:,0]-out[:,:,1:].max(2)
    frames=[]
    for label,values in [('down_pct',calls),('margin',margins)]:
        df=pd.DataFrame(dict(zip(waves,values)))
        df['reverse_effect']=df.reverse-df.real
        df['local_excess']=df.local-df.moved
        df['restore_excess']=df.undo_moved-df.undo
        df['mag_vs_offset']=df.mag-df.offset
        df['orient_vs_offset']=df.orient-df.offset
        df['rev_vs_roll']=df.reverse-df.roll
        frames.append(df.assign(person=sub.person.values,action=np.array(ACT)[sub.y.values],
                                measure=label,**meta))
    return pd.concat(frames).groupby([*meta,'measure','person','action']).mean().reset_index()


def main(test=measure,name="impact_pilot",arms=("CE","P3","P6")):
    t,g,_,a=load()
    x=g-a/G
    key=['person','trial','start','y']
    frames=[];audit=[]
    manifest=pd.read_csv(V.parent/'selection/results/MOT/train.csv.gz').reset_index(names='row')
    t=t.merge(manifest[key+['row']],on=key,how='left',validate='1:1',sort=False)
    assert t.row.notna().all()
    archives=['Intervention_1f00449d','Gait_23d3fcea']
    with ExitStack() as stack:
        old,new=[stack.enter_context(zipfile.ZipFile(Path.home()/'Downloads'/('HAR_'+s+'.zip'))) for s in archives]
        def read(z,name): return io.BytesIO(z.read(name))
        folder='investigation/results/runs/'
        for h in (1,2,3):
            sub=t[t.fold==h]
            with np.load(read(old,folder+f'MOT_{h}.npz')) as f:
                loc=pd.Index(f['eval_idx']).get_indexer(sub.row)
                assert min(loc)>=0 and not set(f['train_idx'])&set(sub.row)
                np.testing.assert_array_equal(f['y'][loc],sub.y)
                np.testing.assert_array_equal(f['subject'][loc],sub.person)
            for seed in (36101,36102):
                for arm in arms:
                    archive,base=(new,'gait/new_models/') if arm=='CE' else (old,folder)
                    stem=base+f'MOT_{h}_{seed}_{arm}'
                    net=Student('motion',6).eval()
                    net.load_state_dict(torch.load(read(archive,stem+'.pt'),map_location='cpu',weights_only=True))
                    with np.load(read(archive,stem+'.npz')) as f:ref=f['logits'][loc]
                    frames.append(test(net,x[sub.index],sub,ref,
                        dict(source='pilot',width=1,h=h,seed=seed,arm=arm),audit))
    export(frames,audit,name)


def export(frames,audit,name):
    df=pd.concat(frames)
    pd.DataFrame(audit).to_csv(D/(name+'_audit.csv'),index=False)
    keys=['width','arm','measure','action']
    people=df.drop(columns=['source','h','seed']).groupby(keys+['person']).mean().reset_index()
    summary=summarize(people,keys,name)
    print(name,len(summary),'rows')


if __name__=='__main__':
    main()
