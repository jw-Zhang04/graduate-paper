"""Frozen, matched perturbations of observed windows. Positive loss = lower recall after attenuation."""
from residual_model import ROOT,summarize
from thigh import V,D,G,load
from residual_probe import components
from check import Student,torch,np,pd,Path,io,zipfile
from contextlib import ExitStack
from scipy.signal.windows import tukey

def fields(x,g,y,b,bs):
    r=y-b
    vert,horiz=components(r,g)
    assert np.allclose(vert+horiz,r)
    # +a/G subtracts the corresponding phone component from x=g-a/G.
    a=x-x.mean(1,keepdims=True)
    size=np.linalg.norm(a,axis=(1,2),keepdims=True)
    taper=tukey(80,.25)[None,:,None]
    out={}
    for name,v in dict(res=r,rot=b,total=y,vertical=vert,horizontal=horiz,
                       refined=y-bs,wrong=y-np.roll(b,25,axis=1)).items():
        for tag,shift in [('real',0),('moved',25)]:
            z=np.roll(v,shift,axis=1)
            z=taper*(z-(z*taper).sum(1,keepdims=True)/taper.sum())
            perturb=np.pad(z,((0,0),(10,10),(0,0)))
            change=perturb*size/np.linalg.norm(perturb,axis=(1,2),keepdims=True)
            np.testing.assert_allclose(np.linalg.norm(change,axis=(1,2)),size.ravel())
            np.testing.assert_allclose(change.mean(1),0,atol=1e-9)
            out[name,tag]=change
    return out

@torch.inference_mode()
def forward(net,x):
    raw=torch.from_numpy(x.astype('float32')).transpose(1,2).contiguous()
    raw/=raw.square().mean((1,2),keepdim=True).sqrt()
    return torch.cat([net(xx) for xx in raw.split(192)]).numpy()

def run():
    t,g,w,a=load()
    x=g-a/G
    manifest=pd.read_csv(V.parent/'selection/results/MOT/train.csv.gz').reset_index(names='row')
    key=['person','trial','start','y']
    t=t.merge(manifest[key+['row']],how='left',on=key,validate='one_to_one')
    assert len(t)==len(g) and t.row.notna().all()
    home=Path.home()/'Downloads'
    rows=[];audit=[]
    with ExitStack() as stack:
        old,new=[stack.enter_context(zipfile.ZipFile(home/('HAR_'+s+'.zip'))) for s in ('Intervention_1f00449d','Gait_23d3fcea')]
        folder='investigation/results/runs/'
        def read(z,name):return io.BytesIO(z.read(name))
        for split in ['later','earlier']:
            with np.load(ROOT/(split+'.npz')) as f:
                ids=f['ids'];target=f['target'];rot=f['rigid'];improved=f['slide4']
            for h in (1,2,3):
                pick=t.fold.values[ids]==h
                ix=ids[pick]
                sub=t.iloc[ix]
                with np.load(read(old,folder+f'MOT_{h}.npz')) as f:
                    loc=pd.Index(f['eval_idx']).get_indexer(sub.row)
                    assert min(loc)>=0 and not set(f['train_idx'])&set(sub.row)
                    np.testing.assert_array_equal(f['y'][loc],sub.y)
                    np.testing.assert_array_equal(f['subject'][loc],sub.person)
                xx=x[ix]
                jobs=fields(xx,g[ix,10:-10],target[pick],rot[pick],improved[pick])
                waves=np.concatenate([xx+dose*j for dose in [.05,.025] for j in jobs.values()])
                for seed in [36101,36102]:
                    for arm in ['CE','LS10','P3','P6']:
                        z,base=(old,folder) if arm.startswith('P') else (new,'gait/new_models/')
                        stem=base+f'MOT_{h}_{seed}_{arm}'
                        net=Student('motion',6).eval()
                        net.load_state_dict(torch.load(read(z,stem+'.pt'),map_location='cpu',weights_only=True))
                        orig=forward(net,xx)
                        with np.load(read(z,stem+'.npz')) as f:stored=f['logits'][loc]
                        err=abs(orig-stored).max()
                        flips=(orig.argmax(1)!=stored.argmax(1)).sum()
                        assert err<1e-3 and flips==0,(split,h,seed,arm,err,flips)
                        audit.append(dict(split=split,h=h,seed=seed,arm=arm,n=len(sub),error=err,flips=flips))
                        stim=forward(net,waves).reshape(2,len(jobs),len(xx),6)
                        calls=stim.argmax(3)
                        for (person,y),ind in sub.groupby(['person','y']).indices.items():
                            true=orig[ind].argmax(1)
                            avg=lambda j:100*(j==y).mean(axis=-1)
                            native=avg(true)
                            for n,part in enumerate(list(jobs)[::2]):
                                real=calls[:,2*n,:][:,ind]
                                moved=calls[:,2*n+1,:][:,ind]
                                loss=native-avg(real)
                                excess=avg(moved)-avg(real)
                                change=lambda label:100*((real[0]==label).mean()-(moved[0]==label).mean())
                                rows.append(dict(split=split,person=person,act=['down','up','walk'][y],
                                    component=part[0],arm=arm,seed=seed,n=len(ind),native=native,
                                    loss=loss[0],moved_loss=native-avg(moved)[0],excess=excess[0],half=excess[1],
                                    down=change(0),up=change(1),walk=change(2)))
                print(split,h,len(ix),flush=True)
    pd.DataFrame(audit).to_csv(D/'residual_replay.csv',index=False)
    raw=pd.DataFrame(rows)
    raw.to_csv(ROOT/'intervention_seed.csv.gz',index=False)
    keys=['split','act','arm','person']
    data=raw.drop(columns='seed').groupby(keys+['component']).mean().reset_index()
    blocks={k:v.set_index(keys).drop(columns='component') for k,v in data.groupby('component')}
    extras=[]
    for name in ['rot','total','wrong']:
        extras.append((blocks['res']-blocks[name]).reset_index().assign(component='res_minus_'+name))
    keys=['split','act','component','person']
    pp={k:v.set_index(keys).drop(columns='arm') for k,v in data.groupby('arm')}
    extras.extend([(pp['P6']-pp[k]).reset_index().assign(arm='P6-'+k) for k in ('CE','P3')])
    table=pd.concat([data,*extras],ignore_index=True)
    out=summarize(table.drop(columns='n'),['split','act','arm','component'],'residual_intervention')
    print(out.query("act=='down' and arm=='CE' and field=='excess'").round(3).to_string(index=False))
if __name__=='__main__':run()
