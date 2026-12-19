"""P0. Equal class weights, paired participants, never pool fitted seeds before F1."""
from actions import P,G,sys,np,pd
sys.path.insert(0,str(P.parent/'stat_review'))
from mathcheck import score,weights,interval,dev,person
from sklearn.metrics import f1_score

def together(group,contrasts):
    mat=np.column_stack(list(contrasts.values()))
    half=np.quantile(np.abs(mat[1:]-mat[0]).max(1),.95)
    return [[group,name,a[0],*interval(a),a[0]-half,a[0]+half] for name,a in zip(contrasts,mat.T)]

COLUMNS='group contrast estimate lo hi joint_lo joint_hi'.split()

def balanced(v,d,w):
    # One vector per recording, zero contribution if a sampled class is absent.
    out=0
    for c,ix in d.groupby('class_id').indices.items():
        u=w[:,person(d)[ix]]
        out=out+(u@v[...,ix].reshape(-1,len(ix)).T)/np.maximum(1,u.sum(1,keepdims=True))
    return 100*out.reshape((len(w),)+v.shape[:-1])/d.class_id.nunique()

def analyze(name):
    d=dev if name=='phone' else pd.read_csv(G/'usc/files.csv').query("include==1 and part=='dev'").drop(columns='fold').reset_index(drop=True)
    w=weights(d,2718 if name=='phone' else 14459)
    z=np.load(P/f'{name}.npz')
    np.testing.assert_array_equal(z['record'],d.record)
    k=d.class_id.nunique()
    mo=score(d,z['motion'],w,k).mean((1,2))
    v=balanced(z['votes'].mean(0),d,w)
    cells=[]
    records=[]
    seeds=[]
    contrasts={}
    predictions=z['pred']
    results={}
    for j,m in enumerate(z['methods']):
        p=predictions[:,:,j]
        all_f=score(d,p,w,k)
        f=all_f.mean((1,2))
        correct=p==d.class_id.to_numpy()[:,None]
        av=correct.mean((0,1,-1))*100
        D=f[:,1]-f[:,0]
        truth,paired=(v[:,j,1]-v[:,j,0]).transpose(2,0,1)
        results[m]=mo[:,j],D[:,1],paired[:,1],truth[:,1],f
        for i,event in enumerate(['natural','shift']):
            a,b=correct[:,:,0,i],correct[:,:,1,i]
            hit=balanced(np.stack([a,~a & b,a & ~b]).mean((1,2,4)),d,w)
            recall=hit[:,1]-hit[:,2]
            np.testing.assert_allclose(recall,balanced(b.mean((0,1,3))-a.mean((0,1,3)),d,w),atol=1.e-9)
            cells.append([name,m,event,mo[0,j],*f[0,:,i],D[0,i],truth[0,i],paired[0,i],truth[0,i]-paired[0,i],
                          hit[0,0],hit[0,1],hit[0,2],recall[0],100*hit[0,1]/(100-hit[0,0])])
        a=av[0,0]-av[0,2]
        records.append([name,m,f[0,0,0]-mo[0,j],av[0,0].mean(),av[0,2].mean(),a.mean(),av[1,0].mean()-av[1,2].mean()])
        s=all_f[0].mean(0)
        for l,seed in enumerate(z['seeds']):
            seeds.append([name,m,seed,*list((s[l,1]-s[l,0])[:2])])
    components=[]
    for m in ('rms','direction','base'):
        a=results[m]
        b=results['center']
        for i,metric in enumerate(['motion','D_shift','mid_shift']):
            if m!='base': contrasts[m+'_minus_center_'+metric]=a[i]-b[i]
        gap=a[4][:,0,1]-b[4][:,0,1]
        r=a[1]/(100-a[4][:,0,1])
        s=b[1]/(100-b[4][:,0,1])
        initial=-gap*(r+s)/2
        rate=(r-s)*(100-(a[4][:,0,1]+b[4][:,0,1])/2)
        np.testing.assert_allclose(initial+rate,a[1]-b[1],atol=1e-9)
        components.append([name,m,initial[0],rate[0],*interval(rate),*(100*np.array([r[0],s[0]]))])
    post=together(name+'_exploratory',{'direction_minus_rms_'+metric:results['direction'][i]-results['rms'][i]
           for i,metric in enumerate(['motion','D_shift','mid_shift','truth_shift'])})
    print(name,np.array([x[2] for x in together(name,contrasts)]).round(3),flush=True)
    return cells,together(name,contrasts)+post,components,records,seeds

if __name__=='__main__':
    fields=[('mechanism','dataset method view motion other own D true_vote paired_vote remaining_vote recall0 corrected broken recall_gain recovered_pct'),
            ('mechanism_tests',' '.join(COLUMNS)),('room','dataset reference initial fraction lo_fraction hi_fraction reference_pct center_pct'),
            ('disruption','dataset method fusion_minus_motion_f1 correct_audio_acc scrambled_acc loss_other loss_own'),
            ('mechanism_seeds','dataset method seed natural shift')]
    for (fn,cols),blocks in zip(fields,zip(analyze('phone'),analyze('usc'))):
        frame=pd.DataFrame(blocks[0]+blocks[1],columns=cols.split())
        frame.to_csv(P/(fn+'.csv'),index=False)
