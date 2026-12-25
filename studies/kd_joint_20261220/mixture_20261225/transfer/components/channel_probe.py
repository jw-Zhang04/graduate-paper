"""Post-hoc check of the explicit magnitude channel at the fixed budget."""
from score_views import (HERE,OUT,RUN,SAVE,VIEWS,SEEDS,base,torch,np,pd,Student,group,
                         test_sets,rotate)
from summarize_views import ACT

def features(x,length):
    diff=torch.nn.functional.pad(x.diff(dim=2).norm(dim=1,keepdim=True),(1,0))
    return torch.cat([x,length,diff],1)


@torch.inference_mode()
def run():
    net=Student("motion",5).eval().cuda()
    ev,x=test_sets()
    rows=[]
    for h in range(4):
        name="WM_"+"".join(str(j) for j in range(4) if j!=h)
        mask=((ev.h==h)|~ev.ds.isin(["MOT","WISDM"])).values
        people,g,y,n=group(ev[mask])
        a=x[mask].cuda()
        # Match the CPU window reduction used by score_views before moving to CUDA.
        b=rotate(x[mask])["mean_turn"].cuda()
        # A constant offset changes the magnitude, while first differences are invariant.
        orig=a.norm(dim=1,keepdim=True)
        turned=b.norm(dim=1,keepdim=True)
        torch.testing.assert_close(a.diff(dim=2),b.diff(dim=2),atol=2e-6,rtol=1e-5)
        batch=torch.cat([features(a,orig),features(b,turned),features(b,orig),features(a,turned)])
        assert torch.isfinite(batch).all()
        for seed in SEEDS:
            for v,path in zip(VIEWS,[RUN,RUN/"center",SAVE]):
                state=torch.load(path/f"{name}_{seed}.pt",weights_only=True)
                if v=="device":
                    state=state[v]
                for arm in ["LS10","P6"]:
                    net.load_state_dict(state[1800][arm])
                    scores=[]
                    for part in batch.split(4096):
                        out=net.conv(part)
                        scores.append(net.head(torch.cat([out.mean(2),out.amax(2)],dim=1)))
                    pred=torch.cat(scores).argmax(1).cpu().numpy()
                    for tag,p in zip(["observed","mean_turn","axes_only","norm_only"],np.split(pred,4)):
                        cm=np.bincount(25*g+5*y+p,minlength=len(n)*25).reshape(-1,5,5)
                        r=people.copy()
                        r[ACT]=200*cm.diagonal(axis1=1,axis2=2)/(n+cm.sum(1))
                        r["F1"]=r[ACT].mean(axis=1)
                        rows.append(r.assign(outer=h,seed=seed,view=v,arm=arm,signal=tag))
        print(h,flush=True)
        del batch
    df=pd.concat(rows,ignore_index=True)
    cols=["F1"]+ACT
    ix=["view","arm","signal","ds"]
    refs=pd.read_csv(HERE/"summary.csv").query("mode=='fixed'").set_index(ix)
    check=df[df.signal.isin(["observed","mean_turn"])].groupby(ix)[cols].mean()
    # The main table uses person weighting for the two held sources, which have equal fold sizes.
    errors=(check-refs.loc[check.index,cols]).abs()
    print("Endpoint maximum difference",errors.max().max(),flush=True)
    if errors.max().max()>1e-6:
        print(errors.loc[errors.max(axis=1)>1e-6])
    np.testing.assert_allclose(check,refs.loc[check.index,cols],atol=1e-6,rtol=0)
    df["ds"]=df.ds.replace({"HARTH_thigh":"HARTH","HARTH_back":"HARTH"})
    z=df.groupby(ix+["person","outer","seed"])[cols].mean().reset_index()
    d=z.groupby(ix)[cols].mean()
    out=[]
    for (v,k,ds),t in d.reset_index().groupby(["view","arm","ds"]):
        q=t.set_index("signal")[cols]
        a=q.loc["observed"]-q.loc["axes_only"]
        b=q.loc["observed"]-q.loc["norm_only"]
        total=q.loc["observed"]-q.loc["mean_turn"]
        cross=total-a-b
        for term,value in [("both",total),("axes",a+cross/2),("magnitude",b+cross/2),("interaction",cross)]:
            out.append(dict(view=v,arm=k,ds=ds,term=term,**value))
    pd.DataFrame(out).to_csv(HERE/"channel_effect.csv",index=False)
    d.to_csv(HERE/"channel_scores.csv")


if __name__=="__main__":
    base.setup()
    run()