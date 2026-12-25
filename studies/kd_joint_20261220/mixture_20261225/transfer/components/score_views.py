"""Evaluate clean and paired signals, saving counts instead of duplicate predictions."""
from components_fit import (HERE,OUT,RUN,SAVE,VIEWS,METHODS,SEEDS,motion,torch,np,pd,base)
import sys
sys.path.insert(0,str(OUT))
from evaluate import test_sets
from validate import Student,group

ACTIONS=["walk","run","sit","stand","stairs"]
MATRIX=[f"n{j}{k}" for j in range(5) for k in range(5)]


def rms(x):
    return x.square().mean((1,2),keepdim=True).sqrt()


def unit(x):
    r=rms(x)
    assert r.min()>0
    return x/r


def decomposed(g,u):
    gm=g.mean(2,keepdim=True)
    gd=g-gm
    ud=u-u.mean(2,keepdim=True)
    x=g+u
    torch.testing.assert_close(ud+gd,x-x.mean(2,keepdim=True),atol=1e-6,rtol=1e-5)
    return {"Gmean":unit(gm).expand_as(x),"G":unit(g),"U":unit(u),"Ufixed":u/rms(x),
            "Uc":unit(ud),"U_Gc":unit(u+gd),"centered":unit(ud+gd),"U_Gmean":unit(u+gm)}


def signal_table(t,g,u):
    def centered(x):
        return x-x.mean(2,keepdim=True)
    def norm(x):
        return x.flatten(1).norm(dim=1)
    x=g+u
    d=centered(x)
    gd=norm(centered(g)).square()
    ud=norm(centered(u)).square()
    assert min(norm(u).min(),norm(d).min())>0
    t=t[["person","action"]].copy()
    t["g_rms"]=rms(centered(g)).flatten().numpy()
    t["u_rms"]=rms(centered(u)).flatten().numpy()
    t["g_fraction_pct"]=(100*gd/(gd+ud)).numpy()
    t["u_mean_pct"]=(100*(1-ud/norm(u).square())).numpy()
    t["gain"]=(norm(x)/norm(u)).numpy()
    t["cosine"]=((d*u).sum((1,2))/(norm(d)*norm(u))).numpy()
    t.groupby(["person","action"]).median().to_csv(HERE/"signal_medians.csv")


def rotate(x):
    # A physical half turn about sensor X only for joint. Separate rotations are probes.
    mu=x.mean(2,keepdim=True)
    r=x.new_tensor([1,-1,-1])[None,:,None]
    a=mu*(r-1)
    cases={"mean_turn":x+a,"residual_turn":x*r-a,"joint_turn":x*r}
    for y in cases.values():
        torch.testing.assert_close(rms(x),rms(y),atol=2e-6,rtol=1e-5)
    return cases


def summarize(meta,votes,original):
    people,g,y,counts=meta
    n=len(people)
    rows=[]
    for arm,pred in votes.items():
        cm=np.bincount(25*g+5*y+pred,minlength=25*n).reshape(n,25)
        np.testing.assert_array_equal(cm.reshape(n,5,5).sum(2),counts)
        r=pd.DataFrame(cm,columns=MATRIX)
        for col,ref in [("ls",votes["LS10"]),("own",original[arm])]:
            good=pred==y
            r[col+"_fix"]=np.bincount(g,good&(ref!=y)).astype(int)
            r[col+"_harm"]=np.bincount(g,~good&(ref==y)).astype(int)
            assert (r[col+"_fix"]-r[col+"_harm"]).sum()==good.sum()-(ref==y).sum()
        rows.append(pd.concat([people,r],axis=1).assign(arm=arm))
    return pd.concat(rows,ignore_index=True)


@torch.inference_mode()
def run():
    assert len(list(SAVE.glob("WM_*.pt")))==24
    steps=pd.read_csv(OUT/"steps.csv").query("policy=='WM'").set_index(["outer","arm"]).selected
    ev,x=test_sets()
    g,u=[torch.tensor(a.astype("float32")).transpose(1,2) for a in motion("evaluation")]
    mot=ev.ds=="MOT"
    torch.testing.assert_close(unit(g+u),x[mot.values],atol=2e-6,rtol=1e-5)
    net=Student("motion",5).eval().cuda()
    signal_table(ev[mot],g,u)
    outputs=[]
    for h in range(4):
        tag="".join(str(i) for i in range(4) if i!=h)
        take=((ev.h==h)|~ev.ds.isin(["MOT","WISDM"])).values
        t=ev[take].reset_index(drop=True)
        is_mot=(t.ds=="MOT").values
        mid=(ev.h[mot]==h).values
        full=group(t)
        part=group(t[is_mot])
        signals={"observed":x[take],**rotate(x[take]),
                 **decomposed(g[mid],u[mid])}
        assert is_mot.sum()==mid.sum()
        batch=torch.cat(list(signals.values())).cuda()
        for seed in SEEDS:
            name=f"WM_{tag}_{seed}.pt"
            added=torch.load(SAVE/name,weights_only=True)
            for view in VIEWS:
                states=added[view]
                if view!="device":
                    orig=torch.load((RUN if view=="original" else RUN/"center")/name,weights_only=True)
                    for step in states:
                        states[step].update({k:orig[step][k] for k in METHODS[:4]})
                for mode in ["fixed","selected"]:
                    votes={k:{} for k in signals}
                    for arm in METHODS:
                        step=1800 if mode=="fixed" else steps.loc[h,"P6" if arm=="swap" else arm]
                        net.load_state_dict(states[step][arm])
                        cases=list(signals) if mode=="fixed" else ["observed","U","centered"]
                        data=batch if mode=="fixed" else torch.cat([signals[k] for k in cases]).cuda()
                        z=torch.cat([net(b) for b in data.split(4096)])
                        assert torch.isfinite(z).all()
                        pred=z.argmax(1).cpu().numpy()
                        for k,a in zip(cases,np.split(pred,np.cumsum([len(signals[k]) for k in cases[:-1]]))):
                            votes[k][arm]=a
                    for k in cases:
                        all_ds=len(signals[k])==len(t)
                        origin=votes["observed"] if all_ds else {a:v[is_mot] for a,v in votes["observed"].items()}
                        r=summarize(full if all_ds else part,votes[k],origin)
                        outputs.append(r.assign(outer=h,seed=seed,view=view,mode=mode,signal=k))
        del batch
        print("held fold",h,flush=True)
    pd.concat(outputs,ignore_index=True).to_csv(HERE/"counts.csv.gz",index=False)


if __name__=="__main__":
    base.setup()
    run()