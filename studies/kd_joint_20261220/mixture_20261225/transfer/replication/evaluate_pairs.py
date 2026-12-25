"""Freeze scores by participant. No target label is used in training or model selection."""
import sys
from pathlib import Path

HERE=Path(__file__).resolve().parent
U=HERE.parent
sys.path.insert(0,str(U))
from evaluate import SEEDS, RUN, torch, base, np, pd, test_sets, group, forward, Student
SAVE=RUN/"replication"


@torch.inference_mode()
def main():
    ev,x=test_sets()
    steps=pd.read_csv(U/"steps.csv").query("policy=='WM' and arm=='LS10'").set_index("outer").selected
    net=Student("motion",5).eval().cuda()
    rows=[]
    for h in range(4):
        tag="".join(str(i) for i in range(4) if i!=h)
        test=(~ev.ds.isin(["MOT","WISDM"])|(ev.h==h)).values
        people,g,y,num=group(ev[test])
        batch=x[test].cuda()
        assert len(people)==18+75+17
        for seed in SEEDS:
            name=f"WM_{tag}_{seed}.pt"
            other=torch.load(SAVE/name,weights_only=True)
            ref=torch.load(RUN/name,weights_only=True)
            for mode,step in [("at_LS",steps[h]),("1800",1800)]:
                models={k:ref[step][k] for k in ["LS10","P3","P6","CE"]}
                models.update(other[step])
                pred={k:forward(net,batch,state).argmax(1) for k,state in models.items()}
                ok={k:v==y for k,v in pred.items()}
                for a,v in pred.items():
                    cm=np.bincount(25*g+5*y+v,minlength=25*len(people)).reshape(-1,5,5)
                    np.testing.assert_array_equal(cm.sum(2),num)
                    block=people.assign(outer=h,seed=seed,mode=mode,step=step,arm=a)
                    for i in range(5):
                        for j in range(5):
                            block[f"n{i}{j}"]=cm[:,i,j]
                    for anchor in ("P6","LS10"):
                        block[anchor+"_fix"]=np.bincount(g,ok[a]&~ok[anchor]).astype(int)
                        block[anchor+"_harm"]=np.bincount(g,ok[anchor]&~ok[a]).astype(int)
                    rows.append(block)
        print(h,flush=True)
    out=pd.concat(rows,ignore_index=True)
    assert len(out)==110*24*(8+13)
    out.to_csv(HERE/"counts.csv.gz",index=False)
    for suffix,dest,n in [(".csv","constraints",288),(".exchange.csv","exchange",96)]:
        frame=pd.concat([pd.read_csv(p.with_suffix(suffix)) for p in sorted(SAVE.glob("WM_*.pt"))])
        assert len(frame)==n
        frame.to_csv(HERE/(dest+".csv"),index=False)


if __name__=="__main__":
    base.setup()
    main()
