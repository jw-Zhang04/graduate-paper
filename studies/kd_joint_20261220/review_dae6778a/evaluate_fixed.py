"""Score once at 1800 steps, including paired flips against each actual comparator."""
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
U = HERE.parent/"mixture_20261225/transfer"
sys.path.insert(0,str(U))
from evaluate import RUN, SEEDS, Student, np, pd, torch, base, forward, group, score, test_sets

SAVE = RUN/"review_dae6778a"


@torch.inference_mode()
def main():
    ev, x = test_sets()
    net = Student("motion",5).eval().cuda()
    rows = []
    for h in range(4):
        tag = "".join(str(i) for i in range(4) if i!=h)
        sel = (~ev.ds.isin(["MOT","WISDM"]) | (ev.h==h)).values
        idx = group(ev[sel])
        y = idx[2]
        batch = x[sel].cuda()
        for seed in SEEDS:
            name = f"WM_{tag}_{seed}.pt"
            ref = torch.load(RUN/name,weights_only=True)[1800]
            swap = torch.load(RUN/"components"/name,weights_only=True)["original"][1800]["swap"]
            new = torch.load(SAVE/name,weights_only=True)
            states = {a:ref[a] for a in ("CE","LS10","P3","P6")}
            states.update(swap=swap,**{"matched_"+a:v for a,v in new.items()})
            z = {a:forward(net,batch,w) for a,w in states.items()}
            for arm,data in z.items():
                own = "matched_P6" if arm.startswith("matched") else "P6"
                # fix/harm on each baseline row describe switching FROM that row TO the named P6.
                frame = score(idx,data,z["LS10"].argmax(1)==y).drop(columns=["fix","harm"])
                for key in (["P6","matched_P6"] if arm in ("CE","LS10") else [own]):
                    flips = score(idx,z[key],data.argmax(1)==y)
                    np.testing.assert_allclose(flips.acc-frame.acc,flips.fix-flips.harm,atol=1e-10)
                    frame[key+"_fix"] = flips.fix
                    frame[key+"_harm"] = flips.harm
                rows.append(frame.assign(outer=h,seed=seed,arm=arm))
        print("scored",h,flush=True)
    out = pd.concat(rows,ignore_index=True)
    assert len(out)==24*110*8 and np.isfinite(out.F1).all()
    out.to_csv(HERE/"people.csv.gz",index=False)
    for k,n in [("graph",54),("energy",6)]:
        parts = sorted(SAVE.glob("*."+k+".csv"))
        # After consolidation, the two training audits are kept as single tables.
        if not parts:
            assert len(pd.read_csv(HERE/(k+".csv"))) == n*24
            continue
        assert len(parts)==24
        x = pd.concat([pd.read_csv(p) for p in parts])
        assert len(x)==n*24
        x.to_csv(HERE/(k+".csv"),index=False)


if __name__=="__main__":
    base.setup()
    main()
