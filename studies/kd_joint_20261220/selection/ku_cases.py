"""Post hoc diagnosis of the two largest participant gains. No model selection or fitting."""
import numpy as np
import pandas as pd
import torch

from cohorts import OUT, ce, ku_windows
from model import load, predict
from run_selection import scores

ROOT = OUT/"KU"


@torch.inference_mode()
def observations():
    d, x, _ = ku_windows(False)
    pd.testing.assert_frame_equal(d,pd.read_csv(ROOT/"evaluation.csv.gz").drop(columns="paired_row"))
    choices = pd.read_csv(ROOT/"choices.csv").pivot(index="h",columns="policy",values="arm")
    raw = torch.from_numpy(x)
    rotated = raw*torch.tensor([1.,-1.,-1.])
    assert torch.equal(rotated.square(),raw.square())
    for h, row in choices.iterrows():
        part = d[d.fold==h]
        mask = d.fold.to_numpy()==h
        for seed in ce.SEEDS:
            folder = ROOT/f"fold{h}_{seed}"
            with np.load(folder/"scores.npz") as saved:
                for policy in ("baseline","teacher"):
                    a = row[policy]
                    model, meta = load(folder/(a+".pt"))
                    assert set(meta["people"]).isdisjoint(part.person)
                    for turned, stream in enumerate((raw,rotated)):
                        z = torch.cat([predict(model,v) for v in stream[mask].split(512)]).numpy()
                        if not turned:
                            np.testing.assert_array_equal(z.argmax(1),saved[a].argmax(1))
                        for u,n,f1,_,_ in scores(z,part.y.to_numpy(),part.person.to_numpy()):
                            keep = part.person.to_numpy()==u
                            y, pred = part.y.to_numpy()[keep], z[keep].argmax(1)
                            t = x[part.index[keep]].astype(float)
                            rms = np.sqrt((t*t).mean((1,2)))
                            a0, a2 = t[y==3,:,0], t[y==3,:,2]
                            angle = (a0*a2).sum(1)/np.sqrt((a0*a0).sum(1)*(a2*a2).sum(1))
                            yield (h,u,seed,policy,a,turned,n,f1,
                                   (y<4).sum(),((y<4)&(pred==5)).sum(),(y==3).sum(),((y==3)&(pred==0)).sum(),
                                   (y==5).sum(),((y==5)&(pred==4)).sum(),
                                   rms[y<4].min(),rms[y==5].max(),rms[y==3].min(),rms[y==0].max(),np.median(angle))


if __name__=="__main__":
    torch.set_num_threads(1)
    cols = ("h person seed policy arm turned n F1 dynamic dyn_to_sit run run_to_down sit sit_to_stand "
            "min_dynamic max_sit min_run max_down original_run_xz").split()
    table = pd.DataFrame(observations(),columns=cols)
    archived = pd.read_csv(OUT/"per_person.csv.gz")
    archived = archived[(archived.ds=="KU")&archived.name.isin(["teacher","baseline"])]
    index = ["h","person","seed","policy"]
    orig = table[table.turned==0].set_index(index)
    ref = archived.rename(columns={"name":"policy"}).set_index(index)
    pd.testing.assert_series_equal(orig.F1.sort_index(),ref.F1.sort_index(),atol=1e-10,rtol=0)
    assert len(table)==18*6*2*2 and not table.duplicated(index+["turned"]).any()
    table.to_csv(ROOT/"cases.csv.gz",index=False)
    print(table.groupby(["person","turned","policy"]).F1.mean().unstack([1,2]).round(2).to_string())
