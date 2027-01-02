"""Check the two-library pooling and auxiliary comparisons on the remaining random streams."""
from pilot_inputs import base,torch,vt,DATA,SEEDS,EXTRA,OUT
from fit_pilot import fit
import sys

if __name__=='__main__':
    base.setup()
    controls="--controls" in sys.argv
    todo=[(ds,h,s) for s in (EXTRA if controls else SEEDS+EXTRA) for h in vt.FOLDS for ds in DATA[:2]]
    with torch.cuda.stream(torch.cuda.Stream()):
        for ds,h,s in todo:
            stem=f'{ds}_{h}_{s}'
            if (OUT/(stem+('_controls.npz' if controls else '_more.npz'))).exists():continue
            fit(ds,h,s,follow=True,controls=controls)
            print(stem,flush=True)
    torch.cuda.synchronize()
