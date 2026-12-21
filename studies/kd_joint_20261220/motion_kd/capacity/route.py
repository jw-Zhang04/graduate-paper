"""Route only the E versus H difference. First letter is the encoder, second is the head."""
import sys
import numpy as np
import pandas as pd

from score_width import data
from train_width import ROUTES,run


if __name__=="__main__":
    ds = sys.argv[1]
    d,x,dest,source = data(ds)
    steps = pd.read_csv(dest/"steps.csv",index_col="fold").common.to_dict()
    with np.load(source/"targets.npz") as z:
        targets = {name+str(h):z[name+str(h)] for h in steps for name in "HE"}
    if sys.argv[2:]==["--psd"]:
        arms,widths = ("PSD",),("base",)
    else:
        assert not sys.argv[2:]
        arms,widths = ROUTES,("base","wide","small")
    run(ds,d,x,targets,{h:(step,) for h,step in steps.items()},600,dest,arms=arms,widths=widths,workers=6)
