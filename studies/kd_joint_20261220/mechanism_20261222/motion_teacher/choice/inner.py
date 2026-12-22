"""Additional teachers only for the nested budget choices."""
from itertools import combinations
from pathlib import Path
import sys

DIR = Path(__file__).resolve().parent
sys.path.insert(0,str(DIR.parent))
import residual as res
from allocation import FOLDS, inputs, torch, pd, np, ce, OUT, VIEWS, SEEDS

POINTS = (150,300,450,600)
INNER = (8101,8102,8103)
RECIPES = ("tree","deep")
ARMS = ["CE"]+[r+a+str(w) for w in (25,50) for r in RECIPES for a in "EP"]


if __name__=="__main__":
    res.setup()
    torch.backends.cudnn.allow_tf32 = True
    d,_,six,_,_,_ = inputs("MOT")
    x = res.tensor(six)
    for held in combinations(FOLDS,3):
        dest = res.model_dir(held)
        dest.mkdir(exist_ok=True)
        for m in res.MEMBERS:
            name = "held"+"".join(map(str,held))+"_"+str(m)
            if not (dest/(name+".csv")).is_file():
                res.fit(d,x,held,m)
            print(name,flush=True)
        nets = res.ensemble(d,held)
        assert len(nets)==3
        for m,net in zip(res.MEMBERS,nets,strict=True):
            use = ~d.fold.isin(held).to_numpy()
            old = pd.read_csv(dest/("held"+"".join(map(str,held))+f"_{m}.csv"))
            assert len(old)==18 and set(old.split)=={"fit"}
            scores = list(res.scores(res.predict(net,x[use]),d.y.to_numpy()[use],d.person.to_numpy()[use]))
            np.testing.assert_allclose(old.query("epoch==15")[["person","n","F1","NLL","accuracy"]],scores,atol=1e-10)
