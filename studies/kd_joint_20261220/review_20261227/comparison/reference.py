"""Complete the original GPU tournament in this directory, leaving legacy artifacts untouched."""
import sys
from itertools import combinations
from pathlib import Path
from shutil import copyfile

HERE = Path(__file__).resolve().parent
FAIR = HERE.parents[1] / "journal_20261226/fair_kd"
sys.path.insert(0, str(FAIR))
import tournament as ref
from common import base, torch, DS, FOLDS, SEEDS_IN, STEPS, pd

VAL = HERE / "reference/validation"


def inner():
    for ds in DS:
        for a, b in combinations(FOLDS, 2):
            stem = f"{ds}_{a}{b}"
            files = [FAIR / "validation" / (stem + s) for s in (".csv.gz", "_audit.csv")]
            if not all(x.exists() for x in files):
                continue
            t = pd.read_csv(files[0])
            assert set(t.config) == set(ref.CONFIG) and set(t.steps) == set(STEPS)
            assert set(t.seed) == set(SEEDS_IN) and set(t.ds) == {ds}
            assert t.a.eq(a).all() and t.b.eq(b).all()
            assert not t.duplicated(ref.INDEX + ["config"]).any()
            for x in files:
                if not (VAL / x.name).exists():
                    copyfile(x, VAL / x.name)
            print("Reusing", stem, flush=True)
        ref.inner(ds)
        ref.choose(ds)


if __name__ == "__main__":
    ref.VAL = VAL
    VAL.mkdir(exist_ok=True, parents=True)
    if sys.argv[1:] != ["inner"]:
        raise ValueError("Use experiment.py outer for the locked comparison")
    base.setup()
    print(torch.__version__, torch.cuda.get_device_name(), flush=True)
    with torch.cuda.stream(torch.cuda.Stream()):
        inner()
    torch.cuda.synchronize()
