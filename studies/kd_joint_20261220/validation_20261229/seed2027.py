"""Independent outer-seed sensitivity check, with the original stage-3 choices."""
import pandas as pd
import perf3_run as run

ARMS = ("CE", "Prior3", "Prior6", "SFixed6", "KD", "LowKD")


def main():
    recipes = run.load_recipe()
    locks = pd.read_csv(run.HERE / "results/performance/locks.csv")
    assert len(locks) == 352
    # Process-local settings only. The six-seed analysis and predictions stay intact.
    run.ROOT = run.HERE / "runs" / "seed2027"
    run.SEEDS = (2027,)
    run.GRIDS = {a: run.GRIDS[a] for a in ARMS}
    with run.lease(), run.torch.cuda.stream(run.torch.cuda.Stream()):
        run.base.setup()
        signature = run.code_id()
        for ds in run.DATA:
            study = run.Study(ds, recipes, signature)
            ref = run.HERE / "runs/performance/contract" / (ds + ".json")
            assert ref.read_bytes() == (run.ROOT / "contract" / ref.name).read_bytes()
            choices = locks[locks.ds == ds].set_index(["h", "width", "arm"], verify_integrity=True)
            study.outer(choices.sort_index(), reuse=False)
            run.torch.cuda.synchronize()
    assert len(list((run.ROOT / "outer").glob("*.npz"))) == 32


if __name__ == "__main__":
    main()
