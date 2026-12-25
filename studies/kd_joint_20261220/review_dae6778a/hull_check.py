"""Take the reported hull distances as given. Verify the switches and re-score from local counts."""
from pathlib import Path
from zipfile import ZipFile
from recheck import HERE, U, CM, SITE, KEYS, pd, np

ARCHIVE = Path.home()/"Downloads/HAR_Research_Review_dae6778a.zip"


def main():
    with ZipFile(ARCHIVE) as z, z.open(ARCHIVE.stem+"/tables/hull_decisions.csv.gz") as f:
        choices = pd.read_csv(f,compression="gzip",dtype={"person":str})
    choices = choices.query("mode=='fixed' and method=='pair' and prior in ['observed','run'] and ds!='WISDM'")
    x = pd.read_csv(U/"components/counts.csv.gz",dtype={"person":str})
    x = x.query("mode=='fixed' and signal=='observed' and view in ['original','device'] and ds not in ['MOT','WISDM'] and arm!='swap'").copy()
    cm = x[CM].values.reshape(-1,5,5)
    ix = KEYS+["arm"]
    res = []
    for prior,frame in choices.groupby("prior"):
        w = cm if prior=="observed" else cm/cm.sum(2,keepdims=True)*np.array([.05,.8,.05,.05,.05])[None,:,None]
        x["score"] = (200*w.diagonal(axis1=1,axis2=2)/(w.sum(1)+w.sum(2))).mean(1)
        x["p_run"] = w[:,:,1].sum(1)/w.sum((1,2))
        q = frame.set_index(ix).sort_index()
        y = x.pivot(index=ix,columns="view",values="score").sort_index()
        assert y.index.equals(q.index)
        for col in ["original","device"]:
            np.testing.assert_allclose(y[col],q[col],rtol=0,atol=1e-8)
        np.testing.assert_array_equal(q.switch,(q.dist_X>q.dist_U+1e-10).astype(int))
        y["hull"] = np.where(q.switch,y.device,y.original)
        np.testing.assert_allclose(y.hull,q.replay,rtol=0,atol=1e-8)
        y["majority"] = np.where(x[x.view=="original"].set_index(ix).p_run.loc[y.index]>.5,y.device,y.original)
        y["KU_only"] = np.where(y.index.get_level_values("ds")=="KU",y.device,y.original)
        y["switch"] = q.switch
        y = y.reset_index()
        y["site"] = y.ds
        y.ds = y.ds.replace(SITE)
        out = y.groupby(["arm","site"])[["original","device","hull","majority","KU_only","switch"]].mean()
        mean = y.groupby(["arm","ds"])[out.columns].mean().groupby("arm").mean()
        mean["hull_gap"] = mean.hull-mean[["device","original"]].max(axis=1)
        res.extend([out.reset_index().assign(prior=prior),mean.reset_index().assign(prior=prior,site="mean")])
    assert len(res)==4
    pd.concat(res).to_csv(HERE/"hull_check.csv",index=False)


if __name__=="__main__":
    main()
