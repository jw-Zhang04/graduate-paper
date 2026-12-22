"""Cross two fixed Jacobians with two training-label interventions on paired streams."""
from residual import HERE, DEST, setup, np, pd, torch, perf_counter
from allocation import OUT, VIEWS, SEEDS, steps, appearances, streams
from common_state import batches, jacobians, analyze, get_cell, self_check

CROSS = HERE/"cross"


def run(panel):
    sources = {"tree":(OUT,panel),"deep":(DEST,"MOT") if panel=="MOT" else (OUT,"deep")}
    values = {}
    for name,(base,tag) in sources.items():
        v = pd.read_csv(base/tag/"response.csv").query("arm=='V'").set_index(["h","seed"])
        j = pd.read_csv(base/tag/"joint.csv").set_index(["h","seed"])
        assert v.b2.min()>0 and abs(j.b2).max()<1e-8
        values[name] = v[["b2"]].join(j[["net_B","net_W","net_C"]])
    start = perf_counter()
    for h,train,held,x,test in batches(panel):
        for s in SEEDS:
            key = f"fold{h}_{s}"
            dest = CROSS/f"{panel}_{key}.csv"
            if dest.is_file():
                continue
            net,items,_ = streams(x,h,s,steps(panel,h),train.y.nunique())
            ids = items[0].flatten().cpu().numpy()
            views = items[1].flatten(0,1)
            present,g,w = appearances(train,ids)
            net.eval().cuda()
            dim = sum(a.numel() for a in net.head.parameters())
            q,states,old,targets = {},{},{},{}
            for name,(base,tag) in sources.items():
                indices,q[name],seen,_,_,_ = get_cell(tag,h,s,base)
                np.testing.assert_array_equal(indices,ids)
                src = VIEWS if base==OUT else base
                f = torch.load(src/tag/(key+".pt"),map_location="cpu",weights_only=True)
                states[name] = f["syncPG" if base==OUT else "P"]
                targets[name] = seen["P"]
                if base==OUT:
                    old[name] = pd.read_csv(base/tag/(key+".gradient.csv")).query("part=='all' and weight=='equal'")
            rows = []
            for ref in ("initial","tree","deep"):
                if ref!="initial":
                    net.load_state_dict(states[ref])
                    with torch.no_grad():
                        check = torch.cat([net(batch) for batch in views.split(512)]).cpu().numpy()
                    np.testing.assert_array_equal(check,targets[ref])
                for source in sources:
                    reuse = source in old and ref in ("initial",source)
                    if reuse:
                        state = "initial" if ref=="initial" else "P"
                        record = old[source].set_index("state").loc[state]
                    if not reuse or (h==0 and s==SEEDS[0]):
                        blocks,maps,err = jacobians(net,views,present,ids,train,g,w,q[source],h,s,False,
                                                     h==0 and s==SEEDS[0])
                        entry = next(analyze(blocks,maps,dim,None,grad_error=err))
                        assert entry["part"]=="all" and entry["weight"]=="equal"
                        if reuse:
                            keys = [k for k in entry if k.endswith(("HD","HH"))]
                            np.testing.assert_allclose([entry[k] for k in keys],record[keys].to_numpy(float),
                                                       rtol=1e-7,atol=1e-11)
                        record = entry
                        del blocks
                    row = dict(panel=panel,h=h,seed=s,ref=ref,source=source,reuse=reuse,
                               **values[source].loc[h,s].to_dict())
                    row["end"] = row["net_B"]/row["b2"]
                    for metric in ["HD","HH"]:
                        diff = record["V_"+metric]-record["R_"+metric]
                        row[metric] = diff
                        row["K"+metric] = diff/row["b2"]
                        row["cross"+metric] = diff-record["self_"+metric]
                        row["adjusted"+metric] = diff-record["add_"+metric]
                    rows.append(row)
            pd.DataFrame(rows).to_csv(dest,index=False)
            print(panel,h,s,round(perf_counter()-start,1),flush=True)


def summarize():
    raw = pd.concat([pd.read_csv(f) for f in sorted(CROSS.glob("*_fold*.csv"))],ignore_index=True)
    assert len(raw)==2*24*3*2 and not raw.duplicated(["panel","h","seed","ref","source"]).any()
    tables = []
    for panel,g in raw.groupby("panel"):
        val = g.set_index(["ref","source","h","seed"]).sort_index()
        for field in ["KHD","KHH","HD","HH"]:
            z = val[field]
            tt,td,dt,dd = (z.loc[a,b] for a,b in [("tree","tree"),("tree","deep"),("deep","tree"),("deep","deep")])
            label,network = (td-tt+dd-dt)/2,(dt-tt+dd-td)/2
            np.testing.assert_allclose(label+network,dd-tt,atol=1e-12)
            changes = dict(tree_at_tree=tt,deep_at_tree=td,tree_at_deep=dt,deep_at_deep=dd,
                        label_at_initial=z.loc["initial","deep"]-z.loc["initial","tree"],
                        label_at_tree=td-tt,label_at_deep=dd-dt,state_on_tree=dt-tt,state_on_deep=dd-td,
                        labels=label,state=network,interaction=dd-dt-td+tt,diagonals=dd-tt)
            for concept,x in changes.items():
                assert len(x)==24
                tables.append(dict(panel=panel,metric=field,contrast=concept,mean=x.mean(),low=x.min(),
                                 high=x.max(),positive=(x>0).sum(),negative=(x<0).sum(),
                                 folds_negative=(x.groupby("h").mean()<0).sum()))
    table = pd.DataFrame(tables)
    raw.to_csv(HERE/"cross_cells.csv",index=False)
    table.to_csv(HERE/"cross_summary.csv",index=False)
    print(table.query("metric=='KHD'").round(6).to_string(index=False))


if __name__=="__main__":
    CROSS.mkdir(exist_ok=True)
    self_check()
    setup()
    with torch.cuda.stream(torch.cuda.Stream()):
        for panel in ("MOT","WISDM"):
            run(panel)
    torch.cuda.synchronize()
    summarize()
