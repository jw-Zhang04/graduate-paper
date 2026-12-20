"""Additional H_u fits with the fixed teacher and training schedule."""
import train
from train import OUT, SEEDS, fit, load, predict, monotonic, np, torch


def grouped_target(z,y,u):
    e = z.double().softmax(1)
    h = e.clone()
    for person,c in torch.unique(torch.stack([u,y],dim=1),dim=0):
        mask = (u==person)&(y==c)
        weights = e[mask].sum(0)
        weights[c] = 0
        assert weights.sum()>0
        weights /= weights.sum()
        q = (1-e[mask,c,None])*weights
        q[:,c] = e[mask,c]
        h[mask] = q
        torch.testing.assert_close(q.mean(0),e[mask].mean(0),rtol=0,atol=1e-12)
    torch.testing.assert_close(h.sum(1),torch.ones_like(e[:,0]),rtol=0,atol=1e-12)
    assert torch.equal(h.gather(1,y[:,None]),e.gather(1,y[:,None]))
    return h.float()


if __name__=="__main__":
    train.start = monotonic()
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(2)
    full = load("train")
    with np.load(OUT/"predictions.npz") as prior:
        np.testing.assert_array_equal(prior["seeds"],SEEDS)
        te,se = int(prior["teacher_epoch"]),int(prior["student_epoch"])
        teacher,_ = fit("teacher",42,full,te,None,[])
        h = grouped_target(predict(teacher,full[0]),*full[1:])
        log = []
        models = [fit("Hu",seed,full,se,h,log)[0] for seed in SEEDS]
        x,y,u = load("test")
        np.testing.assert_array_equal(y.cpu().numpy(),prior["labels"])
        np.testing.assert_array_equal(u.cpu().numpy(),prior["person"])
        np.testing.assert_array_equal(predict(teacher,x).cpu().numpy(),prior["teacher_logits"])
    logits = torch.stack([predict(net,x) for net in models]).cpu().numpy()
    np.savez_compressed(OUT/"hu.npz",logits=logits,seeds=SEEDS)
    train.pd.DataFrame(log,columns="n method seed epoch split nll accuracy".split()).to_csv(
        OUT/"hu_curves.csv",index=False)
