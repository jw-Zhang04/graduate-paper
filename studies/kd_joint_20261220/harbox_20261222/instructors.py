"""Fixed five-class teachers. Inner and outer cross-fitting share no held person."""
from itertools import combinations
from pathlib import Path
from time import perf_counter
import os
import sys

for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[name] = '1'
os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
from prepare import CACHE, HERE, OUT, CLASSES, np, pd
sys.path.insert(0, str(HERE.parent/'mechanism_20261222'))
from allocation import FOLDS, SEEDS, torch, ce
from fit_allocation import setup
import deep_fit as teacher
from scipy.special import softmax

MEMBERS = teacher.MEMBERS
STORE = CACHE/'teachers'
K = len(CLASSES)


def dataset():
    d = pd.read_csv(OUT/'windows.csv.gz')
    six = np.load(CACHE/'six.npy')
    assert six.shape == (11426,100,6) and six.dtype==np.float32
    assert d.paired.all() and d.id.tolist()==list(range(len(six)))
    assert d.groupby('fold').person.nunique().eq(23).all() and d.person.nunique()==92
    assert d.groupby('person').y.nunique().eq(K).all()
    return d, six


def cuda(x):
    return torch.from_numpy(x.transpose(0,2,1).copy()).cuda()


def key(held):
    return ''.join(map(str,held))


def load(held, member, people):
    path = STORE/f'held{key(held)}_{member}.pt'
    state = torch.load(path, map_location='cpu', weights_only=True)
    assert tuple(state['excluded'])==held and state['member']==member
    assert state['people']==sorted(people)
    net = teacher.Teacher()
    net.load_state_dict(state['state'])
    return net.cuda().eval()


def forest(features, y):
    model = ce.train.ExtraTreesClassifier(n_estimators=128, min_samples_leaf=5, criterion='entropy',
        max_features='sqrt', class_weight='balanced', random_state=7201)
    model.fit(features,y)
    np.testing.assert_array_equal(model.classes_,np.arange(K))
    return model


def train():
    setup()
    torch.backends.cudnn.allow_tf32=True
    STORE.mkdir(exist_ok=True,parents=True)
    d,six = dataset()
    raw = cuda(six)
    rows,ledger,pred = [],[],{}
    features = ce.train.teacher_features(six)
    start = perf_counter()
    for n in (3,2):
        for held in combinations(FOLDS,n):
            mask = d.fold.isin(held).to_numpy()
            people = np.unique(d.person[~mask])
            assert len(people)==23*(4-n) and set(people).isdisjoint(d.person[mask])
            tag = key(held)
            ledger.append(dict(held=tag,fit=' '.join(map(str,people)),
                excluded=' '.join(map(str,sorted(set(d.person[mask])))),n=int((~mask).sum())))
            probs = []
            for m in MEMBERS:
                file = STORE/f'held{tag}_{m}'
                if not file.with_suffix('.csv').exists():
                    teacher.fit(d,raw,held,m,fold_size=23,destination=STORE)
                rows.append(pd.read_csv(file.with_suffix('.csv'),dtype={'held':str}))
                net = load(held,m,people)
                with np.load(file.with_suffix('.npz')) as f:
                    np.testing.assert_array_equal(f['index'],np.flatnonzero(mask))
                    np.testing.assert_array_equal(teacher.predict(net,raw[mask]),f['logits'])
                    probs.append(softmax(f['logits'].astype(float),1))
                print('teacher',tag,m,round(perf_counter()-start,1),flush=True)
            if n==2:
                pred['deep'+tag] = np.mean(probs,axis=0)
                pred['tree'+tag] = forest(features[~mask],d.y.to_numpy()[~mask]).predict_proba(features[mask])
                pred['id'+tag] = np.flatnonzero(mask)
    data = pd.concat(rows,ignore_index=True)
    assert len(data)==30*92*3 and not data.duplicated(['held','member','epoch','person']).any()
    data.to_csv(OUT/'teacher_curve.csv.gz',index=False)
    pd.DataFrame(ledger).to_csv(OUT/'teachers.csv',index=False)
    np.savez_compressed(OUT/'teacher_outputs.npz',**pred)
    print('teacher fits checked',len(rows),flush=True)


def models(d,six,held):
    features=ce.train.teacher_features(six)
    nets,trees={},{}
    for v in FOLDS:
        if v in held:
            continue
        excluded=tuple(sorted((*held,v)))
        fit=~d.fold.isin(excluded).to_numpy()
        people=set(d.person[fit])
        assert len(people)==23*(4-len(excluded)) and people.isdisjoint(d.person[~fit])
        nets[v]=[load(excluded,m,people) for m in MEMBERS]
        trees[v]=forest(features[fit],d.y.to_numpy()[fit])
        if len(held)==1:
            mask=~fit
            with np.load(OUT/'teacher_outputs.npz') as saved:
                np.testing.assert_array_equal(trees[v].predict_proba(features[mask]),saved['tree'+key(excluded)])
                batch=cuda(six[mask])
                used=d.fold.to_numpy()[mask]==v
                batch[~used]=0  # The held batch shape matches the archived prediction pass.
                with torch.backends.cudnn.flags(enabled=True,deterministic=True,allow_tf32=True):
                    probs=[softmax(teacher.predict(net,batch).astype(float),1) for net in nets[v]]
                np.testing.assert_array_equal(np.mean(probs,axis=0)[used],saved['deep'+key(excluded)][used])
    return nets,trees


if __name__=='__main__':
    train()
