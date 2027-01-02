"""Read only row-indexed numeric data. No code from the supplied zip is executed."""
from wave_regression import DATA, SEEDS, LABELS, D, OUT, packet, meta, parts, weights
from io import BytesIO
from zipfile import ZipFile
import sys
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import log_softmax
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits


def held(z,ds,h,s,arm,rows):
    return packet(z,f'results/{ds}_{h}_{s}_{arm}_-1',rows)


def readout(x,y,tr,w):
    scale = StandardScaler().fit(x[tr],sample_weight=w)
    design = np.c_[scale.transform(x),np.ones(len(y))]
    fit = design[tr]
    k = y.max()+1
    truth = np.eye(k)[y[tr]]
    # Average multinomial loss with the same C=.05 penalty, excluding the intercept.
    def objective(v):
        b = v.reshape(k,-1,order='F')
        logp = log_softmax(fit@b.T,axis=1)
        loss = -np.sum(w[:,None]*truth*logp) + 10*np.sum(b[:,:-1]**2)
        grad = ((np.exp(logp)-truth)*w[:,None]).T@fit
        grad[:,:-1] += 20*b[:,:-1]
        return loss/w.sum(),grad.ravel(order='F')/w.sum()
    sol = minimize(objective,np.zeros(k*design.shape[1]),jac=True,method='L-BFGS-B',
                   options=dict(maxiter=1000,gtol=1e-7,ftol=64*np.finfo(float).eps,maxls=50))
    assert sol.success
    return design[~tr]@sol.x.reshape(k,-1,order='F').T,scale


def quality(y,p,groups):
    err = ref = 0.
    for i in groups:
        a,b = y[i],p[i]
        ac,bc = a-a.mean(0),b-b.mean(0)
        err = err+np.array([np.mean((a-b)**2),np.mean((ac-bc)**2)])
        ref = ref+np.array([np.mean(a*a),np.mean(ac*ac)])
    assert ref.min()>0
    return 100*(1-err/ref)


def metrics(y,p,k,acts):
    cm = np.bincount(y*k+p,minlength=k*k).reshape(k,k)
    n = cm.sum(1)
    assert n[acts].min()>0
    rec = 100*cm.diagonal()/n.clip(1)
    return np.array([rec[acts].mean(),(200*cm.diagonal()/(n+cm.sum(0)).clip(1)).mean() if n.min() else np.nan,
                     rec[acts[0]],rec[acts[1:]].mean()])


def teachers(z,ds,t,h):
    out=[]
    for j,fit,_ in parts(t,h):
        if j==3:continue
        a = {}
        for arm in 'ADG':
            stem = f'{ds}_{h}_{27023 if arm=="A" else 27019}_{arm}_{j}'
            raw = packet(z,'inner_external/'+stem,t.row[~fit])
            inner = (t.fold[~fit]!=h).to_numpy()
            saved = packet(z,'cache/'+stem,t.row[~fit & (t.fold!=h)])
            np.testing.assert_array_equal(saved['z'],raw['z'][inner])
            a[arm] = raw['z'][~inner]
        out.append({k:(a['A']+a[k]).argmax(1) for k in 'GD'}|
                   {'single'+k:a[k].argmax(1) for k in 'GD'})
    return out


def audit(z,ds,cloud_only):
    t = meta(z,ds)
    lab = LABELS[ds]
    k = len(lab)
    acts = [lab.index(v) for v in ['walk','up','down','stairs'] if v in lab]
    changes,skills,checks,shared = [],[],[],[]
    for h in [1,2,3]:
        tr = t.fold.to_numpy()!=h
        ev = t[~tr].reset_index(drop=True)
        teacher = teachers(z,ds,t,h)
        obj = packet(z,f'proxy/{ds}_{h}_target',t.row)
        truth = obj['truth'][~tr]
        y = t.y.to_numpy()
        if not cloud_only:
            with np.load(OUT/f'{ds}_{h}.npz') as f:
                np.testing.assert_array_equal(f['rows'],t.row)
                data = dict(f)
            a = np.full((len(t),k),np.nan)
            for j,_,va in parts(t,h):
                if j<3:
                    a[va] = packet(z,f'cache/{ds}_{h}_27023_A_{j}',t.row[va])['z']
            w = weights(t[tr])
            w *= 1200/w.sum()
        for s in SEEDS:
            r = packet(z,f'proxy/{ds}_{h}_{s}',ev.row)
            calls = {name:r[name].argmax(1) for name in ['Base','Real','Pred','Null','FixedPred']}
            aux = {}
            pred = {'Tree':obj['ip'][~tr],'TreePerm':obj['permuted'][~tr]}
            for name in ['A','KDD','KDG','PermG','LateG','LateD','AuxG','AuxPerm','AuxA','LS',
                         'OrigZAG','OrigZA','OrigZAS','OrigZAR','OrigZAW']:
                b = held(z,ds,h,s,name,ev.row)
                calls[name] = b['z'].argmax(1)
                if name=='A' and not cloud_only: a[~tr] = b['z']
                if name=='OrigZA': np.testing.assert_allclose(r['Base'],b['z'],atol=1e-7)
                if name in ('AuxG','AuxPerm'):
                    np.testing.assert_allclose(b['truth']*b['sd']+b['mu'],truth,atol=2e-6)
                    aux[name] = (b['truth'].astype(float),b['pred'].astype(float))
                    pred[name] = (b['pred']*b['sd']+b['mu']).astype(float)
            def replace(p):
                # Hold every coefficient including intercept fixed and change only J.
                return r['Real']+((p-truth)/r['Real_sd'][-5:])@r['Real_coef'][:,-5:].T
            np.testing.assert_allclose(replace(pred['Tree']),r['FixedPred'],atol=1e-8)
            for name in ['AuxG','AuxPerm']:
                calls['Fixed'+name] = replace(pred[name]).argmax(1)
            pairs = ['Real-Base','Pred-Base','Pred-Null','FixedPred-Base','FixedAuxG-Base','FixedAuxG-FixedAuxPerm',
                     'LateG-LateD','LateG-A','KDG-KDD','KDG-A','KDG-PermG','AuxG-AuxPerm','AuxG-AuxA','AuxG-A',
                     'OrigZAG-OrigZA','OrigZAG-OrigZAS','OrigZAG-OrigZAR','OrigZAG-OrigZAW']
            if not cloud_only:
                x = np.c_[a-a.mean(1,keepdims=True),data['ax']]
                assert np.isfinite(x).all()
                for label,v in [('Base',x),('Real',np.c_[x,obj['truth']])]:
                    u,scale = readout(v,y,tr,w)
                    np.testing.assert_allclose(scale.mean_,r[label+'_mu'],atol=1e-9)
                    np.testing.assert_allclose(scale.scale_,r[label+'_sd'],atol=1e-9)
                    checks.append((ds,h,s,label,abs(u-r[label]).max(),(u.argmax(1)!=calls[label]).sum()))
                for label,col in [('Wave','sync'),('Shift','shift')]:
                    pred[label] = data[col][~tr]
                    calls[label] = readout(np.c_[x,data[col]],y,tr,w)[0].argmax(1)
                    calls['Fixed'+label] = replace(pred[label]).argmax(1)
                pairs += ['Wave-Base','Shift-Base','Wave-Shift','Real-Wave','FixedWave-Base','FixedWave-FixedShift']
            for person,g in ev.groupby('person'):
                keys = [ds,h,s,person]
                ids = g.index.to_numpy()
                groups = [g.index[g.y==c] for c in acts]
                def q(p):
                    return quality((truth-obj['mu'])/obj['sd'],(p-obj['mu'])/obj['sd'],groups)
                qs = {l:q(p) for l,p in pred.items()}
                # The auxiliary head used augmented moments, unlike the proxy.
                for name,ab in aux.items():qs[name]=quality(*ab,groups)
                for l,b in [('Tree','TreePerm'),('AuxG','AuxPerm'),('Wave','Shift')]:
                    if l in qs:qs[l+'-'+b] = qs[l]-qs[b]
                for name,v in qs.items():skills.append(keys+[name,*v])
                if not cloud_only:
                    # Same person, true action and original (incorrect) prediction.
                    for act,ids_c in zip(acts,groups):
                        base = calls['Base'][ids_c]
                        wrong = base!=act
                        real = (calls['Real'][ids_c]==act)&wrong
                        # Sensitivity to the base margin. Split each original prediction stratum in two.
                        yy = r['Base'][ids_c]
                        margin = yy[:,act]-np.max(np.delete(yy,act,axis=1),axis=1)
                        finer = 2*base
                        for c in np.unique(base):
                            sel = base==c
                            finer[sel] += margin[sel]>np.median(margin[sel])
                        def excess(v,key):
                            st = np.unique(key,return_inverse=True)[1]
                            return v-(np.bincount(st,v)/np.bincount(st))[st]
                        ref = calls['Real'][ids_c]==act
                        def rates(arm):
                            win = calls[arm][ids_c]==act
                            return 100*np.array([np.mean(win&real),np.mean(win*excess(real,base)),
                                np.mean(win&wrong),np.mean(~win&~wrong)])
                        cw,cs = rates('Wave'),rates('Shift')
                        delta = (calls['Wave'][ids_c]==act).astype(int)-(calls['Shift'][ids_c]==act)
                        def aligned(event,sign,key):
                            return 100*np.mean(sign*delta*excess(event,key))
                        measures=[aligned(real,1,finer),aligned(~ref&~wrong,-1,base),aligned(~ref&~wrong,-1,finer)]
                        shared.append(keys+[lab[act],100*real.mean(),*cw,*cs,cw[1]-cs[1],
                            100*np.mean(~ref&~wrong),*measures])
                for span,ix in [('all',ids),('interior',g.index[g.interior].to_numpy())]:
                    yy = ev.y.to_numpy()[ix]
                    if not set(acts).issubset(yy):continue
                    values = {name:metrics(yy,c[ix],k,acts) for name,c in calls.items()}
                    for pair in pairs:
                        a1,a0 = pair.split('-')
                        ca,cb = calls[a1][ix]==yy,calls[a0][ix]==yy
                        def avg(v):return 100*np.mean([v[yy==c].mean() for c in acts])
                        diff = values[a1]-values[a0]
                        fix,harm = avg(ca&~cb),avg(cb&~ca)
                        assert abs(fix-harm-diff[0])<1e-8
                        changes.append(keys+[span,pair,*diff,fix,harm])
                    for tag,student in [('',('LateG','LateD')),('single',('KDG','KDD'))]:
                        td = np.mean([metrics(yy,p[tag+'G'][ix],k,acts)-metrics(yy,p[tag+'D'][ix],k,acts)
                                      for p in teacher],axis=0)
                        gap = td-(values[student[0]]-values[student[1]])
                        for label,val in [('Teacher',td),('Gap',gap)]:
                            changes.append(keys+[span,tag+label,*val,np.nan,np.nan])
    return changes,skills,checks,shared


def summarize(df,by,metrics):
    rows=[]
    for names,g in df.groupby(by):
        meta = dict(zip(by,names if isinstance(names,tuple) else [names]))
        main=[]
        def add(ds,p):
            for j,m in enumerate(metrics):
                if not np.isfinite(p[:,j]).all():continue
                lo,hi = np.quantile(p[1:,j],[.025,.975])
                rows.append(meta|dict(ds=ds,metric=m,n=len(people) if ds!='main3' else total,
                                      mean=p[0,j],lo=lo,hi=hi))
        total=0
        for i,ds in enumerate(DATA):
            people = g[g.ds==ds].groupby('person')[metrics].mean()
            n = len(people)
            assert n>0
            rng = np.random.default_rng(290102+i)
            wt = rng.multinomial(n,np.full(n,1/n),size=15000)/n
            vals = np.vstack([people.to_numpy().mean(0),wt@people.to_numpy()])
            add(ds,vals)
            if ds!='KU':
                total += n
                main.append(vals)
        add('main3',np.mean(main,axis=0))
    return pd.DataFrame(rows)


def verify(z,s,q):
    for name,contrasts in [('differences',['KDG-KDD','KDG-PermG','LateG-LateD','AuxG-AuxPerm','OrigZAG-OrigZA']),
                           ('proxy',['Real-Base','Pred-Base','Pred-Null']),('gap',['fusion','single'])]:
        old = pd.read_csv(BytesIO(z.read('summary/'+name+'.csv')))
        if 'window' in old: old=old[old.window=='all']
        old = old[old.contrast.isin(contrasts)&old.metric.isin(['gait','macroF1'])].copy()
        if name=='gap':old.contrast=old.contrast.replace({'fusion':'Gap','single':'singleGap'})
        cols = ['ds','contrast','metric']
        aligned = old.merge(s[s.window=='all'],on=cols,validate='1:1')
        assert len(aligned)==len(contrasts)*10
        for key in ['mean','lo','hi']:np.testing.assert_allclose(aligned[key+'_x'],aligned[key+'_y'],atol=1e-7)
    for path,method,metric in [('proxy_quality','Tree-TreePerm','delta_within'),('aux_quality','AuxG-AuxPerm','within')]:
        old = pd.read_csv(BytesIO(z.read('summary/'+path+'.csv')))
        if 'arm' in old:old=old[old.arm.isin(['proxy',method])]
        val = old[old.metric==metric].set_index('ds')['mean'].sort_index()
        cur = q[(q.contrast==method)&(q.metric=='within')].set_index('ds')['mean'].sort_index()
        np.testing.assert_allclose(val,cur,atol=.0001)


def main(path,cloud_only):
    changes,skills,checks,shared=[],[],[],[]
    with ZipFile(path) as z,threadpool_limits(limits=1):
        for ds in DATA:
            a,b,c,joint = audit(z,ds,cloud_only)
            changes.extend(a); skills.extend(b);checks.extend(c); shared.extend(joint)
        keys = ['ds','h','seed','person']
        metrics = ['gait','macroF1','walk','stairs','fix','harm']
        df = pd.DataFrame(changes,columns=keys+['window','contrast']+metrics)
        qf = pd.DataFrame(skills,columns=keys+['contrast','total','within'])
        sc = summarize(df,['window','contrast'],metrics)
        sq = summarize(qf,['contrast'],['total','within'])
        verify(z,sc,sq)
        print('cloud reference checks passed')
        if cloud_only:return
        chk = pd.DataFrame(checks,columns=['ds','fold','seed','readout','max_diff','flips'])
        print(chk.groupby('readout')[['max_diff','flips']].max())
        assert chk.flips.sum()==0 and len(chk)==48 and chk.max_diff.max()<1e-6
        met = ['real_fix','wave_common','wave_excess','wave_fix','wave_harm',
               'shift_common','shift_excess','shift_fix','shift_harm','extra','real_harm','extra_margin','shared_harm','shared_harm_margin']
        all_act = pd.DataFrame(shared,columns=keys+['act']+met)
        people = all_act.groupby(keys)[met].mean().reset_index()
        people['excess_difference'] = people.extra_margin-people.shared_harm_margin
        met.append('excess_difference')
        net = df.query("window=='all' and contrast=='Wave-Base'").set_index(keys).gait.sort_index()
        np.testing.assert_allclose((people.wave_fix-people.wave_harm),net.to_numpy(),atol=1e-7)
        sharing = summarize(people.assign(scope='gait'),['scope'],met)
        all_act['excess_difference'] = all_act.extra_margin-all_act.shared_harm_margin
        all_act['wave_net'] = all_act.wave_fix-all_act.wave_harm
        all_act['real_net'] = all_act.real_fix-all_act.real_harm
        all_act.to_csv(OUT/'action_person.csv.gz',index=False)
        by_action = []
        for (ds,act),part in all_act.groupby(['ds','act']):
            g = part.groupby('person')[met+['wave_net','real_net']].mean()
            n = len(g)
            wt = np.random.default_rng(290102+DATA.index(ds)).multinomial(n,np.full(n,1/n),15000)/n
            lo,hi = np.quantile(wt@g.to_numpy(),[.025,.975],axis=0)
            for col,val,l,r in zip(g,g.mean(),lo,hi):
                by_action.append(dict(ds=ds,act=act,n=n,metric=col,mean=val,lo=l,hi=r))
        pd.DataFrame(by_action).to_csv(D/'action.csv',index=False,float_format='%.9g')
        sharing.to_csv(D/'overlap.csv',index=False,float_format='%.9g')
        folds = df.query("window=='all'").groupby(['ds','h','contrast'])[['gait','macroF1']].mean()
        folds.to_csv(D/'folds.csv',float_format='%.9g')
        people.to_csv(OUT/'shared_person.csv.gz',index=False)
        qdiff = qf[qf.contrast=='Wave-Shift'].groupby(['ds','person']).within.mean()
        matched = df[df.window=='all'].pivot_table(index=['ds','person'],columns='contrast',values='gait')
        matched = matched[['Real-Base','Wave-Base','Wave-Shift']].join(qdiff.rename('Qdiff'))
        matched.to_csv(D/'paired.csv',float_format='%.9g')
        for name,table in [('readout_check',chk),('changes',sc),('quality',sq),('person',df),('q_person',qf)]:
            file = D/(name+'.csv') if 'person' not in name else OUT/(name+'.csv.gz')
            table.to_csv(file,index=False,float_format='%.9g')
        print(sc.query("ds=='main3' and window=='all'").pivot(index='contrast',columns='metric',values='mean').round(3))
        print(sq.query("ds=='main3'").round(3).to_string(index=False))


if __name__=='__main__':main(sys.argv[1],'--cloud-only' in sys.argv)
