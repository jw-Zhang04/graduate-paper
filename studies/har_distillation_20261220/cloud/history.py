"""Recalculate historical results from frozen GitHub tables. A local checkout or two may be supplied."""
from pathlib import Path
from urllib.request import urlopen
import numpy as np,pandas as pd,json,sys
from scipy.stats import spearmanr
P=Path(__file__).parent
def load(k):
    sha,rel=json.loads((P/'sources.json').read_text())[k]
    path=P/'sources'/(k+'.csv')
    if not path.exists():
        path.parent.mkdir(parents=True,exist_ok=True)
        if len(sys.argv)==3: raw=(Path(sys.argv[1 if sha.startswith('f918') else 2])/rel).read_bytes()
        else: raw=urlopen('https://raw.githubusercontent.com/jw-Zhang04/graduate-paper/'+sha+'/'+rel,timeout=50).read()
        if b',' not in raw.splitlines()[0]: raise ValueError(rel)
        path.write_bytes(raw)
    return pd.read_csv(path)
def save(d,n):
    d.to_csv(P/('history_'+n+'.csv'),index=False)
def wrist():
    for byclass in [False,True]:
        both=[]
        for name in (['pac','opc'] if byclass else ['pam','opp']):
            d=load(name).query('scope=="complete" and rule=="strict"').copy()
            if name.startswith('p'):
                if byclass:
                    ex=d.query('split=="original" and subject=="pooled"')
                    save(ex,'pam_original')
                d=d.query('split=="loso" and subject!="pooled"').copy()
                d['config']='pam_wrist'
            d['model']=d.model.replace('nystroem_rbf','rbf')
            ids=['config','model']+(['activity'] if byclass else [])
            m=d.pivot(index=ids+['subject'],columns='method',values=('f1' if byclass else 'macro_f1'))*100
            assert not m.isna().any().any()
            m['infer_delta']=m.multi_teacher-m.wrist_ce
            m['kd_delta']=m.multi_kd-m.wrist_ce
            m['wrist_target_effect']=m.wrist_kd-m.wrist_ce
            m['extra_teacher_effect']=m.multi_kd-m.wrist_kd
            np.testing.assert_allclose(m.kd_delta,m.wrist_target_effect+m.extra_teacher_effect)
            both.append(m.reset_index())
        full=pd.concat(both,ignore_index=True)
        save(full,'wrist_class_people' if byclass else 'wrist_people')
        table=full.groupby(ids).mean(numeric_only=True).reset_index()
        save(table,'wrist_class' if byclass else 'wrist')
        if not byclass:print(table.round(3).to_string(index=False))
def collapse():
    for k,gs in [('uci',[]),('uci_person',['person']),('uci_class',['activity']),('ucim',['arm','split'])]:
        d=load(k).query('width==8')
        if k=='ucim':d=d.query('person=="all"')
        met='f1' if k=='uci_class' else 'macro_f1'
        r=d.pivot(index=gs+['seed'],columns='method',values=met)*100
        r['kd_minus_ls']=r.kd_ce-r.ls;r['kd_minus_ce']=r.kd_ce-r.ce
        save(r.reset_index(),k)
    a=load('video').query('teacher_order=="teacher_correct"')
    f=a.pivot(index=['source','fold'],columns=['current','reference'],values='auc_delta')*100
    f.columns=['_minus_'.join(x) for x in f.columns]
    f['shuffle_minus_ce']=f.kd_minus_ce-f.kd_minus_shuffle
    save(f.reset_index(),'video_folds')
    save(f.groupby(level=0).mean().reset_index(),'video')
    c=load('gyro').query('rule=="uncertain" and budget==0.25').groupby('dataset')[['acc','gyro_suffix','random','gated']].mean()*100
    save(c.reset_index(),'gyro')
def current():
    meta=load('meta')
    d=load('wide').pivot(index=['dataset','class_id'],columns='view',values='H').reset_index().merge(meta,validate='one_to_one')
    assert np.allclose(d['shift'],d.H)
    d['avg_D']=(d.D_rms+d.D_center)/2
    save(d[['dataset','class_id','people','label','motion_change','D_rms','D_center','avg_D','wide','shift']],'classes')
    rec=[]
    for k,t in d.groupby('dataset'):
        subset=t.people>4 if k=='phone' else ~t.class_id.isin([7,8,9])
        for nm,f in [('all',t),('sensitivity',t[subset])]:
            for view in ['natural','wide','shift']:
                corr=lambda r:spearmanr(r.motion_change,-r[view]).statistic
                l=[corr(f.drop(i)) for i in f.index]
                rec.append([k,nm,view,len(f),f.motion_change.mean(),-f[view].mean(),corr(f),min(l),max(l)])
    tab=pd.DataFrame(rec,columns='dataset set view classes acc_direction_change center_extra_benefit spearman omit_min omit_max'.split())
    save(tab,'class_association')
    x=load('siblings')
    x['accuracy_pct']=100*x.correct/x.windows
    save(x,'siblings')
    a=load('old_choice')
    a['raw_minus_g']=a.native_pct-a.common_g_pct
    a['raw_minus_RMS']=a.native_pct-a.rms_pct
    save(a.groupby('cell')[['raw_minus_g','raw_minus_RMS','margin_pp']].mean().reset_index(),'old_gaps')
    b=load('old_out').set_index('policy')
    b['delta_vs_g']=b.outer_macro_f1_pct-b.loc['common_g','outer_macro_f1_pct']
    save(b[['outer_macro_f1_pct','delta_vs_g']].reset_index(),'old_selection')
    c=load('new_choice').pivot(index='fold',columns='view',values='gap')
    c['delta']=c['shift']-c.natural
    save(c.reset_index(),'new_gaps')
    assert load('new_out').L.eq(0).all()
    j=load('levels').pivot(index=['dataset','view'],columns='method',values=['other','own','D'])
    j.columns=['_'.join(z) for z in j.columns]
    j['H']=j.D_rms-j.D_center
    save(j.reset_index(),'new_paired')
if __name__=='__main__': wrist();collapse();current()

