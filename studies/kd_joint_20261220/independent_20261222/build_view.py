"""Build the standalone action and participant figure. Open index.html directly."""
from pathlib import Path
import json

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
DATA = HERE / "results"
OLD = HERE.parent / "reviewer_20261222/views/results"
PANELS = ["KU", "MOT", "WISDM", "AICOS", "deep"]
ACTIONS = ["walk", "stairs", "run", "sit", "stand"]


def data():
    groups, edges, people, contrasts = [pd.read_csv(DATA / (name + ".csv")) for name in
                                         ("by_action", "edges", "people", "contrasts")]
    old = pd.read_csv(OLD / "contrasts.csv")
    result = {}
    for pair, control in [("E-PG","syncE-syncPG"), ("E-CE","syncE-CE"), ("PG-CE","syncPG-CE")]:
        rows = []
        for key in PANELS:
            if key == "AICOS":
                chosen = contrasts[(contrasts.pair==pair)&(contrasts.step=="600")]
            else:
                chosen = old[(old.panel==key)&(old.pair==control)]
            row = chosen[chosen.metric=="F1"].iloc[0]
            subset = groups[(groups.panel==key)&(groups.pair==pair)].set_index("truth").loc[ACTIONS]
            np.testing.assert_allclose(subset.points.sum(),row["mean"],rtol=0,atol=1e-10)
            items = []
            for truth, g in subset.iterrows():
                e = edges[(edges.panel==key)&(edges.pair==pair)&(edges.truth==truth)].set_index("report")
                reports = [[i,*e.loc[a,["points","rate","up","down","more_errors"]].astype(float).tolist()]
                           for i,a in enumerate(ACTIONS) if a in e.index]
                assert abs(sum(r[1] for r in reports) - g.points) < 1e-10
                items.append([g.points,int(g.down),int(g.up),reports])
            rows.append(dict(values=items,mean=float(row["mean"]),n=int(row.people)))
        people_pair = people[(people.pair==pair)&(people.step=="600")].sort_values("F1")
        assert len(people_pair)==22 and abs(people_pair.F1.mean()-rows[3]["mean"]) < 1e-10
        by = [[int(r.person),int(r.h),r.F1] for r in people_pair.itertuples()]
        result[pair] = dict(rows=rows,by=by)
        summary = contrasts[(contrasts.pair==pair)&(contrasts.step=="600")&(contrasts.metric=="F1")].iloc[0]
        result[pair].update({k:float(summary[k]) for k in ("low","high","median","down","up","folds_down","seeds_down")})
    return json.dumps(result,allow_nan=False,separators=(",",":"))


HTML = r"""<!DOCTYPE html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>独立人群复现 · 轻量活动识别蒸馏</title>
<style>
:root{--ink:#18303b;--bg:#f5f6f3;--muted:#4f6769;--sea:#006659;--rust:#a6401d;--line:#d4dedb}
*{box-sizing:border-box}body{margin:0;color:var(--ink);background:var(--bg);font:15px/1.6 "Microsoft YaHei UI","Microsoft YaHei",sans-serif;font-variant-numeric:tabular-nums}
main{max-width:1120px;margin:auto;padding:0 32px 45px}header,.flex,nav{display:flex;align-items:center;gap:10px;flex-wrap:wrap}header,.flex{justify-content:space-between}header{padding:16px 0;border-bottom:1px solid var(--ink);font-size:13px}
h1,h2,h3,p{margin:0}h1{font-size:clamp(24px,3.1vw,34px);letter-spacing:-.03em;margin:18px 0 3px}h2{font-size:20px}h3{font-size:16px}p,small,footer,.help{color:var(--muted)}b.accent,a{color:var(--sea)}a{white-space:nowrap;text-underline-offset:4px}
button{font:inherit;cursor:pointer;border:1px solid #acbfbd;border-radius:5px;padding:7px 13px;background:white;color:inherit}
nav button[aria-pressed=true]{color:white;background:var(--sea);border-color:var(--sea)}
button:focus-visible,summary:focus-visible,a:focus-visible{outline:3px solid #ce792d;outline-offset:2px}nav{margin:16px 0 12px;gap:6px}
section{background:white;border:1px solid var(--line);border-radius:8px;padding:19px 22px;margin-top:14px}
.stats{display:grid;grid-template-columns:1.3fr 1.4fr 1fr 1fr;gap:12px;margin:16px 0 13px}
.stats div{border-left:2px solid #bdd3cc;padding-left:14px}.stats strong{display:block;font-size:24px;line-height:1.4}
.neg{color:var(--rust)}.pos{color:var(--sea)}.sub{font-size:13px}.sub,.help{line-height:1.55}.chip{font-weight:600;color:var(--sea);font-size:13px}
table{border-collapse:separate;border-spacing:4px;width:100%;text-align:right;table-layout:fixed;margin:10px -4px}th{font-weight:500;color:var(--muted);font-size:13px}th:first-child{text-align:left;width:22%}
td,th{padding:2px 5px}#matrix td{padding:0}#matrix button{width:100%;text-align:center;font-weight:600;line-height:1.45;min-height:42px;border:1px solid transparent;border-radius:3px;padding:4px 0}
#matrix th:not(:first-child){text-align:center}#matrix td:last-child{text-align:center;font-weight:700}
#matrix button:hover,#matrix button[aria-pressed=true]{border-color:var(--ink);box-shadow:inset 0 0 0 1px var(--ink)}
#matrix th[scope=row]{font-weight:600;color:var(--ink);font-size:14px}
#matrix tr:nth-child(4) th[scope=row]{color:var(--sea)}#matrix tr:last-child>*{border-top:1px dashed var(--line);padding-top:6px}
#detail{padding:14px 16px;margin:11px 0 0;background:#f6f8f7;border-radius:5px}
#detail td,#detail th{border-bottom:1px solid var(--line);padding:3px 0}
#detail tr:last-child td,#detail tr:last-child th{border:0}
#detail td:last-child{font-weight:700}
#detail table{margin-bottom:4px}.tiles{display:grid;grid-template-columns:repeat(3,1fr);gap:7px 30px;margin:15px 0}
.tile{display:grid;grid-template-columns:46px 1fr 57px;align-items:center;gap:5px;font-size:13px}.tile b{text-align:right}
.bar{position:relative;background:#edf1ef;height:14px}.bar:before{content:'';position:absolute;top:0;bottom:0;left:50%;width:1px;background:#849795}
.bar i{position:absolute;top:2px;height:10px;background:currentColor}
details,footer{font-size:13px;margin:17px 0 0}summary{font-weight:bold;cursor:pointer}details p{margin-top:8px}
@media(max-width:750px){main{padding:0 14px 35px}body{font-size:14px}h2{font-size:17px}section{padding:14px 10px}.stats{grid-template-columns:repeat(2,1fr)}.stats strong{font-size:21px}.tiles{grid-template-columns:repeat(2,1fr);gap:6px 14px}
#matrix th,#matrix th[scope=row],th,#detail td{font-size:12px;padding:1px}#matrix button,#matrix td:last-child{font-size:12px;min-height:37px}table{border-spacing:2px;margin:9px 0}nav button{padding:7px 8px}#detail{padding:10px 8px}.narrow{display:none}}
@media(max-width:510px){.tiles{grid-template-columns:1fr}.stats div{padding-left:8px}#matrix button,#matrix td:last-child{font-size:11px}#matrix th[scope=row]{font-size:11px;overflow-wrap:anywhere}th:first-child{width:22%}#matrix th[scope=row]{font-family:Arial,"Microsoft YaHei",sans-serif}nav button{font-size:13px}#detail th{font-size:11px}}
</style></head><body><main>
<header><b class="accent">轻量人体活动识别　 / 　蒸馏机制</b><span>独立人群复现　·　2026 年 12 月 22 日</span></header>
<h1>换一批手机用户，蒸馏的得失发生在哪些动作上？</h1>
<p>完整蒸馏 E 保留教师给其他动作的分数。投影 PG 固定真类概率，调平同一评分教师下各训练者对同一动作的平均混淆比例。CE 只用硬标签。</p>
<nav aria-label="对照方法"><button data-pair="E-PG">E − PG　主比较</button><button data-pair="E-CE">E − CE　完整蒸馏</button><button data-pair="PG-CE">PG − CE　投影</button></nav>
<section><div class="flex"><h2 id="title"></h2><span class="chip">AICOS-HAR　·　22 人　·　600 步</span></div>
<div class="stats" id="stats" aria-live="polite"></div><p id="reading"></p></section>
<section><div class="flex"><h2>按真实动作分摊宏 F1 差值</h2><span class="sub"><b class="neg">负值拉低总分</b>　<b class="pos">正值抬高总分</b>　单位为百分点</span></div>
<p class="help">选择格子查看改判方向。原生分类计分后再归入五组，未舍入时每行五项之和等于总分差。</p>
<table id="matrix" aria-label="不同数据集各动作对宏 F1 差值的贡献"></table>
<p class="sub">前四行用树教师。末行与 WISDM 树教师共用 48 人。动作分摊属于事后分析。</p>
<div id="detail" aria-live="polite"></div></section>
<section><div class="flex"><h2>AICOS-HAR 逐人宏 F1 变化</h2><span id="scale" class="sub"></span></div>
<p class="sub">22 人各自对六个种子取平均，再按差值排序。中线代表没有变化。</p><div id="bars" class="tiles"></div></section>
<details><summary>评价范围与分母</summary>
<p>高权重、师生同步增强。AICOS-HAR、KU-HAR 与 WISDM 读 600 步。MotionSense 的四折分别读 400、600、350、300 步。KU-HAR、MotionSense 和 WISDM 参与过假设形成。</p>
<p>MotionSense 和 WISDM 的跑步为慢跑。比例变化用每人的真实动作窗作分母，再平均种子与人员。窗次包含六个种子。方向分摊还考虑各类别的真实数、预测数与正确数，因此分摊幅度与误报次数不成固定比例。上下楼互报仅适用于原生分开的六类库。</p>
<p>描述区间按人和种子配对重抽 25,000 次，没有重新划分人群或重新训练。跨零说明幅度仍不确定。四折与六种子都不扩大人员数量。</p></details>
<footer><a href="README.md">研究报告</a>　<a href="actions.md">动作分摊推导</a>　<a href="results/contrasts.csv">对照数据</a>　<a href="results/edges.csv">误判方向表</a>　<a href="../reviewer_20261222/index.html">开发库图表</a></footer>
<script>
const data=__DATA__,datasets=['KU-HAR','MotionSense','WISDM','AICOS-HAR','WISDM 深度'],labels=['走路','楼梯','跑步','坐','站'];
const id=s=>document.getElementById(s), cls=x=>x< -1e-9?'neg':x>1e-9?'pos':'';
const fmt=(x,d=2)=>Math.abs(x)<.5*Math.pow(10,-d)?(Math.abs(x)>1e-9?"≈0":(0).toFixed(d)):(x<0?'−':'+')+Math.abs(x).toFixed(d);
let pair='E-PG',row=3,col=1;
function detail(){
 const r=data[pair].rows[row], [x,d,u,edges]=r.values[col];
 document.querySelectorAll('[data-ij]').forEach(b=>b.setAttribute('aria-pressed',b.dataset.ij===row+'-'+col));
 id('detail').innerHTML='<div class="flex"><h3>'+datasets[row]+'　真实'+labels[col]+'窗口</h3><span>分摊 <b class="'+cls(x)+'">'+fmt(x,3)+'</b> 点　'+d+' 人负向 · '+u+' 人正向 · '+(r.n-u-d)+' 人持平</span></div>'+
 '<table aria-label="真实动作的误报方向分摊"><thead><tr><th>误报为</th><th>误报窗次差</th><th>误报率差</th><th>增 / 减人数</th><th>分摊点数</th></tr></thead><tbody>'+
 edges.map(([i,f,rate,up,down,count])=>'<tr><th scope="row">'+(i===col?'上下互报':labels[i])+'</th><td>'+fmt(count,0)+'</td><td>'+fmt(rate,2)+'</td><td>'+up+' / '+down+'</td><td class="'+cls(f)+'">'+fmt(f,3)+'</td></tr>').join('')+
 '</tbody></table><p class="sub">误报率差按人平均，正值表示误报更频繁。分摊点数为负表示该方向拉低宏 F1。增减人数以外的人误报率持平。</p>';
}
function show(p){
 pair=p;
 const r=data[p],score=r.rows[3].mean;
 document.querySelectorAll('[data-pair]').forEach(b=>b.setAttribute('aria-pressed',b.dataset.pair===p));
 const t={'E-PG':['完整蒸馏减投影','达到事前约定的同向复现标准。区间跨零，效应大小仍不确定。'],
 'E-CE':['完整蒸馏减硬标签','完整蒸馏的楼梯召回低 8.93 点。该比较同时包含教师的多种作用。'],
 'PG-CE':['投影减硬标签','均值略高，受益与受损人数各占一半。楼梯召回仍低 8.42 点。']}[p];
 id('title').textContent=t[0];
 id('stats').innerHTML=[['宏 F1 变化',fmt(score)+' 点',cls(score)],['95% 描述区间','['+fmt(r.low)+', '+fmt(r.high)+']',''],['下降人数',r.down+' / 22',''],['中位数',fmt(r.median)+' 点',cls(r.median)]].map(([s,x,c])=>'<div><small>'+s+'</small><strong class="'+c+'">'+x+'</strong></div>').join('');
 id('reading').textContent=r.folds_down+' / 4 折、'+r.seeds_down+' / 6 个种子下降。'+t[1];
 const max=Math.max(...r.rows.flatMap(q=>q.values.map(a=>Math.abs(a[0]))));
 id('matrix').innerHTML='<thead><tr><th>数据集</th>'+labels.map(v=>'<th>'+v+'</th>').join('')+'<th>总差</th></tr></thead><tbody>'+
 r.rows.map((v,i)=>'<tr><th scope="row">'+datasets[i]+'<span class="narrow">　'+v.n+' 人</span></th>'+v.values.map(([x],j)=>{
  let bg=x<0?'184,78,38':'0,112,94',opacity=.035+.21*Math.abs(x)/max;
  return '<td><button class="'+cls(x)+'" style="background:rgba('+bg+','+opacity+')" data-ij="'+i+'-'+j+'" aria-label="'+datasets[i]+' '+labels[j]+' '+fmt(x,3)+' 点">'+fmt(x)+'</button></td>'
 }).join('')+'<td class="'+cls(v.mean)+'">'+fmt(v.mean)+'</td></tr>').join('')+'</tbody>';
 id('matrix').querySelectorAll('button').forEach(b=>b.onclick=()=>{[row,col]=b.dataset.ij.split('-').map(Number);detail()});
 const limit=Math.ceil(Math.max(...r.by.map(a=>Math.abs(a[2]))));
 id('scale').textContent='坐标范围 ±'+limit+' 点';
 id('bars').innerHTML=r.by.map(([person,fold,v])=>'<div class="tile" title="外测第 '+(fold+1)+' 折"><span>S'+person+'</span><div class="bar '+cls(v)+'" aria-hidden="true"><i style="left:'+(50+Math.min(v,0)*50/limit)+'%;width:'+Math.abs(v)*50/limit+'%"></i></div><b class="'+cls(v)+'">'+fmt(v)+'</b></div>').join('');
 detail()
}
document.querySelectorAll('[data-pair]').forEach(b=>b.onclick=()=>show(b.dataset.pair));
show(pair);
</script></main></body></html>"""

if __name__ == "__main__":
    (HERE / "index.html").write_text(HTML.replace("__DATA__",data()), encoding="utf-8")
