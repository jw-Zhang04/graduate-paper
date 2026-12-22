"""One local graph for the matched reassignment and synchronized teacher comparisons."""
from pathlib import Path
import json

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
PANELS = ["KU", "MOT", "WISDM", "deep"]


def data():
    payload = {}
    for experiment, pairs in [("assignment", ["V-R", "V-G", "R-G", "U-G"]),
                               ("views", ["rawE-rawPG", "syncE-syncPG", "interaction"])]:
        base = HERE / experiment / "results"
        scores = pd.read_csv(base / "contrasts.csv")
        people = pd.read_csv(base / "people.csv")
        for pair in pairs:
            payload[pair] = {}
            for metric in ["F1", "stairs"]:
                rows = []
                for key, n in zip(PANELS, [18, 24, 48, 48]):
                    k = scores[(scores.panel == key) & (scores.pair == pair) & (scores.metric == metric)]
                    assert len(k) == 1
                    row = k.iloc[0]
                    ids = people[(people.panel == key) & (people.pair == pair)].sort_values(metric)
                    vals = ids[metric]
                    assert len(ids) == ids.person.nunique() == row.people == n
                    assert np.isclose(vals.mean(), row["mean"]) and sum(vals < -1e-9) == row.down
                    fields = "mean median low high down up same folds_down seeds_down folds_up seeds_up".split()
                    obj = {field: round(float(row[field]), 6) for field in fields}
                    obj["by"] = [[int(p), round(float(v), 6)] for p,v in zip(ids.person, vals)]
                    rows.append(obj)
                payload[pair][metric] = rows
    return json.dumps(payload, ensure_ascii=False, allow_nan=False, separators=(",", ":"))

HTML = r"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>教师的混淆差异，能帮到新用户吗？</title>
<style>
:root{--bg:#f8f9f5;--ink:#122f33;--muted:#486365;--rule:#d1deda;--paper:white;--sea:#00685f;--soil:#a44a22;--hint:#edf4f1}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.55 "Microsoft YaHei UI","Microsoft YaHei",sans-serif;font-variant-numeric:tabular-nums}
main{max-width:1160px;margin:auto;padding:0 32px 40px}h1,h2,p{margin:0}h1{font-size:clamp(26px,3.5vw,39px);line-height:1.35;letter-spacing:-.03em;text-wrap:balance;margin:22px 0 7px}
h2{font-size:20px;line-height:1.45}p,small,footer{color:var(--muted)}
header,.split,.tabs,.summary,.key,nav{display:flex;align-items:center;gap:9px;flex-wrap:wrap}
header,.split{justify-content:space-between}header{padding:18px 0;border-bottom:1px solid var(--ink);font-size:13px;letter-spacing:.035em}
header b{color:var(--sea)}.split{margin:22px 0 10px}.tabs{gap:5px}
button,select{font:inherit;font-weight:600;color:var(--ink);background:var(--paper);padding:7px 14px;border:1px solid #aec5c0;border-radius:5px;cursor:pointer}
button:hover,select:hover{border-color:var(--sea)}button[aria-pressed=true]{background:var(--sea);color:white;border-color:var(--sea)}
button:focus-visible,select:focus-visible,summary:focus-visible{outline:3px solid #da864e;outline-offset:2px}
#explain{margin:7px 0 14px;min-height:24px}article{background:var(--paper);padding:19px 22px;border:1px solid var(--rule);border-radius:9px}
article .split{margin:0 0 8px}.key{font-size:13px;gap:13px}.bad{color:var(--soil)}.good{color:var(--sea)}
.row{display:grid;grid-template-columns:162px 1fr 193px 71px 108px;align-items:center;gap:14px;border-bottom:1px solid var(--rule);min-height:65px}
.row.top{min-height:37px;color:var(--muted);font-size:13px}.row small,.row b{display:block}.row b{font-size:16px}.row span{white-space:nowrap}
.gauge{position:relative;height:42px;background:linear-gradient(90deg,#fff7f2 50%,#f1f8f5 50%)}
.gauge:before,.bar:before{content:'';position:absolute;width:1px;background:#66817e;top:0;bottom:0;left:50%}
.axis{display:flex;justify-content:space-between}.ci{position:absolute;top:calc(50% - 1.5px);height:3px;background:currentColor;border-radius:2px}
.dot{position:absolute;top:50%;border-radius:50%;background:currentColor;width:12px;height:12px;transform:translate(-50%,-50%);box-shadow:0 0 0 2px white}
#note{margin-top:13px}.summary{gap:20px;color:var(--muted);margin:10px 0 14px}.summary b{color:var(--ink);padding-left:5px}
.tiles{display:grid;grid-template-columns:repeat(3,1fr);gap:10px 26px}.tile{display:grid;align-items:center;grid-template-columns:50px 1fr 60px;gap:8px;font-size:13px}.tile b{text-align:right}
.bar{position:relative;height:13px;background:#f1f4f1}.bar i{position:absolute;top:2px;bottom:2px;background:currentColor}
details{margin-top:18px;border-top:1px solid var(--rule);padding:14px 0 0}summary{cursor:pointer;font-weight:600}details p{margin-top:9px}footer{font-size:13px;margin-top:18px}
@media(max-width:920px){main{padding:0 16px 26px}.row{grid-template-columns:144px 1fr 125px 54px 86px;gap:8px}.tiles{grid-template-columns:repeat(2,1fr)}.row small{font-size:11px}article{padding:15px}}
@media(max-width:710px){body{font-size:14px}.tabs{gap:5px}button,select{padding:7px 10px}.row{grid-template-columns:1fr 1fr;gap:7px 4px;padding:12px 0}.row span:nth-child(3),.row span:last-child{text-align:right}.row.top{display:none}.row b{font-size:15px}.row small{font-size:12px}.gauge{grid-row:2;grid-column:span 2;height:31px}.tiles{grid-template-columns:1fr}.row span:nth-child(4):before{content:'中位数 '}.row span:last-child:before{content:'负向 '}.summary{gap:7px 13px}.axis.mobile{display:flex!important;font-size:12px;color:var(--muted)}}
</style></head><body><main>
<header><b>轻量人体活动识别　/　蒸馏机制</b><span>三库 · 90 人 · 每人 6 个配对种子</span></header>
<h1>教师的混淆差异，<wbr>能帮到新用户吗？</h1>
<p>教师读取加速度和角速度，学生只看加速度。固定每窗真类概率，比较教师把其余概率分给哪些动作、配给哪些人。</p>
<div class="split"><nav aria-label="对照类型">
<button data-key="V-R" aria-pressed="true">实配与重排</button>
<button data-key="rawE-rawPG" aria-pressed="false">完整与投影</button>
<button data-key="interaction" aria-pressed="false">同步评分的影响</button>
</nav><div class="tabs" role="group" aria-label="指标"><button data-m="F1" aria-pressed="true">宏 F1</button><button data-m="stairs" aria-pressed="false">楼梯召回</button></div></div>
<label id="choice">当前比较　<select id="pair"></select></label>
<p id="explain"></p>
<article aria-live="polite">
<div class="split"><h2 id="title"></h2><div class="key"><b class="bad">● 负向</b><b class="good">● 正向</b><span>线段为 95% 描述区间</span></div></div>
<div id="chart"></div>
<p id="note"></p>
</article>
<div class="split"><h2>同一平均差背后，个人变化有多大？</h2><select id="cohort" aria-label="逐人查看的数据集与教师"></select></div>
<article>
<div id="summary" class="summary"></div><div id="people" class="tiles"></div>
<details><summary>方法与阅读限制</summary>
<p>逐人图的每个编号对应一名未参与该折训练的受试者。先计算各人的原生宏 F1 或楼梯合类召回，重排在每个种子内取均值，随后平均配对种子，最后按人等权。逐人图按差值排序，条长在当前人群内共用量尺。接近零的值按未舍入数据计方向。</p>
<p>KU-HAR 和 MotionSense 是六类，WISDM 是五类。楼梯召回按原生判决后合并上下楼。WISDM 两种教师使用同一批 48 人。区间在现有分折和模型内重抽人员与配对种子 25,000 次。跨零无法证明两种方法等效。各库的人数、折数和种子数是三种不同口径。</p>
<p>高权重固定为 T=2、软监督权重 50%。V 与 R 以共享 G 为基准，匹配偏移的加权列交叉乘积。同步评分改变教师目标，也改变它和实际训练输入的配对。图中显示的是条件性比较，应用收益另看硬标签和同预算选型。</p></details>
</article><footer>2026-12-22 · 助手运行的先导实验 · 单位为百分点 · 离线报告，数据来自本目录 assignment 与 views 的结果表。</footer>
<script>
const D=__DATA__, names=['KU-HAR · 树','MotionSense · 树','WISDM · 树','WISDM · 深度'];

const E=id=>document.getElementById(id),fmt=(x,n=2)=>(x>0?'+':'')+x.toFixed(n).replace('-','−');
const pct=x=>100*x+'%', color=x=>x<0?'bad':'good';
const options={
 'V-R':['V − R　实配减等强重排','两组都给不同训练者不同的竞争动作分数。保持改动强度，比较真实对应和均衡重排。'],
 'V-G':['V − G　缩放实配减共享','在合法概率范围内缩小改动后，保留人员平均分配相对共享监督的差异。'],
 'R-G':['R − G　重排减共享','均衡重排的平均目标逐窗回到 G。这里先分别训练各个模型，再平均各人的分数。'],
 'U-G':['U − G　原强度实配减共享','原强度下恢复各人各动作的平均混淆分配，没有保留同一个人不同窗的比例变化。'],
 'rawE-rawPG':['原窗评分　完整 E − 投影 PG','教师在原窗打分，学生使用增强后的输入。PG 调整人员均值，保留同组窗间非真类对数赔率差。'],
 'syncE-syncPG':['同步评分　完整 E − 投影 PG','每次旋转和时间重采样后重新计算教师分数，用这一套打分分别构造 E 和 PG。'],
 'interaction':['同步的 E − PG　减去原窗的 E − PG','正值表示同步后 E 相对 PG 的差值增大。它可能来自 E 提高，也可能来自 PG 下降，不能单独当作应用增益。']
};
const sets={'V-R':['V-R','V-G','R-G','U-G'],'rawE-rawPG':['rawE-rawPG','syncE-syncPG'],'interaction':['interaction']};
let pair='V-R',metric='F1';
names.forEach((a,i)=>E('cohort').add(new Option(a,i)));E('cohort').value='2';
function person(){
 const row=D[pair][metric][+E('cohort').value],range=Math.max(.01,...row.by.map(v=>Math.abs(v[1])));
 E('summary').innerHTML='下降 <b class="bad">'+row.down+'</b>　上升 <b class="good">'+row.up+'</b>　持平 '+row.same+'　/　负向折数 '+row.folds_down+'/4　·　负向种子数 '+row.seeds_down+'/6　/　量尺 ±'+range.toFixed(2)+' 点';
 E('people').innerHTML=row.by.map(([id,x])=>'<div class="tile"><span>'+id+'</span><span class="bar" aria-hidden="true"><i class="'+color(x)+'" style="left:'+pct(.5+Math.min(x,0)/2/range)+';width:'+pct(Math.abs(x)/2/range)+'"></i></span><b class="'+color(x)+'">'+fmt(x,3)+'</b></div>').join('');
}
function render(){
 const rows=D[pair][metric],limit=Math.max(1,Math.ceil(Math.max(...rows.flatMap(r=>[Math.abs(r.low),Math.abs(r.high)]))*2)/2);
 const pos=x=>pct(.5+x/(2*limit)),axis='<div class="axis"><span>−'+limit+'</span><span>0</span><span>+'+limit+'</span></div>';
 E('title').textContent=(metric=='F1'?'宏 F1':'楼梯召回')+'变化 · 百分点';
 E('explain').textContent=options[pair][1];
 E('chart').innerHTML='<div class="row top"><span>人群与教师</span>'+axis+'<span>均值与区间</span><span>中位数</span><span>负向人数</span></div>'+axis.replace('class="axis"','class="axis mobile" style="display:none"')+
 rows.map((r,i)=>'<div class="row"><span><b>'+names[i]+'</b><small>'+r.by.length+' 人</small></span><div class="gauge '+color(r.mean)+'" aria-hidden="true"><i class="ci" style="left:'+pos(r.low)+';width:'+pct((r.high-r.low)/(2*limit))+'"></i><i class="dot" style="left:'+pos(r.mean)+'"></i></div><span><b class="'+color(r.mean)+'">'+fmt(r.mean,3)+'</b><small>['+fmt(r.low,3)+', '+fmt(r.high,3)+']</small></span><span>'+fmt(r.median)+'</span><span>'+r.down+' / '+r.by.length+'</span></div>').join('');
 const sign=pair==='interaction'?'正':'负',pass=rows.slice(0,3).filter(r=>sign==='正'?r.mean>0&&r.up>r.by.length/2&&r.folds_up>2&&r.seeds_up>3:r.mean<0&&r.down>r.by.length/2&&r.folds_down>2&&r.seeds_down>3);
 E('note').textContent='树教师下，均值为'+sign+'且人、折、种子分别过半为'+sign+'的有 '+pass.length+'/3 个库。WISDM 两位教师共用 48 人。'+(metric==='stairs'?'楼梯是辅助动作指标。':'');
 person();
}
function choose(key){
 pair=key;
 document.querySelectorAll('[data-key]').forEach(b=>b.setAttribute('aria-pressed',b.dataset.key===key));
 E('pair').replaceChildren(...sets[key].map(k=>new Option(options[k][0],k)));E('pair').disabled=sets[key].length===1;render();
}
document.querySelectorAll('[data-key]').forEach(b=>b.onclick=()=>choose(b.dataset.key));
document.querySelectorAll('[data-m]').forEach(b=>b.onclick=()=>{metric=b.dataset.m;document.querySelectorAll('[data-m]').forEach(c=>c.setAttribute('aria-pressed',c===b));render()});
E('pair').onchange=()=>{pair=E('pair').value;render()};E('cohort').onchange=person;choose(pair);
</script></main></body></html>"""

if __name__ == "__main__":
    (HERE / "index.html").write_text(HTML.replace("__DATA__", data()), encoding="utf-8")
