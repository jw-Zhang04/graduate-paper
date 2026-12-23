"""Create a self-contained, offline action comparison from the paired result tables."""
from pathlib import Path
import pandas as pd

here = Path(__file__).resolve().parent
actions = pd.read_csv(here/"actions.csv")
edges = pd.read_csv(here/"directions.csv")
assert len(actions)==4*(6*6-2+6*5) and not actions.isna().any().any()
html = """<!doctype html>
<html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>轻量 HAR · 跨人识别与动作误判</title>
<style>
*{box-sizing:border-box}body{background:#f5f6f2;color:#192f3c;font:15px/1.6 system-ui,"Microsoft YaHei",sans-serif;font-variant-numeric:tabular-nums;margin:0}
main{max-width:1140px;margin:auto;padding:38px 26px}h1{font-size:clamp(24px,4vw,34px);margin:6px 0 10px;letter-spacing:-.5px}h2{font-size:20px;margin:23px 0 8px}
header{color:#096a64;font-weight:650;letter-spacing:1px}p{margin:5px 0 11px;color:#536670}a{color:#166760}
nav{display:flex;flex-wrap:wrap;gap:12px 22px;padding:15px 0;border-top:1px solid #d0d9d7;margin-top:20px}
select{background:white;color:#143742;padding:7px;border:1px solid #aebcbd;border-radius:5px;font:inherit}
section{background:white;border:1px solid #dce2df;border-radius:10px;padding:16px 18px;margin:6px 0 14px}
.scroll{overflow:auto}table{width:100%;border-collapse:collapse;white-space:nowrap;font-size:14px}
td,th{padding:6px 8px;text-align:right;border-bottom:1px solid #e8ebea}th{font-weight:550;color:#4d626d}
th:first-child,td:first-child{text-align:left}td:first-child{font-weight:600}tbody tr:last-child td{border:none}
button{display:block;width:100%;font:inherit;cursor:pointer;border:1px solid transparent;border-radius:4px;min-width:58px;padding:7px 6px;color:inherit}
button:hover,button.on{border-color:#22384a;box-shadow:inset 0 0 0 1px #22384a}
.up{color:#006859}.down{color:#ae4024}.small{font-size:13px;color:#556975}
#matrix td{padding:3px}#matrix th:not(:first-child){text-align:center}#matrix td:first-child{padding-right:11px}
#matrix tr:nth-child(5) td{border-top:2px solid #afc0be}
#detail{display:grid;grid-template-columns:1fr 1fr;gap:20px}#detail h2{margin-top:0}
strong{color:#1c3342}#summary{color:#1d4651;margin:0 0 13px}
@media(max-width:780px){main{padding:24px 12px}section{padding:12px}#detail{grid-template-columns:1fr}nav{gap:8px}th,td{padding:6px 5px}#matrix td:first-child,#matrix th:first-child{position:sticky;left:0;background:white}}
</style>
<main>
<header>轻量惯性 HAR　/　配对重训　·　2026.12.23</header>
<h1>逐窗保护后，新用户的哪些动作识别得更准？</h1>
<p>四个库分别训练。保护版 Cap 保留 P2 真类方向的监督方差，每个训练窗的真类概率最多降低 1 个百分点。下表只看留人结果。</p>
<nav><label>比较基准　<select id="base"><option value="LS10">LS10 · 标签平滑</option><option>P2</option><option value="MV">MV · 等方差</option><option value="M">M · 最大最差间距</option></select></label>
<label>动作口径　<select id="mode"><option value="native">原任务</option><option value="five">合并上下楼</option></select></label>
<label>动作指标　<select id="metric"><option value="delta">类别 F1 差</option><option value="rec">召回率差</option><option value="points">对宏 F1 差的分摊</option></select></label></nav>
<section>
<p id="summary"></p><div class="scroll"><table id="matrix"></table></div>
<p class="small" id="note"></p>
<div class="small"><span class="up">■ 提高</span>　<span class="down">■ 降低</span>　差值均为 Cap 减基准，单位为点。点击动作格查看改判方向。深度教师复用前两库人员。</div>
</section>
<section id="detail"><div id="stats"></div><div id="directions"></div></section>
<p class="small">每人先平均六种子，再按人等权。区间仅对已有模型的人员和配对种子重抽，未作多重比较校正。五类口径将原来的硬判决和真值合并，未改变训练。MotionSense 和 WISDM 记录慢跑，其余两库记录跑步。</p>
<p class="small"><a href="README.md">研究判断</a>　<a href="effects.csv">配对差值</a>　<a href="actions.csv">动作明细</a>　<a href="directions.csv">误判流向</a>　<a href="protocol.md">重训约定</a></p>
</main>
<script>
const A=__A__,E=__E__;
const panels={MOT:'MotionSense · 树',WISDM:'WISDM · 树',KU:'KU-HAR · 树',AICOS:'AICOS-HAR · 树',strong:'MotionSense · 深',deep:'WISDM · 深'};
const names={walk:'走路',run:'跑 / 慢跑',up:'上楼',down:'下楼',stairs:'楼梯',sit:'坐',stand:'站'};
const el=id=>document.getElementById(id),fmt=n=>n.toFixed(2),sign=n=>(n>0?'+':'')+fmt(n),avg=r=>r.reduce((a,b)=>a+b,0)/r.length;
const color=v=>v>0?'up':v<0?'down':'',num=v=>'<span class="'+color(v)+'">'+sign(v)+'</span>';
let panel='MOT',action='walk';
function render(){
 const b=el('base').value,mode=el('mode').value,m=el('metric').value,rows=A.filter(r=>r.base==b&&r.mode==mode);
 const labels=Object.keys(names).filter(x=>mode=='native'||!['up','down'].includes(x));
 const v=r=>m=='rec'?r.recall-r.base_recall:r[m],ds=Object.keys(panels);
 const totals=ds.map(p=>avg(rows.filter(r=>r.panel==p).map(r=>r.delta)));
 const group=g=>num(avg(g))+' 点（'+g.filter(v=>v>0).length+'/'+g.length+' 库提高）';
 el('summary').innerHTML='<b>宏 F1　Cap − '+b+'</b>　四库树教师 '+group(totals.slice(0,4))+'　两库深度教师 '+group(totals.slice(4));
 if(!rows.some(r=>r.panel==panel&&r.action==action))action=mode=='five'?'stairs':'up';
 const max=Math.max(.01,...rows.map(r=>Math.abs(v(r))));
 let t='<thead><tr><th>独立训练条件</th><th>基准</th><th>Cap</th><th>宏 F1 差</th>'+labels.map(n=>'<th>'+names[n]+'</th>').join('')+'</tr></thead><tbody>';
 ds.forEach((p,j)=>{
  const rs=rows.filter(r=>r.panel==p);
  t+='<tr><td>'+panels[p]+'</td><td>'+fmt(avg(rs.map(r=>r.base_F1)))+'</td><td>'+fmt(avg(rs.map(r=>r.F1)))+'</td><td style="text-align:center">'+num(totals[j])+'</td>';
  for(const n of labels){
   const r=rs.find(r=>r.action==n);
   if(!r){t+='<td style="text-align:center;color:#a1acaf">—</td>';continue}
   const d=v(r),c=d>0?'26,159,130':'228,121,75';
   t+='<td><button aria-label="'+panels[p]+names[n]+sign(d)+'" class="'+(panel==p&&action==n?'on':'')+'" data-p="'+p+'" data-n="'+n+'" style="background:rgba('+c+','+(.03+.33*Math.abs(d)/max)+')">'+sign(d)+'</button></td>';
  }
  t+='</tr>';
 });
 el('matrix').innerHTML=t+'</tbody>';
 el('note').textContent={delta:'类别 F1 同时受漏报和误报影响。各类别 F1 差的平均值等于宏 F1 差。',rec:'召回率只看真实属于该动作的窗口。纠错率减破坏率等于召回率差。',points:'按真实动作对宏 F1 差分摊，计入错报到其他类别的影响。各动作分摊相加等于宏 F1 差。'}[m];
 const r=rows.find(r=>r.panel==panel&&r.action==action);
 const entry=(n,l,h)=>'<tr><td>'+n+'</td><td>'+fmt(l)+'</td><td>'+fmt(h)+'</td><td>'+num(h-l)+'</td></tr>';
 el('stats').innerHTML='<h2>'+panels[panel]+'　/　'+names[action]+'</h2><p>'+r.people+' 人　·　'+r.windows+' 个留人窗　·　'+r.up+' 人类别 F1 上升，'+r.down+' 人下降</p><table><tr><th>动作表现</th><th>'+b+'</th><th>Cap</th><th>差值</th></tr>'+entry('类别 F1',r.base_F1,r.F1)+entry('召回率',r.base_recall,r.recall)+'</table><p>类别 F1 差的 95% 描述区间为 ['+sign(r.lo)+', '+sign(r.hi)+']。'+r.folds_up+'/4 折、'+r.seeds_up+'/6 种子提高。</p><p>对宏 F1 差的分摊为 '+num(r.points)+' 点。</p>';
 const errors=E.filter(e=>e.base==b&&e.mode==mode&&e.panel==panel&&e.action==action).sort((a,b)=>Math.abs(b.change)-Math.abs(a.change));
 el('directions').innerHTML='<h2>误判到哪里</h2><p>纠错 '+fmt(r.fixed)+'%　破坏 '+fmt(r.harmed)+'%　错类互换 '+fmt(r.other)+'%</p><table><tr><th>误报成</th><th>'+b+' %</th><th>Cap %</th><th>误报增减</th></tr>'+errors.map(e=>'<tr><td>'+names[e.wrong]+'</td><td>'+fmt(e.before)+'</td><td>'+fmt(e.after)+'</td><td class="'+color(-e.change)+'">'+sign(e.change)+'</td></tr>').join('')+'</table><p class="small">分母是本人该真实动作的全部窗口，误报减少标绿。错类互换不改变召回率。</p>';
}
el('matrix').onclick=e=>{if(e.target.dataset.p){panel=e.target.dataset.p;action=e.target.dataset.n;render()}};
document.querySelectorAll('select').forEach(s=>s.onchange=render);render();
</script></html>"""
for name,table in [("__A__",actions),("__E__",edges)]:
    html = html.replace(name,table.to_json(orient="records",double_precision=8))
(here/"index.html").write_text(html,encoding="utf-8")
