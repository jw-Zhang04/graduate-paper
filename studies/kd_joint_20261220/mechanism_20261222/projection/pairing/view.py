"""Create a standalone file:// action explorer from saved, equal-person tables."""
from pathlib import Path
import pandas as pd

here = Path(__file__).resolve().parent
actions = pd.read_csv(here / "actions.csv")
edges = pd.read_csv(here / "edges.csv")
effects = pd.read_csv(here / "effects.csv").query("metric=='F1'")
assert len(actions) == 5 * 23 and len(edges) == 5 * (3 * 6**2 + 5**2)
page = """<!doctype html>
<html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>P2 逐窗配对与动作识别</title>
<style>
*{box-sizing:border-box}body{margin:0;color:#193343;background:#f4f6f5;font:15px/1.55 system-ui,"Microsoft YaHei",sans-serif;font-variant-numeric:tabular-nums}
main{max-width:1110px;margin:auto;padding:28px 22px 38px}header{font-size:13px;font-weight:600;color:#096c65;letter-spacing:1px}
h1{font-size:clamp(23px,3.3vw,32px);margin:6px 0}h2{font-size:18px;margin:0 0 8px}h3{font-size:15px;margin:0 0 6px}
p{margin:.4em 0;color:#536774}a{color:#126754}select{font:inherit;padding:6px;color:inherit;background:white;border:1px solid #9fb6bb;border-radius:5px;max-width:100%}
nav{display:flex;align-items:center;gap:8px 15px;flex-wrap:wrap;margin:17px 0 12px}
article{border:1px solid #d8e1df;background:white;border-radius:10px;padding:16px;margin:12px 0}
.scroll{overflow-x:auto}table{width:100%;border-collapse:collapse;white-space:nowrap;font-size:14px}
th,td{text-align:right;padding:6px 9px;border-bottom:1px solid #e3ebea}th{color:#516775;font-weight:500}td:first-child,th:first-child{text-align:left}
tbody tr:last-child td{border-bottom:none}td:first-child{font-weight:600}#matrix td{padding:3px}#matrix th:not(:first-child){text-align:center}
button{display:block;width:100%;min-width:65px;cursor:pointer;border-radius:4px;padding:8px 4px;font:inherit;border:1px solid transparent}
button:hover,button.sel{border-color:#1a384a;box-shadow:inset 0 0 0 1px #1a384a}
.pos{color:#03695e}.neg{color:#ae3b24}.small{font-size:13px;color:#526a75}
#detail{display:grid;grid-template-columns:1fr 1fr;gap:22px;margin-top:18px}#detail section{min-width:0}#summary{font-weight:600;color:#1b4954;margin:0 0 8px}
@media(max-width:740px){main{padding:18px 10px}article{padding:11px}#detail{grid-template-columns:1fr}th,td{padding:6px 4px}#matrix th:first-child,#matrix td:first-child{position:sticky;left:0;background:white}}
</style>
<main>
<header>轻量惯性 HAR　/　四库留人验证　·　2026.12.23</header>
<h1>教师的建议配回原窗，哪些动作更容易认对？</h1>
<p>112 名参与者，四库分别训练。学生始终只看三轴加速度。错配在同人、同动作、不同原始窗口间进行，三套分别训练后平均分数。</p>
<nav><select id="pair" aria-label="对照"><option value="P2-swap">六轴原配 − 六轴错配</option><option value="Acc-swap">三轴原配 − 三轴错配</option><option value="P2-Acc">六轴原配 − 三轴原配</option><option value="P2-LS10">六轴原配 − 标签平滑</option><option value="Acc-LS10">三轴原配 − 标签平滑</option></select>
<select id="metric" aria-label="指标"><option value="F1">类别 F1 差</option><option value="recall">召回率差</option><option value="points">按真实动作分摊宏 F1 差</option></select></nav>
<article><div id="summary"></div><div class="scroll"><table id="matrix"></table></div>
<p class="small" id="note"></p><div class="small">点选动作查看得失。<span class="pos">■ 提高</span>　<span class="neg">■ 降低</span>　颜色按本表绝对值大小显示。WISDM 合并上下楼，MotionSense 和 WISDM 记录慢跑。</div></article>
<article><h2 id="title"></h2><p id="stats"></p><div id="detail"></div></article>
<article><h2>加入角速度后，配回原窗的价值改变了多少？</h2>
<div class="scroll"><table id="sensors"></table></div>
<p class="small">配对收益为原配减错配。交互为六轴配对收益减三轴配对收益，等于原配换教师的变化减错配换教师的变化。全表使用宏 F1 点。区间按人员与种子配对重抽，限定于当前划分。</p></article>
<p class="small"><a href="README.md">研究结论</a>　<a href="protocol.md">实验约定</a>　<a href="actions.csv">动作明细</a>　<a href="edges.csv">混淆方向</a>　<a href="effects.csv">全部比较</a></p>
</main><script>
const A=__A__,E=__E__,D=__D__,panels={MOT:'MotionSense',WISDM:'WISDM',KU:'KU-HAR',AICOS:'AICOS-HAR'},names={walk:'走路',run:'跑 / 慢跑',up:'上楼',down:'下楼',stairs:'楼梯',sit:'坐',stand:'站'};
const el=id=>document.getElementById(id),sign=n=>Math.abs(n)<.0005?'0.000':(n>0?'+':'')+n.toFixed(3);
const num=n=>'<span class="'+(n>0?'pos':'neg')+'">'+sign(n)+'</span>',delta=(p,c)=>D.find(d=>d.panel==p&&d.comparison==c);
const table=(th,tr)=>'<thead><tr>'+th.map(t=>'<th>'+t+'</th>').join('')+'</tr></thead><tbody>'+tr.map(t=>'<tr>'+t.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</tbody>';
let panel='KU',action='run';
function render(){
 const pair=el('pair').value,m=el('metric').value,data=A.filter(a=>a.pair==pair);
 const metric={F1:'各类别 F1 差的平均值等于宏 F1 差。',recall:'分母为每人的该真实动作窗口数。纠错率减破坏率等于召回率差。',points:'每个真实动作计入误报到其他类别的影响，所有行贡献之和等于宏 F1 差。'};
 const c=({'P2-swap':'P2-Swap6','Acc-swap':'Acc-Swap3'})[pair]||pair,t=delta('tree4',c);
 el('summary').innerHTML='四库等权宏 F1 差　'+num(t.mean)+' 点　·　'+t.up+'/'+t.people+' 人提高　·　'+t.datasets_up+'/4 库提高';
 el('note').textContent=metric[m]+' 宏 F1 列始终为库内人员等权差，单位为点。';
 const max=Math.max(...data.map(d=>Math.abs(d[m])));
 el('matrix').innerHTML=table(['数据集','宏 F1',...Object.values(names)],Object.entries(panels).map(([p,name])=>[name,num(delta(p,c).mean),...Object.keys(names).map(n=>{
   const d=data.find(r=>r.panel==p&&r.action==n); if(!d)return '—'; const v=d[m],rgb=v>0?'26,159,130':'227,111,73';
   return '<button aria-label="'+name+names[n]+sign(v)+'" data-p="'+p+'" data-n="'+n+'" class="'+(panel===p&&action===n?'sel':'')+'" style="background:rgba('+rgb+','+(.025+.32*Math.abs(v)/max)+')">'+sign(v)+'</button>';
 })]));
 const a=data.find(r=>r.panel==panel&&r.action==action),edges=E.filter(e=>e.panel==panel&&e.pair==pair);
 el('title').textContent=panels[panel]+' · '+names[action]+'　/　'+el('pair').selectedOptions[0].text;
 el('stats').innerHTML='类别 F1 '+num(a.F1)+' 点，'+a.people_up+' 人提高、'+a.people_down+' 人下降。召回率 '+num(a.recall)+' 点。纠错 '+a.fixed.toFixed(2)+'%，破坏 '+a.harmed.toFixed(2)+'%。';
 const row=edges.filter(e=>e.true==action&&e.predicted!=action).sort((x,y)=>Math.abs(y.rate)-Math.abs(x.rate));
 const col=edges.filter(e=>e.predicted==action).sort((x,y)=>Math.abs(y.class_f1_points)-Math.abs(x.class_f1_points));
 el('detail').innerHTML='<section><h3>这种动作被误判成了什么？</h3><div class="scroll"><table>'+table(['误判为','误判率差（百分点）'],row.map(e=>[names[e.predicted],sign(e.rate)]))+'</table></div><p class="small">正值表示此类误判变多。各行相加等于召回率差的相反数。</p></section><section><h3>哪些真实动作改变了这个类别的 F1？</h3><div class="scroll"><table>'+table(['真实动作','类别 F1 贡献（点）'],col.map(e=>[names[e.true]+(e.true==action?' · 命中':' · 误报'),num(e.class_f1_points)]))+'</table></div><p class="small">把该类别 F1 的变化分成命中数改变和各类误报数改变的贡献，各项相加等于类别 F1 差。</p></section>';
}
el('sensors').innerHTML=table(['数据集','六轴配对收益','三轴配对收益','原配换教师','错配换教师','交互','95% 描述区间'],Object.entries({...panels,tree4:'四库等权'}).map(([p,name])=>{const t=delta(p,'D6-D3');return [name,...['P2-Swap6','Acc-Swap3','P2-Acc','Swap6-Swap3','D6-D3'].map(c=>num(delta(p,c).mean)),'['+sign(t.lo)+', '+sign(t.hi)+']']}));
el('matrix').onclick=e=>{if(e.target.dataset.p){panel=e.target.dataset.p;action=e.target.dataset.n;render()}};
document.querySelectorAll('select').forEach(s=>s.onchange=render); render();
</script></html>"""
for key, df in [("__A__", actions), ("__E__", edges), ("__D__", effects)]:
    page = page.replace(key, df.to_json(orient="records", double_precision=8))
(here / "index.html").write_text(page, encoding="utf-8")
