#!/usr/bin/env python3
"""Grid replay page: real days on the 33-bus feeder, half-hour by half-hour, for every controller.

    python experiments/grid_replay.py --set london --stride 2      # record the days (slow)
    python experiments/grid_replay.py --set australia --stride 6
    python scripts/grid_replay_page.py                             # write results/grid_replay.html

The page is also served by ``scripts/revision_dashboard.py`` at http://127.0.0.1:8765/grid.
It is one self-contained file: the recorded runs are embedded, nothing is loaded from the
network and nothing is sent anywhere. It replays recorded simulation runs (real household days,
the project's AC power flow, trained policies); it is not a connection to a physical grid.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
DATA = REPO / "results" / "grid_replay"
ORDER = ["london", "australia"]

CSS = """
:root{color-scheme:light;--page:#f9f9f9;--surface:#fff;--ink:#191919;--ink2:#666;--grid:#e7e7e7;--axis:#c2c2c2;
--border:rgba(11,11,11,.10);--s1:#257de0;--s2:#f47230;--crit:#dc3c3d;--hover:rgba(11,11,11,.05);
--v0:#84b9f3;--v1:#519ced;--v2:#257de0;--v3:#1757ac;--v4:#0e3d7e}
@media (prefers-color-scheme:dark){:root{color-scheme:dark;--page:#0b0b0b;--surface:#191919;--ink:#efefef;--ink2:#9c9c9c;
--grid:#303030;--axis:#474747;--border:rgba(255,255,255,.10);--s1:#338ced;--s2:#e76624;--crit:#eb6263;--hover:rgba(255,255,255,.06);
--v0:#1757ac;--v1:#2370cd;--v2:#338ced;--v3:#6aabf1;--v4:#b6d5f8}}
*{box-sizing:border-box}body{margin:0;background:var(--page);color:var(--ink);font:15px/1.45 system-ui,-apple-system,"Segoe UI",sans-serif}
main{max-width:1320px;margin:0 auto;padding:28px 28px 60px}h1{font-size:24px;margin:0 0 4px}
.sub{color:var(--ink2);margin:0;max-width:980px}a{color:var(--s1)}
.controls{display:flex;flex-wrap:wrap;gap:10px 16px;align-items:end;margin:20px 0 14px;padding:12px 16px;background:var(--surface);border:1px solid var(--border);border-radius:8px}
.controls label{display:grid;gap:3px;font-size:12.5px;color:var(--ink2)}
select,button,input[type=range]{font:inherit;color:var(--ink)}
select,button{background:var(--surface);border:1px solid var(--axis);border-radius:6px;padding:6px 10px;min-height:34px}
button{cursor:pointer}button:hover,select:hover{background:var(--hover)}
.seg{display:inline-flex}.seg button{border-radius:0;margin-left:-1px}.seg button:first-child{border-radius:6px 0 0 6px;margin-left:0}
.seg button:last-child{border-radius:0 6px 6px 0}.seg button[aria-pressed=true]{background:var(--ink);color:var(--surface);border-color:var(--ink)}
.time{flex:1 1 300px;min-width:260px}.time div{display:flex;gap:10px;align-items:center}.time input{flex:1}
#play{min-width:86px;font-weight:600}#clock{font-variant-numeric:tabular-nums;font-weight:600;color:var(--ink);min-width:104px}
.tiles{display:grid;grid-template-columns:repeat(6,1fr);gap:12px}
.tile,figure,.card{background:var(--surface);border:1px solid var(--border);border-radius:8px}
.tile{padding:12px 14px}.tile b{display:block;font-size:25px;font-weight:600;line-height:1.2;font-variant-numeric:tabular-nums}
.tile span{color:var(--ink2);font-size:13px}.tile small{display:block;color:var(--ink2);font-size:12px;margin-top:2px;font-variant-numeric:tabular-nums}
figure{margin:12px 0 0;padding:14px 16px 12px;position:relative}figcaption b{display:block;font-size:14.5px}figcaption small{color:var(--ink2);font-size:12.5px}
.grid2{display:grid;grid-template-columns:1fr 1fr;gap:12px}
.legend{display:flex;flex-wrap:wrap;gap:6px 18px;font-size:12.5px;color:var(--ink2);margin:8px 0 2px;align-items:center}
.legend i{display:inline-block;width:10px;height:10px;border-radius:2px;margin-right:5px;vertical-align:-1px}
.legend .ln{width:18px;height:0;border-top:2px solid;border-radius:0;vertical-align:3px}.legend .ln.dash{border-top-style:dashed}
.legend b{color:var(--ink);font-weight:600;font-variant-numeric:tabular-nums}
svg{width:100%;height:auto;display:block}
.edge{stroke:var(--axis);stroke-width:2.5;stroke-linecap:round}.bus{stroke:var(--surface);stroke-width:2}
.b0{fill:var(--v0)}.b1{fill:var(--v1)}.b2{fill:var(--v2)}.b3{fill:var(--v3)}.b4{fill:var(--v4)}
.ring{fill:none;stroke:var(--crit);stroke-width:2.5}.bang{fill:var(--crit);font-size:15px;font-weight:700}
.pip{fill:var(--grid)}.pip.on{fill:var(--s2)}.blab{fill:var(--ink2);font-size:11px;font-variant-numeric:tabular-nums}
.sublab{fill:var(--ink);font-size:12px;font-weight:600}.hitc{fill:transparent;cursor:default}
.gl{stroke:var(--grid);stroke-width:1}.ax{stroke:var(--axis);stroke-width:1}.tick{fill:var(--ink2);font-size:11px;font-variant-numeric:tabular-nums}
.lim{stroke:var(--ink2);stroke-width:1;stroke-dasharray:5 4}.cur{stroke:var(--ink);stroke-width:1;opacity:.55}
.sA{stroke:var(--s1)}.sB{stroke:var(--s2)}.sN{stroke:var(--ink2);stroke-dasharray:5 4}
.ser{fill:none;stroke-width:2;stroke-linejoin:round;stroke-linecap:round}.ghost{opacity:.28}
.dot{stroke:var(--surface);stroke-width:2}.dA{fill:var(--s1)}.dB{fill:var(--s2)}.dN{fill:var(--ink2)}
.win{fill:var(--ink2);opacity:.16}.cell{fill:var(--s2)}.cell.l0{fill:var(--grid);fill-opacity:.55}
.cell.l1{fill-opacity:.3}.cell.l2{fill-opacity:.52}.cell.l3{fill-opacity:.76}.cell.l4{fill-opacity:1}
.tip{position:absolute;pointer-events:none;background:var(--surface);border:1px solid var(--border);border-radius:6px;padding:6px 9px;
font-size:12.5px;box-shadow:0 2px 8px rgba(0,0,0,.14);white-space:nowrap;display:none;z-index:5}
.tip i{display:inline-block;width:8px;height:8px;border-radius:2px;margin-right:6px}
.card{margin-top:12px;padding:6px 16px 10px;overflow-x:auto}.card h2{font-size:14.5px;margin:10px 0 2px}.card p{color:var(--ink2);font-size:12.5px;margin:0 0 6px}
table{border-collapse:collapse;width:100%;font-size:14px}
th{text-align:left;color:var(--ink2);font-weight:500;font-size:12.5px;padding:8px 10px 6px;border-bottom:1px solid var(--axis)}
td{padding:7px 10px;border-bottom:1px solid var(--grid)}tr:last-child td{border-bottom:0}td.n,th.n{text-align:right;font-variant-numeric:tabular-nums}
tbody tr{cursor:pointer}tbody tr:hover{background:var(--hover)}tr.selA td:first-child{box-shadow:inset 3px 0 0 var(--s1);font-weight:600}
tr.selB td:first-child{box-shadow:inset 3px 0 0 var(--s2)}
.foot{color:var(--ink2);font-size:12.5px;margin-top:22px;max-width:980px}.empty{color:var(--ink2)}
@media (max-width:1000px){.tiles{grid-template-columns:repeat(2,1fr)}.grid2{grid-template-columns:1fr}}
"""

JS = r"""
const SETS=JSON.parse(document.getElementById('data').textContent),CFG=JSON.parse(document.getElementById('cfg').textContent);
const $=id=>document.getElementById(id),NS='http://www.w3.org/2000/svg';
const S={set:0,day:0,a:'ippo',b:'schedule',t:0,playing:!matchMedia('(prefers-reduced-motion: reduce)').matches,speed:1};
const POS=[];for(let i=0;i<18;i++)POS.push([50+62*i,200]);
POS.push([112,140],[112,80],[174,80],[236,80],[174,260],[174,320],[236,320],[360,260],[360,320]);
for(let i=0;i<6;i++)POS.push([422+62*i,320]);
const hhmm=k=>{const m=Math.round(k*30);return String(Math.floor(m/60)).padStart(2,'0')+':'+String(m%60).padStart(2,'0')};
const vm=v=>0.9+v/1e4,bin=x=>x>=.99?0:x>=.98?1:x>=.97?2:x>=.96?3:4;
const set=()=>SETS[S.set],day=()=>set().days[S.day],run=k=>day().runs[k],lab=k=>set().labels[k];
const fx=(x,d)=>x.toFixed(d),esc=s=>String(s).replace(/[&<>]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;'}[c]));
function tipAt(fig,tip,e,html){tip.innerHTML=html;tip.style.display='block';const r=fig.getBoundingClientRect();
  let l=e.clientX-r.left+14;if(l+tip.offsetWidth>r.width-8)l=e.clientX-r.left-tip.offsetWidth-14;
  tip.style.left=Math.max(4,l)+'px';tip.style.top=Math.max(4,e.clientY-r.top-12)+'px'}
function mkTip(fig){const t=document.createElement('div');t.className='tip';fig.appendChild(t);return t}

/* ---------- feeder ---------- */
let busEl=[],ringEl=[],bangEl=[],pipEl=[],agentOf=[];
function buildFeeder(){
  const s=set(),svg=$('feeder');agentOf=Array.from({length:s.n_bus},()=>[]);s.agents.forEach((a,i)=>agentOf[a.bus].push(i));
  let h='';s.lines.forEach(([a,b])=>{h+=`<line class="edge" x1="${POS[a][0]}" y1="${POS[a][1]}" x2="${POS[b][0]}" y2="${POS[b][1]}"/>`});
  for(let i=0;i<s.n_bus;i++){const[x,y]=POS[i];
    if(i===0)h+=`<rect id="bus0" class="bus b0" x="${x-13}" y="${y-13}" width="26" height="26" rx="4"/><text class="sublab" x="${x-13}" y="${y+34}">Substation</text>`;
    else{h+=`<circle id="ring${i}" class="ring" cx="${x}" cy="${y}" r="17.5" visibility="hidden"/><circle id="bus${i}" class="bus b0" cx="${x}" cy="${y}" r="12"/>`;
      h+=`<text class="blab" x="${x-15}" y="${y-13}" text-anchor="end">${i+1}</text><text id="bang${i}" class="bang" x="${x+17}" y="${y+22}" visibility="hidden">!</text>`;
      for(let k=0;k<CFG.levels-1;k++)h+=`<rect id="pip${i}_${k}" class="pip" x="${x+17}" y="${y-11-k*7}" width="9" height="5" rx="1.5"/>`}
    h+=`<circle class="hitc" data-bus="${i}" cx="${x}" cy="${y}" r="22"/>`}
  svg.innerHTML=h;busEl=[];ringEl=[];bangEl=[];pipEl=[];
  for(let i=0;i<s.n_bus;i++){busEl.push($('bus'+i));ringEl.push($('ring'+i));bangEl.push($('bang'+i));
    pipEl.push(Array.from({length:CFG.levels-1},(_,k)=>$(`pip${i}_${k}`)))}
}
function levelOf(r,t,bus){const a=agentOf[bus];return a.length?Math.max(...a.map(i=>+r.lv[t][i])):0}
function drawFeeder(){const r=run(S.a),v=r.vm[S.t],s=set();
  for(let i=0;i<s.n_bus;i++){const x=vm(v[i]),b=bin(x);busEl[i].setAttribute('class','bus b'+b);
    if(i===0)continue;const low=x<s.v_min||(r.low[S.t]==='1'&&v[i]===Math.min(...v));ringEl[i].setAttribute('visibility',low?'visible':'hidden');bangEl[i].setAttribute('visibility',low?'visible':'hidden');
    const L=levelOf(r,S.t,i);pipEl[i].forEach((p,k)=>p.setAttribute('class',k<L?'pip on':'pip'))}
}

/* ---------- line charts ---------- */
const W=600,H=290,X0=50,X1=586,Y0=16,Y1=254;
const xs=k=>X0+(k+.5)/48*(X1-X0);
function nice(lo,hi,n){const raw=(hi-lo)/n,p=Math.pow(10,Math.floor(Math.log10(raw))),f=raw/p,st=(f<1.5?1:f<3?2:f<7?5:10)*p;
  const a=Math.floor(lo/st)*st,out=[];for(let v=a;v<=hi+st*.501;v+=st)out.push(+v.toFixed(6));return out}
function series(){const out=[{k:'none',cls:'N',name:lab('none')}];if(S.b&&S.b!==S.a&&S.b!=='none')out.push({k:S.b,cls:'B',name:lab(S.b)});
  if(S.a!=='none')out.push({k:S.a,cls:'A',name:lab(S.a)});return out}
function chart(svg,get,opt){const ser=series().map(s=>({...s,y:get(s.k)}));let lo=Infinity,hi=-Infinity;
  ser.forEach(s=>s.y.forEach(v=>{lo=Math.min(lo,v);hi=Math.max(hi,v)}));if(opt.limit!==undefined){lo=Math.min(lo,opt.limit-.004);}
  const pad=(hi-lo)*.08;lo=opt.zero?0:lo-pad;hi+=pad;const tk=nice(lo,hi,5);lo=Math.min(lo,tk[0]);hi=Math.max(hi,tk[tk.length-1]);
  const ys=v=>Y1-(v-lo)/(hi-lo)*(Y1-Y0);let h='';
  tk.forEach(v=>{h+=`<line class="gl" x1="${X0}" x2="${X1}" y1="${ys(v)}" y2="${ys(v)}"/><text class="tick" x="${X0-7}" y="${ys(v)+4}" text-anchor="end">${fx(v,opt.dec)}</text>`});
  for(let hr=0;hr<=24;hr+=4){const x=X0+hr/24*(X1-X0);h+=`<text class="tick" x="${x}" y="${Y1+17}" text-anchor="middle">${String(hr).padStart(2,'0')}:00</text>`}
  h+=`<line class="ax" x1="${X0}" x2="${X1}" y1="${Y1}" y2="${Y1}"/>`;
  if(opt.limit!==undefined)h+=`<line class="lim" x1="${X0}" x2="${X1}" y1="${ys(opt.limit)}" y2="${ys(opt.limit)}"/><text class="tick" x="${X1}" y="${ys(opt.limit)+14}" text-anchor="end">limit ${opt.limit.toFixed(2)} pu</text>`;
  const path=(y,n)=>y.slice(0,n).map((v,k)=>(k?'L':'M')+xs(k).toFixed(1)+' '+ys(v).toFixed(1)).join('');
  ser.forEach(s=>{h+=`<path class="ser ghost s${s.cls}" d="${path(s.y,48)}"/>`});
  ser.forEach(s=>{h+=`<path class="ser s${s.cls}" d="${path(s.y,S.t+1)}"/>`});
  ser.forEach(s=>{const k=opt.pick(s.y);h+=`<circle class="dot d${s.cls}" cx="${xs(k)}" cy="${ys(s.y[k])}" r="4.5"/>`});
  h+=`<line class="cur" x1="${xs(S.t)}" x2="${xs(S.t)}" y1="${Y0}" y2="${Y1}"/><line class="cur hov" x1="0" x2="0" y1="${Y0}" y2="${Y1}" visibility="hidden"/>`;
  svg.innerHTML=h;svg._ser=ser;svg._opt=opt}
const argmax=y=>y.reduce((b,v,k)=>v>y[b]?k:b,0),argmin=y=>y.reduce((b,v,k)=>v<y[b]?k:b,0);
const loadOf=k=>k==='none'?day().base:run(k).res,vminOf=k=>run(k).vm.map(r=>vm(Math.min(...r)));
function drawCharts(){chart($('cload'),loadOf,{dec:2,pick:argmax,unit:' MW'});chart($('cvolt'),vminOf,{dec:3,pick:argmin,unit:' pu',limit:set().v_min});
  const cols={A:'var(--s1)',B:'var(--s2)',N:'var(--ink2)'},pb=Math.max(...day().base);
  $('lload').innerHTML=series().map(s=>{const p=Math.max(...loadOf(s.k));
    return `<span><i class="ln${s.cls==='N'?' dash':''}" style="border-color:${cols[s.cls]}"></i>${esc(s.name)} · peak <b>${fx(p,2)} MW</b>${s.k==='none'?'':' ('+(p<=pb?'−':'+')+fx(Math.abs(100*(1-p/pb)),1)+' %)'}</span>`}).join('');
  $('lvolt').innerHTML=series().map(s=>{const y=vminOf(s.k),n=run(s.k).lowv;
    return `<span><i class="ln${s.cls==='N'?' dash':''}" style="border-color:${cols[s.cls]}"></i>${esc(s.name)} · lowest <b>${fx(Math.min(...y),3)} pu</b>, ${n} half-hour${n===1?'':'s'} below the limit</span>`}).join('')}
function hoverChart(svg){const fig=svg.closest('figure'),tip=mkTip(fig);
  svg.addEventListener('mousemove',e=>{const r=svg.getBoundingClientRect(),x=(e.clientX-r.left)/r.width*W;
    const k=Math.max(0,Math.min(47,Math.round((x-X0)/(X1-X0)*48-.5))),hv=svg.querySelector('.hov');if(!hv)return;
    hv.setAttribute('x1',xs(k));hv.setAttribute('x2',xs(k));hv.setAttribute('visibility','visible');
    const cols={A:'var(--s1)',B:'var(--s2)',N:'var(--ink2)'};
    tipAt(fig,tip,e,`<b>${hhmm(k)} to ${hhmm(k+1)}</b><br>`+svg._ser.map(s=>`<i style="background:${cols[s.cls]}"></i>${esc(s.name)}: ${fx(s.y[k],svg._opt.dec)}${svg._opt.unit}`).join('<br>'))});
  svg.addEventListener('mouseleave',()=>{tip.style.display='none';const hv=svg.querySelector('.hov');if(hv)hv.setAttribute('visibility','hidden')});
  svg.addEventListener('click',e=>{const r=svg.getBoundingClientRect(),x=(e.clientX-r.left)/r.width*W;setT(Math.max(0,Math.min(47,Math.round((x-X0)/(X1-X0)*48-.5))))})}

/* ---------- heatmap ---------- */
const HX=46,HW=1180-HX-8,CW=HW/48,RH=13,HY=32;let rows=[];
function peakWindow(){const b=day().base,p=Math.max(...b);return b.map(v=>v>=.9*p)}
function drawHeat(){const s=set(),r=run(S.a),svg=$('heat');rows=s.agents.map((a,i)=>({i,bus:a.bus})).sort((p,q)=>p.bus-q.bus);
  const HH=HY+rows.length*RH+24;svg.setAttribute('viewBox',`0 0 1180 ${HH}`);let h='';const w=peakWindow();
  w.forEach((on,k)=>{if(on)h+=`<rect class="win" x="${HX+k*CW}" y="${HY-12}" width="${CW}" height="${rows.length*RH+12}"/>`});
  const k0=w.indexOf(true);if(k0>=0)h+=`<text class="tick" x="${HX+k0*CW}" y="${HY-15}">peak window of the uncontrolled day</text>`;
  rows.forEach((row,j)=>{h+=`<text class="tick" x="${HX-8}" y="${HY+j*RH+9.5}" text-anchor="end">${row.bus+1}</text>`;
    for(let k=0;k<48;k++)h+=`<rect class="cell l${r.lv[k][row.i]}" x="${(HX+k*CW+1).toFixed(1)}" y="${HY+j*RH+1}" width="${(CW-2).toFixed(1)}" height="${RH-2}" rx="1.5"/>`});
  for(let hr=0;hr<=24;hr+=2)h+=`<text class="tick" x="${HX+hr/24*HW}" y="${HY+rows.length*RH+16}" text-anchor="${hr===24?'end':'middle'}">${String(hr).padStart(2,'0')}:00</text>`;
  h+=`<rect id="hcur" x="${HX+S.t*CW}" y="${HY-1}" width="${CW}" height="${rows.length*RH+2}" fill="none" stroke="var(--ink)" stroke-width="1.5" rx="2"/>`;
  svg.innerHTML=h;const base=day().base,cut=base.map((v,k)=>Math.max(v-r.res[k],0)),tot=cut.reduce((a,b)=>a+b,0);
  const inw=cut.reduce((a,b,k)=>a+(w[k]?b:0),0),act=r.lv.filter(x=>/[1-9]/.test(x)).length;
  $('heatnote').textContent=S.a==='none'?'No control: no agent acts.':`${esc(lab(S.a))}: active in ${act} of 48 half-hours; ${tot>0?fx(100*inw/tot,0):'0'} % of the load it removes falls inside the peak window (shaded).`}
function hoverHeat(){const svg=$('heat'),fig=svg.closest('figure'),tip=mkTip(fig);
  svg.addEventListener('mousemove',e=>{const r=svg.getBoundingClientRect(),vb=svg.viewBox.baseVal,x=(e.clientX-r.left)/r.width*vb.width,y=(e.clientY-r.top)/r.height*vb.height;
    const k=Math.floor((x-HX)/CW),j=Math.floor((y-HY)/RH);if(k<0||k>47||j<0||j>=rows.length){tip.style.display='none';return}
    const a=set().agents[rows[j].i],L=+run(S.a).lv[k][rows[j].i];
    tipAt(fig,tip,e,`<b>Bus ${a.bus+1} · ${hhmm(k)} to ${hhmm(k+1)}</b><br>${a.homes} homes, ${a.group} income group<br>Level ${L} of ${CFG.levels-1}: ${fx(100*L/(CFG.levels-1)*CFG.max_curtail,0)} % of the flexible load switched off`)});
  svg.addEventListener('mouseleave',()=>{tip.style.display='none'});
  svg.addEventListener('click',e=>{const r=svg.getBoundingClientRect(),x=(e.clientX-r.left)/r.width*1180;setT(Math.max(0,Math.min(47,Math.floor((x-HX)/CW))))})}

/* ---------- tiles, table, frame ---------- */
function drawTiles(){const r=run(S.a),t=S.t,b=day().base,v=r.vm[t].map(vm),lo=Math.min(...v),at=v.indexOf(lo),s=set();
  const pb=Math.max(...b),pr=Math.max(...(S.a==='none'?b:r.res)),sofar=[...r.low.slice(0,t+1)].filter(c=>c==='1').length;
  const acting=[...r.lv[t]].filter(c=>c!=='0').length,now=S.a==='none'?b[t]:r.res[t];
  const T=[[hhmm(t)+' to '+hhmm(t+1),'time of day','half-hour '+(t+1)+' of 48'],
    [fx(now,2)+' MW','residential load now','without control: '+fx(b[t],2)+' MW'],
    [fx(pr,2)+' MW','peak of the day','without control: '+fx(pb,2)+' MW'],
    [fx(r.cut,1)+' %','peak cut on this day','proven limit: '+fx(day().bound,1)+' %'],
    [fx(lo,3)+' pu','lowest voltage now','at bus '+(at+1)+' · limit '+s.v_min.toFixed(2)],
    [acting+' of '+s.agents.length,'agents acting now','low-voltage half-hours so far: '+sofar+' (day: '+r.lowv+')']];
  $('tiles').innerHTML=T.map(x=>`<div class="tile"><b>${x[0]}</b><span>${x[1]}</span><small>${x[2]}</small></div>`).join('')}
function drawTable(){const d=day(),keys=Object.keys(d.runs).sort((p,q)=>d.runs[q].cut-d.runs[p].cut);
  $('tbody').innerHTML=keys.map(k=>{const r=d.runs[k];return `<tr data-k="${k}" class="${k===S.a?'selA':k===S.b?'selB':''}"><td>${esc(lab(k))}</td><td class="n">${fx(r.cut,1)} %</td>`+
    `<td class="n">${d.bound>0?fx(100*r.cut/d.bound,0)+' %':'–'}</td><td class="n">${r.lowv}</td><td class="n">${fx(r.vmin,3)}</td><td class="n">${fx(r.shed,1)} %</td><td class="n">${k==='none'?'–':fx(r.jain,2)}</td></tr>`}).join('')}
function frame(){drawFeeder();drawCharts();drawTiles();$('slider').value=S.t;$('clock').textContent=hhmm(S.t)+' to '+hhmm(S.t+1);
  const c=$('hcur');if(c)c.setAttribute('x',HX+S.t*CW);$('fcap').textContent=`${lab(S.a)} · ${day().date} · ${hhmm(S.t)} to ${hhmm(S.t+1)}`}
function setT(t){S.t=t;frame()}
function refreshDay(){drawHeat();drawTable();frame()}
function fill(sel,opts,val){sel.innerHTML=opts.map(([v,t])=>`<option value="${v}"${v==val?' selected':''}>${esc(t)}</option>`).join('')}
function refreshSet(){const s=set();if(S.day>=s.days.length)S.day=0;if(!s.labels[S.a])S.a=Object.keys(s.labels)[0];if(S.b&&!s.labels[S.b])S.b='';
  fill($('day'),s.days.map((d,i)=>[i,d.date+' · peak '+fx(Math.max(...d.base),2)+' MW']),S.day);
  const ks=Object.keys(s.labels).map(k=>[k,s.labels[k]]);fill($('ca'),ks,S.a);fill($('cb'),[['','(none)']].concat(ks.filter(k=>k[0]!=='none')),S.b);
  document.querySelectorAll('#sets button').forEach((b,i)=>b.setAttribute('aria-pressed',i===S.set));
  $('setnote').textContent=s.note+'. '+s.days.length+(s.days.length===1?' day':' days')+' recorded; learners are training seed '+s.seed+'.';buildFeeder();refreshDay()}
function setPlay(p){S.playing=p;$('play').textContent=p?'❚❚ Pause':'▶ Play'}
let last=0;function tick(ts){if(S.playing&&ts-last>650/S.speed){last=ts;S.t=(S.t+1)%48;frame()}requestAnimationFrame(tick)}

if(!SETS.length){document.querySelector('main').insertAdjacentHTML('beforeend','<p class="empty">No recorded days yet. Run experiments/grid_replay.py first.</p>')}
else{
  $('sets').innerHTML=SETS.map((s,i)=>`<button data-i="${i}">${esc(s.title)}</button>`).join('');
  $('sets').addEventListener('click',e=>{const b=e.target.closest('button');if(b){S.set=+b.dataset.i;S.day=0;S.t=0;refreshSet()}});
  $('day').addEventListener('change',e=>{S.day=+e.target.value;S.t=0;refreshDay()});
  $('ca').addEventListener('change',e=>{S.a=e.target.value;refreshDay()});
  $('cb').addEventListener('change',e=>{S.b=e.target.value;refreshDay()});
  $('play').addEventListener('click',()=>setPlay(!S.playing));
  $('speed').addEventListener('change',e=>{S.speed=+e.target.value});
  $('slider').addEventListener('input',e=>{setPlay(false);setT(+e.target.value)});
  $('tbody').addEventListener('click',e=>{const tr=e.target.closest('tr');if(tr){S.a=tr.dataset.k;$('ca').value=S.a;refreshDay()}});
  const ffig=$('feeder').closest('figure'),ftip=mkTip(ffig);
  $('feeder').addEventListener('mousemove',e=>{const c=e.target.closest('.hitc');if(!c){ftip.style.display='none';return}
    const i=+c.dataset.bus,r=run(S.a),x=vm(r.vm[S.t][i]),ag=agentOf[i].map(j=>set().agents[j]);let h=`<b>${i===0?'Substation (bus 1)':'Bus '+(i+1)}</b><br>Voltage ${fx(x,4)} pu${x<set().v_min||(r.low[S.t]==='1'&&r.vm[S.t][i]===Math.min(...r.vm[S.t]))?' · below the limit':''}`;
    if(ag.length){const L=levelOf(r,S.t,i);h+=`<br>${ag.map(a=>a.homes+' homes, '+a.group+' income group').join('; ')}<br>Level ${L} of ${CFG.levels-1}: ${fx(100*L/(CFG.levels-1)*CFG.max_curtail,0)} % of the flexible load switched off`}
    tipAt(ffig,ftip,e,h)});
  $('feeder').addEventListener('mouseleave',()=>{ftip.style.display='none'});
  hoverChart($('cload'));hoverChart($('cvolt'));hoverHeat();setPlay(S.playing);refreshSet();requestAnimationFrame(tick);
  document.addEventListener('keydown',e=>{if(e.target.matches('select,input,button'))return;
    if(e.key===' '){e.preventDefault();setPlay(!S.playing)}else if(e.key==='ArrowRight'){setPlay(false);setT((S.t+1)%48)}else if(e.key==='ArrowLeft'){setPlay(false);setT((S.t+47)%48)}});
}
"""


def low_flags(run: dict, v_min: float) -> tuple[str, int]:
    """Per half-hour: was the lowest bus voltage below the limit? Returns (flags, unresolved).

    Newer recordings carry the environment's own flags. Older ones only have voltages rounded
    to 0.0001 pu, so a half-hour whose rounded minimum equals the limit is undecided; the day's
    exact count (``lowv``) settles it unless only some of those half-hours were below.
    """
    if "low" in run:
        return run["low"], 0
    thr = int(round((v_min - 0.9) * 1e4))
    mins = [min(row) for row in run["vm"]]
    sure = [m < thr for m in mins]
    edge = [m == thr for m in mins]
    need = int(run["lowv"]) - sum(sure)
    if need <= 0:
        return "".join("1" if s else "0" for s in sure), 0
    if need >= sum(edge):
        return "".join("1" if s or e else "0" for s, e in zip(sure, edge)), 0
    out, left = [], need  # undecided: flag the first ones, and report it
    for s, e in zip(sure, edge):
        take = e and left > 0
        left -= int(take)
        out.append("1" if s or take else "0")
    return "".join(out), 1


def load_sets() -> list[dict]:
    files = sorted(
        DATA.glob("*.json"), key=lambda p: ORDER.index(p.stem) if p.stem in ORDER else 99
    )
    sets = [json.loads(p.read_text(encoding="utf-8")) for p in files]
    for s in sets:
        s["unresolved"] = 0
        for d in s["days"]:
            for r in d["runs"].values():
                r["low"], bad = low_flags(r, s["v_min"])
                s["unresolved"] += bad
                assert r["low"].count("1") == r["lowv"], (s["set"], d["date"])
                r.pop("loading", None)  # not shown; keeps the page small
                r.pop("load", None)
    return sets


def env_config() -> dict:
    """Number of curtailment levels and the largest curtailed share, from the feeder config."""
    cfg = {"levels": 5, "max_curtail": 0.6}
    path = REPO / "configs" / "env" / "feeder33.yaml"
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            key, _, rest = line.partition(":")
            if key.strip() == "n_levels":
                cfg["levels"] = int(rest.split("#")[0])
            elif key.strip() == "max_curtail":
                cfg["max_curtail"] = float(rest.split("#")[0])
    return cfg


def page(served: bool = False) -> str:
    sets = load_sets()
    stamp = max((p.stat().st_mtime for p in DATA.glob("*.json")), default=0)
    recorded = time.strftime("%d %b %Y, %H:%M", time.localtime(stamp)) if stamp else "not yet"
    back = "/" if served else "revision_dashboard.html"
    bins = ["0.99 to 1.00", "0.98 to 0.99", "0.97 to 0.98", "0.96 to 0.97", "below 0.96"]
    ramp = "".join(
        f'<span><i style="background:var(--v{i})"></i>{lab}</span>' for i, lab in enumerate(bins)
    )
    h = [
        '<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">',
        f"<title>GovGridMARL grid replay</title><style>{CSS}</style></head><body><main>",
        "<h1>Grid replay: real days on the 33-bus feeder</h1>",
        '<p class="sub">Every controller that was tested or trained, on the same homes and the same day, half-hour by half-hour. '
        f"Recorded simulation runs of {recorded}: real household days, AC power flow, trained policies. "
        f'Not a connection to a physical grid. <a href="{back}">Status dashboard</a></p>',
        '<div class="controls">',
        '<label>Homes<span class="seg" id="sets"></span></label>',
        '<label>Day<select id="day"></select></label>',
        '<label>Controller (blue, shown on the feeder)<select id="ca"></select></label>',
        '<label>Compare with (orange)<select id="cb"></select></label>',
        '<label class="time">Time of day<div><button id="play">Play</button>'
        '<select id="speed" aria-label="speed"><option value="0.5">0.5×</option><option value="1" selected>1×</option><option value="2">2×</option><option value="4">4×</option></select>'
        '<input id="slider" type="range" min="0" max="47" step="1" value="0" aria-label="half-hour of the day"><span id="clock"></span></div></label>',
        "</div>",
        '<div class="tiles" id="tiles"></div>',
        '<figure><figcaption><b>The feeder now</b><small id="fcap"></small></figcaption>',
        f'<div class="legend"><span>Bus voltage (pu):</span>{ramp}'
        '<span><svg width="30" height="16" viewBox="0 0 30 16" style="width:30px;display:inline-block;vertical-align:-3px"><circle cx="8" cy="8" r="6.5" class="ring"/><text x="19" y="13" class="bang">!</text></svg>below the limit of 0.95</span>'
        '<span><i style="background:var(--s2)"></i>curtailment level of the homes at the bus, 0 to 4 bars</span></div>',
        '<svg id="feeder" viewBox="0 44 1180 316" role="img" aria-label="One-line diagram of the 33-bus feeder with bus voltages and curtailment levels"></svg></figure>',
        '<div class="grid2">',
        "<figure><figcaption><b>Residential load through the day (MW)</b><small>The dot marks the peak of each line. Click the chart to jump to a time.</small></figcaption>"
        '<div class="legend" id="lload"></div><svg id="cload" viewBox="0 0 600 290" role="img" aria-label="Residential load per half-hour"></svg></figure>',
        "<figure><figcaption><b>Lowest bus voltage through the day (pu)</b><small>The dot marks the lowest point of each line.</small></figcaption>"
        '<div class="legend" id="lvolt"></div><svg id="cvolt" viewBox="0 0 600 290" role="img" aria-label="Lowest bus voltage per half-hour"></svg></figure>',
        "</div>",
        '<figure><figcaption><b>When does each agent act? Curtailment level by bus and half-hour</b><small id="heatnote"></small></figcaption>'
        '<div class="legend"><span>Level:</span>'
        + "".join(
            f'<span><i class="cell l{i}" style="background:var(--s2);opacity:{o}"></i>{i}</span>'
            for i, o in zip(range(1, 5), (0.3, 0.52, 0.76, 1))
        )
        + '<span><i style="background:var(--grid)"></i>0 (no action)</span><span>Rows: bus number</span></div>'
        '<svg id="heat" viewBox="0 0 1180 470" role="img" aria-label="Curtailment level of every agent for every half-hour"></svg></figure>',
        '<div class="card"><h2>All controllers on this day</h2><p>Click a row to show that controller. Sorted by peak cut.</p>'
        '<table><thead><tr><th>Controller</th><th class="n">Peak cut</th><th class="n">Share of the proven limit</th><th class="n">Low-voltage half-hours</th>'
        '<th class="n">Lowest voltage (pu)</th><th class="n">Energy switched off</th><th class="n">Fairness (Jain)</th></tr></thead><tbody id="tbody"></tbody></table></div>',
        '<p class="foot"><span id="setnote"></span> The numbers of one day and one seed differ from the tables of the report, which average all days and all seeds. '
        "The proven limit is the solver's bound for that day: no controller that respects the comfort limits can cut the peak by more. "
        "Validation homes only; the locked test split is not used. Keys: space plays and pauses, the arrow keys step through the day. "
        "Rebuild with experiments/grid_replay.py and scripts/grid_replay_page.py.</p>",
        f'</main><script type="application/json" id="cfg">{json.dumps(env_config())}</script>',
        '<script type="application/json" id="data">'
        + json.dumps(sets, separators=(",", ":")).replace("</", "<\\/")
        + "</script>",
        f"<script>{JS}</script></body></html>",
    ]
    return "".join(h)


def main() -> int:
    out = REPO / "results" / "grid_replay.html"
    out.write_text(page(), encoding="utf-8")
    print(f"wrote {out} ({out.stat().st_size / 1e6:.1f} MB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
