from __future__ import annotations

HTML = r"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>PhonoWeave — Boundary review</title>
<style>
:root{--line:#c9cac6;--ink:#171816;--muted:#60635e;--sel:#1d4f91;--ok:#24653f;--danger:#8d2f2f;--bg:#f4f4f1;--cons:#b23a3a;--vow:#1d4f91}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--ink);font:14px/1.45 -apple-system,BlinkMacSystemFont,"Segoe UI","PingFang SC",sans-serif}
header{display:flex;gap:16px;align-items:center;padding:10px 16px;border-bottom:1px solid var(--line);background:#ecece8}
header a{color:var(--sel);text-decoration:none}
.spacer{flex:1}
main{padding:16px;max-width:1200px;margin:0 auto}
.work{display:grid;grid-template-columns:260px 1fr;gap:16px}
.panel{background:#fff;border:1px solid var(--line);border-radius:6px;padding:12px}
.list{background:#fff;border:1px solid var(--line);border-radius:6px;max-height:70vh;overflow:auto}
.item{display:flex;gap:8px;padding:6px 10px;border-bottom:1px solid #eee;cursor:pointer}
.item.sel{background:#e3ebf6}
.item .no{color:var(--muted);width:28px}
.item .txt{flex:1}
.item .ok{color:var(--ok)}
.row{display:flex;gap:10px;align-items:center;flex-wrap:wrap;margin:8px 0}
button{font:inherit;padding:5px 12px;border:1px solid var(--line);border-radius:4px;background:#fff;cursor:pointer}
button.primary{background:var(--sel);color:#fff;border-color:var(--sel)}
button.lang.active{background:var(--ink);color:#fff}
button:disabled{opacity:.45;cursor:default}
canvas{width:100%;height:220px;border:1px solid var(--line);border-radius:4px;background:#fbfbf9;cursor:ew-resize;margin-top:8px}
.hint{color:var(--muted)}
.legend .sw{display:inline-block;width:12px;height:12px;border-radius:2px;margin:0 4px -1px 10px}
#status{color:var(--muted);margin-top:8px;min-height:20px}
#status.error{color:var(--danger)}
</style>
</head>
<body>
<header><strong>PHONOWEAVE</strong><a href="/supplement" id="back"></a><span id="title"></span><span class="spacer"></span>
<button class="lang" id="zh">中文</button><button class="lang" id="en">EN</button></header>
<main>
<div class="row"><span class="hint" id="summary"></span><label><input type="checkbox" id="all"> <span id="t-all"></span></label></div>
<div class="work">
<div class="list" id="list"></div>
<div class="panel">
<div class="row"><strong id="label"></strong><span class="hint" id="flags"></span></div>
<div class="hint legend"><span class="sw" style="background:var(--cons)"></span><span id="t-cons"></span><span class="sw" style="background:var(--vow)"></span><span id="t-vowel"></span></div>
<canvas id="wave"></canvas>
<div class="hint" id="t-help"></div>
<div class="row"><button id="play-cv"></button><button id="play-all"></button>
<button class="primary" id="save"></button><button id="prev"></button><button id="next"></button></div>
</div>
</div>
<div id="status"></div>
</main>
<script>
const T={
zh:{title:'检查切点',back:'返回录音',cons:'辅音起点',vowel:'元音起点（对齐拍点的位置）',help:'拖动竖线调整；选中一条线后可用 ← → 每次移动 5 毫秒。听起来没问题就直接点"确认"。',playCv:'播放这个音节',playAll:'播放前后',save:'确认并下一个',prev:'上一个',next:'下一个',summary:(n,m)=>`共 ${m} 个音节，其中 ${n} 个需要确认。`,none:'没有需要确认的切点，可以回到录音页面点"分析这一轮"。',saved:'已保存。',loading:'正在检测切点…',
flags:{weak_vowel_onset:'元音起点不明显',vowel_far_from_beat:'离拍点较远',consonant_length_clamped:'辅音长度异常',no_metronome:'录音时没有节拍声',manual:'已手动标记'},all:'显示全部音节',summaryAll:(m)=>`共 ${m} 个音节。`},
en:{title:'Boundary review',back:'Back to recording',cons:'consonant start',vowel:'vowel onset (aligned to the beat)',help:'Drag a line to move it; after selecting a line, ← → move it by 5 ms. If it sounds right, just confirm.',playCv:'Play syllable',playAll:'Play with context',save:'Confirm and next',prev:'Previous',next:'Next',summary:(n,m)=>`${m} syllables, ${n} to check.`,none:'Nothing to check. Go back to the recording page and analyze the round.',saved:'Saved.',loading:'Detecting boundaries…',
flags:{weak_vowel_onset:'unclear vowel onset',vowel_far_from_beat:'far from the beat',consonant_length_clamped:'unusual consonant length',no_metronome:'recorded without metronome sound',manual:'marked by hand'},all:'Show all syllables',summaryAll:(m)=>`${m} syllables.`}};
const $=id=>document.getElementById(id);
let lang=localStorage.getItem('phonoweave.language')||'zh',items=[],done=new Set(),pos=0,ctx=null,buffers={},cur=null,drag=null,active='v',view=null;
const t=k=>T[lang][k];
const shown=x=>x.replace(/v/g,'ü');
function setStatus(s,err=false){$('status').textContent=s;$('status').classList.toggle('error',err)}
function applyLang(){
  document.documentElement.lang=lang==='zh'?'zh-CN':'en';localStorage.setItem('phonoweave.language',lang);
  $('zh').classList.toggle('active',lang==='zh');$('en').classList.toggle('active',lang==='en');
  [['title','title'],['back','back'],['t-cons','cons'],['t-vowel','vowel'],['t-help','help'],['play-cv','playCv'],['play-all','playAll'],['save','save'],['prev','prev'],['next','next'],['t-all','all']].forEach(([id,k])=>$(id).textContent=t(k));
  renderList();if(cur)show();
}
async function api(path,body){
  const r=await fetch(path,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body||{})});
  const d=await r.json();if(!r.ok)throw new Error(d.error||'error');return d;
}
function renderList(){
  $('list').innerHTML=items.map((x,i)=>`<div class="item ${i===pos?'sel':''}" data-i="${i}"><span class="no">${i+1}</span><span class="txt">${shown(x.syllable)} · ${x.layer}</span><span class="ok">${done.has(i)?'✓':''}</span></div>`).join('');
  document.querySelectorAll('.item').forEach(el=>el.onclick=()=>{pos=Number(el.dataset.i);load()});
}
async function buffer(item){
  const key=item.key;if(buffers[key])return buffers[key];
  const r=await fetch(`/api/review/wav?layer=${encodeURIComponent(item.layer)}&wav=${encodeURIComponent(item.wav)}`);
  if(!r.ok)throw new Error('wav');
  ctx=ctx||new (window.AudioContext||window.webkitAudioContext)();
  buffers[key]=await ctx.decodeAudioData(await r.arrayBuffer());return buffers[key];
}
async function load(){
  if(!items.length)return;
  const item=items[pos];
  cur={item,c:item.onset?item.consonant_ms:item.vowel_ms,v:item.vowel_ms,buf:await buffer(item)};
  active='v';renderList();show();
}
function show(){
  const x=cur.item;
  $('label').textContent=`${pos+1} / ${items.length} · ${shown(x.syllable)} · ${x.layer} · ${x.wav}`;
  $('flags').textContent=x.flags.map(f=>t('flags')[f]||f).join('，');
  draw();
}
function draw(){
  const c=$('wave'),d=window.devicePixelRatio||1;c.width=c.clientWidth*d;c.height=c.clientHeight*d;
  const g=c.getContext('2d'),buf=cur.buf,data=buf.getChannelData(0),sr=buf.sampleRate;
  const start=Math.max(0,Math.min(cur.c,cur.item.beat_ms)-250),end=Math.min(buf.duration*1000,cur.item.end_ms+120);
  view={start,end};
  const w=c.width,h=c.height,ms2x=ms=>(ms-start)/(end-start)*w;
  g.clearRect(0,0,w,h);g.strokeStyle='#8a8c86';g.beginPath();
  const a=Math.floor(start*sr/1000),b=Math.floor(end*sr/1000),step=Math.max(1,Math.floor((b-a)/w));
  for(let px=0;px<w;px++){let lo=0,hi=0;const i0=a+px*step;for(let i=i0;i<Math.min(i0+step,b);i++){lo=Math.min(lo,data[i]);hi=Math.max(hi,data[i])}
    g.moveTo(px,h/2-hi*h*0.45);g.lineTo(px,h/2-lo*h*0.45)}
  g.stroke();
  g.setLineDash([4*d,4*d]);g.strokeStyle='#b5b6b1';g.beginPath();g.moveTo(ms2x(cur.item.beat_ms),0);g.lineTo(ms2x(cur.item.beat_ms),h);g.stroke();g.setLineDash([]);
  const mark=(ms,color,sel)=>{g.strokeStyle=color;g.lineWidth=(sel?3:2)*d;g.beginPath();g.moveTo(ms2x(ms),0);g.lineTo(ms2x(ms),h);g.stroke();g.lineWidth=1};
  if(cur.item.onset)mark(cur.c,getComputedStyle(document.body).getPropertyValue('--cons'),active==='c');
  mark(cur.v,getComputedStyle(document.body).getPropertyValue('--vow'),active==='v');
}
function msAt(ev){const r=$('wave').getBoundingClientRect();return view.start+(ev.clientX-r.left)/r.width*(view.end-view.start)}
$('wave').onmousedown=ev=>{if(!cur)return;const ms=msAt(ev);
  const which=!cur.item.onset||Math.abs(ms-cur.v)<Math.abs(ms-cur.c)?'v':'c';drag=which;active=which;move(ms)};
window.onmousemove=ev=>{if(drag)move(msAt(ev))};
window.onmouseup=()=>{drag=null};
function move(ms){
  if(active==='c')cur.c=Math.min(ms,cur.v-5);else{cur.v=Math.max(ms,cur.item.onset?cur.c+5:0);if(!cur.item.onset)cur.c=cur.v}
  draw();
}
window.onkeydown=ev=>{if(!cur)return;if(ev.key==='ArrowLeft'||ev.key==='ArrowRight'){ev.preventDefault();move((active==='c'?cur.c:cur.v)+(ev.key==='ArrowLeft'?-5:5))}};
function play(from,to){
  const s=ctx.createBufferSource();s.buffer=cur.buf;s.connect(ctx.destination);
  ctx.resume();s.start(0,Math.max(0,from)/1000,Math.max(0.05,(to-from)/1000));
}
$('play-cv').onclick=()=>cur&&play(cur.c-20,cur.item.end_ms);
$('play-all').onclick=()=>cur&&play(view.start,view.end);
$('save').onclick=async()=>{
  if(!cur)return;
  try{await api('/api/review/save',{key:cur.item.key,index:cur.item.index,consonant_ms:cur.c,vowel_ms:cur.v});
    done.add(pos);setStatus(t('saved'));if(pos<items.length-1){pos++;await load()}else renderList()}
  catch(e){setStatus(e.message,true)}
};
$('prev').onclick=()=>{if(pos>0){pos--;load()}};
$('next').onclick=()=>{if(pos<items.length-1){pos++;load()}};
$('zh').onclick=()=>{lang='zh';applyLang()};$('en').onclick=()=>{lang='en';applyLang()};
async function refresh(){
  setStatus(t('loading'));
  try{const d=await api('/api/review/items',{all:$('all').checked});items=d.items;pos=Math.min(pos,Math.max(items.length-1,0));
    done=new Set(items.map((x,i)=>x.flags.includes('manual')?i:-1).filter(i=>i>=0));
    $('summary').textContent=$('all').checked?T[lang].summaryAll(d.tokens):T[lang].summary(items.length,d.tokens);
    setStatus(items.length?'':t('none'));renderList();if(items.length)await load();}
  catch(e){setStatus(e.message,true)}
}
$('all').onchange=()=>{pos=0;refresh()};
applyLang();refresh();
</script>
</body>
</html>
"""
