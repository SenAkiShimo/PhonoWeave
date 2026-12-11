from __future__ import annotations

HTML = r"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>PhonoWeave — oto</title>
<style>
:root{--line:#c9cac6;--ink:#171816;--muted:#60635e;--sel:#1d4f91;--ok:#24653f;--danger:#8d2f2f;--bg:#f4f4f1;
--off:#5b5d58;--ovl:#1f8a4c;--pre:#d23b3b;--fix:#e6a3b8;--cut:#5b5d58}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--ink);font:14px/1.45 -apple-system,BlinkMacSystemFont,"Segoe UI","PingFang SC",sans-serif}
header{display:flex;gap:16px;align-items:center;padding:10px 16px;border-bottom:1px solid var(--line);background:#ecece8}
header a{color:var(--sel);text-decoration:none}
.spacer{flex:1}
main{padding:12px 16px;max-width:1400px;margin:0 auto}
.work{display:grid;grid-template-columns:260px 1fr;gap:14px}
.panel{background:#fff;border:1px solid var(--line);border-radius:6px;padding:12px}
.side{display:flex;flex-direction:column;gap:6px}
.list{background:#fff;border:1px solid var(--line);border-radius:6px;height:70vh;overflow:auto}
.item{display:flex;gap:8px;padding:4px 10px;border-bottom:1px solid #eee;cursor:pointer;font-family:ui-monospace,Menlo,monospace;font-size:13px}
.item.sel{background:#e3ebf6}
.item .txt{flex:1;white-space:pre}
.item .k{color:var(--muted);width:42px}
.item .ok{color:var(--ok)}
.item .ed{color:var(--sel)}
.row{display:flex;gap:10px;align-items:center;flex-wrap:wrap;margin:6px 0}
button,select,input[type=text]{font:inherit;padding:5px 10px;border:1px solid var(--line);border-radius:4px;background:#fff}
button{cursor:pointer}
button.primary{background:var(--sel);color:#fff;border-color:var(--sel)}
button.lang.active{background:var(--ink);color:#fff}
.alias{font-size:26px;font-weight:600;font-family:ui-monospace,Menlo,monospace;white-space:pre}
canvas{display:block;width:100%;border:1px solid var(--line);background:#fff;cursor:ew-resize}
#spec{height:230px;border-bottom:none;border-radius:4px 4px 0 0}
#wave{height:110px;border-radius:0 0 4px 4px;background:#fbfbf9}
.hint{color:var(--muted)}
.legend span{margin-right:12px}
.legend i{display:inline-block;width:12px;height:12px;border-radius:2px;vertical-align:-1px;margin-right:4px}
table.values{border-collapse:collapse;font-family:ui-monospace,Menlo,monospace;font-size:13px}
table.values td{padding:2px 10px 2px 0}
.keys{color:var(--muted);font-size:13px;margin-top:6px}
.keys b{display:inline-block;min-width:20px;text-align:center;border:1px solid var(--line);border-radius:3px;padding:0 4px;margin:0 2px;background:#fafaf8;color:var(--ink);font-weight:500}
details{background:#fff;border:1px solid var(--line);border-radius:6px;padding:8px 12px;margin-bottom:10px}
details table{border-collapse:collapse;font-size:13px}
details td{padding:2px 12px 2px 0;vertical-align:top}
details td:first-child{font-family:ui-monospace,Menlo,monospace;white-space:nowrap}
#missing{color:var(--danger)}
#status{color:var(--muted);margin-top:8px;min-height:20px}
#status.error{color:var(--danger)}
</style>
</head>
<body>
<header><strong>PHONOWEAVE</strong><a href="/supplement" id="back"></a><span id="title"></span><span class="spacer"></span>
<button class="lang" id="zh">中文</button><button class="lang" id="en">EN</button></header>
<main>
<div class="row"><span class="hint" id="summary"></span></div>
<details id="naming"><summary id="t-naming"></summary><div id="naming-body"></div></details>
<div class="work">
<div class="side">
<div class="row"><select id="kind"></select><label><input type="checkbox" id="unchecked"> <span id="t-unchecked"></span></label></div>
<input type="text" id="search">
<div class="list" id="list"></div>
</div>
<div class="panel">
<div class="row"><span class="alias" id="alias"></span><span class="hint" id="label"></span></div>
<div class="row legend" id="legend"></div>
<div class="row"><span class="spacer"></span><button id="zoom-in">＋</button><button id="zoom-out">－</button></div>
<div><canvas id="spec"></canvas><canvas id="wave"></canvas></div>
<div class="row">
<button id="play"></button><button id="play-pre"></button><button id="reset"></button>
<button class="primary" id="save"></button><button id="prev"></button><button id="next"></button>
<span class="spacer"></span><table class="values" id="values"></table>
</div>
<div class="keys" id="keys"></div>
</div>
</div>
<div id="status"></div>
</main>
<script>
const T={
zh:{title:'检查 oto',back:'返回录音',naming:'命名规则和完整性检查',unchecked:'只看没检查的',search:'搜索别名，例如 a b',
kinds:{all:'全部',cv:'CV',start:'句首 - CV',vc:'VC',end:'结尾 R'},
kindName:{cv:'CV',start:'句首',vc:'VC',end:'结尾'},
legend:['左边界（offset）','重叠（overlap）','先行发声（preutterance）','固定段（consonant）','右边界（cutoff）'],
fields:['左边界','固定段','右边界','先行发声','重叠'],
play:'播放整条',playPre:'从先行发声播放',reset:'撤销改动',save:'确认并下一个',prev:'上一个',next:'下一个',
summary:(n,c,e)=>`共 ${n} 条，已检查 ${c} 条，改过 ${e} 条`,
missingNone:'完整性：每个音节的 CV、每个韵尾接每个辅音的 VC、每个韵尾的 R 都在。',
missing:n=>`缺少 ${n} 个条目：`,
vowelHead:'韵尾类别（VC 和 R 的前半）',consHead:'辅音条目（VC 的后半）',
rules:'CV 写成音节本身，如 <code>ba</code>；句首写成 <code>- ba</code>；VC 写成「韵尾类别 空格 辅音条目」，如 <code>a b</code>；结尾写成 <code>a R</code>。',
keys:'在图上按住拖动：拖离按下位置最近的那条线　<b>←</b><b>→</b> 移动选中的线 5 毫秒（<b>Shift</b> 1 毫秒）　<b>空格</b> 播放整条　<b>P</b> 从先行发声播放　在图上<b>点右键</b>或按<b>回车</b> 确认并下一个　<b>Backspace</b> 上一个　<b>+</b>/<b>-</b> 缩放',
saved:'已保存。',allDone:'这一类都看完了。',none:'没有符合条件的条目。',loading:'正在读取…'},
en:{title:'Check oto',back:'Back to recording',naming:'Naming and completeness',unchecked:'Unchecked only',search:'Search aliases, e.g. a b',
kinds:{all:'All',cv:'CV',start:'Start - CV',vc:'VC',end:'End R'},
kindName:{cv:'CV',start:'start',vc:'VC',end:'end'},
legend:['Offset','Overlap','Preutterance','Fixed (consonant)','Cutoff'],
fields:['Offset','Fixed','Cutoff','Preutter','Overlap'],
play:'Play entry',playPre:'Play from preutterance',reset:'Undo changes',save:'Confirm and next',prev:'Previous',next:'Next',
summary:(n,c,e)=>`${n} entries, ${c} checked, ${e} edited`,
missingNone:'Complete: every CV, every final-to-consonant VC and every final R is present.',
missing:n=>`${n} entries are missing:`,
vowelHead:'Final classes (first half of VC and R)',consHead:'Consonant entries (second half of VC)',
rules:'CV is the syllable, e.g. <code>ba</code>; at the start <code>- ba</code>; VC is "final class, space, consonant entry", e.g. <code>a b</code>; ending <code>a R</code>.',
keys:'Press on the view and drag: moves the line closest to where you pressed　<b>←</b><b>→</b> move the selected line 5 ms (<b>Shift</b>: 1 ms)　<b>Space</b> play entry　<b>P</b> play from preutterance　<b>right-click</b> the view or <b>Enter</b>: confirm and next　<b>Backspace</b> previous　<b>+</b>/<b>-</b> zoom',
saved:'Saved.',allDone:'All entries in this view are done.',none:'No entries match.',loading:'Loading…'}};
const $=id=>document.getElementById(id);
const LINES=['offset','overlap','pre','fixed','end'];
let lang=localStorage.getItem('phonoweave.language')||'zh',data=null,items=[],pos=0,ctx=null,buffers={},cur=null,drag=false,active='pre',view=null,specCache=null,playing=null,saving=false;
const t=k=>T[lang][k];
function setStatus(s,err=false){$('status').textContent=s;$('status').classList.toggle('error',err)}
async function api(path,body){
  const r=await fetch(path,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body||{})});
  const d=await r.json();if(!r.ok)throw new Error(d.error||'error');return d;
}
function applyLang(){
  document.documentElement.lang=lang==='zh'?'zh-CN':'en';localStorage.setItem('phonoweave.language',lang);
  $('zh').classList.toggle('active',lang==='zh');$('en').classList.toggle('active',lang==='en');
  [['title','title'],['back','back'],['t-naming','naming'],['t-unchecked','unchecked'],['play','play'],['play-pre','playPre'],['reset','reset'],['save','save'],['prev','prev'],['next','next']].forEach(([id,k])=>$(id).textContent=t(k));
  $('search').placeholder=t('search');$('keys').innerHTML=t('keys');
  const k=$('kind').value||'all';$('kind').innerHTML=Object.entries(t('kinds')).map(([v,n])=>`<option value="${v}">${n}</option>`).join('');$('kind').value=k;
  const css=getComputedStyle(document.body);
  $('legend').innerHTML=['--off','--ovl','--pre','--fix','--cut'].map((v,i)=>`<span><i style="background:${css.getPropertyValue(v)}"></i>${t('legend')[i]}</span>`).join('');
  renderNaming();renderList();if(cur)show();
}
function renderNaming(){
  if(!data)return;
  const row=(k,v)=>`<tr><td>${k}</td><td>${v.join('、')}</td></tr>`;
  $('naming-body').innerHTML=`<p>${t('rules')}</p>`+
    (data.missing.length?`<p id="missing">${T[lang].missing(data.missing.length)} ${data.missing.join('，')}</p>`:`<p>${t('missingNone')}</p>`)+
    `<p><b>${t('vowelHead')}</b></p><table>${Object.entries(data.vowels).map(([k,v])=>row(k,v)).join('')}</table>`+
    `<p><b>${t('consHead')}</b></p><table>${Object.entries(data.consonants).map(([k,v])=>row(k,v)).join('')}</table>`;
}
function filtered(){
  const kind=$('kind').value,q=$('search').value.trim(),only=$('unchecked').checked;
  return data.items.filter(x=>(kind==='all'||x.kind===kind)&&(!q||x.alias.includes(q))&&(!only||!x.checked));
}
function renderList(){
  if(!data)return;
  $('summary').textContent=T[lang].summary(data.items.length,data.items.filter(x=>x.checked).length,data.items.filter(x=>x.edited).length);
  $('list').innerHTML=items.map((x,i)=>`<div class="item ${i===pos?'sel':''}" data-i="${i}"><span class="k">${t('kindName')[x.kind]}</span><span class="txt">${x.alias}</span><span class="ed">${x.edited?'✎':''}</span><span class="ok">${x.checked?'✓':''}</span></div>`).join('');
  document.querySelectorAll('.item').forEach(el=>el.onclick=()=>{pos=Number(el.dataset.i);load()});
  const sel=document.querySelector('.item.sel');if(sel)sel.scrollIntoView({block:'nearest'});
}
function refilter(){const key=cur&&cur.item.key;items=filtered();pos=Math.max(0,items.findIndex(x=>x.key===key));renderList();if(items.length)load();else setStatus(t('none'))}
async function buffer(item){
  const key=item.layer+'/'+item.wav;if(buffers[key])return buffers[key];
  const r=await fetch(`/api/review/wav?layer=${encodeURIComponent(item.layer)}&wav=${encodeURIComponent(item.wav)}`);
  if(!r.ok)throw new Error('wav');
  ctx=ctx||new (window.AudioContext||window.webkitAudioContext)();
  buffers[key]=await ctx.decodeAudioData(await r.arrayBuffer());return buffers[key];
}
function positions(x,buf){
  const end=x.cutoff<0?x.offset-x.cutoff:buf.duration*1000-x.cutoff;
  return {offset:x.offset,overlap:x.offset+x.overlap,pre:x.offset+x.preutter,fixed:x.offset+x.consonant,end};
}
async function load(){
  if(!items.length)return;
  const item=items[pos];
  try{const buf=await buffer(item);cur={item,buf,p:positions(item,buf)}}
  catch(e){setStatus(e.message,true);return}
  specCache=null;initialView();renderList();show();setStatus('');
}
let viewWidth=Number(localStorage.getItem('phonoweave.oto.width'))||0;
function initialView(){
  const total=cur.buf.duration*1000,p=cur.p;
  const w=viewWidth>0?Math.min(viewWidth,total):Math.min(total,(p.end-p.offset)+300);
  const mid=(p.offset+p.end)/2,start=Math.max(0,Math.min(mid-w/2,total-w));
  view={start,end:start+w};
}
function zoomBy(f){
  const mid=cur.p[active],total=cur.buf.duration*1000,w=Math.min(Math.max((view.end-view.start)/f,40),total);
  const start=Math.max(0,Math.min(mid-w/2,total-w));view={start,end:start+w};viewWidth=w;
  localStorage.setItem('phonoweave.oto.width',String(Math.round(w)));specCache=null;draw();
}
function keepVisible(ms){
  const width=view.end-view.start,margin=width*0.06,total=cur.buf.duration*1000;let shift=0;
  if(ms>view.end-margin)shift=ms-(view.end-margin);else if(ms<view.start+margin)shift=ms-(view.start+margin);
  if(!shift)return;const start=Math.max(0,Math.min(view.start+shift,total-width));view={start,end:start+width};
}
function values(){
  const p=cur.p;return {offset:p.offset,consonant:p.fixed-p.offset,cutoff:-(p.end-p.offset),preutter:p.pre-p.offset,overlap:p.overlap-p.offset};
}
function show(){
  const x=cur.item;
  $('alias').textContent=x.alias;
  $('label').textContent=`${pos+1} / ${items.length} · ${x.layer} · ${x.wav}`;
  const v=values();
  $('values').innerHTML='<tr>'+['offset','consonant','cutoff','preutter','overlap'].map((k,i)=>`<td>${t('fields')[i]} ${v[k].toFixed(1)}</td>`).join('')+'</tr>';
  draw();
}
function fft(re,im){
  const n=re.length;
  for(let i=1,j=0;i<n;i++){let bit=n>>1;for(;j&bit;bit>>=1)j^=bit;j^=bit;if(i<j){[re[i],re[j]]=[re[j],re[i]];[im[i],im[j]]=[im[j],im[i]]}}
  for(let len=2;len<=n;len<<=1){const ang=-2*Math.PI/len,wr=Math.cos(ang),wi=Math.sin(ang);
    for(let i=0;i<n;i+=len){let cr=1,ci=0;for(let k=0;k<len/2;k++){
      const ar=re[i+k],ai=im[i+k],br=re[i+k+len/2]*cr-im[i+k+len/2]*ci,bi=re[i+k+len/2]*ci+im[i+k+len/2]*cr;
      re[i+k]=ar+br;im[i+k]=ai+bi;re[i+k+len/2]=ar-br;im[i+k+len/2]=ai-bi;const nr=cr*wr-ci*wi;ci=cr*wi+ci*wr;cr=nr}}}
}
function spectrogram(w,h){
  const key=`${view.start}|${view.end}|${w}|${h}`;if(specCache&&specCache.key===key)return specCache.img;
  const buf=cur.buf,d=buf.getChannelData(0),sr=buf.sampleRate,n=512,bins=Math.floor(8000/(sr/n)),img=new ImageData(w,h),cols=[];let peak=-1e9;
  const win=new Float32Array(n).map((_,i)=>0.5-0.5*Math.cos(2*Math.PI*i/(n-1)));
  for(let px=0;px<w;px++){
    const c=Math.floor((view.start+(px+0.5)/w*(view.end-view.start))*sr/1000),re=new Float32Array(n),im=new Float32Array(n);
    for(let i=0;i<n;i++){const j=c-n/2+i;re[i]=(j>=0&&j<d.length?d[j]:0)*win[i]}
    fft(re,im);const col=new Float32Array(bins);
    for(let k=0;k<bins;k++){col[k]=10*Math.log10(re[k]*re[k]+im[k]*im[k]+1e-12);if(col[k]>peak)peak=col[k]}
    cols.push(col);
  }
  for(let px=0;px<w;px++)for(let y=0;y<h;y++){
    const k=Math.floor((1-y/h)*(bins-1)),v=Math.max(0,Math.min(1,(cols[px][k]-peak+70)/70)),g=Math.round(255*(1-v)),o=(y*w+px)*4;
    img.data[o]=g;img.data[o+1]=g;img.data[o+2]=g;img.data[o+3]=255;
  }
  specCache={key,img};return img;
}
function draw(){
  const dpr=window.devicePixelRatio||1,spec=$('spec'),wave=$('wave'),p=cur.p;
  const sw=Math.floor(spec.clientWidth),sh=Math.floor(spec.clientHeight);
  spec.width=sw;spec.height=sh;const gs=spec.getContext('2d');gs.putImageData(spectrogram(sw,sh),0,0);
  wave.width=wave.clientWidth*dpr;wave.height=wave.clientHeight*dpr;
  const g=wave.getContext('2d'),buf=cur.buf,d=buf.getChannelData(0),sr=buf.sampleRate,w=wave.width,h=wave.height;
  g.strokeStyle='#8a8c86';g.beginPath();
  const a=Math.floor(view.start*sr/1000),b=Math.floor(view.end*sr/1000),step=Math.max(1,Math.floor((b-a)/w));
  let peak=1e-6;for(let i=a;i<b;i++)peak=Math.max(peak,Math.abs(d[i]||0));
  for(let px=0;px<w;px++){let lo=0,hi=0;const i0=a+Math.floor(px*(b-a)/w);for(let i=i0;i<Math.min(i0+step,b);i++){lo=Math.min(lo,d[i]);hi=Math.max(hi,d[i])}
    g.moveTo(px,h/2-hi/peak*h*0.45);g.lineTo(px,h/2-lo/peak*h*0.45)}
  g.stroke();
  const css=getComputedStyle(document.body),col=v=>css.getPropertyValue(v).trim();
  const colors={offset:col('--off'),overlap:col('--ovl'),pre:col('--pre'),fixed:col('--fix'),end:col('--cut')};
  for(const [canvas,c2,s] of [[spec,gs,1],[wave,g,dpr]]){
    const W=canvas.width,H=canvas.height,x=ms=>(ms-view.start)/(view.end-view.start)*W;
    c2.fillStyle='rgba(60,60,60,0.28)';c2.fillRect(0,0,Math.max(0,x(p.offset)),H);c2.fillRect(x(p.end),0,W-x(p.end),H);
    c2.fillStyle='rgba(230,120,160,0.22)';c2.fillRect(x(p.offset),0,x(p.fixed)-x(p.offset),H);
    for(const k of LINES){c2.strokeStyle=colors[k];c2.lineWidth=(k===active?3:1.5)*s;c2.beginPath();c2.moveTo(x(p[k]),0);c2.lineTo(x(p[k]),H);c2.stroke()}
  }
}
function msAt(ev,canvas){const r=canvas.getBoundingClientRect();return view.start+(ev.clientX-r.left)/r.width*(view.end-view.start)}
for(const id of ['spec','wave']){
  $(id).oncontextmenu=ev=>{ev.preventDefault();confirm_()};
  $(id).onmousedown=ev=>{
    if(!cur||ev.button!==0)return;
    const ms=msAt(ev,$(id));
    active=LINES.reduce((best,k)=>Math.abs(cur.p[k]-ms)<Math.abs(cur.p[best]-ms)?k:best,LINES[0]);
    drag=id;move(ms);
  };
}
window.onmousemove=ev=>{if(drag)move(msAt(ev,$(drag)))};
window.onmouseup=()=>{drag=false};
function move(ms){
  const p=cur.p;ms=Math.max(0,Math.min(ms,cur.buf.duration*1000));
  if(active==='offset')ms=Math.min(ms,p.overlap,p.pre,p.fixed);
  else if(active==='end')ms=Math.max(ms,p.fixed,p.pre)+0;
  else ms=Math.max(ms,p.offset);
  p[active]=ms;keepVisible(ms);show();
}
function play(from,to){
  if(!cur)return;if(playing){try{playing.stop()}catch(e){}}
  const s=ctx.createBufferSource();s.buffer=cur.buf;s.connect(ctx.destination);
  ctx.resume();s.start(0,Math.max(0,from)/1000,Math.max(0.05,(to-from)/1000));playing=s;
}
const playAll=()=>cur&&play(cur.p.offset,cur.p.end),playPre=()=>cur&&play(cur.p.pre,cur.p.end);
async function confirm_(){
  if(!cur||saving)return;saving=true;
  try{const d=await api('/api/oto/save',{layer:cur.item.layer,alias:cur.item.alias,...values()});
    Object.assign(cur.item,d);setStatus(t('saved'));
    if(pos<items.length-1){pos++;await load()}else{renderList();setStatus(t('allDone'))}}
  catch(e){setStatus(e.message,true)}
  finally{saving=false}
}
window.onkeydown=ev=>{
  if(!cur||ev.target.tagName==='INPUT'||ev.target.tagName==='SELECT')return;
  const step=ev.shiftKey?1:5;
  if(ev.key==='ArrowLeft'||ev.key==='ArrowRight'){ev.preventDefault();move(cur.p[active]+(ev.key==='ArrowLeft'?-step:step))}
  else if(ev.key===' '){ev.preventDefault();playAll()}
  else if(ev.key==='p'||ev.key==='P')playPre();
  else if(ev.key==='Enter'){ev.preventDefault();confirm_()}
  else if(ev.key==='Backspace'){ev.preventDefault();if(pos>0){pos--;load()}}
  else if(ev.key==='+'||ev.key==='=')zoomBy(1.6);
  else if(ev.key==='-')zoomBy(1/1.6);
};
$('zoom-in').onclick=()=>zoomBy(1.6);$('zoom-out').onclick=()=>zoomBy(1/1.6);
$('play').onclick=playAll;$('play-pre').onclick=playPre;$('save').onclick=confirm_;
$('reset').onclick=()=>{if(cur){cur.p=positions(cur.item,cur.buf);show()}};
$('prev').onclick=()=>{if(pos>0){pos--;load()}};
$('next').onclick=()=>{if(pos<items.length-1){pos++;load()}};
$('kind').onchange=refilter;$('unchecked').onchange=refilter;$('search').oninput=refilter;
window.onresize=()=>{if(cur){specCache=null;draw()}};
$('zh').onclick=()=>{lang='zh';applyLang()};$('en').onclick=()=>{lang='en';applyLang()};
async function init(){
  setStatus(t('loading'));
  try{data=await api('/api/oto/items');applyLang();refilter()}
  catch(e){setStatus(e.message,true)}
}
applyLang();init();
</script>
</body>
</html>
"""
