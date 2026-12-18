from __future__ import annotations

HTML = r"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>PhonoWeave — Supplement recording</title>
<style>
:root{--line:#c9cac6;--ink:#171816;--muted:#60635e;--sel:#1d4f91;--ok:#24653f;--danger:#8d2f2f;--bg:#f4f4f1}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--ink);font:14px/1.45 -apple-system,BlinkMacSystemFont,"Segoe UI","PingFang SC",sans-serif}
header{display:flex;gap:16px;align-items:center;padding:10px 16px;border-bottom:1px solid var(--line);background:#ecece8}
header a{color:var(--sel);text-decoration:none}
header .spacer{flex:1}
header button.lang{border:1px solid var(--line);background:#fff;padding:2px 8px;cursor:pointer}
header button.lang.active{background:var(--sel);color:#fff}
main{max-width:1000px;margin:0 auto;padding:16px}
h2{font-size:15px;margin:0 0 8px}
.panel{background:#fff;border:1px solid var(--line);padding:14px;margin-bottom:14px}
.row{display:flex;gap:10px;align-items:center;flex-wrap:wrap;margin:8px 0}
textarea,input[type=text],input[type=number],select{font:inherit;padding:5px 7px;border:1px solid var(--line);background:#fff}
textarea{width:100%;height:150px;font-family:ui-monospace,Menlo,monospace}
button{font:inherit;padding:6px 12px;border:1px solid #8a8c88;background:#fff;cursor:pointer}
button.primary{background:var(--sel);border-color:var(--sel);color:#fff}
button:disabled{opacity:.45;cursor:default}
.hint{color:var(--muted);font-size:13px}
.work{display:grid;grid-template-columns:260px 1fr;gap:14px}
.list{max-height:520px;overflow:auto;border:1px solid var(--line);background:#fff}
.item{padding:6px 10px;border-bottom:1px solid #eee;cursor:pointer;display:flex;gap:8px;font-family:ui-monospace,Menlo,monospace;font-size:12px}
.item.sel{background:#e3ecf8}
.item .no{color:var(--muted);width:22px}
.item .txt{flex:1;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.item .ok{color:var(--ok)}
.tokens{display:flex;flex-wrap:wrap;gap:8px;margin:10px 0;min-height:56px}
.token{font-size:26px;padding:4px 12px;border:2px solid var(--line);border-radius:6px;background:#fafaf8}
.token.hot{border-color:var(--sel);background:#e3ecf8}
canvas{width:100%;height:70px;background:#fff;border:1px solid var(--line);display:block;margin:6px 0}
.meter{height:10px;background:#e4e4e0;margin:6px 0}
.meter div{height:100%;width:0;background:var(--ok)}
.meter div.hot{background:var(--danger)}
#status{color:var(--muted);margin-top:8px;min-height:20px}
#status.error{color:var(--danger)}
</style>
</head>
<body>
<header><strong>PHONOWEAVE</strong><a href="/">Workbench</a><span id="title"></span><span class="spacer"></span>
<button class="lang" id="zh">中文</button><button class="lang" id="en">EN</button></header>
<main>
<div id="setup">
<section class="panel">
<h2 id="t-personal"></h2>
<div class="hint" id="t-personal-hint"></div>
<div class="row"><label><span id="t-pitch"></span> <input type="text" id="probe-pitch" value="C4" size="6"></label>
<label><span id="t-bpm2"></span> <input type="number" id="probe-bpm" min="30" max="240" value="100" style="width:80px"></label>
<button class="primary" id="probe"></button></div>
<div class="row"><span class="hint" id="t-or"></span>
<input type="text" id="open-path" size="40" placeholder="/Users/.../session_20260101_120000">
<button id="open"></button></div>
</section>
<section class="panel"><div class="row"><label><span id="t-import"></span> <input type="file" id="import" accept=".zip,application/zip"></label></div></section>
<section class="panel" id="recent-panel" hidden>
<h2 id="t-recent"></h2>
<div class="hint" id="recent-root"></div>
<div id="recent"></div>
</section>
<details class="panel"><summary id="t-manual"></summary>
<h2 id="t-setup"></h2>
<div class="hint" id="t-lines-hint"></div>
<textarea id="lines" spellcheck="false"></textarea>
<div class="row"><label><span id="t-layers"></span> <input type="text" id="layers" size="22"></label>
<label><span id="t-bpm"></span> <input type="number" id="bpm" min="30" max="240" value="90" style="width:80px"></label></div>
<div class="row"><button id="create"></button></div>
</details>
</div>
<section id="session" hidden>
<div class="panel"><div class="row"><span id="session-dir" class="hint"></span></div>
<div class="row"><label><span id="t-layer"></span> <select id="layer"></select></label>
<button id="mic"></button><button id="tone"></button><span class="hint" id="t-phones"></span></div>
<div class="row"><label><input type="checkbox" id="metro"> <span id="t-metro"></span></label>
<label><input type="checkbox" id="reftone" checked> <span id="t-reftone"></span></label>
<span class="hint" id="t-metro-hint"></span></div>
<div class="row"><button id="review"></button><button id="adapt"></button><button id="oto"></button><span class="hint" id="round-info"></span></div>
<div class="row"><label><input type="checkbox" id="opt-er"> <span id="t-opt-er"></span></label><label><input type="checkbox" id="opt-zero"> <span id="t-opt-zero"></span></label><label><input type="checkbox" id="opt-glide"> <span id="t-opt-glide"></span></label></div>
<div class="hint" id="t-opt-hint"></div>
<pre class="hint" id="adapt-out" style="white-space:pre-wrap;margin:4px 0"></pre>
<div class="row"><button id="phone"></button><span class="hint" id="phone-hint"></span></div>
<div class="row"><button id="send-takes"></button><button id="send-lines"></button><label><span id="t-import-lines"></span> <input type="file" id="import-lines" accept=".json,application/json"></label></div>
<div class="row" id="phone-box" hidden><input id="phone-url" readonly style="flex:1;min-width:240px"><button id="phone-copy"></button></div></div>
<div class="work">
<div><div class="list" id="list"></div><div class="hint" id="count"></div></div>
<div class="panel">
<div class="hint" id="line-label"></div>
<div class="tokens" id="tokens"></div>
<div class="meter"><div id="level"></div></div>
<div class="row"><button class="primary" id="record"></button><button id="play"></button><button id="prev"></button><button id="next"></button></div>
<canvas id="take"></canvas>
<audio id="audio" hidden></audio>
<div class="hint" id="take-meta"></div>
</div>
</div>
</section>
<div id="status"></div>
</main>
<script>
const T={
zh:{title:'录音',setup:'新建录音会话',linesHint:'每行是一串用下划线连接的音节，按顺序在节拍上唱出来。',layers:'音高层（空格分隔）',bpm:'速度 BPM',reftone:'录前播放参考音',create:'新建会话',or:'或继续上次的会话：',open:'打开',layer:'音高层',mic:'启用麦克风',tone:'参考音',phones:'请戴耳机，避免节拍声被录进去。',record:'录制',play:'回放',prev:'上一行',next:'下一行',counts:'已录',micReady:'麦克风已启用。',micFail:'无法使用麦克风：',saved:'已保存：',noLines:'请先填入要录的行。',metro:'节拍声',recent:'以前的会话',recentRoot:p=>`保存在：${p}`,openBtn:'打开',progress:(d,n,r,f)=>`已录 ${d}/${n} · 第 ${r} 轮${f?' · 已完成':''}`,needsReview:n=>`还有 ${n} 个切点没检查。切点不准会让分析出错，建议先检查。`,goReview:'去检查切点',force:'仍然分析',metroHint:'关掉后不发声，屏幕上的字仍按节奏高亮；这样录的行，检查切点时会列出全部音节让你手动标。',probe:'开始',personal:'录制我的录音表（中文）',personalHint:'先给你一份第一轮录音表。录完后程序会分析，只对还分不清的地方再加几行，最多 2 轮；之后给你一份补录表，只录还缺的部分，录完直接生成声库。戴耳机，跟着节拍器一拍念一个字，保持在同一个音高上。',pitch:'音高',manual:'高级：手动输入补录行（给已有声库补录用）',review:'检查切点',adapt:'分析这一轮',adapting:'正在分析，可能需要几分钟…',incomplete:n=>`还有 ${n} 条没有录。`,nextRound:(r,n)=>`第 ${r} 轮已分析，新增 ${n} 行，已加到列表末尾，录完后先检查切点再分析。`,finished:p=>`完成。你的录音表：${p}`,undecided:'仍未确定，下一轮再测：',settledSame:'测不出明显差别，按同一个处理：',oto:'检查 oto',importLabel:'导入录音（手机或电脑发来的 zip）：',sendTakes:'打包录音发给组织者',packing:'正在打包…',sendLines:'导出录音表给录音者',importLines:'导入组织者发来的录音表（json）：',takesReady:p=>`已打包：${p}\n把这个 zip 发给组织者。`,linesReady:n=>`已下载录音表（${n}），发给录音者。`,linesImported:n=>`录音表已更新，现在一共 ${n} 行，新加的行在列表末尾。`,phone:'生成手机录音链接',copy:'复制链接',phoneReady:(n,l)=>`这个链接里有 ${n} 行还没录的（音高 ${l}）。发给录音的人，用手机浏览器打开；录完她会发回一个 zip，在开始页点「导入手机录音」。`,phoneNone:'这个音高的行都录完了。',imported:n=>`已导入 ${n} 行。`,copied:'已复制。',optEr:'补录表里不要 er（儿）',optGlide:'把 y、w 当作元音（只标元音起点，不单独录 y、w 的辅音段）',optZero:'补录表里不录零声母前的过渡（a、o、e 开头的音节前的 VC）',optHint:'默认都不勾：y、w 按辅音处理，有自己的辅音段和 VC，er 和零声母前的过渡也都录。前两项只影响生成补录表那一次；第三项还会改变切点的标法。',finalRound:n=>`测试结束。已经录过的部分全部留用，只需再补录 ${n} 行，已加到列表末尾。录完、检查切点后再点「分析这一轮」，就会生成声库。`,bank:(f,g,u)=>`声库草稿已生成：${f}\n拆音说明：${g}\n请点「检查 oto」把每一条看一遍再用。${u?`\n有 ${u} 个条目用到了没检查过的可疑切点。`:''}`,settledApart:'测量值偏向不同，分开处理：',round:r=>`第 ${r} 轮`},
en:{title:'Recording',setup:'New recording session',linesHint:'Each line is a string of syllables joined by underscores, sung in order on the beat.',layers:'Pitch layers (space separated)',bpm:'Tempo (BPM)',reftone:'Play a reference tone before recording',create:'New session',or:'or continue a session:',open:'Open',layer:'Pitch layer',mic:'Enable microphone',tone:'Reference tone',phones:'Use headphones so the click is not recorded.',record:'Record',play:'Play',prev:'Previous',next:'Next',counts:'Recorded',micReady:'Microphone enabled.',micFail:'Could not use the microphone: ',saved:'Saved: ',noLines:'Enter the lines to record first.',metro:'Metronome sound',recent:'Previous sessions',recentRoot:p=>`Saved in: ${p}`,openBtn:'Open',progress:(d,n,r,f)=>`${d}/${n} recorded · round ${r}${f?' · finished':''}`,needsReview:n=>`${n} boundaries are not checked yet. Wrong boundaries spoil the analysis; check them first.`,goReview:'Check boundaries',force:'Analyze anyway',metroHint:'When off, nothing is played and the syllables still light up on the beat; every syllable of such takes is listed for manual marking.',probe:'Start',personal:'Record my recording list (Mandarin)',personalHint:'You get a round 1 list first. After you record it, the analysis adds a few lines only for what it cannot tell apart yet, at most 2 rounds; then you get a short list of what is still missing, and after recording it the voicebank is built. Use headphones and chant one syllable per beat on one pitch.',pitch:'Pitch',manual:'Advanced: enter supplement lines by hand (for an existing voicebank)',review:'Check boundaries',adapt:'Analyze this round',adapting:'Analyzing, this can take a few minutes…',incomplete:n=>`${n} takes are not recorded yet.`,nextRound:(r,n)=>`Round ${r} analyzed: ${n} lines were added at the end of the list. Record them, check boundaries, then analyze again.`,finished:p=>`Done. Your recording list: ${p}`,undecided:'Still undecided, tested again next round:',settledSame:'No clear difference measured, treated as one:',oto:'Check oto',importLabel:'Import recordings (zip from a phone or computer):',sendTakes:'Package recordings for the organizer',packing:'Packaging…',sendLines:'Export the list for the singer',importLines:'Import the list from the organizer (json):',takesReady:p=>`Packaged: ${p}\nSend this zip to the organizer.`,linesReady:n=>`Downloaded the list (${n}); send it to the singer.`,linesImported:n=>`List updated: ${n} lines now, the new ones at the end.`,phone:'Make phone recording link',copy:'Copy link',phoneReady:(n,l)=>`The link holds ${n} unrecorded lines (pitch ${l}). Send it to the singer to open in a phone browser; they send back a zip, which you import on the start page.`,phoneNone:'Every line at this pitch is recorded.',imported:n=>`Imported ${n} lines.`,copied:'Copied.',optEr:'Leave er out of the remaining list',optGlide:'Treat y and w as part of the vowel (no separate y/w consonant part)',optZero:'Skip connections into syllables without an initial (a, o, e)',optHint:'All off by default: y and w are initials with their own consonant part and VC, and er and the connections into a/o/e syllables are recorded. The first two only affect the remaining list; the third also changes how boundaries are marked.',finalRound:n=>`Testing is done. Everything recorded so far is kept; only ${n} more lines are needed and were added at the end of the list. Record them, check boundaries, then analyze again to build the voicebank.`,bank:(f,g,u)=>`Voicebank draft written: ${f}\nGuide: ${g}\nUse Check oto to go through every entry before using it.${u?`\n${u} entries use flagged boundaries that were not checked.`:''}`,settledApart:'Measurements lean towards different, kept apart:',round:r=>`Round ${r}`}};
const $=id=>document.getElementById(id);
let lang=localStorage.getItem('phonoweave.language')||'zh',S=null,layer='',index=0,stream=null,ctx=null,src=null,proc=null,analyser=null,chunks=[],capStart=null,busy=false,ever=null;
const t=k=>T[lang][k];
function setStatus(s,err=false){$('status').textContent=s;$('status').classList.toggle('error',err)}
function applyLang(){
  document.documentElement.lang=lang==='zh'?'zh-CN':'en';localStorage.setItem('phonoweave.language',lang);
  $('zh').classList.toggle('active',lang==='zh');$('en').classList.toggle('active',lang==='en');
  [['title','title'],['t-setup','setup'],['t-lines-hint','linesHint'],['t-layers','layers'],['t-bpm','bpm'],['t-reftone','reftone'],['create','create'],['t-or','or'],['open','open'],['t-layer','layer'],['mic','mic'],['tone','tone'],['t-phones','phones'],['record','record'],['play','play'],['prev','prev'],['next','next'],['probe','probe'],['t-personal','personal'],['t-personal-hint','personalHint'],['t-pitch','pitch'],['t-bpm2','bpm'],['t-manual','manual'],['review','review'],['oto','oto'],['send-takes','sendTakes'],['send-lines','sendLines'],['t-import-lines','importLines'],['t-import','importLabel'],['phone','phone'],['phone-copy','copy'],['adapt','adapt'],['t-metro','metro'],['t-metro-hint','metroHint'],['t-recent','recent'],['t-opt-er','optEr'],['t-opt-zero','optZero'],['t-opt-hint','optHint'],['t-opt-glide','optGlide']].forEach(([id,k])=>$(id).textContent=t(k));
  if(S)render();
}
async function api(path,body){
  const r=await fetch(path,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)});
  const d=await r.json();if(!r.ok)throw new Error(d.error||'error');return d;
}
async function loadDefaults(){
  try{const d=await (await fetch('/api/supplement/defaults')).json();
    $('lines').value=d.lines||'';$('layers').value=(d.layers||['G3','D4','G4','D5']).join(' ');if(d.bpm)$('bpm').value=d.bpm}catch(e){}
}
function enter(d){
  S=d;layer=S.layers[0];index=0;if(typeof showOptions==='function')showOptions();
  $('setup').hidden=true;$('session').hidden=false;
  $('session-dir').textContent=S.directory;
  $('layer').innerHTML=S.layers.map(l=>`<option>${l}</option>`).join('');
  render();showTake();
}
function isDone(l,i){return S.completed[l].includes(i)}
const shown=x=>x.replace(/v/g,'ü');
$('metro').checked=localStorage.getItem('phonoweave.metronome')!=='off';
$('metro').onchange=()=>localStorage.setItem('phonoweave.metronome',$('metro').checked?'on':'off');
function roundInfo(){const r=S.rounds||[];$('round-info').textContent=r.length?T[lang].round(r.length):''}
$('probe').onclick=async()=>{
  try{const d=await api('/api/probe/session',{layers:$('probe-pitch').value,bpm:Number($('probe-bpm').value)});enter(d);roundInfo()}
  catch(e){setStatus(e.message,true)}
};
$('review').onclick=()=>{location.href='/review'};
$('oto').onclick=()=>{location.href='/oto'};
$('send-takes').onclick=async()=>{
  try{setStatus(t('packing'));const d=await api('/api/exchange/takes',{});setStatus(T[lang].takesReady(d.path))}
  catch(e){setStatus(e.message,true)}};
$('send-lines').onclick=async()=>{
  try{const d=await api('/api/exchange/lines',{});const name=`${d.session}_list.json`;
    const a=document.createElement('a');a.href=URL.createObjectURL(new Blob([JSON.stringify(d)],{type:'application/json'}));
    a.download=name;document.body.appendChild(a);a.click();a.remove();setStatus(T[lang].linesReady(name))}
  catch(e){setStatus(e.message,true)}};
$('import-lines').onchange=async()=>{
  const f=$('import-lines').files[0];if(!f)return;
  try{const d=await api('/api/exchange/import-lines',JSON.parse(await f.text()));enter(d);roundInfo();setStatus(T[lang].linesImported(d.lines.length))}
  catch(e){setStatus(e.message,true)}
  $('import-lines').value=''};
$('phone').onclick=async()=>{
  try{const d=await api('/api/phone/task',{layer});
    if(!d.lines){$('phone-box').hidden=true;$('phone-hint').textContent=t('phoneNone');return}
    $('phone-url').value=d.url;$('phone-box').hidden=false;$('phone-hint').textContent=T[lang].phoneReady(d.lines,d.layer)}
  catch(e){setStatus(e.message,true)}};
$('phone-copy').onclick=async()=>{$('phone-url').select();try{await navigator.clipboard.writeText($('phone-url').value)}catch(e){document.execCommand('copy')}setStatus(t('copied'))};
$('import').onchange=async()=>{
  const f=$('import').files[0];if(!f)return;
  try{const r=await fetch('/api/phone/import',{method:'POST',headers:{'Content-Type':'application/zip'},body:f});
    const d=await r.json();if(!r.ok)throw new Error(d.error||'import failed');
    enter(d);roundInfo();setStatus(T[lang].imported(d.imported))}
  catch(e){setStatus(e.message,true)}
  $('import').value=''};
async function loadRecent(){
  try{const d=await (await fetch('/api/supplement/sessions')).json();
    if(!d.sessions||!d.sessions.length)return;
    $('recent-panel').hidden=false;$('recent-root').textContent=T[lang].recentRoot(d.root);
    $('recent').innerHTML=d.sessions.map((x,i)=>`<div class="row"><button data-dir="${i}">${t('openBtn')}</button><span>${x.name}</span><span class="hint">${x.layers.join(' ')} · ${T[lang].progress(x.recorded,x.total,x.rounds,x.finished)}</span></div>`).join('');
    document.querySelectorAll('#recent button').forEach(b=>b.onclick=async()=>{
      try{const s=await api('/api/supplement/open',{path:d.sessions[Number(b.dataset.dir)].directory});enter(s);roundInfo()}catch(e){setStatus(e.message,true)}});
  }catch(e){}
}
loadRecent();
$('adapt').onclick=()=>runAdapt(false);
async function runAdapt(force){
  if(busy)return;busy=true;render();$('adapt-out').textContent=t('adapting');
  try{
    const d=await api('/api/adapt',{force});
    if(d.status==='incomplete'){$('adapt-out').textContent=T[lang].incomplete(d.missing)}
    else if(d.status==='needs_review'){
      $('adapt-out').innerHTML=`${T[lang].needsReview(d.flagged)} <button id="go-review">${t('goReview')}</button> <button id="force">${t('force')}</button>`;
      $('go-review').onclick=()=>{location.href='/review'};$('force').onclick=()=>{busy=false;runAdapt(true)};
    }
    else{
      const und=d.undecided&&d.undecided.length?'\n'+t('undecided')+'\n  '+d.undecided.join('\n  '):'';
      const list=(k,a)=>a&&a.length?'\n'+t(k)+'\n  '+a.join('\n  '):'';
      const settled=list('settledSame',d.merged)+list('settledApart',d.separate);
      if(d.status==='next_round'||d.status==='final_round'){const first=S.lines.length;enter(d.session);index=Math.min(first,S.lines.length-1);render();
        $('adapt-out').textContent=(d.status==='final_round'?T[lang].finalRound(d.new_lines):T[lang].nextRound(d.round,d.new_lines)+und)+settled}
      else if(d.status==='bank')$('adapt-out').textContent=T[lang].bank(d.folder,d.guide,d.unchecked)+settled;
      else $('adapt-out').textContent=T[lang].finished(d.reclist)+settled;
    }
  }catch(e){$('adapt-out').textContent='';setStatus(e.message,true)}
  busy=false;render();roundInfo();
}
function render(){
  $('list').innerHTML=S.lines.map((line,i)=>`<div class="item ${i===index?'sel':''}" data-i="${i}"><span class="no">${i+1}</span><span class="txt">${shown(line.join('_'))}</span><span class="ok">${isDone(layer,i)?'✓':''}</span></div>`).join('');
  document.querySelectorAll('.item').forEach(x=>x.onclick=()=>{if(!busy){index=Number(x.dataset.i);render();showTake()}});
  $('count').textContent=`${t('counts')} ${S.completed[layer].length}/${S.lines.length}`;
  $('line-label').textContent=`${index+1} / ${S.lines.length} · ${layer} · ${S.bpm} BPM`;
  $('tokens').innerHTML=S.lines[index].map((x,i)=>`<span class="token" id="tok${i}">${shown(x)}</span>`).join('');
  $('record').disabled=!stream||busy;$('play').disabled=!isDone(layer,index)||busy;
  $('prev').disabled=busy||index<=0;$('next').disabled=busy||index>=S.lines.length-1;
}
async function enableMic(){
  try{
    stream=await navigator.mediaDevices.getUserMedia({audio:{channelCount:1,echoCancellation:false,noiseSuppression:false,autoGainControl:false}});
    ctx=new (window.AudioContext||window.webkitAudioContext)();
    src=ctx.createMediaStreamSource(stream);analyser=ctx.createAnalyser();analyser.fftSize=1024;src.connect(analyser);
    meter();setStatus(t('micReady'));render();
  }catch(e){setStatus(t('micFail')+e.message,true)}
}
function meter(){
  const a=new Float32Array(analyser.fftSize);analyser.getFloatTimeDomainData(a);
  let p=0;for(const v of a)p=Math.max(p,Math.abs(v));
  const el=$('level');el.style.width=Math.min(100,p*100)+'%';el.classList.toggle('hot',p>0.98);
  requestAnimationFrame(meter);
}
function freqOf(name){
  const m=/([A-G])([#b]?)(-?\d)$/.exec(name);if(!m)return null;
  const base={C:0,D:2,E:4,F:5,G:7,A:9,B:11}[m[1]]+(m[2]==='#'?1:m[2]==='b'?-1:0);
  const midi=(Number(m[3])+1)*12+base;return 440*Math.pow(2,(midi-69)/12);
}
function tone(freq,when,len){
  const o=ctx.createOscillator(),g=ctx.createGain();o.frequency.value=freq;
  g.gain.setValueAtTime(0.0001,when);g.gain.exponentialRampToValueAtTime(0.12,when+0.05);
  g.gain.setValueAtTime(0.12,when+len-0.08);g.gain.exponentialRampToValueAtTime(0.0001,when+len);
  o.connect(g);g.connect(ctx.destination);o.start(when);o.stop(when+len+0.02);
}
let noiseBuffer=null;
function click(when,accent){
  if(!$('metro').checked)return;
  const f=freqOf(layer),g=ctx.createGain();
  if(f){
    const o=ctx.createOscillator();o.type='triangle';o.frequency.value=accent?2*f:f;
    g.gain.setValueAtTime(0.0001,when);g.gain.exponentialRampToValueAtTime(accent?0.16:0.12,when+0.005);
    g.gain.exponentialRampToValueAtTime(0.0001,when+0.09);
    o.connect(g);g.connect(ctx.destination);o.start(when);o.stop(when+0.1);
    return;
  }
  if(!noiseBuffer){
    noiseBuffer=ctx.createBuffer(1,Math.floor(ctx.sampleRate*0.03),ctx.sampleRate);
    const d=noiseBuffer.getChannelData(0);for(let i=0;i<d.length;i++)d[i]=Math.random()*2-1;
  }
  const n=ctx.createBufferSource();n.buffer=noiseBuffer;
  g.gain.setValueAtTime(accent?0.12:0.08,when);g.gain.exponentialRampToValueAtTime(0.0001,when+0.03);
  n.connect(g);g.connect(ctx.destination);n.start(when);
}
const sleep=ms=>new Promise(r=>setTimeout(r,ms));
function startCapture(){
  chunks=[];capStart=null;
  proc=ctx.createScriptProcessor(4096,1,1);
  proc.onaudioprocess=e=>{
    if(capStart===null)capStart=e.playbackTime-e.inputBuffer.length/ctx.sampleRate;
    chunks.push(new Float32Array(e.inputBuffer.getChannelData(0)));
  };
  src.connect(proc);proc.connect(ctx.destination);
}
function stopCapture(){
  proc.disconnect();src.disconnect(proc);
  const n=chunks.reduce((a,c)=>a+c.length,0),out=new Float32Array(n);let o=0;
  for(const c of chunks){out.set(c,o);o+=c.length}return out;
}
function encodeWav(samples,sr){
  const b=new ArrayBuffer(44+samples.length*2),v=new DataView(b);
  const s=(o,x)=>{for(let i=0;i<x.length;i++)v.setUint8(o+i,x.charCodeAt(i))};
  s(0,'RIFF');v.setUint32(4,36+samples.length*2,true);s(8,'WAVE');s(12,'fmt ');
  v.setUint32(16,16,true);v.setUint16(20,1,true);v.setUint16(22,1,true);v.setUint32(24,sr,true);
  v.setUint32(28,sr*2,true);v.setUint16(32,2,true);v.setUint16(34,16,true);s(36,'data');v.setUint32(40,samples.length*2,true);
  let o=44;for(let i=0;i<samples.length;i++,o+=2){const x=Math.max(-1,Math.min(1,samples[i]));v.setInt16(o,x<0?x*32768:x*32767,true)}
  return b;
}
async function playReference(){
  const f=freqOf(layer);if(!f)return;
  await ctx.resume();tone(f,ctx.currentTime+0.05,1.2);await sleep(1500);
}
async function record(){
  if(busy||!stream)return;
  busy=true;render();
  try{
    await ctx.resume();
    if($('reftone').checked)await playReference();
    const line=S.lines[index],beat=60/S.bpm;
    startCapture();
    await sleep(250);
    const first=ctx.currentTime+0.3,times=[];
    click(first,true);                       // count-in
    for(let i=0;i<line.length;i++){const when=first+(i+1)*beat;times.push(when);click(when,i===0)}
    const end=first+(line.length+2)*beat;click(end,true);
    await new Promise(resolve=>{
      const tick=()=>{
        const now=ctx.currentTime;
        times.forEach((w,i)=>{const el=$('tok'+i);if(el)el.classList.toggle('hot',now>=w&&now<w+beat)});
        if(now<end+beat*0.5)requestAnimationFrame(tick);else resolve();
      };tick();
    });
    document.querySelectorAll('.token').forEach(x=>x.classList.remove('hot'));
    const samples=stopCapture(),sr=ctx.sampleRate;
    const beats=times.map(w=>Math.round((w-capStart)*1000));
    const q=new URLSearchParams({layer,index,sample_rate:sr,beats:beats.join(','),click:$('metro').checked?'1':'0'});
    const r=await fetch('/api/supplement/recording?'+q,{method:'POST',headers:{'Content-Type':'audio/wav'},body:encodeWav(samples,sr)});
    const d=await r.json();if(!r.ok)throw new Error(d.error||'save failed');
    if(!S.completed[layer].includes(index))S.completed[layer].push(index);
    setStatus(t('saved')+d.saved);
  }catch(e){setStatus(e.message,true);try{stopCapture()}catch(_){}}
  busy=false;render();showTake();
}
async function showTake(){
  const c=$('take'),d=window.devicePixelRatio||1;c.width=c.clientWidth*d;c.height=c.clientHeight*d;
  const g=c.getContext('2d');g.clearRect(0,0,c.width,c.height);
  $('audio').removeAttribute('src');$('take-meta').textContent='';
  if(!isDone(layer,index))return;
  const key=layer+'|'+index;ever=key;
  const r=await fetch(`/api/supplement/recording?layer=${encodeURIComponent(layer)}&index=${index}&t=${Date.now()}`);
  if(!r.ok||ever!==key)return;
  const blob=await r.blob();$('audio').src=URL.createObjectURL(blob);
  try{
    const ac=new (window.AudioContext||window.webkitAudioContext)();
    const buf=await ac.decodeAudioData(await blob.arrayBuffer());await ac.close();
    const x=buf.getChannelData(0),step=Math.max(1,Math.floor(x.length/c.width));
    g.beginPath();
    for(let px=0;px<c.width;px++){let m=0;for(let j=0;j<step;j++){const i=px*step+j;if(i<x.length)m=Math.max(m,Math.abs(x[i]))}
      g.moveTo(px,c.height/2-m*c.height*.46);g.lineTo(px,c.height/2+m*c.height*.46)}
    g.stroke();$('take-meta').textContent=`${buf.duration.toFixed(2)} s`;
  }catch(e){}
}
$('create').onclick=async()=>{
  if(!$('lines').value.trim()){setStatus(t('noLines'),true);return}
  try{enter(await api('/api/supplement/session',{lines:$('lines').value,layers:$('layers').value,bpm:Number($('bpm').value)}))}
  catch(e){setStatus(e.message,true)}
};
$('open').onclick=async()=>{
  try{enter(await api('/api/supplement/open',{path:$('open-path').value.trim()}))}catch(e){setStatus(e.message,true)}
};
$('layer').onchange=()=>{layer=$('layer').value;render();showTake()};
$('mic').onclick=enableMic;
$('tone').onclick=async()=>{if(!ctx){setStatus(t('mic'),true);return}await playReference()};
$('record').onclick=record;
$('play').onclick=()=>{if($('audio').src)$('audio').play()};
$('prev').onclick=()=>{if(index>0){index--;render();showTake()}};
$('next').onclick=()=>{if(index<S.lines.length-1){index++;render();showTake()}};
$('zh').onclick=()=>{lang='zh';applyLang()};$('en').onclick=()=>{lang='en';applyLang()};
const OPTS={'opt-er':'drop_er','opt-zero':'skip_zero_vc','opt-glide':'glides_as_vowels'};
for(const [id,key] of Object.entries(OPTS))$(id).onchange=async()=>{
  try{const d=await api('/api/session/options',{[key]:$(id).checked});S.options=d.options}catch(e){setStatus(e.message,true)}};
function showOptions(){const o=(S&&S.options)||{};for(const [id,key] of Object.entries(OPTS))$(id).checked=!!o[key]}
applyLang();loadDefaults();
</script>
</body>
</html>
"""
