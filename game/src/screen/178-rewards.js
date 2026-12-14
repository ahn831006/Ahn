/* GPT · 확정된 정산 결과와 성장 아이템 지급 기록만 읽는다. */
const rwTypes={
 recruitTix:['모집권','#eac165','장','새 장수를 모집합니다.'],
 awkItem:[ITEM_NAME.awkItem,'#de94ff','개','장수의 각성에 사용합니다.'],
 ivTix:[ITEM_NAME.ivTix,'#6de2bd','장','초기 능력치 하나를 다시 뽑습니다.'],
 rerollTix:[ITEM_NAME.rerollTix,'#87baff','장','특성 후보를 다시 뽑습니다.'],
 resetTix:[ITEM_NAME.resetTix,'#f49177','장','배분한 능력치를 회수합니다.'],
 bp:['설계도','#a4ddff','장','성에 보루를 짓습니다.']
};
const rwText=t=>String(t).replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;');
const rwAmount=it=>Object.keys(rwTypes).filter(k=>it[k]>0).map(k=>`${rwTypes[k][0]} ${+it[k]}${rwTypes[k][2]}`).join(' · ');
function rwIcon(k){
 const glyph={
 recruitTix:'M-11 8H11L8 5V-5H-8V5ZM-13-5L0-12 13-5ZM-2 8V-1H2V8',
 ivTix:'M0-13L10-3 0 12-10-3ZM0-6L4-2 0 4-4-2Z',
 rerollTix:'M10-3A10 10 0 0 0-9-4M-10-10L-9-3-3-5M-10 3A10 10 0 0 0 9 4M10 10L9 3 3 5',
 resetTix:'M-8-7A11 11 0 1 1-10 5M-8-13V-6H-1M0-3V4M-4 0H4',
 bp:'M-10 9V-5L0-11 10-5V9ZM-10-5L0 1 10-5M0 1V9'
 };
 return `<svg class="rwIcon" aria-hidden="true" viewBox="0 0 64 64" style="color:${rwTypes[k][1]}">${k==='awkItem'?`
 <path fill="#632ea7" stroke="#ffdf9d" stroke-width="2" d="M32 2L53 24 48 45 32 62 16 45 11 24Z"/>
 <path fill="currentColor" d="M32 4L41 25 32 47 23 25ZM12 24L23 25 17 44ZM52 24L41 25 47 44Z"/>
 <path fill="#fff2ff" d="M32 4L23 25 12 24ZM32 47L41 25 32 14Z"/>
 <path fill="#ffdd91" d="M3 27L19 45 32 51 45 45 61 27 53 47 32 59 11 47Z"/>
 <path fill="#fff" d="M41 1L43 12 54 14 43 16 41 27 39 16 28 14 39 12Z"/>`:`
 <g transform="translate(32 32) rotate(23)">
 <path fill="#120f10" stroke="#bd863e" stroke-width="3" d="M-15-23H20V24H-15Z"/>
 <path fill="currentColor" stroke="#ffeab6" stroke-width="2" d="M-18-25H16V25H-18Z"/>
 <path fill="#15191c" fill-opacity=".85" d="M-15-22H13V22H-15Z"/>
 <path d="M-14-19H12M-14 19H12M-4-16H2M-4 16H2" stroke="currentColor"/>
 <path d="${glyph[k]}" fill="none" stroke="currentColor" stroke-width="2.5" stroke-linejoin="round" stroke-linecap="round"/>
 <path d="M-21-27H19V-22H-21ZM-21 22H19V27H-21Z" fill="#d0994d" stroke="#ffe8ad"/></g>`}</svg>`;
}
function rwChest(){
 return `<div class="rwChest" aria-hidden="true"><i></i>
 <svg viewBox="0 0 200 126">
 <defs>
 <linearGradient id="rwGold" x2=".2" y2="1"><stop stop-color="#fffbc0"/><stop offset=".27" stop-color="#dc8e29"/><stop offset=".62" stop-color="#ffdf82"/><stop offset="1" stop-color="#91511e"/></linearGradient>
 <linearGradient id="rwRed" x2="0" y2="1"><stop stop-color="#441510"/><stop offset=".46" stop-color="#bb4425"/><stop offset="1" stop-color="#41100c"/></linearGradient>
 </defs>
 <ellipse cx="100" cy="114" rx="74" ry="9" fill="#050403" opacity=".56"/>
 <g stroke="url(#rwGold)" stroke-width="4" fill="url(#rwRed)">
 <path d="M40 63L50 42H150L160 63V108H40Z"/>
 <g class="rwLid">
 <path d="M40 63V45Q42 27 56 27H144Q158 27 160 45V63Z"/>
 <path d="M41 48H159M58 28Q50 38 52 62M142 28Q150 38 148 62M71 28Q64 36 66 62M129 28Q136 36 134 62"/>
 <path fill="url(#rwGold)" d="M90 56L100 44 110 56 100 68Z"/></g>
 <path class="rwLight" fill="#fffdda" d="M38 64L56 53H144L162 64Z"/>
 <path d="M38 65H162V109H38Z"/>
 <path d="M40 72H160M40 102H160M52 65V109M148 65V109M65 65V109M135 65V109"/>
 <path fill="url(#rwGold)" d="M39 103H57V115H39ZM143 103H161V115H143Z"/>
 <path fill="#64200d" d="M100 60L122 84 100 107 78 84Z"/>
 <path fill="#39b198" d="M100 70L112 84 100 98 88 84Z"/>
 </g>
 <path fill="#e0fff7" d="M100 73V84H91Z"/>
 </svg>
 ${Array.from({length:18},(_,i)=>`<b style="--dx:${(i*71%173)-86}px;--dy:${-20-i*23%51}px;--lag:${i%5*.07}s"></b>`).join('')}</div>`;
}
// #64 지급 번호로 확인한다. 순환 기록의 앞이 잘려도 기존 보상과 섞이지 않는다.
function rwReason(e){
 const label=e.reason??e.src;
 return (e.first&&!label.startsWith('첫 ')?'최초 · ':'')+rwText(label);
}
function rwSources(rows){
 return rows.map(e=>`<div class="rwReason"><b>${rwReason(e)}</b><span>${rwAmount(e.items).split(' · ').map(t=>`<em>${t}</em>`).join(' · ')}</span></div>`).join('');
}
function rwTerritory(rank){
 const dots=W.cities.map(c=>[c.x-145,c.y-50]);
 return `<svg class="rwMap" role="img" aria-label="시즌 종료 시점의 영토" viewBox="0 0 745 612">
 ${ROADS.map(([i,j])=>`<path stroke="#c4ab784f" stroke-width="6" d="M${dots[i]}L${dots[j]}"/>`).join('')}
 ${W.cities.map((c,i)=>`<g transform="translate(${dots[i]})"><circle r="20" fill="${oColor(c.owner)}" stroke="${c.owner===0?'#ffdf94':'#d4ceaa'}" stroke-width="${c.owner===0?6:2}"/>
 <text y="59" font-size="33" fill="#fff4d4" stroke="#0d1514" stroke-width="8" paint-order="stroke" text-anchor="middle">${rwText(c.name)}</text></g>`).join('')}</svg>
 <table class="rwRank"><thead><tr><th>순위</th><th>세력</th><th>보유 성</th><th>총 병력</th></tr></thead><tbody>
 ${rank.map(({o,n,tr},i)=>`<tr class="${o===0?'rwMine':''}"><td>${i+1}위</td><td><i style="background:${oColor(o)}"></i>${oName(o)}</td><td>${n}개</td><td>${fmt(tr)}</td></tr>`).join('')}
 </tbody></table><p class="rwNote">보유 성 수가 같으면 총 병력으로 순위를 정합니다.</p>`;
}
function rwGrowth(before,ups){
 const keys=heroIds().sort((a,b)=>Number(ups.includes(b))-Number(ups.includes(a)));
 return `<div class="rwSub">보유 장수 ${keys.length}명 <strong>레벨 상승 ${ups.length}명</strong></div>`+keys.map(k=>{
  const r=R[k],prev=before.R[k],max=r.lv>=GROW.maxLv;
  let gain=r.exp-prev.exp;
  for(let lv=prev.lv;lv<r.lv;lv++)gain+=expNeed(lv);
  return `<div class="rwHero">${medal(k)}<div><div class="rwSub"><b>${heroOf(k).name} <small>№${r.seq}</small></b>
   <strong>${r.lv>prev.lv?'Lv.'+prev.lv+' → ':''}Lv.${r.lv}</strong></div>
   <div class="rwMeter"><i style="width:${max?100:100*r.exp/expNeed(r.lv)}%"></i></div>
   <div class="rwSub"><small>${max?'최고 레벨':fmt(r.exp)+' / '+fmt(expNeed(r.lv))}</small><small>경험치 +${Math.max(0,gain)}</small></div>
   </div></div>`;
 }).join('');
}
let rwLastSeason=null; // 이번 접속에서만 다시 읽을 수 있는 표시용 사본
async function showSeasonRewards({head,unifier,rank,my,bonus,ups,tixWin,itemWin,firstWin,before}){
 const bp=bpCount()-(before.STATS.bp||0);
 const total=sumItems([itemWin.items,...firstWin.map(f=>f[1]),{recruitTix:tixWin,bp}]);
 const report=seasonReport();
 const issued=new Set(report.items.grantIds);
 const rows=itemLog().filter(e=>issued.has(e.id));
 const lastBattle=itemPending().filter(e=>!issued.has(e.id)&&e.season===report.season);
 rwStopToast();
 const calm=calmMap();
 const rankText=unifier==null&&my>0?'시즌 '+(my+1)+'위':head;
 const cards=Object.keys(rwTypes).filter(k=>total[k]>0).map((k,i)=>`
 <button class="rwCard" data-reward="${k}" aria-pressed="false" style="--lag:${i*.1}s;--gem:${rwTypes[k][1]}">
 ${rwIcon(k)}<span>${rwTypes[k][0]}</span><b>×${total[k]}</b></button>`).join('');
 const summary=`<section class="rwSummary ${calm?'rwStill':''} ${my?'rwCool':''}">
 <header><small>제${W.season}시즌　·　${Math.min(SEASON_H,W.t)}시간</small><strong>${rankText}</strong>
 <div>${unifier==null?'':'최종 '+(my+1)+'위　·　'}보유 성 ${rank[my].n}개　·　병력 ${fmt(rank[my].tr)}</div></header>
 <nav aria-label="시즌 결과">${['획득 보상','영토와 순위','장수 성장'].map((t,i)=>`<button data-rw-tab="${i}" aria-pressed="${i===0}">${t}</button>`).join('')}</nav>
 <div class="rwScroll">
 <section class="rwPane">
 <div class="rwOpen">${rwChest()}<button class="rwSkip" ${calm?'hidden':''}>건너뛰기</button></div>
 <div class="rwLoot">${cards}</div>
 <div class="rwHint" aria-live="polite"></div>
 <div class="rwBase">모집권 ${tixWin}장　·　장수 기본 경험치 +${bonus}</div>
 ${itemWin.short?`<p class="rwNote">${ITEM_CFG.minTurn}시간 전에 시즌이 끝나 순위에 따른 성장 아이템은 지급되지 않았습니다.</p>`:''}
 <div id="itemWin">${rwSources(rows)}</div>
 ${bp>0?`<div class="rwReason"><b>시즌 1위</b><span>설계도 ${bp}장</span></div>`:''}
 ${lastBattle.length?`<div class="rwBase">이번 시즌 미확인 보상 · 위 합계에서 제외</div>${rwSources(lastBattle)}`:''}
 </section>
 <section class="rwPane" hidden>${rwTerritory(rank)}</section>
 <section class="rwPane" hidden>${rwGrowth(before,ups)}</section>
 </div></section>`;
 rwLastSeason={head,summary};
 await rwOpenResult(rwLastSeason,false);
 // 정산을 닫을 때만, 이 화면에 나온 기록만 확인한다. 다시 보기는 조회 전용이다.
 const shown=[...rows,...lastBattle].map(e=>e.id);
 if(shown.length)itemSeen(shown);
}
function rwOpenResult({head,summary},replay){
 return modal(head,summary,[replay?'닫기':'다음 시즌'],{onOpen:b=>{
  const root=b.querySelector('.rwSummary'),skip=root.querySelector('.rwSkip');
  const finish=()=>{root.classList.add('rwStill');skip.hidden=true};
  if(replay)finish();
  skip.onclick=finish;
  root.querySelector('.rwBase').onanimationend=finish;
  root.querySelectorAll('[data-rw-tab]').forEach((btn,i)=>btn.onclick=()=>{
   finish();
   root.querySelectorAll('[data-rw-tab]').forEach(t=>t.setAttribute('aria-pressed',t===btn));
   root.querySelectorAll('.rwPane').forEach((v,j)=>v.hidden=i!==j);
   root.querySelector('.rwScroll').scrollTop=0;
  });
  root.querySelectorAll('[data-reward]').forEach(btn=>btn.onclick=()=>{
   finish();
   const k=btn.dataset.reward,active=btn.getAttribute('aria-pressed')==='false';
   root.querySelectorAll('[data-reward]').forEach(t=>t.setAttribute('aria-pressed',active&&t===btn));
   root.querySelector('.rwHint').textContent=active?rwTypes[k][3]+'  보유 '+(STATS[k]||0)+rwTypes[k][2]:'';
  });
  if(!replay)b.querySelector('.mbtns').insertAdjacentHTML('afterbegin','<small>장수와 보상은 남고 영토와 건물은 초기화됩니다.</small>');
 }});
}

// 저장된 미확인 기록만 보여 준다. 확인하기 전 창을 열거나 게임을 닫으면 다음에 다시 보여 준다.
let rwLast=[],rwTimer;
function rwStopToast(){
 clearTimeout(rwTimer);
 $('#rwToast')?.remove();
}
function rwReset(stats){
 rwStopToast();
 rwLast=(stats?.glog||[]).map(e=>({...e,first:String(e.code).startsWith('first:')}));
}
$('#resumeBtn').addEventListener('click',()=>rwReset(pending?.STATS),true);
function rwSaved(){
 const now=STATS.glog||[];
 if(!now.length||heroHold)return false;
 try{
  const saved=JSON.parse(localStorage.getItem('cheonha.v1'))?.stats;
  if(scene==='title'&&!pending)return saved?.seasons===STATS.seasons&&JSON.stringify(saved.glog)===JSON.stringify(now);
  const campaign=JSON.parse(localStorage.getItem(SAVE_KEY))?.STATS;
  return [saved,campaign].every(s=>s?.seasons===STATS.seasons&&JSON.stringify(s.glog)===JSON.stringify(now));
 }catch{return false}
}
function rwHistory(){
 const rows=rwSaved()?itemLog():rwLast;
 if(!rows.length)return '';
 return `<details class="rwHistory"><summary>성장 아이템 획득 기록 · ${rows.length}건</summary>${rows.slice().reverse().map(e=>`<small>제${e.season??((e.s|0)+1)}시즌</small>${rwSources([e])}`).join('')}</details>`;
}
function rwCanShow(){
 return !document.hidden&&scene==='world'&&!W.over&&!heroHold&&!busy&&$('#modal').hidden&&$('#estate').hidden;
}
function rwCheck(){
 if(!rwCanShow()){rwStopToast();return}
 const fresh=itemPending();
 if(!fresh.length){rwStopToast();return}
 const ids=fresh.map(e=>e.id),key=ids.join(',');
 if($('#rwToast')?.dataset.ids===key||!rwSaved())return;
 rwReset(STATS);
 const el=document.createElement('aside');
 el.dataset.ids=key;el.id='rwToast';el.setAttribute('role','status');
 if(!calmMap())el.classList.add('rwEnter');
 const it=sumItems(fresh.map(e=>e.items));
 el.innerHTML=`<strong>${fresh.length>3?'미확인 보상 '+fresh.length+'건 · 기록에서 확인':fresh.map(rwReason).join(' · ')}</strong><div>${Object.keys(rwTypes).filter(k=>it[k]>0).map(k=>`<span>${rwIcon(k)}${rwTypes[k][0]} ×${it[k]}</span>`).join('')}</div>`;
 document.body.appendChild(el);
 rwTimer=setTimeout(()=>{
  if(!el.isConnected)return;
  el.remove();
  if(rwCanShow()&&rwSaved()){
   itemSeen(ids);
  }
 },3800);
}
BEV.on('recruit:result',()=>queueMicrotask(rwCheck));
BEV.on('item:grant',()=>queueMicrotask(rwCheck));
// 영지나 다른 창이 알림을 가린 동안에는 확인 시간이 흐르지 않는다.
document.addEventListener('visibilitychange',rwCheck);
const rwObserver=new MutationObserver(()=>queueMicrotask(rwCheck));
for(const selector of ['#modal','#estate','#bacts'])rwObserver.observe($(selector),{attributes:true,attributeFilter:['hidden']});
