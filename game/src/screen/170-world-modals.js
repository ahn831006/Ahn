async function diplomacy(){
 const n=counts();
 const rows=[1,2,3].map(o=>{const alive=!W.elim[o];const tr=W.cities.filter(c=>c.owner===o).reduce((a,c)=>a+c.troops,0);
  const st=allied(o)?'<b class="good">동맹</b>':W.truce[o]?`유예 ${W.truce[o]}시간`:'경쟁';
  return`<tr><td><span style="color:${LORDS[o].color}">■</span> ${LORDS[o].name}</td><td>${alive?n[o]||0:'멸망'}</td><td>${alive?fmt(tr):'-'}</td><td>${st}</td><td>${alive?(allied(o)?`<button data-dis="${o}">해체</button>`:`<button data-pro="${o}">동맹 제안</button>`):''}</td></tr>`}).join('');
 const p=modal('외교',`<div class="scroll"><table><tr><th>군주</th><th>성</th><th>병력</th><th>관계</th><th></th></tr>${rows}</table></div><p class="sub">동맹은 동시에 한 곳만 맺을 수 있습니다. 해체하면 1시간 동안 서로 공격하지 않고, 3시간 뒤 새 동맹을 맺을 수 있습니다.</p><p id="dmsg"></p>`,['닫기'],{onOpen:b=>{
  b.querySelectorAll('[data-pro]').forEach(x=>x.onclick=()=>{const o=+x.dataset.pro;const m=b.querySelector('#dmsg');
   if(W.alliance){m.innerHTML=`<span class="bad">이미 ${LORDS[W.alliance.with].name}과(와) 동맹 중입니다. 두 번째 동맹은 맺을 수 없습니다.</span>`;return}
   if(W.allyCd>0){m.innerHTML=`<span class="bad">동맹 해체 후 ${W.allyCd}시간 뒤에 새 동맹을 맺을 수 있습니다.</span>`;return}
   const mine0=n[0]||0,theirs=n[o]||0;const ok=W.boss||mine0<=theirs+1;
   if(ok){W.alliance={with:o,since:W.t};m.innerHTML=`<span class="good">${LORDS[o].name}이(가) 동맹을 수락했습니다.</span>`;log(`${LORDS[o].name}과(와) 동맹 체결`,'g');renderTop()}
   else m.innerHTML=`${LORDS[o].name}: "지금 손잡을 이유가 없소." (공동의 적이 나타나면 다시 제안해 보세요)`});
  b.querySelectorAll('[data-dis]').forEach(x=>x.onclick=()=>{const o=+x.dataset.dis;W.alliance=null;W.truce[o]=1;W.allyCd=3;b.querySelector('#dmsg').innerHTML=`${LORDS[o].name}과(와) 동맹을 해체했습니다. 양쪽에 알렸고 1시간 뒤부터 다시 경쟁합니다.`;log(`${LORDS[o].name}과(와) 동맹 해체`);renderTop()})}});
 await p;renderWorldUI();
}
// 특성 선택. 각성은 177-awakening.js에 표시한다.
function traitHtml(k){
 const r=R[k],own=[...new Set(r.traits)],offer=traitOffer(k);
 const line=t=>{const d=TRAITS[t],n=traitLv(k,t);return`<b>${d.name}</b>${d.v.length>1?` ${n}/${d.v.length}단계`:''} <small class="sub">${d.d(traitVal(k,t))}</small>`};
 const cand=t=>{const d=TRAITS[t],n=traitLv(k,t),v=d.v[n];return`<div class="brow grTrait" style="grid-template-columns:1fr auto"><div><b>${d.name}</b> <small class="sub">${d.cat}${n?` · 강화 ${n} → ${n+1}단계`:''}</small><br><small class="sub">${d.d(v)}</small></div><button data-tr="${t}">선택</button></div>`};
 return`<h3 style="margin:12px 0 4px">특성 <small class="sub">10레벨마다 선택 · 같은 특성을 다시 고르면 강화</small></h3>`+
  (own.length?own.map(t=>`<div>${line(t)}</div>`).join(''):'<p class="sub">아직 고른 특성이 없습니다.</p>')+
  (offer.length?`<section class="grTraits"><p>고를 수 있는 선택 <b>${traitPicks(k)}</b>번 · 아래 셋 중 하나</p><div class="grActions"><button id="gReroll" ${rerollTix()?'':'disabled'}>다시 뽑기 (보유 ${rerollTix()}장)</button><button class="grFast" hidden>바로 공개</button></div>${offer.map(cand).join('')}</section>`:`<p class="sub">다음 특성 선택: Lv${(r.traits.length+1)*TRAIT_EVERY}</p>`);
}
// 장수 성장 rev2: 능력치 배분 화면 (rev2: 저장 안내 고정 표시, 자동 저장 복구 시 열린 창 갱신)
let growRefresh=null;
function growModal(k,returnTop=0){
 const g=heroOf(k),r=R[k];let relAsk=false;
 let stage=0,prior=null,reveal=null;
 const off=BEV.on('awaken',e=>{if(e.id===k)stage=e.stage});
 const body=()=>`${hallNotice()}${hallGrowth(k)}${awPanel(k)}
  <p class="hFree">남은 능력치 <b id="gFree">${r.free}</b>점 <button id="gAuto" ${r.free?'':'disabled'}>자동 배분</button></p>`+
  grValues(k)+
  '<h3>능력치 배분</h3>'+STAT_KEYS.map(s=>`<div class="brow" style="grid-template-columns:1fr auto auto"><div><b>${STAT_NAME[s]} ${statRaw(k,s)}</b> <small class="sub">${statText(k,s)}</small><br><small class="sub">${STAT_DESC[s]}</small></div><button data-st="${s}" data-n="1" ${r.free?'':'disabled'}>+1</button><button data-st="${s}" data-n="5" ${r.free>=5?'':'disabled'}>+5</button></div>`).join('')+
  `<p class="sub">한 능력치에 50점을 넘게 찍으면 효율이 줄어듭니다 (70% → 45% → 25%).</p>`+traitHtml(k)+
  `<p class="sub">능력치와 특성을 다시 고르려면 초기화권이 필요합니다. 보유 ${resetTix()}장 <button id="gReset" ${resetTix()&&(STAT_KEYS.some(s=>r.pts[s])||r.traits.length)?'':'disabled'}>초기화</button></p>`+
  `<p><button id="gLock">${r.lock?'잠금 해제':'잠금'}</button> <button id="gRel" ${releaseBlock(k)?'disabled':''}>${relAsk?'정말 내보내기 (되돌릴 수 없음)':'내보내기'}</button> <small class="sub">${r.lock?'잠긴 장수는 내보낼 수 없습니다.':releaseBlock(k)}</small></p>`;
 const bind=b=>{growRefresh=()=>{if(document.body.contains(b)&&!$('#modal').hidden&&b.querySelector('#gFree'))bind(b)};
  const mb=b.querySelector('.mbody');const top=b.scrollTop,warn=!!(heroHold||heroErr||heroNote);if(!R[k]?.owned){b.querySelector('.mbtns button').click();return}
  const expanded=[...mb.querySelectorAll('details')].map(d=>d.open);
  // 각성이나 재추첨 저장이 보류되면 저장 전 수치를 유지하고 같은 변경을 다시 누르지 못하게 한다.
  if(heroHold&&(prior||reveal)){
   mb.querySelector('.gmsg')?.remove();
   mb.insertAdjacentHTML('afterbegin',hallNotice());
  }else mb.innerHTML=body();
  heroNote='';
  mb.querySelectorAll('details').forEach((d,i)=>d.open=!!expanded[i]);
  if(stage&&stage===r.awk&&!heroHold){
   stage=0;awShow(b,heroView(k),prior,()=>bind(b));prior=null;return;
  }
  // 스크롤되는 것은 창(#mbox)이다. 안내가 있으면 맨 위로 올리고(안내 줄은 위에 붙어 고정된다), 없으면 보던 위치를 지킨다
  b.scrollTop=warn?0:top;
  // 저장 확인 중에는 변경 버튼을 모두 잠그고 [저장 다시 시도]만 둔다
  if(heroHold){mb.querySelectorAll('button').forEach(x=>{if(x.id!=='gRetry')x.disabled=true});mb.querySelector('#gRetry').onclick=()=>{if(!retryHeroSave())bind(b)};return}
  const rolled=reveal;reveal=null;
  if(rolled?.kind==='iv'&&r.ivPend){
   grReveal(b,k,rolled.free,(choice,stat)=>{
    if(choice!==null)ivDecide(k,choice);
    bind(b);
    if(!heroHold&&!heroErr)mb.querySelector('[data-slot="'+stat+'"]')?.scrollIntoView({block:'center',behavior:'instant'});
   });
   return;
  }
  const draw=(button,kind,action)=>{
   if(!button.isConnected||button.disabled||button.inert||reveal||heroHold)return;
   const free=kind==='iv'&&!!r.ivFree[button.dataset.iv];
   if(action()||heroHold)reveal={kind,free};
   bind(b);
  };
  mb.querySelectorAll('[data-st]').forEach(x=>x.onclick=()=>{allocStat(k,x.dataset.st,+x.dataset.n);bind(b)});
  mb.querySelectorAll('[data-tr]').forEach(x=>x.onclick=()=>{pickTrait(k,x.dataset.tr);bind(b)});
  mb.querySelector('#gReroll')?.addEventListener('click',e=>draw(e.currentTarget,'traits',()=>rerollTraits(k)));mb.querySelector('#gAwk')?.addEventListener('click',()=>{prior=heroView(k);if(!awaken(k)&&!heroHold)prior=null;bind(b)});
  mb.querySelectorAll('[data-iv]').forEach(x=>x.onclick=()=>draw(x,'iv',()=>ivRoll(k,x.dataset.iv)));mb.querySelectorAll('[data-ivd]').forEach(x=>x.onclick=()=>{ivDecide(k,x.dataset.ivd==='1');bind(b)});
  mb.querySelector('#gLock').onclick=()=>{setLock(k,!R[k].lock);relAsk=false;bind(b)};
  mb.querySelector('#gRel').onclick=()=>{if(!relAsk){relAsk=true;bind(b);return}if(releaseHero(k)){b.querySelector('.mbtns button').click();return}relAsk=false;bind(b)};
  mb.querySelector('#gAuto').onclick=()=>{autoAlloc(k);bind(b)};mb.querySelector('#gReset').onclick=()=>{resetStats(k);bind(b)};
  if(rolled?.kind==='traits')grTraitReveal(b);
 };
 modal(`${g.name} · 성장`,'',['돌아가기'],{onOpen:b=>{bind(b);b.scrollTop=0}}).then(()=>{off();growRefresh=null;rosterModal('owned',returnTop)});
}

/* ================= BATTLE ================= */
