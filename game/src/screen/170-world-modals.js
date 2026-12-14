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
function rosterModal(){
 const rows=[...new Set([...ORDER,...heroIds().filter(id=>!unconfirmedHero(id))])].sort((a,b)=>ORDER.indexOf(pkOf(a))-ORDER.indexOf(pkOf(b))).map(k=>{const g=heroOf(k),r=R[k];return`<div class="brow" style="grid-template-columns:auto 1fr;${r.owned?'':'opacity:.45'}">${medal(k)}<div><b>${g.name}</b> <small class="sub">${r.owned?`${gradeOf(k)} · Lv${r.lv} · ${CLS[g.cls].n} · 공 ${Math.round(g.atk*lvMul(k)*growOf(k,'atk'))} 방 ${Math.round(g.def*lvMul(k)*growOf(k,'def'))} 이동 ${g.mv}`:'미보유 · '+recruitText(k)}${g.officer?' · 태수 시 '+g.officer.desc.replace('문관 · ',''):''}${W&&r.owned&&heroStatus(k).label?` · <span class="bad">${heroStatus(k).label}</span>`:''}${W&&r.owned&&hs(k).fat&&heroStatus(k).code!=='tired'&&heroStatus(k).code!=='spent'?` · 피로 ${hs(k).fat}`:''}</small><br><small><b style="color:var(--gold2)">${g.sk.name}</b> ${g.sk.desc}</small>${r.owned?`<div class="bar" style="height:4px"><i style="width:${r.lv>=GROW.maxLv?100:r.exp/(r.lv*1.2)}%;background:var(--gold)"></i></div><button data-grow="${k}" style="margin-top:4px">성장${r.free?` · 미배분 ${r.free}점`:''}${traitPicks(k)?` · 특성 선택 ${traitPicks(k)}`:''}${awkReady(k)?' · 각성 가능':''}</button>`:''}</div></div>`}).join('');
 const civ=Object.keys(OFFICERS).filter(k=>!heroOf(k)).map(k=>{const at=W&&govOf(k);return`<div class="brow" style="grid-template-columns:auto 1fr">${govMedal(k)}<div><b>${govName(k)}</b> <small class="sub">${OFFICERS[k].desc}</small><br><small class="sub">${at?`${at.name} 태수`:'대기 · 성 화면에서 태수로 임명'}</small></div></div>`}).join('');
 modal('개인 영지 · 장수',`<p class="sub">장수 레벨과 영입한 장수는 시즌이 끝나도 남습니다. 패배해도 장수를 잃지 않고 3시간 동안 부상으로 쉽니다.</p><p><button id="rcOpen" class="pri">장수 모집 · 모집권 ${recruitTix()}장</button> <small class="sub">보유 ${ownedCount()}/${RECRUIT_CFG.cap}명${unseenBatches().length?` · 확인하지 않은 모집 결과 ${unseenBatches().length}건`:''}</small></p>${rows}<h3 style="margin:12px 0 4px">문관 (태수 전용)</h3>${civ}`,['닫기'],{onOpen:b=>{b.querySelectorAll('[data-grow]').forEach(x=>x.onclick=()=>growModal(x.dataset.grow));b.querySelector('#rcOpen').onclick=()=>recruitModal()}});
}
// 장수 모집 rev1: 모집 화면 (글자와 버튼만. 연출과 화면 디자인은 GPT 담당. 규칙은 048-recruit.js)
function recruitModal(){
 const sg=x=>(x>0?'+':'')+Math.round(x*100)+'%',pc=x=>(Math.round(x*1000)/10)+'%';
 const GM='position:sticky;top:-18px;z-index:2;background:#1e1a13;padding:8px 0;margin:0 0 6px;border-bottom:1px solid var(--gold)';
 const body=()=>{const f=recruitInfo(),pend=recruitPending(),p0=pend[0];
  return`${heroHold?`<div class="gmsg" style="${GM}"><p class="bad" style="margin:0 0 6px">${HOLD_MSG}</p><button id="gRetry" class="pri">저장 다시 시도</button></div>`:heroErr?`<div class="gmsg" style="${GM}"><p class="bad" style="margin:0">${heroErr}</p></div>`:heroNote?`<div class="gmsg" style="${GM}"><p style="margin:0;color:var(--gold2)">${heroNote}</p></div>`:''}`+
   (f.holding?`<p class="sub" id="rcHold">모집 결과는 저장이 확인된 뒤에 표시됩니다.</p>`:'')+
   `<p>모집권 <b id="rcTix">${f.tix}</b>장 · 보유 장수 ${f.owned}/${f.cap}명</p><p><button id="rc1" ${f.tix>=1?'':'disabled'}>1회 모집</button> <button id="rc10" ${f.tix>=10?'':'disabled'}>10회 모집</button></p>`+
   `<p class="sub">확률 · 인물 ${f.pool.length}명이 같은 확률 · 능력치 한 칸이 +10%(S)일 확률 ${pc(f.rates.s)}, 그 밖의 값은 각 ${pc(f.rates.other)}${Object.keys(f.rates.variant).map(v=>` · ${heroOf(VARIANTS[v].of).name}는 ${pc(f.rates.variant[v])} 확률로 ${VARIANTS[v].name}`).join('')}</p>`+
   (p0?`<h3 style="margin:12px 0 4px">모집 결과 · ${p0.n}명</h3>`+p0.results.map(x=>`<div class="brow" style="grid-template-columns:1fr auto"><div><b>${x.name}</b> <small class="sub">${x.grade} · ${CLS[x.cls].n}${x.rare?' · 희귀 변종':''}</small><br><small class="sub">${IV.keys.map(k=>`${IV.name[k]} ${sg(x.iv[k])}`).join(' · ')}</small></div><small class="sub">${x.dup?'중복':'새 인물'}</small></div>`).join('')+
    `<p><button id="rcSeen" class="pri">확인</button>${pend.length>1?` <small class="sub">확인하지 않은 결과가 ${pend.length-1}건 더 있습니다</small>`:''}</p>`:'')};
 const bind=b=>{growRefresh=()=>{if(document.body.contains(b)&&!$('#modal').hidden&&b.querySelector('#rcTix'))bind(b)};
  const mb=b.querySelector('.mbody'),top=b.scrollTop,warn=!!(heroHold||heroErr||heroNote);mb.innerHTML=body();heroNote='';b.scrollTop=warn?0:top;
  if(heroHold){mb.querySelectorAll('button').forEach(x=>{if(x.id!=='gRetry')x.disabled=true});mb.querySelector('#gRetry').onclick=()=>{retryHeroSave();bind(b)};return}
  mb.querySelector('#rc1').onclick=()=>{recruitDraw(1);bind(b)};mb.querySelector('#rc10').onclick=()=>{recruitDraw(10);bind(b)};
  const sb=mb.querySelector('#rcSeen');if(sb)sb.onclick=()=>{recruitSeen(recruitPending()[0].bid);bind(b)}};
 modal('장수 모집','',['돌아가기'],{onOpen:bind}).then(rosterModal);
}
// 특성·각성 rev1: 성장 화면 안의 특성·각성 부분 (글자와 버튼만)
function traitHtml(k){
 const r=R[k],own=[...new Set(r.traits)],offer=traitOffer(k),a=r.awk||0;
 const line=t=>{const d=TRAITS[t],n=traitLv(k,t);return`<b>${d.name}</b>${d.v.length>1?` ${n}/${d.v.length}단계`:''} <small class="sub">${d.d(traitVal(k,t))}</small>`};
 const cand=t=>{const d=TRAITS[t],n=traitLv(k,t),v=d.v[n];return`<div class="brow" style="grid-template-columns:1fr auto"><div><b>${d.name}</b> <small class="sub">${d.cat}${n?` · 강화 ${n} → ${n+1}단계`:''}</small><br><small class="sub">${d.d(v)}</small></div><button data-tr="${t}">선택</button></div>`};
 const AW=['1차 · 필살기 위력 +10%, 기력 소모 -10','2차 · 능력치 6종 +5, 시작 사기 +5','3차 · 필살기 위력 +15% 추가, 시작 기력 60'];
 return`<h3 style="margin:12px 0 4px">특성 <small class="sub">10레벨마다 선택 · 같은 특성을 다시 고르면 강화</small></h3>`+
  (own.length?own.map(t=>`<div>${line(t)}</div>`).join(''):'<p class="sub">아직 고른 특성이 없습니다.</p>')+
  (offer.length?`<p>고를 수 있는 선택 <b>${traitPicks(k)}</b>번 · 아래 셋 중 하나 <button id="gReroll" ${rerollTix()?'':'disabled'}>다시 뽑기 (보유 ${rerollTix()}장)</button></p>${offer.map(cand).join('')}`:`<p class="sub">다음 특성 선택: Lv${(r.traits.length+1)*TRAIT_EVERY}</p>`)+
  `<h3 style="margin:12px 0 4px">각성 <small class="sub">${a}/3단계</small></h3>`+AW.map((x,i)=>`<div class="sub" style="${i<a?'color:var(--gold2)':''}">${i<a?'완료':'Lv'+AWK.lv[i]} · ${x}</div>`).join('')+
  (a<3?`<p>${awkReady(k)?'각성할 수 있습니다.':`Lv${AWK.lv[a]}에 각성할 수 있습니다.`} 각성 아이템 보유 ${awkItems()}개 <button id="gAwk" ${awkReady(k)&&awkItems()?'':'disabled'}>각성</button></p>`:'');
}
// 장수 성장 rev2: 능력치 배분 화면 (rev2: 저장 안내 고정 표시, 자동 저장 복구 시 열린 창 갱신 · 글자와 버튼만. 화면 디자인은 GPT 담당)
let growRefresh=null;
function growModal(k){
 const g=heroOf(k),r=R[k];let relAsk=false;
 const GM='position:sticky;top:-18px;z-index:2;background:#1e1a13;padding:8px 0;margin:0 0 6px;border-bottom:1px solid var(--gold)';
 const body=()=>`${heroHold?`<div class="gmsg" style="${GM}"><p class="bad" style="margin:0 0 6px">${HOLD_MSG}</p><button id="gRetry" class="pri">저장 다시 시도</button></div>`:heroErr?`<div class="gmsg" style="${GM}"><p class="bad" style="margin:0">${heroErr}</p></div>`:heroNote?`<div class="gmsg" style="${GM}"><p style="margin:0;color:var(--gold2)">${heroNote}</p></div>`:''}<p class="sub">Lv${r.lv}${r.lv>=GROW.maxLv?' (최대)':` · 다음 레벨까지 ${expNeed(r.lv)-r.exp}`} · 공 ${Math.round(g.atk*lvMul(k)*growOf(k,'atk'))} 방 ${Math.round(g.def*lvMul(k)*growOf(k,'def'))}</p><p>남은 능력치 <b id="gFree">${r.free}</b>점 <button id="gAuto" ${r.free?'':'disabled'}>자동 배분</button></p>`+
  `<p>등급 <b>${gradeOf(k)}</b> <small class="sub">초기 능력치 (개체마다 다름 · 능력치마다 무료 재설정 1회, 이후 재설정권 ${ivTix()}장)</small></p>`+IV.keys.map(s=>{const v=r.iv[s],pd=r.ivPend&&r.ivPend.stat===s?r.ivPend:null,sg=x=>(x>0?'+':'')+Math.round(x*100)+'%';return`<div class="brow" style="grid-template-columns:1fr auto"><div><b>${IV.name[s]} ${sg(v)}</b> <small class="sub">${ivGrade(v)}</small>${pd?` <small class="sub">새 값 ${sg(pd.value)}</small>`:''}</div>${pd?`<span><button data-ivd="1">새 값 적용</button> <button data-ivd="0">기존 유지</button></span>`:ivIsMax(v)?'<small class="sub">최고값</small>':`<button data-iv="${s}" ${!r.ivPend&&(r.ivFree[s]||ivTix())?'':'disabled'}>재설정${r.ivFree[s]?' (무료)':''}</button>`}</div>`}).join('')+
  STAT_KEYS.map(s=>`<div class="brow" style="grid-template-columns:1fr auto auto"><div><b>${STAT_NAME[s]} ${statRaw(k,s)}</b> <small class="sub">${statText(k,s)}</small><br><small class="sub">${STAT_DESC[s]}</small></div><button data-st="${s}" data-n="1" ${r.free?'':'disabled'}>+1</button><button data-st="${s}" data-n="5" ${r.free>=5?'':'disabled'}>+5</button></div>`).join('')+
  `<p class="sub">한 능력치에 50점을 넘게 찍으면 효율이 줄어듭니다 (70% → 45% → 25%).</p>`+traitHtml(k)+
  `<p class="sub">능력치와 특성을 다시 고르려면 초기화권이 필요합니다. 보유 ${resetTix()}장 <button id="gReset" ${resetTix()&&(STAT_KEYS.some(s=>r.pts[s])||r.traits.length)?'':'disabled'}>초기화</button></p>`+
  `<p><button id="gLock">${r.lock?'잠금 해제':'잠금'}</button> <button id="gRel" ${releaseBlock(k)?'disabled':''}>${relAsk?'정말 내보내기 (되돌릴 수 없음)':'내보내기'}</button> <small class="sub">${r.lock?'잠긴 장수는 내보낼 수 없습니다.':releaseBlock(k)}</small></p>`;
 const bind=b=>{growRefresh=()=>{if(document.body.contains(b)&&!$('#modal').hidden&&b.querySelector('#gFree'))bind(b)};
  const mb=b.querySelector('.mbody');const top=b.scrollTop,warn=!!(heroHold||heroErr||heroNote);mb.innerHTML=body();heroNote='';
  // 스크롤되는 것은 창(#mbox)이다. 안내가 있으면 맨 위로 올리고(안내 줄은 위에 붙어 고정된다), 없으면 보던 위치를 지킨다
  b.scrollTop=warn?0:top;
  // 저장 확인 중에는 변경 버튼을 모두 잠그고 [저장 다시 시도]만 둔다
  if(heroHold){mb.querySelectorAll('button').forEach(x=>{if(x.id!=='gRetry')x.disabled=true});mb.querySelector('#gRetry').onclick=()=>{retryHeroSave();bind(b)}}
  mb.querySelectorAll('[data-st]').forEach(x=>x.onclick=()=>{allocStat(k,x.dataset.st,+x.dataset.n);bind(b)});
  mb.querySelectorAll('[data-tr]').forEach(x=>x.onclick=()=>{pickTrait(k,x.dataset.tr);bind(b)});
  mb.querySelector('#gReroll')?.addEventListener('click',()=>{rerollTraits(k);bind(b)});mb.querySelector('#gAwk')?.addEventListener('click',()=>{awaken(k);bind(b)});
  mb.querySelectorAll('[data-iv]').forEach(x=>x.onclick=()=>{ivRoll(k,x.dataset.iv);bind(b)});mb.querySelectorAll('[data-ivd]').forEach(x=>x.onclick=()=>{ivDecide(k,x.dataset.ivd==='1');bind(b)});
  mb.querySelector('#gLock').onclick=()=>{setLock(k,!R[k].lock);relAsk=false;bind(b)};
  mb.querySelector('#gRel').onclick=()=>{if(!relAsk){relAsk=true;bind(b);return}if(releaseHero(k)){b.querySelector('.mbtns button').click();return}relAsk=false;bind(b)};
  mb.querySelector('#gAuto').onclick=()=>{autoAlloc(k);bind(b)};mb.querySelector('#gReset').onclick=()=>{resetStats(k);bind(b)}};
 modal(`${g.name} · 성장`,'',['돌아가기'],{onOpen:bind}).then(rosterModal);
}

/* ================= BATTLE ================= */
