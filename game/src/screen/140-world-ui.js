/* 전황 자원과 고정 명령대. 병력과 보급 수치는 기존 규칙만 참조한다. */
function renderTop(){
 const totals=counts(),own=mine(),food=own.reduce((sum,c)=>sum+c.food,0);
 const metric=(icon,label,value)=>`<span class="resource" aria-label="${label} ${value}">${realmIcon(icon)}<span>${label}<b>${value}</b></span></span>`;
 $('#top').innerHTML=`<div class="realmBar">
  <span class="season"><b>시즌 ${W.season}</b><span>${Math.min(W.t,SEASON_H)} / ${SEASON_H}시</span></span>
  ${metric('coin','금화',fmt(W.gold))}${metric('rice','총 식량',fmt(food))}${metric('city','보유 성',own.length+'/'+W.cities.length)}
  <button id="mapPrefs" aria-label="환경 설정">${realmIcon('gear')}</button>
  <i style="width:${Math.min(100,100*W.t/SEASON_H)}%"></i>
 </div>`;
 const tool=(id,icon,label)=>`<button id="${id}" aria-label="${label}" title="${label}">${realmIcon(icon)}</button>`;
 const cmd=(id,icon,label)=>`<button id="${id}">${realmIcon(icon)}${label}</button>`;
 $('#rank').innerHTML=`<section class="mapTools" aria-label="지도 조작">
  ${tool('mAll','map','전체 지도')}${tool('mHome','home','아군 위치')}${tool('mIn','plus','확대')}${tool('mOut','minus','축소')}</section>
  <button class="realmFlag" id="front" aria-label="전황과 피로도">${realmIcon('fan')} 피로 ${Math.round(W.fatigue)}${W.alliance?' · '+LORDS[W.alliance.with].name+' 동맹':''}</button>
  <div class="mapKey" aria-label="세력별 보유 성">${LORDS.map((l,i)=>`<span><i style="background:${atlasPalette[i]}"></i>${oName(i)} <b>${totals[i]||0}</b></span>`).join('')}</div>
  <nav aria-label="전장 메뉴">${cmd('bEstate','estate','영지')}${cmd('bGen','heroes','장수')}${cmd('bCities','city','내정')}${cmd('bDip','treaty','외교')}${cmd('bHistory','scroll','기록')}
  <button id="bEnd">턴 종료 <span>›</span></button></nav>`;
 $('#bEstate').onclick=openEstate;
 $('#bEnd').onclick=endTurn;$('#bDip').onclick=diplomacy;$('#bGen').onclick=()=>rosterModal();
 $('#mapPrefs').onclick=realmSettings;$('#front').onclick=$('#bHistory').onclick=realmChronicle;
 $('#bCities').onclick=realmCities;$('#mAll').onclick=realmOverview;$('#mHome').onclick=realmHome;
 $('#mIn').onclick=()=>realmZoom(1.28);$('#mOut').onclick=()=>realmZoom(1/1.28);
}
function renderWorldUI(){if(scene!=='world')return;queueMicrotask(checkpoint);queueMicrotask(rwCheck);renderTop();if(sel>=0)renderSide()}
function renderSide(){
 const c=W.cities[sel],s=$('#side');s.hidden=false;const S=SIZE[c.size];
 const same=s.dataset.city===String(sel);
 if(!same){s.scrollTop=0;s.classList.remove('expanded')}
 s.dataset.city=sel;
 const ours=c.owner===0;
 let h=`<header class="cityHead">
 <div class="cityMark" style="--sx:${['s','m','l','c'].indexOf(c.size)%2*100}%;--sy:${['l','c'].includes(c.size)?100:0}%"></div>
 <div><h2>${c.name} ${ours&&c.id===W.capital?'<small>수도</small>':''}</h2>
 <span style="color:${oColor(c.owner)}">◆</span> ${oName(c.owner)} · ${S.n}${isolated(c)?' · 고립':''}</div>
 ${ours?`<button id="manage">${s.classList.contains('expanded')?'접기':'내정 관리'}</button>`:''}
 <button id="sx" aria-label="성 정보 닫기">${realmIcon('close')}</button></header>`;
 if(W.wander&&(W.wander.at===c.id||ADJ[W.wander.at].includes(c.id))){h+=wanderBox(c)}
 if(c.owner===0){
  const sp=supply(c.id),iso=isolated(c);const avail=Math.max(0,c.troops-c.training);
  h+=`<div class="grid2"><div class="stat"><small>병력</small><b>${fmt(c.troops)}</b>${c.training?` <small>훈련 중 ${fmt(c.training)}</small>`:''}</div>
   <div class="stat"><small>민심</small><b class="${c.morale<30?'bad':c.morale>65?'good':''}">${Math.round(c.morale)}</b>${c.rebel?` <small class="bad">반란 ${c.rebel}시간</small>`:''}</div>
   <div class="stat"><small>인구</small><b>${fmt(c.pop)}</b></div><div class="stat"><small>성벽</small><b>Lv${c.b.wall}</b>${c.wallDmg>0?` <small class="bad">손상 ${Math.round(c.wallDmg*100)}%</small>`:''}</div></div>
   <div class="fiefMore">${govBox(c)}
   <div class="box"><h3>식량 · 보급</h3>이 성 비축 <b>${fmt(c.food)}</b> / ${fmt(foodCap(c))} · 생산 ${fmt(foodProd(c))} · 소비 ${fmt(foodUse(c))}<br>
   ${sp.cp.length>1?`도로로 이어진 <b>${sp.cp.length}개 성</b>이 ${fmt(sp.stock)}을 공유`:'<span class="bad">연결된 아군 성 없음 · 자체 비축으로 버팀</span>'}<br>
   시간당 <b class="${sp.net<0?'bad':'good'}">${sp.net>=0?'+':''}${fmt(sp.net)}</b>${sp.net<0?` · <span class="bad">${Math.floor(sp.eta)}시간 뒤 고갈</span>`:''}
   ${iso?'<br><span class="bad">수도와 보급로가 끊겼습니다. 우회로를 확보하면 다시 공유합니다.</span>':''}</div>
   <div class="box"><h3>내정 · 금화 ${fmt(W.gold)}</h3>${BLD.map(([k,n,e])=>{const lv=c.b[k];const cost=bCost(lv+1);return`<div class="brow"><span class="nm">${n} ${lv}</span><span class="ef">${bEff(c,k)}</span>${lv>=5?'<button disabled>최고</button>':`<button data-b="${k}" ${W.gold<cost?'disabled':''}>${fmt(cost)}금</button>`}</div>`}).join('')}</div>
   <div class="box"><h3>방어 시설 · 설계도 ${bpCount()}장</h3>${Object.keys(FORT).map(k=>{const d=FORT[k],n=fortsOf(c)[k],why=fortBlock(c,k);return`<div class="brow"><span class="nm">${d.n} ${n}/${d.max}</span><span class="ef">${k==='tower'?`성문 근처 ${d.rng}칸의 적을 매 라운드 사격`:`관청 주변 수비 +${Math.round(d.def*100)}% · 설계도 ${d.bp}장`}</span><button data-fort="${k}" ${why?'disabled':''} title="${why}">${n>=d.max?'완료':fmt(d.cost)+'금'}</button></div>`}).join('')}</div>
   <div class="acts"><button id="aRec">징병 +${fmt(recBatch(c))}</button><button id="aRel">구휼</button>${c.wallDmg>0?'<button id="aRep">성벽 수리</button>':''}</div>
   <div class="sub" style="margin-top:6px;font-size:12px">징병 ${fmt(recBatch(c)*.6)}금·식량 ${fmt(recBatch(c)*.4)} · 구휼 식량 600 → 민심 +15</div></div>`;
  const tg=attackTargets(c.id);
  if(tg.length)h+=`<div class="marchList"><h3>출진 <small>병력 ${fmt(avail)}</small></h3><div class="acts">${tg.map(t=>`<button class="route" data-atk="${t}">${W.cities[t].name} <small style="color:${oColor(W.cities[t].owner)}">${oName(W.cities[t].owner)}</small></button>`).join('')}</div></div>`;
  if(c.fresh)h+=`<div class="sub">이번 시간에 점령한 성이라 다음 시간부터 출진할 수 있습니다.</div>`;
 }else{
  const known=c.scout>=W.t||ADJ[c.id].some(n=>W.cities[n].owner===0)||(W.wander&&(W.wander.at===c.id||ADJ[W.wander.at].includes(c.id)));
  h+=`<div class="grid2"><div class="stat"><small>수비 병력</small><b>${known?fmt(c.troops):'정찰 필요'}</b></div><div class="stat"><small>성벽</small><b>${known?'Lv'+c.b.wall:'?'}</b></div></div>`;
  if(c.owner===BOSS)h+=`<div class="box"><h3>월드 보스</h3>장각이 이끄는 황건적. 3시간마다 이웃 성을 습격합니다. 토벌하면 금화 3,000과 여포 합류.${W.alliance?` 동맹 ${LORDS[W.alliance.with].name}의 장수 2명이 함께 싸웁니다.`:''}</div>`;
  if(allied(c.owner))h+=`<div class="box">동맹 세력의 성입니다. 동맹 중에는 공격할 수 없습니다.</div>`;
  if(!known)h+=`<div class="acts"><button id="aSc" ${W.gold<100?'disabled':''}>정찰 (100금)</button></div>`;
  const org=originsFor(c.id);
  if(org.length&&!allied(c.owner))h+=`<div class="acts"><button class="pri" data-atk2="${c.id}">${c.owner===BOSS?'장각 토벌':'공격하기'}</button></div>`;
  else if(!W.wander&&!allied(c.owner))h+=`<div class="sub">아군 성과 도로로 이어져야 공격할 수 있습니다.</div>`;
 }
 s.innerHTML=h;
 const more=s.querySelector('.fiefMore');
 if(more)s.append(more);
 const manage=$('#manage');
 if(manage)manage.onclick=()=>{
  const open=s.classList.toggle('expanded');manage.textContent=open?'접기':'내정 관리';
  s.scrollTop=open?Math.max(0,more.offsetTop-64):0;
  focusCity(c,true);
 };
 $('#sx').onclick=closeSide;
 s.querySelectorAll('[data-fort]').forEach(b=>b.onclick=()=>{if(buildFort(c,b.dataset.fort))renderWorldUI()});
 s.querySelectorAll('[data-b]').forEach(b=>b.onclick=()=>{const k=b.dataset.b,cost=bCost(c.b[k]+1);if(W.gold<cost)return;W.gold-=cost;c.b[k]++;log(`${c.name} ${BLD.find(x=>x[0]===k)[1]} Lv${c.b[k]}`);renderWorldUI()});
 const rec=$('#aRec');if(rec)rec.onclick=()=>recruit(c);
 const rel=$('#aRel');if(rel)rel.onclick=()=>{if(takeFood(c.id,600)){c.morale=Math.min(100,c.morale+15);if(c.morale>=15)c.rebel=0;log(`${c.name}에 곡식을 풀었습니다. 민심 +15`,'g')}else log('보급망의 식량이 부족합니다.','w');renderWorldUI()};
 s.querySelectorAll('[data-pol]').forEach(b=>b.onclick=()=>{c.policy=b.dataset.pol;renderWorldUI()});
 const gs=$('#gSet');if(gs)gs.onclick=()=>govModal(c);
 s.querySelectorAll('[data-rsv]').forEach(b=>b.onclick=()=>{W.reserve=clamp((W.reserve??800)+ +b.dataset.rsv,0,10000);renderWorldUI()});
 const rep=$('#aRep');if(rep)rep.onclick=()=>{if(W.gold<300){log('금화가 부족합니다.','w');return}W.gold-=300;c.wallDmg=Math.max(0,c.wallDmg-.5);log(`${c.name} 성벽을 수리했습니다.`);renderWorldUI()};
 const sc=$('#aSc');if(sc)sc.onclick=()=>{W.gold-=100;c.scout=W.t+3;log(`${c.name} 정찰 완료: 수비 ${fmt(c.troops)}`);renderWorldUI()};
 s.querySelectorAll('[data-atk]').forEach(b=>b.onclick=()=>sortie(+b.dataset.atk,c.id));
 s.querySelectorAll('[data-atk2]').forEach(b=>b.onclick=()=>sortie(+b.dataset.atk2));
 s.querySelectorAll('[data-w]').forEach(b=>b.onclick=()=>wanderAct(b.dataset.w,c));
}
function govBox(c){
 const g=c.gov,away=govAway(c),pl=govPlan(c),pol=c.policy||'bal';
 return `<div class="box"><h3>태수 · 자동 내정</h3>
  ${g?`<div class="gov">${govMedal(g)}<div><b>${govName(g)}</b><br><small class="sub">${govDesc(g)}</small>${away?`<br><small class="bad">${away} · 이번 시간 태수 효과 중단</small>`:''}</div><button id="gSet">교체</button></div>`
   :`<div class="gov"><div class="sub">태수 없음 · 직접 관리</div><button id="gSet" class="pri">태수 임명</button></div>`}
  ${g?`<div class="pols">${Object.entries(POLICY).map(([k,p])=>`<button data-pol="${k}" class="${pol===k?'on':''}">${p.n}</button>`).join('')}</div>
  <div class="sub" style="font-size:12px">${POLICY[pol].d}</div>
  <div class="plan">턴 종료 때 · ${pl?`<b>${pl.label}</b>${pl.cost?` · ${fmt(pl.cost)}금`:''}${pl.food?` · 식량 ${fmt(pl.food)}`:''}`:away?'태수 부재로 쉼':'할 일 없음'}</div>`:''}
  <div class="rsv">비축 금화 <b>${fmt(W.reserve??800)}</b> 아래로는 쓰지 않음<button data-rsv="-500" aria-label="비축선 낮추기">−</button><button data-rsv="500" aria-label="비축선 높이기">+</button></div></div>`;
}
function bEff(c,k){switch(k){case'office':return`민심 목표 ${55+5*c.b.office+Math.round(moraleBonus(c))}`;case'farm':return`식량 ${fmt(foodProd(c))}/시간`;case'market':return`금화 ${fmt(goldProd(c))}/시간`;case'barracks':return`징병 ${fmt(recBatch(c))}`;case'wall':return`성문 ${fmt(Math.round(gateMax(c.b.wall)*(GATE_SIZE[c.size]||1)))}`;case'store':return`비축 ${fmt(foodCap(c))}`}}
const recBatch=c=>400+200*c.b.barracks;
const gateMax=lv=>500+380*lv;
