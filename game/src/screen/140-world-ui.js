/* ---- world UI ---- */
function renderTop(){
 const n=counts();
 $('#top').innerHTML=`<span class="ttl">천하쟁패</span><span class="chip">시즌 ${W.season} · <b>${Math.min(W.t,SEASON_H)}</b>/${SEASON_H}시간</span>
  <span class="chip">금화 <b>${fmt(W.gold)}</b></span><span class="chip ${W.fatigue>40?'bad':''}">피로도 <b>${Math.round(W.fatigue)}</b></span><span class="chip">보유 성 <b>${n[0]||0}</b>/16</span>
  ${W.alliance?`<span class="chip opt">동맹 <b style="color:${LORDS[W.alliance.with].color}">${LORDS[W.alliance.with].name}</b></span>`:''}
  <span class="sp"></span><button id="bGen">장수</button><button id="bDip">외교</button><button class="pri" id="bEnd">턴 종료 ▸</button>`;
 $('#bEnd').onclick=endTurn;$('#bDip').onclick=diplomacy;$('#bGen').onclick=()=>rosterModal();
 const rk=[0,1,2,3].map(o=>({o,n:n[o]||0})).sort((a,b)=>b.n-a.n);
 $('#rank').innerHTML=rk.map(r=>`<div><i style="background:${oColor(r.o)}"></i>${r.o===0?'나':LORDS[r.o].name}<span style="margin-left:auto;color:var(--gold2)">${r.n}</span></div>`).join('')+(W.boss?`<div><i style="background:${OWN[9].color}"></i>황건적<span style="margin-left:auto">${n[9]||0}</span></div>`:'');
}
function renderWorldUI(){if(scene!=='world')return;queueMicrotask(checkpoint);renderTop();if(sel>=0)renderSide()}
function renderSide(){
 const c=W.cities[sel],s=$('#side');s.hidden=false;const S=SIZE[c.size];
 let h=`<button class="x" id="sx">닫기</button><h2>${c.name}</h2><div class="sub"><span style="color:${oColor(c.owner)}">■</span> ${c.owner===0?'아군':oName(c.owner)} · ${S.n}${c.id===W.capital&&c.owner===0?' · 수도':''}</div>`;
 if(W.wander&&(W.wander.at===c.id||ADJ[W.wander.at].includes(c.id))){h+=wanderBox(c)}
 if(c.owner===0){
  const sp=supply(c.id),iso=isolated(c);const avail=Math.max(0,c.troops-c.training);
  h+=`<div class="grid2"><div class="stat"><small>병력</small><b>${fmt(c.troops)}</b>${c.training?` <small>훈련 중 ${fmt(c.training)}</small>`:''}</div>
   <div class="stat"><small>민심</small><b class="${c.morale<30?'bad':c.morale>65?'good':''}">${Math.round(c.morale)}</b>${c.rebel?` <small class="bad">반란 ${c.rebel}시간</small>`:''}</div>
   <div class="stat"><small>인구</small><b>${fmt(c.pop)}</b></div><div class="stat"><small>성벽</small><b>Lv${c.b.wall}</b>${c.wallDmg>0?` <small class="bad">손상 ${Math.round(c.wallDmg*100)}%</small>`:''}</div></div>
   ${govBox(c)}
   <div class="box"><h3>식량 · 보급</h3>이 성 비축 <b>${fmt(c.food)}</b> / ${fmt(foodCap(c))} · 생산 ${fmt(foodProd(c))} · 소비 ${fmt(foodUse(c))}<br>
   ${sp.cp.length>1?`도로로 이어진 <b>${sp.cp.length}개 성</b>이 ${fmt(sp.stock)}을 공유`:'<span class="bad">연결된 아군 성 없음 · 자체 비축으로 버팀</span>'}<br>
   시간당 <b class="${sp.net<0?'bad':'good'}">${sp.net>=0?'+':''}${fmt(sp.net)}</b>${sp.net<0?` · <span class="bad">${Math.floor(sp.eta)}시간 뒤 고갈</span>`:''}
   ${iso?'<br><span class="bad">수도와 보급로가 끊겼습니다. 우회로를 확보하면 다시 공유합니다.</span>':''}</div>
   <div class="box"><h3>내정 · 금화 ${fmt(W.gold)}</h3>${BLD.map(([k,n,e])=>{const lv=c.b[k];const cost=bCost(lv+1);return`<div class="brow"><span class="nm">${n} ${lv}</span><span class="ef">${bEff(c,k)}</span>${lv>=5?'<button disabled>최고</button>':`<button data-b="${k}" ${W.gold<cost?'disabled':''}>${fmt(cost)}금</button>`}</div>`}).join('')}</div>
   <div class="box"><h3>방어 시설 · 설계도 ${bpCount()}장</h3>${Object.keys(FORT).map(k=>{const d=FORT[k],n=fortsOf(c)[k],why=fortBlock(c,k);return`<div class="brow"><span class="nm">${d.n} ${n}/${d.max}</span><span class="ef">${k==='tower'?`성문 근처 ${d.rng}칸의 적을 매 라운드 사격`:`관청 주변 수비 +${Math.round(d.def*100)}% · 설계도 ${d.bp}장`}</span><button data-fort="${k}" ${why?'disabled':''} title="${why}">${n>=d.max?'완료':fmt(d.cost)+'금'}</button></div>`}).join('')}</div>
   <div class="acts"><button id="aRec">징병 +${fmt(recBatch(c))}</button><button id="aRel">구휼</button>${c.wallDmg>0?'<button id="aRep">성벽 수리</button>':''}</div>
   <div class="sub" style="margin-top:6px;font-size:12px">징병 ${fmt(recBatch(c)*.6)}금·식량 ${fmt(recBatch(c)*.4)} · 구휼 식량 600 → 민심 +15</div>`;
  const tg=attackTargets(c.id);
  if(tg.length)h+=`<div class="box"><h3>출진 가능한 이웃 성 · 출진 병력 ${fmt(avail)}</h3><div class="acts">${tg.map(t=>`<button class="warn" data-atk="${t}">${W.cities[t].name} <small style="color:${oColor(W.cities[t].owner)}">${oName(W.cities[t].owner)}</small></button>`).join('')}</div></div>`;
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
