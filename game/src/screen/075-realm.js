/* GPT · 캠페인 메뉴와 지도 탐색. UI 설정/기록은 전장 저장과 분리한다. */
const realmIcons={
 heroes:'M5 20Q6 15 10 15M14 15Q18 15 19 20M8 8V11A4 4 0 0 0 16 11V8M5 9H19M7 8Q8 3 12 3Q16 3 17 8M12 1V6M8 20L10 15L12 18L14 15L16 20',
 city:'M2 21H22M4 20V12H8V20M16 20V12H20V20M2 12L7 9H17L22 12ZM5 7Q11 5 12 2Q13 5 19 7ZM8 7V9M16 7V9M10 20V16Q12 13 14 16V20',
 treaty:'M3 21V3M4 4Q8 1 12 5L10 11Q7 8 4 10M21 21V3M20 4Q16 1 12 5L14 11Q17 8 20 10M7 17H17M10 14L7 17 10 20M14 14L17 17 14 20',
 scroll:'M6 3H20Q22 3 22 7H18Q18 3 20 3M18 7V18Q18 21 15 21H5Q2 21 2 17H12Q12 21 15 21M5 17V6Q5 3 7 3M8 8H15M8 12H13',
 gear:'M10 2H14L15 5L17 6L20 5L22 9L19 11V13L22 15L20 19L17 18L15 19L14 22H10L9 19L7 18L4 19L2 15L5 13V11L2 9L4 5L7 6L9 5ZM16 12A4 4 0 1 1 8 12A4 4 0 1 1 16 12',
 guide:'M12 20Q8 17 2 18V4Q8 3 12 6Q16 3 22 4V18Q16 17 12 20V6',
 duel:'M3 3L8 5L20 20M21 3L16 5L4 20M3 14L10 20M21 14L14 20M8 10L3 3M16 10L21 3',
 home:'M3 12H6M18 12H21M12 3V6M12 18V21M19 12A7 7 0 1 1 5 12A7 7 0 1 1 19 12M14 12A2 2 0 1 1 10 12A2 2 0 1 1 14 12',
 map:'M2 6L9 3L15 6L22 3V18L15 21L9 18L2 21ZM9 3V18M15 6V21',
 coin:'M22 12A10 10 0 1 1 2 12A10 10 0 1 1 22 12M9 9H15V15H9Z',
 rice:'M5 22L18 3M9 16Q4 16 4 10Q9 10 9 16M12 12Q7 10 8 5Q13 7 12 12M8 18Q13 14 16 18Q12 22 8 18M12 13Q17 9 20 13Q16 17 12 13M15 8Q14 3 20 2Q20 7 15 8',
 fan:'M12 18L2 9Q12 -2 22 9L12 18ZM12 18L7 6M12 18V4M12 18L17 6M10 20L14 16M14 20L10 16',
 sun:'M18 12A6 6 0 1 1 6 12A6 6 0 1 1 18 12M12 1V4M12 20V23M1 12H4M20 12H23M4 4L6 6M18 18L20 20M4 20L6 18M18 6L20 4',
 plus:'M4 12H20M12 4V20',minus:'M4 12H20',close:'M5 5L19 19M5 19L19 5'
};
const realmIcon=k=>`<svg viewBox="0 0 24 24" aria-hidden="true" class="realmIcon"><path d="${realmIcons[k]}" fill="none" stroke="currentColor" stroke-width="1.65" stroke-linecap="round" stroke-linejoin="round"/></svg>`;
const realmNotes=[],realmOpts={motion:true,numbers:true};
try{const prefs=JSON.parse(localStorage.getItem('cheonha.map.ui.v1'));for(const k of Object.keys(realmOpts))realmOpts[k]=prefs?.[k]!==false}catch{}
const calmMap=()=>!realmOpts.motion||matchMedia('(prefers-reduced-motion: reduce)').matches;
function realmSettings(){
 const check=(key,label,on)=>`<label>${label}<input type="checkbox" data-pref="${key}" ${on?'checked':''}></label>`;
 modal('환경 설정',`<div class="realmBox">${check('motion','타이틀·지도·모집·성장 움직임',realmOpts.motion)}${check('numbers','지도에 확인된 병력 표시',realmOpts.numbers)}
 ${window.__game.sound?check('audio','전투·모집·성장 효과음',window.__game.sound.on):''}
 <p class="sub">작은 축척에서는 성 이름만 표시합니다. 기기의 움직임 줄이기 설정이 우선합니다.</p><p class="bad" id="prefErr"></p></div>`,['닫기'],{onOpen:b=>{
  b.querySelectorAll('[data-pref]').forEach(el=>el.onchange=()=>{
   const k=el.dataset.pref;
   if(k==='audio'){window.__game.setSound({on:el.checked});return}
   realmOpts[k]=el.checked;$('#title').classList.toggle('still',!realmOpts.motion);
   try{localStorage.setItem('cheonha.map.ui.v1',JSON.stringify(realmOpts))}catch{$('#prefErr').textContent='이 기기에 설정을 저장하지 못했습니다.'}
  });
 }});
}
function realmGuide(){
 modal('천하통일 전장',`<article class="realmBox">
 <h3>성 하나에서 시작하는 ${SEASON_H}시간</h3>
 <p>무작위로 받은 성에서 출발해 ${CITY_DEF.length}개 성을 통일하세요. 시간이 끝나면 성을 가장 많이 차지한 군주가 승리합니다.</p>
 <h3>진군과 점령</h3><p>수도에 연결된 길을 따라 진군하세요. 이웃 성을 누르면 공격할 수 있습니다. 직접 지휘에서는 성문을 돌파하고 관청을 점령하세요.</p>
 <h3>내정과 보급</h3><p>턴 종료마다 한 시간이 지납니다. 도로로 이어진 아군 성은 식량을 공유합니다. 고립된 성은 비축분을 쓰고, 민심이 15 미만이면 반란이 일어날 수 있습니다.</p>
 <h3>동맹과 재기</h3><p>한 세력과 동맹을 맺을 수 있습니다. 마지막 성을 잃어도 유랑군으로 재기할 수 있습니다. 시즌이 끝나도 보유 장수와 성장은 유지됩니다.</p></article>`,['닫기']);
}
function realmChronicle(){
 const safe=t=>t.replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;');
 const n=counts(),lords=[0,1,2,3].sort((a,b)=>(n[b]||0)-(n[a]||0));
 modal('전황과 기록',`<div class="realmBox"><h3>시즌 ${W.season} · ${W.t}시간째</h3>
 ${lords.map(o=>`<div class="realmLine"><span><i style="background:${oColor(o)}"></i>${o?oName(o):'아군'} ${o&&allied(o)?' · 동맹':''}</span><b>${n[o]||0}개 성</b></div>`).join('')}
 ${W.boss?`<p class="bad">황건적 봉기 · ${W.cities[W.boss.city].name}</p>`:''}
 ${rwHistory()}
 <h3>최근 소식</h3>${realmNotes.slice().reverse().map(e=>`<p>${safe(e)}</p>`).join('')||'<p>이번 접속 중 새 소식이 없습니다.</p>'}</div>`,['닫기']);
}
// GPT · 국가 내정은 현재 시간의 보급망과 태수 상태만 읽는다.
function realmCities(){
 if(busy||W.over||scene!=='world'||!$('#modal').hidden)return;
 const own=mine(),nets=new Map(),capital=W.cities[W.capital];
 for(const c of own){
  if(nets.has(c.id))continue;
  const net=supply(c.id);
  for(const id of net.cp)nets.set(id,net);
 }
 const rows=own.map(c=>{
  const sp=nets.get(c.id),cut=capital?.owner===0&&!sp.cp.includes(W.capital);
  const falling=sp.net<0,empty=sp.stock+sp.net<=0,low=c.morale<30;
  const priority=c.rebel>0?0:empty?1:low?2:cut?3:falling?4:5;
  const notes=[];
  if(c.rebel>0)notes.push('반란 '+c.rebel+'시간 남음');
  else if(low)notes.push('반란 조짐');
  if(empty)notes.push('다음 턴 식량난');
  else if(falling)notes.push('약 '+Math.ceil(sp.eta)+'시간 뒤 식량 고갈');
  if(cut)notes.push('수도와 단절');
  return {c,sp,priority,cut,notes};
 });
 rows.sort((a,b)=>a.priority-b.priority||a.c.rebel-b.c.rebel||
  a.sp.eta-b.sp.eta||a.c.morale-b.c.morale||a.c.id-b.c.id);
 const groups=[
  ['all','전체',rows],
  ['risk','주의',rows.filter(r=>r.notes.length)],
  ['cut','고립',rows.filter(r=>r.cut)],
  ['vacant','태수 없음',rows.filter(r=>!r.c.gov)]
 ];
 const signed=n=>(n>0?'+':'')+(n!==0&&Math.abs(n)<1?n.toFixed(2):fmt(n));
 function cityRow({c,sp,priority,notes}){
  const gov=c.gov?govName(c.gov)+' · '+(govAway(c)||POLICY[c.policy||'bal'].n):'태수 없음';
  const mark=c.id===W.capital?'<small>수도</small>':'';
  return `<button type="button" class="adCity" data-fief="${c.id}" data-level="${priority<3?'urgent':notes.length?'watch':'safe'}">
   <span class="adTop"><b>${c.name}</b>${mark}<span>${gov}</span><i aria-hidden="true">›</i></span>
   <span class="adStats"><span>민심 <b>${Math.floor(c.morale)}</b></span><span>병력 <b>${fmt(c.troops)}</b></span><span>성벽 <b>Lv.${c.b.wall}</b></span></span>
   <span class="adFood">${realmIcon('rice')}${sp.cp.length>1?sp.cp.length+'개 성 공유':'자체 비축'} ${fmt(sp.stock)}<b>${signed(sp.net)}/시</b></span>
   ${notes.length?`<span class="adNotes">${notes.map(n=>`<span>${n}</span>`).join('')}</span>`:''}
  </button>`;
 }
 const tip=rows.length?'성을 선택하면 해당 성의 내정 관리로 이동합니다.':'유랑군으로 성을 점령하세요.';
 const controls=groups.map(([id,name,items])=>`<button type="button" data-ad="${id}" aria-pressed="${id==='all'}">${name}<b>${items.length}</b></button>`).join('');
 modal('국가 내정',`<section class="adBoard">
   <header>${realmIcon('city')}<b>보유 성 ${own.length}개</b><span>보급망 ${new Set(nets.values()).size}개</span></header>
   <nav aria-label="보유 성 필터">${controls}</nav>
   <div class="adList" aria-live="polite"></div>
   <small>${tip}</small></section>`,['닫기'],{onOpen:b=>{
   const list=b.querySelector('.adList'),filters=b.querySelectorAll('[data-ad]');
   function show(key){
    const items=groups.find(([id])=>key===id)[2];
    filters.forEach(t=>t.setAttribute('aria-pressed',String(t.dataset.ad===key)));
    list.innerHTML=items.map(cityRow).join('')||'<p>'+(own.length?'해당하는 성이 없습니다.':'아직 점령한 성이 없습니다.')+'</p>';
    list.scrollTop=0;
   }
   filters.forEach(t=>t.onclick=()=>show(t.dataset.ad));
   list.onclick=e=>{
    const el=e.target.closest('[data-fief]');if(!el)return;
    const id=Number(el.dataset.fief);
    if(W.cities[id]?.owner!==0)return;
    b.querySelector('.mbtns button').click();realmPick(id,true);
   };
   show('all');
 }});
}
function realmPick(id,manage=false){
 if(busy||W.over||!W.cities[id])return;
 sel=id;renderSide();const s=$('#side');s.scrollTop=0;
 if(manage&&$('#manage')){s.classList.add('expanded');$('#manage').textContent='접기';s.scrollTop=Math.max(0,s.querySelector('.fiefMore').offsetTop-64)}
 focusCity(W.cities[id],true);
}
function realmHome(){
 const id=W.wander?.at??(W.cities[W.capital]?.owner===0?W.capital:mine()[0]?.id);
 if(id==null)return;
 realmPick(id);
}
function realmOverview(){
 if(busy||W.over)return;
 closeSide();const top=$('#top').getBoundingClientRect().bottom,bottom=$('#rank').getBoundingClientRect().top;
 const xs=W.cities.map(c=>c.x),ys=W.cities.map(c=>c.y);
 const x0=Math.min(...xs),x1=Math.max(...xs),y0=Math.min(...ys),y1=Math.max(...ys);
 const z=Math.max(zMin(),Math.min((VW-72)/(x1-x0),(bottom-top-70)/(y1-y0),1.18));
 realmFly((x0+x1)/2,(y0+y1)/2+(VH-top-bottom)/(2*z),z);
}
function realmZoom(f){
 const z=clamp(camW.z*f,zMin(),2.4),s=$('#side'),y=($('#top').getBoundingClientRect().bottom+(s.hidden||(!portrait()&&VW>=680)?$('#rank'):s).getBoundingClientRect().top)/2;
 const x=!portrait()&&VW>=680&&!s.hidden?s.getBoundingClientRect().left/2:VW/2;
 realmFly(camW.x+(x-VW/2)*(1/camW.z-1/z),camW.y+(y-VH/2)*(1/camW.z-1/z),z);
}
let realmFlight=0;
function realmFly(x,y,z,animate=true){
 const ticket=++realmFlight,start=performance.now(),from={...camW};
 function frameAt(now){
  if(ticket!==realmFlight||scene!=='world')return;
  const u=animate&&!calmMap()?Math.max(0,1-Math.max(0,1-(now-start)/300)**3):1;
  camW.x=from.x+(x-from.x)*u;camW.y=from.y+(y-from.y)*u;camW.z=from.z+(z-from.z)*u;clampCam();
  if(u<1)requestAnimationFrame(frameAt);
 }
 frameAt(start);
}
