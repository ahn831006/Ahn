// 장수 운영 화면. 저장과 모집 판정은 규칙 모듈만 수행한다.
const hallRank = grade => `<i class="hRank" data-grade="${grade}">${grade}</i>`;
const hallPercent = v => (v>0?'+':'')+Math.round(v*100)+'%';
function hallArt(x){
 const i=FACE[x.key];
 return SKILL_ART[x.art]
  ? `<img class="hPainting" src="${SKILL_ART[x.art]}" alt="">`
  : `<span class="hPortrait med face${i>=8?' extra':''}" style="--face:${faceStyle(i)}"></span>`;
}
function hallNotice(){
 const text=heroHold?HOLD_MSG:heroErr||heroNote;
 return text?`<div class="gmsg" role="status"><span class="${heroHold||heroErr?'bad':'good'}">${text}</span>
 ${heroHold?'<button id="gRetry" class="pri">저장 다시 시도</button>':''}</div>`:'';
}
// 성장 화면에 다녀와도 검색과 스크롤을 유지한다. 이 값은 영구 저장하지 않는다.
function hallCollection(root,b,ids,view){
 const seen=new Map();
 const heroes=ids.map(heroView).filter(Boolean);
 for(const v of heroes)seen.set(v.name,(seen.get(v.name)||0)+1);
 const order=['SSSS','SSS','SS','S','A','B'];
 const canGrow=v=>!!(v.free||v.picks||v.ivPending||v.awkReady&&awkItems());
 const filters={all:()=>true,grow:canGrow,ready:v=>heroStatus(v.id).sortie,locked:v=>v.lock};
 const sorters={base:null,lv:(a,b)=>b.lv-a.lv,grade:(a,b)=>order.indexOf(a.grade)-order.indexOf(b.grade),
  recent:(a,b)=>b.no-a.no,atk:(a,b)=>b.power.atk-a.power.atk};
 const host=root.querySelector('.hcOwned');
 host.innerHTML=`<div class="hcTools">
  <div class="hcSearch"><svg viewBox="0 0 24 24" aria-hidden="true"><circle cx="10" cy="10" r="6.5"/><path d="M15 15l6 6"/></svg>
   <input type="search" id="hcQuery" aria-label="장수 이름이나 병종, 기술 검색" placeholder="이름 · 병종 · 기술" maxlength="32" autocomplete="off"></div>
  <select id="hcSort" aria-label="장수 정렬"><option value="base">기본순</option><option value="lv">레벨순</option><option value="grade">등급순</option><option value="recent">최신순</option><option value="atk">공격순</option></select>
  <button id="hcLayout"></button>
  <div class="hcFilters">${[['all','전체'],['grow','성장 가능'],['ready','출진 가능'],['locked','잠금']].map(([key,text])=>`<button data-hc-filter="${key}">${text}</button>`).join('')}<output id="hcCount" aria-live="polite"></output></div>
 </div>
 <div class="hcDeck"></div>
 <div class="hcEmpty" hidden><p>조건에 맞는 장수가 없습니다.</p><button>검색과 필터 초기화</button></div>`;
 const find=s=>host.querySelector(s),deck=find('.hcDeck'),query=find('#hcQuery'),sort=find('#hcSort'),layout=find('#hcLayout');
 query.value=view.query;sort.value=view.sort;
 const cards=new Map();
 for(const v of heroes){
  const btn=document.createElement('button'),i=FACE[v.key],art=SKILL_ART[v.art];
  const hint=[v.status.label,v.status.fat&&!['tired','spent'].includes(v.status.code)?'피로 '+v.status.fat:''].filter(Boolean).join(' · ');
  const notices=[v.ivPending?'재설정 확인':'',v.picks?'특성 선택 '+v.picks:'',v.awkReady?(awkItems()?'각성 가능':'각성 가능 레벨 · 아이템 필요'):'',v.free?'능력치 +'+v.free:''].filter(Boolean);
  btn.className='hcCard';btn.dataset.grow=v.id;btn.dataset.grade=v.grade;
  btn.innerHTML=`<span class="hcPic">
    ${art?'<img alt="" decoding="async" loading="lazy">':`<span class="hcFace${i>=8?' extra':''}" style="--face:${faceStyle(i)}"></span>`}
    ${hallRank(v.grade)}<span class="hcClass">${v.clsName}</span>
    <span class="hcWho"><strong>${v.name}</strong><span>Lv.${v.lv}</span></span>
   </span>
   <span class="hcData">
    <span class="hcName"><strong>${v.name}</strong> ${hallRank(v.grade)}　Lv.${v.lv}</span>
    <span class="hcLine"><span>${v.skill.name}</span><small>${v.lock?'잠금 ':''}${seen.get(v.name)>1?'№'+v.no:''}</small></span>
    <span class="hcMeter" aria-label="${v.expNeed?'경험치 '+v.exp+' / '+v.expNeed:'최고 레벨'}"><i style="width:${v.expNeed?Math.min(100,100*v.exp/v.expNeed):100}%"></i></span>
    <span class="hcStats">공격 <b>${v.power.atk}</b>　방어 <b>${v.power.def}</b>${v.awk?`<em>${v.awk}차</em>`:''}</span>
    ${hint?`<span class="hcState">${hint}</span>`:''}
    ${notices.length?`<span class="hcReady">${notices.join(' · ')}</span>`:''}
   </span>`;
  if(art)btn.querySelector('img').src=art;
  btn.onclick=()=>growModal(v.id,{...view,top:b.scrollTop});
  cards.set(v.id,btn);
 }
 function update(){
  const match=view.query.replace(/\s/g,'');
  const rows=heroes.filter(v=>filters[view.filter](v)&&[v.name,v.clsName,v.skill.name].some(t=>t.replace(/\s/g,'').includes(match)));
  if(sorters[view.sort])rows.sort(sorters[view.sort]);
  deck.classList.toggle('hcCompact',view.list);
  layout.textContent=view.list?'카드':'목록';
  layout.setAttribute('aria-label',layout.textContent+' 보기로 전환');
  deck.replaceChildren(...rows.map(v=>cards.get(v.id)));
  host.querySelectorAll('[data-hc-filter]').forEach(t=>t.setAttribute('aria-pressed',t.dataset.hcFilter===view.filter));
  find('#hcCount').textContent=rows.length+'명';
  find('.hcEmpty').hidden=rows.length>0;
  // 긴 목록 아래쪽에서 검색해도 도구와 첫 결과가 함께 보인다.
  b.scrollTop=Math.min(b.scrollTop,host.getBoundingClientRect().top-b.getBoundingClientRect().top+b.scrollTop-55);
 }
 query.oninput=()=>{view.query=query.value;update()};
 sort.onchange=()=>{view.sort=sort.value;update()};
 layout.onclick=()=>{view.list=!view.list;update()};
 host.querySelectorAll('[data-hc-filter]').forEach(t=>t.onclick=()=>{view.filter=t.dataset.hcFilter;update()});
 find('.hcEmpty button').onclick=()=>{view.query=query.value='';view.filter='all';update()};
 update();
}

function rosterModal(tab='owned',scroll=0){
 if(heroHold){
  modal('저장 확인',hallNotice(),['닫기'],{onOpen:b=>{
   const go=()=>{if(!$('#modal').hidden&&b.querySelector('#gRetry')){growRefresh=null;rosterModal()}};
   growRefresh=go;
   b.querySelector('#gRetry').onclick=()=>retryHeroSave();
  }});
  return;
 }
 const f=recruitInfo(),ids=heroIds().filter(k=>!unconfirmedHero(k)),missing=ORDER.filter(k=>!ownedPerson(k));
 const tabs=[['owned','보유',ids.length],['missing','미보유',missing.length],['civil','문관',Object.keys(OFFICERS).filter(k=>!heroOf(k)).length]];
 const view=typeof scroll==='object'?scroll:{list:false,sort:'base',query:'',filter:'all',top:scroll};
 function render(b){
  const root=b.querySelector('.mbody');
  const rows=tab==='owned'?['<div class="hcOwned"></div>']:tab==='missing'?missing.map(k=>
   `<div class="hUnit">${medal(k)}<span><strong>${GENS[k].name}</strong> · ${CLS[GENS[k].cls].n}
   <small class="hLine">${claimed(k)?'조건 보상 수령 완료 · 모집으로 획득 가능':recruitText(k)}</small>
   <small class="hLine">${GENS[k].sk.name} · ${GENS[k].sk.desc}</small></span></div>`):
   Object.keys(OFFICERS).filter(k=>!heroOf(k)).map(k=>{const city=W&&govOf(k);
    return `<div class="hUnit">${govMedal(k)}<span><strong>${govName(k)}</strong>
    <small class="hLine">${OFFICERS[k].desc} · ${city?city.name+' 태수':'임명 가능'}</small></span></div>`});
  root.innerHTML=`<div class="hRoster">
   <button id="rcOpen"><span>장수 모집 <b>›</b><small>모집권 ${f.tix}장${f.unseen?' · 미확인 '+f.unseen+'건':''}</small></span>
    ${hallArt({art:'zhaoyun'})}</button>
   <nav>${tabs.map(([key,label,n])=>`<button data-list="${key}" aria-pressed="${tab===key}">${label} ${n}</button>`).join('')}</nav>
   ${rows.join('')||'<p>모든 장수를 모았습니다.</p>'}
   <p class="sub">보유 ${f.owned}/${f.cap}명 · 장수와 성장 기록은 다음 시즌에도 유지됩니다. 패배한 장수는 3시간 동안 쉽니다.</p>
  </div>`;
  root.querySelector('#rcOpen').onclick=()=>recruitModal();
  if(tab==='owned')hallCollection(root,b,ids,view);
  root.querySelectorAll('[data-list]').forEach(el=>el.onclick=()=>{tab=el.dataset.list;view.top=0;render(b)});
  b.scrollTop=view.top;
 }
 modal('개인 영지 · 장수','',['닫기'],{onOpen:render});
}
function hallGrowth(k){
 const v=heroView(k),p=v.power,g=heroOf(k);
 return `<section class="hGrowth">
    <div class="hBanner">${hallArt(v)}<div>
    <small>${v.clsName}  ·  Lv.${v.lv}${v.lock?'  ·  잠금':''}</small>
    <strong>${v.name} ${hallRank(v.grade)}</strong>
    <span>공격 ${p.atk}　방어 ${p.def}　이동 ${p.mv}</span>
    </div></div>
    <div class="hProgress"><span style="width:${v.expNeed?Math.min(100,100*v.exp/v.expNeed):100}%"></span></div>
    <div class="hCaption">보유 번호 ${v.no} <span>${v.expNeed?'경험치 '+v.exp+' / '+v.expNeed:'최고 레벨'}</span></div>
    <details><summary>${v.skill.name} · 기력 ${v.skill.cost}</summary><p>${v.skill.desc}</p>
    ${g.officer?'<p>태수 효과 · '+g.officer.desc+'</p>':''}</details>
   </section>`;
}
function hallStats(x){
 return `<div class="hStats">${IV.keys.map(k=>`<span>${IV.name[k]} <b class="${x.ivGrade[k]==='S'?'hMax':''}">${hallPercent(x.iv[k])}</b></span>`).join('')}</div>`;
}
function hallResult(batch,idx){
 const x=batch.results[idx],group=batch.n>1;
 return `<section class="hResult" data-bid="${batch.bid}" data-grade="${x.grade}">
  <div class="hCaption"><b>모집 결과 · ${batch.n}명</b>
   <small>모집 당시 능력치</small></div>
  <div class="hBanner ${group?'hCompact':''}">${hallArt(x)}
   <div><small>${x.rare?'희귀 변종 · ':''}${x.dup?'중복':'첫 영입'} · ${CLS[x.cls].n}</small>
   <strong>${x.name}</strong>${hallRank(x.grade)}</div>
  </div>
  ${hallStats(x)}
  ${group?`<div class="hPicks">${batch.results.map((v,i)=>`<button data-pick="${i}" aria-pressed="${idx===i}">
   ${v.rare?`<img class="med face" alt="" src="${SKILL_ART[v.art]}">`:medal(v.key)}
   <span>${v.name}<small>${v.dup?'중복':'첫 영입'}</small></span>${hallRank(v.grade)}</button>`).join('')}</div>`:''}
  <button id="rcSeen" class="pri">결과 확인</button>
 </section>`;
}
// 이벤트는 방금 저장된 묶음 번호만 전달한다. 능력치는 사본에서만 읽고, 재입장 시 연출은 생략한다.
function recruitModal(back=rosterModal){
 const fresh=new Set();
 let focus=0,showing=null,history=false,cancel=null;
 const off=BEV.on('recruit:result',e=>{fresh.add(e.bid)});
 function render(b){
  cancel?.();cancel=null;
  const mb=b.querySelector('.mbody'),f=recruitInfo(),pct=x=>Math.round(x*1000)/10+'%';
  const queue=heroHold?[]:recruitPending(),batch=queue[0],seen=history&&!heroHold?recruitLog().filter(v=>v.seen).reverse():[];
  const animate=batch&&fresh.delete(batch.bid)&&!matchMedia('(prefers-reduced-motion: reduce)').matches;
  if(showing!==batch?.bid){
   // 순서는 그대로 두고 희귀 변종과 높은 등급을 먼저 크게 보여 준다.
   const score=x=>(x.rare?10:0)+['B','A','S','SS','SSS','SSSS'].indexOf(x.grade);
   focus=batch?batch.results.reduce((best,x,i,arr)=>score(x)>score(arr[best])?i:best,0):0;
   showing=batch?.bid;
  }
  // 저장된 순서를 그대로 재생. 건너뛰기나 연출 종료는 결과 화면만 열고 확인 처리는 따로 한다.
  if(animate){
   mb.innerHTML='<div class="hHall"></div>';
   b.scrollTop=0;heroNote='';
   cancel=playRecruitReveal(mb.firstElementChild,batch,()=>render(b));
   return;
  }
  const draw=n=>!heroHold&&f.tix>=n&&f.owned+n<=f.cap&&f.unseen<RECRUIT_CFG.unseenCap?'':'disabled';
  const rate=`인물 ${f.pool.length}명이 같은 확률 · 능력치 한 칸이 +10%(S)일 확률 ${pct(f.rates.s)}, 그 밖의 값은 각 ${pct(f.rates.other)}. ${Object.entries(f.rates.variant).map(([key,p])=>GENS[VARIANTS[key].of].name+'는 '+pct(p)+' 확률로 '+VARIANTS[key].name).join(' · ')}`;
  // 저장 대기 중에는 메모리에 반영된 차감량과 인원을 확정값으로 표시하지 않는다.
  const balance=f.holding?'<p class="sub" id="rcHold">저장이 끝나면 모집 결과와 남은 모집권, 보유 장수 수를 표시합니다.</p>':
   `<div class="hCaption"><b>모집권 <span id="rcTix">${f.tix}</span>장</b> <span>보유 ${f.owned} / ${f.cap}명</span></div>`;
  mb.innerHTML=`<div class="hHall">${hallNotice()}${balance}
   ${batch?hallResult(batch,focus)+(queue.length>1?`<p>확인할 결과가 ${queue.length-1}건 더 있습니다.</p>`:''):`<div class="hBanner hCover">
    ${hallArt({art:'guanyu'})}<div><small>천하쟁패</small><strong>영웅을<br>맞이하라</strong><span>모집권 한 장에 장수 한 명</span></div></div>`}
   <div class="hDraw"><button id="rc1" ${draw(1)}>1회 모집<small>모집권 1장</small></button>
   <button id="rc10" class="pri" ${draw(10)}>10회 모집<small>모집권 10장</small></button></div>
   <p class="hInfo">${!f.holding&&f.owned+10>f.cap?'보관함의 빈자리만큼 모집할 수 있습니다. ':''}시즌 1~4위 보상으로 ${RECRUIT_CFG.season.join('·')}장, 월드 보스 토벌로 ${RECRUIT_CFG.boss}장을 얻습니다.</p>
   <div class="hRates"><b>모집 확률</b><p>${rate}</p></div>
   <button id="rcHistory" aria-expanded="${history}" ${heroHold?'disabled':''}>확인한 모집 기록 ${history?'−':'＋'}</button>
   ${history?(seen.map(v=>`<details><summary>제${v.bid}회 · ${v.n}명 · ${new Date(v.at).toLocaleDateString('ko-KR')}</summary>
    ${v.results.map(x=>`<div>${x.name} ${hallRank(x.grade)} ${hallStats(x)}</div>`).join('')}</details>`).join('')||'<p>아직 확인한 기록이 없습니다.</p>'):''}</div>`;
  heroNote='';
  const find=s=>mb.querySelector(s);
  if(heroHold){find('#gRetry').onclick=()=>{if(!retryHeroSave())render(b)};b.scrollTop=0;return}
  function pull(n){recruitDraw(n);history=false;render(b);b.scrollTop=0}
  find('#rc1').onclick=()=>pull(1);
  find('#rc10').onclick=()=>pull(10);
  find('#rcHistory').onclick=()=>{history=!history;render(b);find('#rcHistory').scrollIntoView({block:'start'})};
  if(!batch)return;
  mb.querySelectorAll('[data-pick]').forEach(el=>el.onclick=()=>{focus=+el.dataset.pick;render(b);b.scrollTop=0});
  find('#rcSeen').onclick=()=>{recruitSeen(batch.bid);render(b);b.scrollTop=0};
 }
 modal('장수 모집','',['돌아가기'],{onOpen:b=>{
  growRefresh=()=>{if(!$('#modal').hidden&&b.querySelector('.hHall'))render(b)};
  render(b);b.scrollTop=0;
 }}).then(()=>{cancel?.();off();growRefresh=null;back()});
}
