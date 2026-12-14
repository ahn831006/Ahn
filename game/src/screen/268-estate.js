/* GPT · 개인 영지. 새 자원이나 건물 상태를 저장하지 않고 기존 조회·변경 창구를 쓴다. */
realmIcons.estate='M2 10Q7 10 12 4Q17 10 22 10L20 12H4ZM12 2V4M6 12V20M18 12V20M10 20V15H14V20M3 20H21M2 22H22M4 8L2 10M20 8L22 10';
realmIcons.stash='M3 8Q3 5 6 5H18Q21 5 21 8V19H3ZM3 11H21M7 5V19M17 5V19M11 10H13V14H11Z';
const estateRoot=$('#estate');
const estateUnder=['title','cv','side','rank','top','mini','orders'];
const estateBuildings=[
 ['keep','본성',53,18],['hall','장수관',22,36],['draw','모집소',80,40],
 ['train','훈련소',23,60],['forge','대장간',80,62]
];
$('#tEstate').insertAdjacentHTML('afterbegin',realmIcon('estate'));
$('#tEstate').onclick=openEstate;
function openEstate(){
 if(busy||scene==='battle'||W.over||!$('#modal').hidden||!estateRoot.hidden)return;
 estateUnder.forEach(id=>$('#'+id).inert=true);
 estateRoot.inert=false;estateRoot.hidden=false;
 estateRoot.innerHTML=`<div class="esView">
  <div class="esLand">
   <div class="esEmbers" aria-hidden="true">${Array.from({length:16},(_,i)=>`<i style="left:${(i*37)%96+2}%;top:${35+i*23%58}%;animation-delay:-${i*.61}s;animation-duration:${5+i%4}s"></i>`).join('')}</div>
   ${estateBuildings.map(([act,name,x,y])=>`<button class="esPlace" data-es="${act}" style="left:${x}%;top:${y}%"><span>${name}<i></i></span></button>`).join('')}
  </div>
 </div>
 <header>
  <button data-es="back" aria-label="영지 나가기">‹</button>
  <h2>개인 영지</h2>
  <button data-es="hall" aria-label="보유 장수">${realmIcon('heroes')}<b id="esCount"></b></button>
  <button data-es="draw" aria-label="모집권과 장수 모집">${rwIcon('recruitTix')}<b id="esTickets"></b></button>
 </header>
 <footer>
  <div class="esSummary"></div>
  <nav aria-label="영지 메뉴">
   <button data-es="collection">${realmIcon('heroes')}도감</button>
   <button data-es="stash">${realmIcon('stash')}보관함</button>
   <button data-es="record">${realmIcon('scroll')}전적</button>
   <button data-es="enter"></button>
  </nav>
 </footer>`;
 estateRoot.classList.toggle('esCalm',calmMap());
 estateRefresh();
 estateRoot.querySelector('[data-es=back]').focus({preventScroll:true});
}
function estateRefresh(){
 if(estateRoot.hidden)return;
 const world=scene==='world',old=world?W:pending?.W,info=recruitInfo();
 const f=heroHold?null:info;
 const trainable=heroHold?0:heroIds().filter(k=>R[k].free||R[k].ivPend||traitPicks(k)||awkReady(k)&&awkItems()).length;
 $('#esCount').textContent=f?f.owned+'/'+f.cap:'—';
 $('#esTickets').textContent=f?f.tix+'장':'—';
 $('#estate [data-es=enter]').textContent=world?'전장 복귀  ›':pending?'이어하기  ›':'전장 입장  ›';
 const summary=$('#estate .esSummary');
 summary.textContent=old?`제${old.season}시즌　·　${Math.min(SEASON_H,old.t)}시간　·　보유 성 ${old.cities.filter(c=>c.owner===0).length}개`:
  `제${STATS.seasons+1}시즌 출전 준비　·　수집 ${ORDER.filter(k=>ownedPerson(k)).length} / ${ORDER.length}명`;
 if(heroHold)summary.textContent='장수 변경 저장 확인 중 · 장수관에서 다시 시도';
 const labels={train:trainable,draw:f?.unseen};
 estateRoot.querySelectorAll('.esPlace').forEach(b=>{
  const n=labels[b.dataset.es],dot=b.querySelector('i');
  dot.hidden=!n;
  dot.textContent=n||'';
  dot.setAttribute('aria-label',b.dataset.es==='train'?'성장 가능 '+n+'명':'미확인 '+n+'건');
 });
}
function leaveEstate(){
 if(estateRoot.hidden)return;
 estateRoot.hidden=true;estateRoot.inert=false;estateRoot.replaceChildren();
 estateUnder.forEach(id=>$('#'+id).inert=false);
 if(scene==='title'&&!pending)showTitle();
 (scene==='title'?$('#tEstate'):$('#bEstate'))?.focus({preventScroll:true});
}
function estateEnter(){
 const title=scene==='title';
 leaveEstate();
 if(title)$(pending?'#resumeBtn':'#goBtn').click();
}
function estateRecords(keep){
 const w=scene==='world'?W:pending?.W;
 const complete=STATS.seasons||0;
 const data=[['완주',complete+'회'],['시즌 1위',(STATS.wins||0)+'회'],['최다 영토',(STATS.best||0)+'개 성']];
 const html=`<div class="esPanel"><div class="esCrest">${realmIcon('estate')}
  <b>${w?'제'+w.season+'시즌 · '+Math.min(SEASON_H,w.t)+'시간':'제'+(complete+1)+'시즌 출전 준비'}</b></div>
  <div class="esStats">${data.map(([k,v])=>`<span>${k}<strong>${v}</strong></span>`).join('')}</div>
  ${keep?`<p>${w?'이번 시즌에 보유한 성은 '+w.cities.filter(c=>c.owner===0).length+'개입니다.':'새 시즌은 무작위로 정해진 성 한 곳에서 시작합니다.'}</p>
  <p class="sub">장수와 성장 기록은 다음 시즌에도 이어집니다. 성과 방어 시설은 시즌마다 새로 시작합니다.</p>`:rwHistory()||'<p class="sub">첫 성장 아이템을 획득하면 여기에 기록됩니다.</p>'}
 </div>`;
 const action=keep?$('#estate [data-es=enter]').textContent:rwLastSeason?'지난 정산 보기':'';
 modal(keep?'본성':'군주 전적',html,action?[action,'닫기']:['닫기']).then(i=>{
  if(i===0&&action){if(keep)estateEnter();else rwOpenResult(rwLastSeason,true)}
 });
}
function estateStash(){
 const counts={...items(),bp:bpCount(),recruitTix:recruitTix()};
 const desc={recruitTix:'시즌 순위 보상과 월드 보스 토벌',bp:'시즌 1위, 성 점령 기회 보상과 월드 보스 토벌',
  awkItem:'시즌 누적 보상, 보스 누적 토벌과 최초 달성',ivTix:'시즌 순위 보상, 월드 보스 토벌과 최초 달성',
  resetTix:'시즌 1위와 첫 시즌 완주',rerollTix:'시즌 순위 보상, 견고한 성 점령과 월드 보스 토벌'};
 const html=Object.keys(rwTypes).map(k=>`<details class="esItem"><summary>${rwIcon(k)}<b>${rwTypes[k][0]}</b><strong>${counts[k]}${rwTypes[k][2]}</strong></summary>
 <p>${rwTypes[k][3]}</p><p class="sub">획득처 · ${desc[k]}</p></details>`).join('');
 modal('보관함',html,['닫기']);
}
function estateForge(){
 const w=scene==='world'?W:pending?.W;
 const row=c=>`<button data-work="${c.id}"><b>${rwText(c.name)}</b><span>방어탑 ${c.forts?.tower||0}/${FORT.tower.max}　보루 ${c.forts?.bastion||0}/${FORT.bastion.max}　›</span></button>`;
 const rows=w?.cities.filter(c=>c.owner===0).map(row).join('')||'';
 const html=`<div class="esPanel"><div class="esCrest">${rwIcon('bp')}<b>보유 설계도 ${bpCount()}장</b></div>
 <p>보루 하나에 설계도 ${FORT.bastion.bp}장과 금화 ${fmt(FORT.bastion.cost)}가 필요합니다. 방어탑은 금화 ${fmt(FORT.tower.cost)}로 지을 수 있습니다.</p>
 <p class="sub">${rows?'성을 선택하면 전장 내정의 방어 시설로 이동합니다.':w?'성을 점령하면 방어 시설을 지을 수 있습니다.':'전장에 입장한 뒤 성 내정에서 방어 시설을 지을 수 있습니다.'}</p>
 <div class="esWorks">${rows}</div></div>`;
 modal('대장간 · 성 방어 시설',html,['닫기'],{onOpen:b=>b.querySelectorAll('[data-work]').forEach(t=>t.onclick=()=>{
  b.querySelector('.mbtns button').click();
  estateAction('work',Number(t.dataset.work));
 })});
}
async function estateAction(action,city){
 if(estateRoot.hidden||!$('#modal').hidden)return;
 if(action==='back'){leaveEstate();return}
 if(heroHold){rosterModal();return}
 if(action==='enter'){estateEnter();return}
 if(action==='keep'||action==='record'){estateRecords(action==='keep');return}
 if(action==='forge'){estateForge();return}
 if(action==='stash'){estateStash();return}
 // 저장된 전장의 부상·태수·참전 상태를 읽기 전에는 장수 변경을 시작하지 않는다.
 if(scene==='title'&&pending){
  const inBattle=!!pending.battle;
  const message=inBattle?'전투를 마치고 지도에서 영지를 열면 장수를 관리할 수 있습니다.':
    '저장된 시즌을 이어서 엽니다. 영지에서 나가면 해당 전장으로 돌아갑니다.';
  if(await modal('진행 중인 시즌',`<p>${message}</p>`,['취소',inBattle?'전투 이어하기':'이어하고 열기'])!==1)return;
  estateEnter();
  if(inBattle||scene!=='world'||W.over||!$('#modal').hidden)return;
  openEstate();
 }
 if(action==='work'){
  if(scene!=='world'||W.cities[city]?.owner!==0)return;
  leaveEstate();realmPick(city,true);
  $('#side [data-fort]')?.scrollIntoView({block:'center'});
 }else if(action==='draw')recruitModal(estateRefresh);
 else if(action==='train')rosterModal('owned',{list:true,sort:'lv',filter:'grow',query:'',top:0});
 else rosterModal(action==='collection'?'missing':'owned');
}
estateRoot.onclick=e=>{
 const t=e.target.closest('[data-es]');if(t)estateAction(t.dataset.es);
};
estateRoot.onkeydown=e=>{if(e.key==='Escape'&&$('#modal').hidden)leaveEstate()};
new MutationObserver(()=>{
 if(estateRoot.hidden)return;
 estateRoot.inert=!$('#modal').hidden;
 if($('#modal').hidden)estateRefresh();
}).observe($('#modal'),{attributes:true,attributeFilter:['hidden']});
