/* ---- turn ---- */
async function endTurn(){
 if(busy||W.over)return;busy=true;closeSide();
 const ev=[];
 econ();govStep();moraleStep(ev);aiTurn(ev);eventsStep(ev);
 for(const k in W.injured)if(--W.injured[k]<=0){delete W.injured[k];log(`${heroOf(k).name}이(가) 부상에서 회복했습니다.`,'g')}
 if(W.wander){const w=W.wander;w.troops+=150;w.food-=w.troops*.04;if(w.food<0){w.food=0;w.troops=Math.round(w.troops*.9)}}
 W.back=W.used;heroIds().forEach(k=>{if(W.hs?.[k]?.fat)addFat(k,-(govOf(k)?FAT.govRest:FAT.rest))});
 W.used={};W.sortied=false;W.hunted=false;W.cities.forEach(c=>{c.training=0;c.fresh=false});
 W.t++;
 renderWorldUI();
 await resolveEvents(ev);
}
async function resolveEvents(ev){
 while(ev.length){
  const {kind,id,attack,prev}=ev.shift(),c=W.cities[id];
  if(kind==='rebel')await rebellion(c);
  if(kind==='defense')await defendCity(c,attack,ev);
  if(kind==='boss'){await modal('월드 보스 출현',`<p>${c.name}에 <b>장각</b>과 황건적 5,200명이 봉기했습니다${prev>=0?` (${LORDS[prev].name}의 성)`:''}. 세 시간마다 이웃 성을 습격합니다.</p><p>토벌하면 금화 3,000과 함께 <b>여포</b>가 합류합니다.</p>`,['확인']);
   const offer=[1,2,3].filter(o=>W.cities.some(x=>x.owner===o)&&!W.elim[o]).sort((a,b)=>counts()[b]-counts()[a])[0];
   if(offer!==undefined)await allianceOffer(offer,'장각 토벌을 위해')}
 }
 for(let o=1;o<4;o++)if(!W.elim[o]&&!W.cities.some(c=>c.owner===o)){W.elim[o]=1;log(`${LORDS[o].name} 세력이 멸망했습니다.`);if(allied(o))W.alliance=null}
 busy=false;renderWorldUI();checkEnd();flushNotice();
}
// 시즌 결과를 저장하지 못했을 때, 지금 게임을 닫으면 어디로 돌아가는지 실제 저장 내용을 읽어서 알려 준다
function seasonEndWhere(endSaved){
 if(endSaved)return'시즌 마지막 상태는 저장되어 있습니다. 지금 게임을 닫아도 다음에 [이어하기]를 누르면 마지막 턴을 다시 하지 않고 시즌이 바로 마무리되며 보상을 한 번 받습니다.';
 let d=null;try{d=JSON.parse(localStorage.getItem(SAVE_KEY))}catch(e){}
 if(d&&d.v===1&&d.W&&!d.W.over&&d.W.season===W.season)return`시즌 마지막 상태도 저장하지 못했습니다. 마지막으로 저장된 지점은 <b>${d.W.t}시간째${d.battle?' 전투 중':''}</b>입니다. 지금 게임을 닫으면 [이어하기]가 그 지점으로 돌아가고, 그 뒤의 진행은 다시 해야 합니다.`;
 return'시즌 마지막 상태도 저장하지 못했고, 저장된 진행이 없습니다. 지금 게임을 닫으면 이번 시즌의 진행과 보상을 잃습니다.';
}
function checkEnd(){
 const n=counts();
 for(let o=0;o<4;o++)if((n[o]||0)===16){seasonEnd(o);return}
 if(W.t>SEASON_H)seasonEnd(null);
}
async function seasonEnd(unifier){
 if(W.over)return;
 // rev3 (GPT 교차 검증 4): 종료 조건에 닿은 상태를 정산 전에 바로 기록한다. renderWorldUI 가 예약한 자동 저장은
 // W.over 가 켜진 뒤에 돌아서 아무것도 쓰지 않으므로, 여기서 직접 쓴다. 이 기록에서 이어하면 마지막 턴을 다시 하지 않고 바로 정산된다.
 const endSnap=JSON.stringify({v:1,W,R,STATS,sel,seed,camW,camB,battle:null});
 const writeEnd=()=>{try{localStorage.setItem(SAVE_KEY,endSnap);return localStorage.getItem(SAVE_KEY)===endSnap}catch(e){return false}};
 let endSaved=writeEnd();
 W.over=true;   // rev2: 시즌 진행 저장은 영구 저장이 확인된 뒤에 지운다 (아래)
 const n=counts();const troopsOf=o=>W.cities.filter(c=>c.owner===o).reduce((a,c)=>a+c.troops,0)+(o===0&&W.wander?W.wander.troops:0);
 const rank=[0,1,2,3].map(o=>({o,n:n[o]||0,tr:troopsOf(o)})).sort((a,b)=>b.n-a.n||b.tr-a.tr);
 const my=rank.findIndex(r=>r.o===0);const bonus=GROW.seasonExp[my];
 // 시즌 정산 rev2 (GPT 교차 검증): 결과와 보상은 여기서 한 번만 계산한다. 이벤트는 저장이 확인된 뒤에 낸다.
 const lvB=Object.fromEntries(heroIds().map(k=>[k,R[k].lv])),expB=Object.fromEntries(heroIds().map(k=>[k,R[k].exp])),gid0=STATS.gseq||0; /* 연출 연결 rev2: 정산 전 상태 */
 const q=[];txq=q;let ups;try{ups=heroIds().filter(k=>gainExp(k,bonus))}finally{txq=null}
 const tixWin=RECRUIT_CFG.season[my]||0;STATS.recruitTix=recruitTix()+tixWin;   // 모집 rev1: 시즌 순위별 모집권
 const itemWin=grantSeason(my,W.t,unifier===0);const firstWin=itemFirsts();          // 성장 아이템 rev1: 시즌 보상과 최초 달성 보상(이 저장에 함께 들어간다)
 STATS.lastSeason=seasonReportBuild({unifier,rank,my,bonus,tixWin,itemWin,firstWin,lv0:lvB,exp0:expB,gid0}); /* 연출 연결 rev2: 정산 기록(이 저장에 함께 들어간다) */
 STATS.seasons++;if(my===0){STATS.wins++;STATS.bp=bpCount()+BP.rank1}STATS.best=Math.max(STATS.best,n[0]||0);
 // 영구 저장이 확인될 때까지 시즌 진행 저장을 지우지 않는다. 실패하면 같은 결과를 다시 저장할 뿐 다시 계산하지 않는다(보상 중복 없음).
 // 저장 전에 종료하면 영구 저장에는 보상이 없고 시즌 진행 저장이 남아 있으므로, 이어하기로 돌아와 한 번만 정산된다.
 // 저장 후에 종료하면 시즌 번호가 달라져 남은 시즌 진행 저장은 읽지 않는다(readCheckpoint).
 while(!saveRosterStrict()){
  if(!endSaved)endSaved=writeEnd();
  await modal('저장 실패',`<p>시즌 결과(순위와 보상)를 아직 저장하지 못했습니다. 저장 공간을 확인한 뒤 [저장 다시 시도]를 눌러 주세요.</p><p class="sub">결과와 보상은 이미 정해졌고 한 번만 반영됩니다.</p><p id="endWhere">${seasonEndWhere(endSaved)}</p>`,['저장 다시 시도']);
 }
 if(heroHold){const hq=heroHold.q;heroHold=null;heroErr='';hq.forEach(([t,d])=>BEV.emit(t,d))}  // 확인 중이던 장수 변경도 이 저장에 함께 들어갔다
 q.forEach(([t,d])=>BEV.emit(t,d));
 itemSync();BEV.emit('season:report',seasonReport()); /* 연출 연결 rev2: 저장이 확인된 뒤에만 낸다 */
 clearCheckpoint();
 const head=unifier!=null?(unifier===0?'천하통일!':`${LORDS[unifier].name}의 천하통일`):(my===0?'시즌 1위':'시즌 종료');
 await modal(head,`<p>${unifier!=null?`${oName(unifier)}이(가) 16개 성을 모두 차지했습니다.`:`${SEASON_H}시간이 지났습니다. 보유 성 수로 순위를 정합니다 (동률이면 총 병력).`}</p>
  <div class="scroll"><table><tr><th>순위</th><th>군주</th><th>성</th><th>병력</th></tr>${rank.map((r,i)=>`<tr${r.o===0?' style="color:var(--gold2)"':''}><td>${i+1}</td><td>${r.o===0?'나':LORDS[r.o].name}</td><td>${r.n}</td><td>${fmt(r.tr)}</td></tr>`).join('')}</table></div>
  ${itemWin.items&&itemText(itemWin.items)?`<p id="itemWin">성장 아이템 · ${itemText(itemWin.items)}</p>`:itemWin.short?`<p id="itemWin" class="sub">${ITEM_CFG.minTurn}시간을 채우지 못한 시즌이라 성장 아이템 보상은 없습니다.</p>`:''}${firstWin.map(([n,it])=>`<p class="itemFirst">최초 달성 · ${n}: ${itemText(it)}</p>`).join('')}
  <p>보상 · 모집권 ${tixWin}장 · 보유 장수 전원 경험치 +${bonus}${ups.length?` · 레벨 업: ${ups.map(k=>heroOf(k).name).join(', ')}`:''}</p><p class="sub">전장 영토와 건물은 초기화되고, 장수 레벨과 영입한 장수는 개인 영지에 남습니다.</p>`,['다음 시즌']);
 W=newWorld();sel=-1;showTitle();
}
expose({checkEnd});
