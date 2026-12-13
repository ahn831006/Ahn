/* ---- turn ---- */
async function endTurn(){
 if(busy||W.over)return;busy=true;closeSide();
 const ev=[];
 econ();govStep();moraleStep(ev);aiTurn(ev);eventsStep(ev);
 for(const k in W.injured)if(--W.injured[k]<=0){delete W.injured[k];log(`${GENS[k].name}이(가) 부상에서 회복했습니다.`,'g')}
 if(W.wander){const w=W.wander;w.troops+=150;w.food-=w.troops*.04;if(w.food<0){w.food=0;w.troops=Math.round(w.troops*.9)}}
 W.back=W.used;ORDER.forEach(k=>{if(R[k].owned&&W.hs?.[k]?.fat)addFat(k,-(govOf(k)?FAT.govRest:FAT.rest))});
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
 busy=false;renderWorldUI();checkEnd();
}
function checkEnd(){
 const n=counts();
 for(let o=0;o<4;o++)if((n[o]||0)===16){seasonEnd(o);return}
 if(W.t>SEASON_H)seasonEnd(null);
}
async function seasonEnd(unifier){
 if(W.over)return;W.over=true;clearCheckpoint();
 const n=counts();const troopsOf=o=>W.cities.filter(c=>c.owner===o).reduce((a,c)=>a+c.troops,0)+(o===0&&W.wander?W.wander.troops:0);
 const rank=[0,1,2,3].map(o=>({o,n:n[o]||0,tr:troopsOf(o)})).sort((a,b)=>b.n-a.n||b.tr-a.tr);
 const my=rank.findIndex(r=>r.o===0);const bonus=[400,250,150,80][my];
 const ups=ORDER.filter(k=>R[k].owned&&gainExp(k,bonus));
 STATS.seasons++;if(my===0){STATS.wins++;STATS.bp=bpCount()+BP.rank1}STATS.best=Math.max(STATS.best,n[0]||0);saveRoster();
 const head=unifier!=null?(unifier===0?'천하통일!':`${LORDS[unifier].name}의 천하통일`):(my===0?'시즌 1위':'시즌 종료');
 await modal(head,`<p>${unifier!=null?`${oName(unifier)}이(가) 16개 성을 모두 차지했습니다.`:`${SEASON_H}시간이 지났습니다. 보유 성 수로 순위를 정합니다 (동률이면 총 병력).`}</p>
  <div class="scroll"><table><tr><th>순위</th><th>군주</th><th>성</th><th>병력</th></tr>${rank.map((r,i)=>`<tr${r.o===0?' style="color:var(--gold2)"':''}><td>${i+1}</td><td>${r.o===0?'나':LORDS[r.o].name}</td><td>${r.n}</td><td>${fmt(r.tr)}</td></tr>`).join('')}</table></div>
  <p>보상 · 보유 장수 전원 경험치 +${bonus}${ups.length?` · 레벨 업: ${ups.map(k=>GENS[k].name).join(', ')}`:''}</p><p class="sub">전장 영토와 건물은 초기화되고, 장수 레벨과 영입한 장수는 개인 영지에 남습니다.</p>`,['다음 시즌']);
 W=newWorld();sel=-1;showTitle();
}

