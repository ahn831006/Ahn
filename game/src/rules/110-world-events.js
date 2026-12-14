/* ---- events: boss & raids ---- */
function eventsStep(ev){
 const t=W.t;
 if(t===8&&!W.eventsDone.boss){W.eventsDone.boss=1;
  const cand=W.cities.filter(c=>c.owner===NEU);const c=cand.length?pick(cand):pick(W.cities.filter(c=>c.owner!==0));
  const prev=c.owner;c.owner=BOSS;c.troops=5200;W.boss={city:c.id,next:t+3,hp:1};
  ev.push({kind:'boss',id:c.id,prev});
 }
 if(W.boss){const b=W.cities[W.boss.city];if(b.owner!==BOSS){W.boss=null}else{b.troops=Math.min(7000,b.troops+150);
  if(t>=W.boss.next){W.boss.next=t+3;const tg=ADJ[b.id].map(i=>W.cities[i]).filter(c=>c.owner!==BOSS);if(tg.length){const T=pick(tg);const send=Math.round(b.troops*.6);
   if(T.owner===0){b.troops-=send;ev.push({kind:'defense',id:T.id,attack:{o:BOSS,send,from:b.id}})}
   else{b.troops-=send;const r=autoResolve(send,T);if(r.win){log(`황건적이 ${josa(T.name,'을','를')} 약탈했습니다.`,'w');T.troops=Math.round(T.troops*.3)+300;T.morale=30}b.troops+=Math.round(r.att*.8)}}}}}
 if((t===14&&!W.eventsDone.r1)||(t===30&&!W.eventsDone.r2)){const k=t===14?'r1':'r2';W.eventsDone[k]=1;
  const n=counts();let lead=0;[1,2,3].forEach(o=>{if((n[o]||0)>(n[lead]||0))lead=o});
  const own=W.cities.filter(c=>c.owner===lead);if(own.length){const T=own.sort((a,b)=>k==='r1'?a.y-b.y:b.y-a.y)[0];
   const name=k==='r1'?'오환':'남만';W.raids.push({name,target:T.id,eta:t+3,troops:3200+W.t*30});
   log(`침공 예고 · ${name} 3,${k==='r1'?'2':'6'}00여 명이 ${T.name}(${oName(lead)}) ${k==='r1'?'북쪽':'남쪽'} 국경으로 3시간 뒤 들이닥칩니다.`,'w')}}
 for(const r of W.raids.slice()){if(t>=r.eta){W.raids.splice(W.raids.indexOf(r),1);const T=W.cities[r.target];
  if(T.owner===0)ev.push({kind:'defense',id:T.id,attack:{o:RAID,send:r.troops,raid:r.name}});
  else{const res=autoResolve(r.troops,T);if(res.win){const was=T.owner;T.owner=RAID;T.troops=res.att;log(`${r.name}이 ${oName(was)}의 ${josa(T.name,'을','를')} 함락했습니다.`,'w')}else log(`${T.name}이 ${r.name}의 침공을 막아냈습니다.`)}}}
 for(const k in W.truce)if(--W.truce[k]<=0)delete W.truce[k];
 if(W.allyCd>0)W.allyCd--;
}
async function allianceOffer(o,why){
 if(W.alliance){await modal('동맹 제안',`<p>${LORDS[o].name}이(가) ${why} 동맹을 제안했지만, 이미 ${LORDS[W.alliance.with].name}과(와) 동맹 중이라 받을 수 없습니다.</p><p class="sub">동맹은 한 군주당 동시에 한 곳만 맺을 수 있습니다.</p>`,['확인']);return}
 const i=await modal('동맹 제안',`<p>${medalRaw(LORDS[o].name[0],LORDS[o].color)} <b>${LORDS[o].name}</b>이(가) ${why} 동맹을 제안합니다.</p><p>동맹 중에는 서로 공격하지 않고, 보스 토벌전에 ${LORDS[o].name}의 장수 2명이 함께 싸웁니다. 성 개수는 합산하지 않습니다.</p>`,['동맹 체결','거절']);
 if(i===0){W.alliance={with:o,since:W.t};log(`${LORDS[o].name}과(와) 동맹을 맺었습니다.`,'g')}
 renderWorldUI();
}
async function defendCity(c,a,remaining=[]){
 if(c.owner!==0)return;
 const foe=a.raid||oName(a.o);
 const i=await modal(`${c.name} 방어전`,`<p><b>${foe}군 ${fmt(a.send)}명</b>이 ${josa(c.name,'을','를')} 공격합니다. 수비 병력 ${fmt(c.troops)} · 성벽 Lv${c.b.wall}${c.wallDmg>0?` (손상 ${Math.round(c.wallDmg*100)}%)`:''}.</p><p class="sub">직접 지휘하면 관청을 지키거나 적을 섬멸해야 합니다. 15라운드를 버티면 승리합니다.</p>`,['직접 지휘','자동 전투']);
 const foeGens=a.o===BOSS?[['장각','각',true],['장보','보'],['장량','량']]:a.o===RAID?[[a.raid+' 대인','만'],[a.raid+' 기병','기'],[a.raid+' 궁수','궁']]:lordGens(a.o);
 if(i===1){const r=autoResolve(a.send,c,1);W.fatigue+=2;
  if(r.win)loseCity(c,a.o===RAID?RAID:a.o,r.att,`${c.name}이(가) ${foe}군에 함락되었습니다.`);
  else{log(`${c.name} 방어 성공. 남은 수비 병력 ${fmt(c.troops)}.`,'g');if(a.from!=null&&W.cities[a.from].owner===a.o)W.cities[a.from].troops+=r.att}
  renderWorldUI();return}
 const avail=uniquePeople(heroIds().filter(k=>assignHeroes([k],'defend',a.o===BOSS).ok).sort((x,y)=>(c.gov===y)-(c.gov===x)||R[y].lv-R[x].lv)).slice(0,DEF_PARTY); // 같은 인물은 한 명만 (태수 우선, 레벨순). 명단이 정해진 뒤에 참전·피로를 적는다
 avail.forEach(k=>{hs(k).def=W.t;addFat(k,FAT.defend)});
 const n=Math.max(1,avail.length);const per=Math.floor(c.troops/n);
 const pu=avail.length?avail.map(k=>({key:k,troops:per})):[{generic:{name:'수비대장',h:'수',cls:'inf',atk:70,def:75,mv:4,rng:1,vis:4},troops:c.troops}];
 const ne=clamp(Math.ceil(a.send/1100),2,5);const eu=[];for(let j=0;j<ne;j++){const g=foeGens[j%foeGens.length];eu.push(enemyGen(g,Math.floor(a.send/ne),a.o===BOSS?BOSS:a.o===RAID?RAID:a.o,j===0&&g[2]))}
 const res=await runBattle({resume:{id:c.id,a,remaining},forts:{...fortsOf(c)},size:c.size,kind:'defense',title:`${c.name} 방어전`,pUnits:pu,eUnits:eu,wall:c.b.wall,wallDmg:c.wallDmg,maxRound:15});
 settleDefense(res,c,a);
}
function settleDefense(res,c,a){
 W.fatigue+=2;
 if(res.towers!=null)fortsOf(c).tower=Math.min(fortsOf(c).tower,res.towers);
 if(res.win){c.troops=Math.max(100,res.pTroops);c.wallDmg=res.wallDmg;log(`${c.name} 방어에 성공했습니다!`,'g');if(a.from!=null&&W.cities[a.from].owner===a.o)W.cities[a.from].troops+=res.eTroops}
 else{if(res.towers!=null)c.fortLeft=res.towers;loseCity(c,a.o,Math.max(300,res.eTroops),`${c.name}의 관청이 함락되었습니다.`,res.pTroops)}
 renderWorldUI();
}
function loseCity(c,o,troops,msg,survivors=0){
 if(c.gov){log(`${c.name} 태수 ${govName(c.gov)}이(가) 몸을 피했습니다.`);c.gov=null}
 fortsFall(c,c.fortLeft??Math.floor(fortsOf(c).tower/2));delete c.fortLeft;c.owner=o;c.troops=troops;c.morale=45;c.rebel=0;log(msg,'w');
 if(o===BOSS&&W.boss)W.boss.city=c.id;
 const own=mine();
 if(own.length){const to=own.sort((a,b)=>gdist(c.id,a.id)-gdist(c.id,b.id))[0];to.troops+=survivors;if(W.capital===c.id){W.capital=own.sort((a,b)=>SIZE[b.size].mul-SIZE[a.size].mul)[0].id;log(`수도를 ${W.cities[W.capital].name}(으)로 옮겼습니다.`)}}
 else{W.wander={at:c.id,troops:survivors,food:600};W.notice='wander';setTimeout(flushNotice,50)}
}
// 유랑군 안내 rev2 (GPT 교차 검증): 예전에는 50ms 뒤에 무조건 창을 띄워, 같은 때 뜨는 시즌 정산·저장 실패 창이나 다른 사건 창을 덮었다.
// 이제는 안내를 W.notice 에 걸어 두고, 다른 창이 없고 턴 처리가 끝났고 시즌이 끝나지 않았을 때만 띄운다.
// 띄우는 때: 턴 종료 처리의 끝, 출진 처리의 끝, 이어하기 직후, 그리고 성을 잃은 직후(조용할 때만).
function flushNotice(){
 if(!W||!W.notice)return false;
 if(W.over){W.notice=null;return false}                       // 시즌이 끝났으면 안내할 필요가 없다
 if(busy||scene!=='world'||!$('#modal').hidden)return false;   // 다른 창이나 처리가 있으면 기다린다
 const kind=W.notice;
 checkpoint();   // 창이 떠 있는 동안에는 자동 저장이 되지 않으므로, 띄우기 전에 지금 상태(안내가 걸린 채)를 저장한다. 이때 닫으면 이어하기에서 다시 안내한다
 W.notice=null;
 if(kind==='wander')modal('유랑군','<p>마지막 성을 잃었습니다. 하지만 전쟁은 끝나지 않았습니다.</p><p>남은 장수와 병력으로 <b>유랑군</b>을 이끌고 사냥과 의병 모집으로 힘을 모은 뒤, 이웃 성을 점령하면 영토 운영을 다시 시작합니다.</p>',['재기를 노린다']).then(()=>checkpoint());
 return true}
expose({flushNotice});
