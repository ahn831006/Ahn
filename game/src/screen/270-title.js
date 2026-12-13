/* ================= boot ================= */
function showTitle(){scene='title';
 pending=readCheckpoint();
 $('#resumeBtn').hidden=!pending;
 if(pending)$('#resumeBtn').textContent='이어하기 · '+pending.W.t+'시간'+(pending.battle?' · '+pending.battle.round+'라운드':'');
 $('#log').innerHTML='';['#top','#rank','#side','#mini','#bacts','#hint','#ucard'].forEach(s=>$(s).hidden=true);$('#title').hidden=false;
 $('#troster').innerHTML=ORDER.filter(k=>R[k].owned).map(k=>`<div>${medal(k,true)}<b>${GENS[k].name}</b>Lv${R[k].lv} · ${GENS[k].sk.name}</div>`).join('');
 $('#trec').textContent=STATS.seasons?`지난 기록 · ${STATS.seasons}시즌 참가, 1위 ${STATS.wins}회, 최다 보유 ${STATS.best}개 성`:'출발 성은 매 시즌 무작위로 정해집니다.';
 camW.z=zMin()*1.02;camW.x=520;camW.y=370}
$('#goBtn').onclick=async()=>{
 if(pending && await modal('새 시즌 시작','<p>저장된 전장 진행 상황을 덮어씁니다. 영입한 장수와 경험치는 유지됩니다.</p>',['취소','새로 시작'])!==1)return;
 pending=null;$('#title').hidden=true;scene='world';const c=W.cities[W.capital];sel=c.id;
 camW.z=clamp(Math.min(VW/700,VH/520),zMin(),1.6);camW.x=c.x+(VW>760?110/camW.z:0);camW.y=c.y+(VW>760?0:120/camW.z);clampCam();showWorldUI();
 log(`시즌 ${W.season} 시작 · 출발 성은 ${c.name}입니다. 이웃 성을 점령해 영토를 넓히세요.`,'g');
 log('도로로 이어진 아군 성끼리 식량을 공유합니다. 한 시간이 한 턴입니다.')};
let drawPractice;function frame(){try{if(!$('#duel').hidden)drawPractice();else if(scene==='world')drawWorld();else if(scene==='battle')drawBattle();else if(W)drawWorld(true)}catch(e){console.error(e)}requestAnimationFrame(frame)}
