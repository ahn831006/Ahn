// 타이틀 · 개인 정보 확인은 저장을 변경하지 않는다.
$('#tPrefs').innerHTML=realmIcon('gear');
$('#tPrefs').onclick=realmSettings;
$('#tGuide').onclick=realmGuide;
$('#tHeroes').onclick=()=>modal('보유 장수 · '+heroIds().length+'명',`<div class="titleHeroes">${$('#troster').innerHTML}</div>`,['닫기']);
for(const [id,icon] of [['tHeroes','heroes'],['duelBtn','duel'],['tGuide','guide']])$('#'+id).insertAdjacentHTML('afterbegin',realmIcon(icon));
$('#dawnSparks').innerHTML=Array.from({length:23},(_,i)=>`<i style="left:${(i*47)%100}%;animation-delay:-${i*.71}s;animation-duration:${5+i%6}s"></i>`).join('');
$('#title').classList.toggle('still',!realmOpts.motion);
/* ================= boot ================= */
function showTitle(){scene='title';realmNotes.length=0;
 pending=readCheckpoint();
 rwReset(STATS);
 $('#resumeBtn').hidden=!pending;
 $('#goBtn').textContent=pending?'새 시즌 시작':'천하통일 전장 입장';
 if(pending)$('#resumeBtn').textContent='이어하기 · '+pending.W.t+'시간'+(pending.battle?' · '+pending.battle.round+'라운드':'');
 $('#log').innerHTML='';['#top','#rank','#side','#mini','#bacts','#hint','#ucard'].forEach(s=>$(s).hidden=true);$('#title').hidden=false;
 $('#troster').innerHTML=heroIds().map(k=>`<div>${medal(k,true)}<b>${heroOf(k).name}</b>Lv${R[k].lv} · ${heroOf(k).sk.name}</div>`).join('');
 $('#trec').textContent=STATS.seasons?`지난 기록 · ${STATS.seasons}시즌 참가, 1위 ${STATS.wins}회, 최다 보유 ${STATS.best}개 성`:'출발 성은 매 시즌 무작위로 정해집니다.';
 if(rwLastSeason){
  const btn=document.createElement('button');
  btn.id='rwReview';btn.textContent='시즌 결과 다시 보기　›';
  btn.onclick=()=>rwOpenResult(rwLastSeason,true);
  $('#trec').appendChild(btn);
 }
 camW.z=zMin()*1.02;camW.x=520;camW.y=370}
$('#goBtn').onclick=async()=>{
 if(pending && await modal('새 시즌 시작','<p>저장된 전장 진행 상황을 덮어씁니다. 영입한 장수와 경험치는 유지됩니다.</p>',['취소','새로 시작'])!==1)return;
 pending=null;$('#title').hidden=true;scene='world';const c=W.cities[W.capital];sel=c.id;
 camW.z=portrait()?1.36:clamp(Math.min(VW/650,VH/420),1.08,1.6);
 showWorldUI();focusCity(c);
 log(`${c.name}에서 출발합니다. 이웃 성을 점령하세요.`,'g');
};
let drawPractice,lastWorldFrame=-Infinity;
function frame(now=performance.now()){try{if(!$('#duel').hidden)drawPractice();else if(scene==='world'&&estateRoot.hidden){if(now-lastWorldFrame>=30||ptrs.size){drawWorld();lastWorldFrame=now}}else if(scene==='battle')drawBattle();}catch(e){console.error(e)}requestAnimationFrame(frame)}
