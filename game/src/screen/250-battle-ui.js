/* ---- battle UI ---- */
function showBattleUI(){document.body.classList.add('inb');['#side','#rank'].forEach(s=>$(s).hidden=true);$('#mini').hidden=false;$('#bacts').hidden=false;$('#hint').hidden=false;$('#top').hidden=false;renderBTop();renderActs();hideUnit();
 if(portrait()){
  setHint(objText());
  if(B.round===1&&!B.units.some(u=>u.acted))frameArmy(true);
  else if(!B.units.some(u=>u.side==='p'&&!u.dead&&onScreen(u.x,u.y)))frameArmy();
 }
}
function hideBattleUI(){document.body.classList.remove('inb');['#mini','#bacts','#hint','#ucard'].forEach(s=>$(s).hidden=true)}
function showWorldUI(){$('#top').hidden=false;$('#rank').hidden=false;renderWorldUI()}
function renderBTop(){const ph=B.phase==='p'?'아군 차례':B.phase==='a'?'동맹 차례':'적군 차례';const gt=B.gates.map(g=>g.hp>0?`${Math.round(g.hp/g.max*100)}%`:'파괴').join('·');
 $('#top').innerHTML=`<span class="binfo"><span class="ttl"><span class="axis">${defending()?'↓ 수비':'↑ 진격'}</span>${B.cfg.title}</span><span class="bsub"><span class="chip phase ${B.phase}"><b>${B.round}/${B.maxRound}</b> <span class="roundWord">라운드 · </span>${ph}</span>${B.gates.length?`<span class="chip gates"><span class="roundWord">성</span>문 <b>${gt}</b></span>`:''}</span></span><span class="sp"></span><button id="bSkip">연출 ${B.skipCut?'끔':'켬'}</button><button id="bSnd" class="${SND.on?'':'off'}" aria-pressed="${SND.on}">소리</button><button class="warn" id="bRet">후퇴</button><button class="pri" id="bEndP" ${B.phase!=='p'?'disabled':''}>턴 종료 ▸</button>`;
 $('#bSkip').onclick=()=>{B.skipCut=!B.skipCut;renderBTop()};
 $('#bSnd').onclick=()=>{sndCtx();soundModal()};
 $('#bEndP').onclick=endPlayerPhase;
 $('#bRet').onclick=async()=>{if(B.phase!=='p'||B.anim||B.done)return;const i=await modal('후퇴','<p>전투를 포기하고 남은 병력을 데리고 물러납니까?</p>',['후퇴','계속 싸운다']);if(i===0)endBattle(false)};
}
function renderActs(lock){const el=$('#bacts');const u=B.selU;
 if(lock||B.phase!=='p'||B.done){el.innerHTML='';return}
 if(!u||B.state==='idle'||B.state==='info'){const left=B.units.filter(o=>!o.dead&&o.side==='p'&&!o.acted).length;el.innerHTML=`<button id="nx" ${left?'':'disabled'}>다음 부대 (${left})</button>`;const nx=$('#nx');if(nx)nx.onclick=()=>{const n=B.units.find(o=>!o.dead&&o.side==='p'&&!o.acted);if(n){centerOn(n.x,n.y);selectUnit(n)}};return}
 const step=B.state==='move'&&portrait()?forwardTile(u):null;
 const tg=attackTargetsFrom(u,u.x,u.y);const sk=u.chain==='move'?null:u.sk;
 if(B.state==='move'||B.state==='act'){el.innerHTML=`${step?`<button id="advance">${defending()?'↓':'↑'} 전진</button>`:''}<button id="aA" ${tg.length?'':'disabled'}>${u.cls==='heal'?'치료':'공격'}</button>${sk?`<button id="aS" class="pri" ${u.mp>=sk.cost?'':'disabled'}>${sk.name} <small>${sk.cost}</small></button>`:''}<button id="aD">방어</button><button id="aW">대기</button><button id="aC">${u.moved?'이동 취소':'선택 해제'}</button>`;
  if(step)$('#advance').onclick=()=>{if(B.selU===u&&B.state==='move'&&!B.anim&&B.phase==='p')doMove(u,...step)};
  $('#aA').onclick=()=>{B.state='attack';B.hl.clear();tg.forEach(t=>B.hl.set(t.x+','+t.y,u.cls==='heal'?'h':'a'));setHint(u.cls==='heal'?'치료할 아군을 고르세요':'공격할 대상을 고르세요');renderActs()};
  if(sk)$('#aS').onclick=enterSkill;
  $('#aD').onclick=()=>{u.defend=true;floatText(u.x,u.y,'방어','#9fd3ff');finishAct(u)};
  $('#aW').onclick=()=>finishAct(u);$('#aC').onclick=cancelSel;return}
 if(B.state==='attack'||B.state==='skill'){const fire=B.state==='skill'&&(sk.type==='self'||sk.type==='revive'||(sk.type==='area'&&B.preview));
  el.innerHTML=`${fire?`<button class="pri" id="aF">${sk.name} 발동</button>`:''}<button id="aB">뒤로</button>`;
  if(fire)$('#aF').onclick=()=>fireSkill(u,B.preview?B.preview[0]:u.x,B.preview?B.preview[1]:u.y);
  $('#aB').onclick=()=>{B.preview=null;openActions()}}
}
function showUnit(u){const c=$('#ucard');c.hidden=false;const col=u.key?heroOf(u.key).c:u.color;
 c.innerHTML=`<div class="hd">${medalRaw(u.h,col)}<div><div class="nm" style="color:${u.side==='e'?'#ff9b84':u.side==='a'?'#9fc2ff':'var(--gold2)'}">${u.name}${u.lv?` <small style="font-size:12px;color:var(--mut)">Lv${u.lv}</small>`:''}</div><div class="cl">${u.side==='e'?'적군':u.side==='a'?'동맹군':'아군'} · ${CLS[u.cls].n} · 이동 ${u.mv} · 사거리 ${u.rng} · 시야 ${u.vis}${u.stun?' · <span class="bad">기절</span>':''}${u.defend?' · 방어 태세(기습 무효)':''}${u.side!=='e'&&u.hid&&B.phase==='p'?' · <span class="good">은신</span>':''}</div><div class="quick">병력 ${fmt(u.troops)} · 사기 ${morOf(u)} · 기력 ${u.mp}</div></div><button class="more" aria-expanded="false">상세</button></div>
 <div class="row"><span>병력</span><span>${fmt(u.troops)} / ${fmt(u.max)}</span></div><div class="bar"><i style="width:${u.troops/u.max*100}%;${u.side==='e'?'background:var(--red)':''}"></i></div>
 <div class="row"><span>사기</span><span>${morOf(u)} · ${morState(u)}${morMul(u)!==1?` (공·방 ${morMul(u)>1?'+':''}${Math.round((morMul(u)-1)*100)}%)`:''}</span></div>
 <div class="row"><span>기력</span><span>${u.mp} / 100</span></div><div class="bar mp"><i style="width:${u.mp}%"></i></div>
 <div class="row st"><span>공격 ${Math.round(u.atk)}</span><span>방어 ${Math.round(u.def)}</span><span>지형 ${({plain:'평지',road:'도로',forest:'숲 (은폐·방어+20%)',hill:'고지 (시야+2)',town:'시가지',office:'관청 (방어+25%)',bridge:'다리',rubble:'잔해'})[T(u.x,u.y).t]||''}</span></div>
 ${u.sk?`<div class="sk"><b>${u.sk.name}</b> · 기력 ${u.sk.cost} · ${u.sk.desc}</div>`:''}`;crest(u);
 c.classList.remove('expanded');
 const more=c.querySelector('.more');
 more.onclick=()=>{const open=c.classList.toggle('expanded');more.setAttribute('aria-expanded',String(open));more.textContent=open?'접기':'상세'};
}
function hideUnit(){$('#ucard').hidden=true}
function setHint(t){$('#hint').textContent=t}
