/* ---- turn flow ---- */
async function endPlayerPhase(){
 if(B.done||B.phase!=='p'||B.anim)return;cancelSel();
 if(checkBattle(true))return;
 B.phase='a';BEV.emit('phase',{side:'a'});renderActs(true);setHint('동맹군 행동 중…');
 for(const u of B.units.filter(u=>u.side==='a'&&!u.dead)){await aiAct(u);if(checkBattle())return}
 B.phase='e';markHidden('e');BEV.emit('phase',{side:'e'});setHint('적군 행동 중…');renderBTop();await turnBanner('적군 차례','#ff9a85');
 for(const u of B.units.filter(u=>u.side==='e')){if(u.dead)continue;u.defend=false;await aiAct(u);if(checkBattle())return}
 towerFire();if(checkBattle())return;
 if(checkBattle(false,true))return;
 B.round++;
 if(B.round>B.maxRound){endBattle(B.cfg.kind==='defense');return}
 roundMorale();if(checkBattle())return;
 // round start
 for(let y=0;y<B.N;y++)for(let x=0;x<B.N;x++){const t=T(x,y);if(t.fire>0){const o=unitAt(x,y);if(o){hurt(o,Math.round(o.max*.08));}t.fire--;
  if(t.fire>0)DIRS.forEach(([dx,dy])=>{const nx=x+dx,ny=y+dy;if(inB(nx,ny)&&T(nx,ny).t==='forest'&&T(nx,ny).fire===0&&rnd()<.35)T(nx,ny).fireNext=2})}}
 for(let y=0;y<B.N;y++)for(let x=0;x<B.N;x++){const t=T(x,y);if(t.fireNext){t.fire=t.fireNext;t.fireNext=0}}
 B.units.forEach(u=>{if(u.dead)return;u.acted=false;u.moved=false;u.chained=false;u.chain=null;u.killNow=false;if(u.side!=='e')u.defend=false;u.mp=Math.min(100,Math.round(u.mp+15*(u.grow?.mp||1)+(u.tr?.medit||0)));if(u.side==='p'&&u.stun>0){u.stun--;u.acted=true}});
 if(checkBattle())return;
 computeVision();markHidden('p');B.phase='p';BEV.emit('round:start',{round:B.round});BEV.emit('phase',{side:'p'});const f0=B.units.find(o=>!o.dead&&o.side==='p'&&!o.acted);if(f0&&!onScreen(f0.x,f0.y))centerOn(f0.x,f0.y);renderBTop();renderActs();setHint(objText());checkpoint();turnBanner('아군 차례','#9df2c8',`${B.round} / ${B.maxRound} 라운드`);
}
function objText(){const k=B.cfg.kind;const g=B.gates.filter(g=>g.hp>0).length;
 if(k==='siege')return g===2?`목표: 성문 하나를 부수고 관청 점령 · ${B.round}/${B.maxRound}라운드`:`목표: 관청(금색 깃발) 점령 · ${B.round}/${B.maxRound}라운드`;
 if(k==='defense')return`목표: 관청 사수 · ${B.maxRound}라운드까지 ${B.maxRound-B.round+1}라운드 남음`;
 return`목표: 장각 격파 · ${B.round}/${B.maxRound}라운드`}
function checkBattle(endOfPlayer,endOfEnemy){
 if(B.done)return true;const k=B.cfg.kind;const alive=s=>B.units.filter(u=>!u.dead&&u.side===s);
 if(!alive('p').length){endBattle(false);return true}
 if(k==='boss'&&!B.units.some(u=>u.boss&&!u.dead)){endBattle(true);return true}
 if(!alive('e').length){if(k==='siege'){/* must still take office */}else{endBattle(true);return true}}
 if(k==='siege'&&endOfPlayer){const o=unitAt(2,2);if(o&&o.side==='p'){endBattle(true);return true}}
 if(k==='defense'&&endOfEnemy){const o=unitAt(2,2);if(o&&o.side==='e'){endBattle(false);return true}}
 return false}
async function endBattle(win){
 if(B.done)return;B.done=true;BEV.emit('battle:end',{win,kind:B.cfg.kind,round:B.round,units:B.units.map(uref)});$('#top').hidden=true;B.hl.clear();renderActs(true);setHint(win?'승리!':'패배…');
 const pu=B.units.filter(u=>u.side==='p');const fled=B.fled||{p:0,e:0};const pTroops=pu.filter(u=>!u.dead).reduce((a,u)=>a+u.troops,0)+fled.p;const eTroops=B.units.filter(u=>u.side==='e'&&!u.dead).reduce((a,u)=>a+u.troops,0)+fled.e;
 /* 붕괴로 물러난 장수는 다치지 않는다 */const dead=pu.filter(u=>u.dead&&u.key&&!u.routed).map(u=>u.key);const ups=[];
 pu.forEach(u=>{if(!u.key)return;const e=Math.round((u.dmgDealt/8+(u.kills||0)*60+(win?50:15))*GROW.battleExpMul);if(gainExp(u.key,e))ups.push(heroOf(u.key).name);u.expGain=e});saveRoster();
 const g=B.gates.length?Math.min(...B.gates.map(g=>g.hp/g.max)):1;
 await sleep(600);
 await modal(win?'승리':'패배',`<p>${B.cfg.title} · ${B.round}라운드</p><div class="scroll"><table><tr><th>장수</th><th>병력</th><th>경험치</th></tr>${pu.map(u=>`<tr><td>${u.name}${u.routed?' <span class="bad">붕괴</span>':u.dead?' <span class="bad">부상</span>':''}</td><td>${fmt(u.troops)} / ${fmt(u.max)}</td><td>${u.key?'+'+u.expGain:'-'}</td></tr>`).join('')}</table></div>${ups.length?`<p class="good">레벨 업: ${ups.join(', ')}</p>`:''}${dead.length?'<p class="sub">퇴각한 장수는 3시간 동안 부상으로 쉬고, 장수와 장비는 잃지 않습니다.</p>':''}`,['전략 지도로']);
 B.skipCutSaved=B.skipCut;scene='world';hideBattleUI();$('#top').hidden=false;$('#rank').hidden=false;
 B.resolve({win,pTroops,eTroops,dead,wallDmg:B.gates.length?clamp(1-g,0,.9):0,towers:B.cfg.kind==='boss'?null:towersAlive().length});
}
