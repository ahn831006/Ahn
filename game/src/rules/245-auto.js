/* ---- 자동 전투 진행 rev1 (밸런스 시뮬레이션용) · tools/sim.cjs ----
   아군도 AI 로 움직여 전투 하나를 끝까지 진행한다. 실제 플레이에서는 쓰지 않는다. */
async function autoBattle(cfg){
 SIM.fast=true;B.skipCut=true;const stat={chain:{p:0,e:0},kills:{p:0,e:0},surprise:{p:0,e:0},rout:{p:0,e:0},desert:{p:0,e:0},leader:{p:0,e:0},duel:{n:0,win:0,lose:0}};
 const offs=[BEV.on('duel:end',e=>{stat.duel.n++;if(e.win>0)stat.duel.win++;else if(e.win<0)stat.duel.lose++}),BEV.on('chain',e=>stat.chain[e.unit.side==='e'?'e':'p']++),BEV.on('retreat',e=>{if(e.by)stat.kills[e.by.side==='e'?'e':'p']++}),BEV.on('attack',e=>{if(e.surprise||e.ambush)stat.surprise[e.attacker.side==='e'?'e':'p']++}),BEV.on('rout',e=>stat.rout[e.unit.side==='e'?'e':'p']++),BEV.on('desert',e=>stat.desert[e.unit.side==='e'?'e':'p']+=e.lost),BEV.on('leader:down',e=>stat.leader[e.side]++)];
 const done=runBattle(cfg);B.skipCut=true;const start={p:B.units.filter(u=>u.side==='p').reduce((a,u)=>a+u.troops,0),e:B.units.filter(u=>u.side==='e').reduce((a,u)=>a+u.troops,0)};
 let guard=0;
 while(!B.done&&guard++<200){
  if(B.phase==='p'){for(const u of B.units.filter(u=>u.side==='p'&&!u.dead&&!u.acted)){if(u.stun>0)continue;await aiAct(u);u.acted=true;if(checkBattle())break}
   if(!B.done)await endPlayerPhase()}
  else await sleep(0)}
 // 결과 창을 닫는다
 for(let i=0;i<50&&$('#modal').hidden;i++)await sleep(0);
 const btn=$('#mbox .mbtns button');if(btn)btn.click();
 const res=await done;offs.forEach(f=>f());SIM.fast=false;
 return{win:res.win,rounds:B.round,pLeft:res.pTroops/start.p,eLeft:res.eTroops/start.e,...stat}}
// 시뮬레이션용: 난수 씨앗을 직접 정한다 (적 부대를 만들기 전에 불러 같은 판이 똑같이 재현되게 한다)
function simSeed(n){seed=n}
expose({simSeed});
expose({autoBattle,runBattle,enemyGen,SIM});
