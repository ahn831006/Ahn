/* ---- 연쇄 행동 rev1 · docs/전투전술_설계.md ----
   자기 편 차례에 적 부대를 격파한 부대는 한 번 더 움직인다. 지정 장수는 한 번 더 공격까지 할 수 있다.
   부대마다 라운드당 1회. 연쇄 행동 중의 격파로는 다시 얻지 못한다(무한 연쇄 방지).
   u.killNow: 이번 행동에서 격파함 · u.chained: 이번 라운드에 이미 얻음 · u.chain: 지금 연쇄 행동 중('move' | 'attack') */
const CHAIN={on:true,attackers:['zhaoyun','machao','lubu','zhangliao']};
CHAIN.attackers.forEach(k=>{if(GENS[k])GENS[k].chain='attack'});
const chainKind=u=>u.key&&heroOf(u.key)?.chain==='attack'?'attack':'move';
// 행동을 마친 부대에 대해 부른다. 연쇄 행동을 얻었으면 true (그 부대는 아직 행동이 남았다).
function grantChain(u){
 if(u.chain){u.chain=null;u.killNow=false;return false}
 const ok=CHAIN.on&&!u.dead&&u.killNow&&!u.chained&&!B.done;u.killNow=false;if(!ok)return false;
 u.chained=true;u.chain=chainKind(u);u.moved=false;if(u.tr?.combo)u.mp=Math.min(100,u.mp+u.tr.combo);
 floatText(u.x,u.y,'연쇄!','#ffe594',-30);BEV.emit('chain',{unit:uref(u),kind:u.chain});return true}
const chainHint=u=>`${u.name}: 연쇄 행동! ${u.chain==='attack'?'한 번 더 움직이고 공격할 수 있습니다':'한 번 더 움직일 수 있습니다 (공격 불가)'}`;
expose({CHAIN,grantChain,attackTargetsFrom,finishAct,selectUnit,aiAct});
