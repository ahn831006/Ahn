/* ---- 기습·매복·방향 rev1 · docs/전투전술_설계.md ----
   u.hid: 자기 편 차례가 시작될 때 상대에게 보이지 않았는가 · u.hidF: 그때 숲에 있었는가 · u.fdx,u.fdy: 바라보는 방향
   일반 공격에만 적용한다. 필살기에는 적용하지 않는다. */
const TAC={surprise:.25,ambush:.4,flank:.15,rear:.3};
function setFace(u,dx,dy){if(!dx&&!dy)return;if(Math.abs(dx)>=Math.abs(dy)){u.fdx=Math.sign(dx);u.fdy=0}else{u.fdx=0;u.fdy=Math.sign(dy)}}
// 적이 아군 부대 u 를 보고 있는가. 숲에 있으면 2칸 안까지 와야 보인다(아군이 적을 볼 때와 같은 규칙).
function enemySees(u){const forest=T(u.x,u.y).t==='forest';
 return B.units.some(v=>{if(v.dead||v.side!=='e')return false;if(forest)return man(v.x,v.y,u.x,u.y)<=2;const r=v.vis+(T(v.x,v.y).h>0?2:0);return(v.x-u.x)**2+(v.y-u.y)**2<=r*r+1&&los(v.x,v.y,u.x,u.y)})}
// side 편 부대들의 은신 여부를 그 편 차례가 시작될 때 기록한다
function markHidden(side){B.units.forEach(u=>{if(u.dead)return;const mine=side==='e'?u.side==='e':u.side!=='e';if(!mine)return;u.hid=u.side==='e'?!unitVisible(u):!enemySees(u);u.hidF=u.hid&&T(u.x,u.y).t==='forest'})}
// 공격자 a 가 (ax,ay) 에서 d 를 칠 때의 방향: front 정면 · flank 측면 · rear 후방
function angleOf(d,ax,ay){if(d.fdx==null)return'front';const vx=ax-d.x,vy=ay-d.y,dot=vx*d.fdx+vy*d.fdy,cr=Math.abs(vx*d.fdy-vy*d.fdx);return Math.abs(dot)>cr?(dot<0?'rear':'front'):'flank'}
// 전술 보정. mul: 피해 배율, noCounter: 반격 없음, label: 화면에 띄울 말
function tac(a,d,ax=a.x,ay=a.y){
 const sur=!!a.hid&&!d.defend,ang=angleOf(d,ax,ay);let mul=1;const tags=[];
 const gt=a.grow?.tac||1; // 민첩: 기습·측면·후방의 추가 피해를 키운다
 const at=a.tr||{},dt=d.tr||{}; // 특성: 기습 숙련, 측후방 숙련, 경계
 if(sur){mul+=(a.hidF?TAC.ambush:TAC.surprise)*gt*(1+(at.sur||0))*(1-(dt.guard||0));tags.push(a.hidF?'매복':'기습')}
 if(ang==='rear'){mul+=TAC.rear*gt*(1+(at.flank||0));tags.push('후방')}else if(ang==='flank'){mul+=TAC.flank*gt*(1+(at.flank||0));tags.push('측면')}
 return{mul,noCounter:sur||ang==='rear',label:tags.join('·'),sur,ang}}
function dmgCalc(a,d,mul=1){
 const ta=T(a.x,a.y),td=T(d.x,d.y);let atk=a.atk*(ta.h>td.h?1.12:1)*morMul(a);let def=d.def*(1+tdef(td))*(d.defend?1.4:1)*bastionMul(d)*morMul(d);
 // 특성 rev1
 const at=a.tr||{},dt=d.tr||{};
 if(at.van&&B.round<=2)atk*=1+at.van;
 if(at.chase&&d.troops<d.max*.5)mul*=1+at.chase;
 if(at.ranged&&man(a.x,a.y,d.x,d.y)>d.rng)mul*=1+at.ranged;
 if(dt.wall&&d.defend)mul*=1-dt.wall;
 if(dt.last&&d.troops<d.max*.3)def*=1+dt.last;
 if(dt.terrain&&(td.t==='forest'||td.t==='hill'))def*=1+dt.terrain;
 let cb=1;if(a.cls==='cav'&&(d.cls==='str'||d.cls==='heal'||d.cls==='arc'))cb=1.2;if(a.cls==='inf'&&d.cls==='cav')cb=1.1;
 return Math.max(10,Math.round((a.troops*.2+60)*atk/def*mul*cb*(0.9+rnd()*.2)));
}
function hurt(d,n,src){
 const seen=unitVisible(d); // 보이지 않는 적은 맞아도 화면에 아무것도 띄우지 않는다 (전투 화면 rev2)
 n=Math.min(n,d.troops);d.troops-=n;hitFx(d,n,src,seen);if(seen)floatText(d.x,d.y,'-'+fmt(n),d.side==='e'?'#fff1c2':'#ff8a6c');
 BEV.emit('hit',{target:uref(d),src:uref(src),dmg:n,killed:d.troops<=0});
 if(d.troops>0&&n>=d.max*MORALE.bigHitRate)addMor(d,-MORALE.bigHit,'큰 피해');
 if(src){src.dmgDealt+=n;if(src.side!=='e')src.mp=Math.min(100,src.mp+6)}
 d.mp=Math.min(100,d.mp+4);
 if(d.troops<=0){d.dead=true;d.troops=0;if(seen)floatText(d.x,d.y,'퇴각','#ffd34d',-18);BEV.emit('retreat',{unit:uref(d),by:uref(src)});if(src&&src.side===B.phase)src.killNow=true;onUnitLost(d,src);if(d.side==='p')B.fallen.push(d);if(src&&src.key)src.kills=(src.kills||0)+1;
  if(d.side==='e'&&!unitVisible(d)){}}
}
function attackTargetsFrom(u,x,y){
 const out=[];if(u.chain==='move')return out; // 연쇄 행동(이동만)

 if(u.cls==='heal'){B.units.forEach(o=>{if(!o.dead&&!foe(o,u)&&o!==u&&man(x,y,o.x,o.y)<=u.rng&&o.troops<o.max)out.push({u:o,x:o.x,y:o.y})});return out}
 B.units.forEach(o=>{if(o.dead||!foe(o,u))return;const d=man(x,y,o.x,o.y);if(d<1||d>u.rng)return;if(u.side==='p'&&!unitVisible(o))return;out.push({u:o,x:o.x,y:o.y})});
 if(gateOwner()!==u.side&&!(gateOwner()==='p'&&u.side==='a'))B.gates.forEach(g=>{if(g.hp>0&&man(x,y,g.x,g.y)===1)out.push({g,x:g.x,y:g.y})});
 return out;
}
