/* ---- AI ---- */
function distField(u,goals){const N=B.N,d=new Float32Array(N*N).fill(1e9);const q=[];goals.forEach(([x,y])=>{d[y*N+x]=0;q.push([x,y])});
 while(q.length){let bi=0;for(let i=1;i<q.length;i++)if(d[q[i][1]*N+q[i][0]]<d[q[bi][1]*N+q[bi][0]])bi=i;const [x,y]=q.splice(bi,1)[0];const cd=d[y*N+x];
  for(const [dx,dy] of DIRS){const nx=x+dx,ny=y+dy;if(!inB(nx,ny))continue;const c=tcost(u,nx,ny);if(c>=99)continue;if(cd+c<d[ny*N+nx]){d[ny*N+nx]=cd+c;q.push([nx,ny])}}}return d}
async function aiAct(u){
 await aiActOnce(u);
 if(!B.done&&grantChain(u)){await sleep(120);await aiActOnce(u,u.chain==='move');grantChain(u)}
}
async function aiActOnce(u,moveOnly){
 if(u.dead||B.done)return;
 if(MORALE.on&&!moveOnly&&morOf(u)<MORALE.shaken&&u.stun<=0&&rnd()<.5){u.defend=true;if(unitVisible(u))floatText(u.x,u.y,'재정비','#9fe0ff');await sleep(120);return}
 if(u.stun>0){u.stun--;floatText(u.x,u.y,'기절','#f3d98f');await sleep(150);return}
 const R_=reach(u,true);const tiles=R_.tiles;const hostiles=B.units.filter(o=>!o.dead&&foe(o,u));
 if(!hostiles.length&&!B.gates.some(g=>g.hp>0&&gateOwner()!==u.side))return;
 const k=B.cfg.kind;
 // alert state for guards
 if(u.guard&&!u.alert){if(hostiles.some(h=>man(h.x,h.y,u.x,u.y)<=6||(h.x<=8&&h.y<=8))||B.gates.some(g=>g.hp<=0))u.alert=true}
 const vis=()=>u.side!=='e'||unitVisible(u);
 // skill
 if(!moveOnly&&u.sk&&u.mp>=u.sk.cost){const sk=u.sk;let use=false,tx=u.x,ty=u.y;
  if(sk.type==='bolt')use=hostiles.some(h=>man(h.x,h.y,u.x,u.y)<=9);
  else if(sk.type==='self')use=skillArea(u,sk).filter(([x,y])=>{const o=unitAt(x,y);return o&&foe(o,u)}).length>=2;
  if(use){if(vis()&&!onScreen(u.x,u.y)){panTo(u.x,u.y);await panWait()}await doSkill(u,tx,ty);return}}
 // attack options
 let best=null;
 if(!moveOnly)for(const [x,y] of tiles){const tg=attackTargetsFrom(u,x,y);for(const t of tg){let sc;
  if(t.g)sc=k==='defense'||(k==='siege'&&u.side!=='e')?160:0;else{const tc=tac(u,t.u,x,y),est=dmgCalc(u,t.u,tc.mul);sc=est+(est>=t.u.troops?600:0)+tdef(T(x,y))*120-(!tc.noCounter&&t.u.rng>=man(x,y,t.x,t.y)?dmgCalc(t.u,u,.5)*.4:0)+(t.u.boss?100:0)}
  if(u.guard&&!u.alert&&!t.g)sc-=0;if(!best||sc>best.sc)best={x,y,t,sc}}}
 if(u.guard&&!u.alert)best=best&&man(best.x,best.y,u.x,u.y)<=1?best:null;
 if(best&&best.sc>0){const p=R_.path(best.x,best.y);const show=vis()||B.vis[best.y*B.N+best.x];if(show&&!onScreen(best.x,best.y)){panTo(best.x,best.y);await panWait()}await moveAnim(u,p);if(vis()||unitVisible(best.t.u||u)){await attackCmd(u,best.t)}else await attackCmd(u,best.t);await sleep(120);return}
 // move toward goal
 let goals;
 if(u.guard&&!u.alert)return;
 if(k==='defense'&&u.side==='e'){const g=B.gates.filter(g=>g.hp>0);goals=g.length&&!B.gates.some(g=>g.hp<=0)?g.flatMap(g=>DIRS.map(([dx,dy])=>[g.x+dx,g.y+dy]).filter(([x,y])=>passable(x,y)&&(x>8||y>8))):[[2,2]]}
 else if(k==='siege'&&u.side!=='e'){const open=B.gates.some(g=>g.hp<=0);goals=open?[[2,2],...hostiles.map(h=>[h.x,h.y])]:B.gates.flatMap(g=>DIRS.map(([dx,dy])=>[g.x+dx,g.y+dy]).filter(([x,y])=>passable(x,y)&&(x>8||y>8)))}
 else goals=hostiles.map(h=>[h.x,h.y]);
 if(!goals.length)return;
 const df=distField(u,goals);let bt=null,bv=1e9;for(const [x,y] of tiles){const v=df[y*B.N+x];if(v<bv){bv=v;bt=[x,y]}}
 if(bt&&!(bt[0]===u.x&&bt[1]===u.y)){const p=R_.path(bt[0],bt[1]);if(vis()&&!onScreen(bt[0],bt[1])){panTo(bt[0],bt[1]);await panWait()}await moveAnim(u,p);
  if(u.cls!=='arc'&&rnd()<.3)u.defend=true;await sleep(60)}
}
