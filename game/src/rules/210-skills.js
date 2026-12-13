/* ---- skills ---- */
function skillArea(u,sk,tx,ty){
 const a=[];
 if(sk.type==='self'){for(let y=u.y-sk.r;y<=u.y+sk.r;y++)for(let x=u.x-sk.r;x<=u.x+sk.r;x++){if(!inB(x,y)||(x===u.x&&y===u.y))continue;if(sk.r===2&&man(x,y,u.x,u.y)>2)continue;a.push([x,y])}}
 else if(sk.type==='line'){const dx=Math.sign(tx-u.x),dy=Math.sign(ty-u.y);for(let i=1;i<=sk.len;i++){const x=u.x+dx*i,y=u.y+dy*i;if(!inB(x,y))break;const t=T(x,y).t;if(t==='wall'||(t==='gate'&&gateAt(x,y)))break;a.push([x,y])}}
 else if(sk.type==='area'){for(let y=ty-sk.r;y<=ty+sk.r;y++)for(let x=tx-sk.r;x<=tx+sk.r;x++){if(!inB(x,y))continue;if(sk.shape==='dia'&&man(x,y,tx,ty)>sk.r)continue;a.push([x,y])}}
 return a;
}
async function doSkill(u,tx,ty){
 const sk=u.sk;u.mp-=sk.cost;BEV.emit('skill',{unit:uref(u),skill:{name:sk.name,type:sk.type},tx,ty});await cutscene(u);if(unitVisible(u))floatText(u.x,u.y,sk.name,'#ffdb76',-15);
 if(sk.type==='self'){const a=skillArea(u,sk);B.fx.push({k:'ring',x:u.x,y:u.y,r:sk.r,t0:now(),dur:700,c:sk.stun?'#f3d98f':'#ff5a3a'});await sleep(250);
  for(const [x,y] of a){const o=unitAt(x,y);if(o&&foe(o,u)){hurt(o,dmgCalc(u,o,sk.mul),u);if(sk.stun&&!o.dead){o.stun=sk.stun;floatText(o.x,o.y,'기절','#f3d98f',-16)}}}}
 else if(sk.type==='line'){const a=skillArea(u,sk,tx,ty);B.fx.push({k:'dragon',pts:[[u.x,u.y],...a],t0:now(),dur:900});await sleep(420);
  for(const [x,y] of a){const o=unitAt(x,y);if(o&&foe(o,u))hurt(o,dmgCalc(u,o,sk.mul),u);const g=gateAt(x,y);if(g)hitGate(g,u,1.2)}}
 else if(sk.type==='multi'){const o=unitAt(tx,ty);for(let i=0;i<sk.hits&&o&&!o.dead;i++){await lunge(u,tx,ty,i);hurt(o,dmgCalc(u,o,sk.mul),u);await sleep(120)}}
 else if(sk.type==='area'){const a=skillArea(u,sk,tx,ty);B.fx.push({k:'fire',tiles:a,t0:now(),dur:800});await sleep(300);
  for(const [x,y] of a){const o=unitAt(x,y);if(o&&foe(o,u))hurt(o,dmgCalc(u,o,sk.mul),u);const t=T(x,y);if(!['water','wall','gate'].includes(t.t))t.fire=Math.max(t.fire,sk.burn+(u.tr?.fire||0))}}
 else if(sk.type==='revive'){const f=B.fallen.filter(o=>o.dead&&o!==u);
  if(f.length){const o=f[f.length-1];const spots=[];for(let r=1;r<=3&&!spots.length;r++)for(let y=u.y-r;y<=u.y+r;y++)for(let x=u.x-r;x<=u.x+r;x++)if(passable(x,y)&&!unitAt(x,y)&&man(x,y,u.x,u.y)<=r)spots.push([x,y]);
   if(spots.length){o.dead=false;o.troops=Math.round(o.max*.4);[o.x,o.y]=spots[0];o.fx=o.x;o.fy=o.y;o.acted=true;o.stun=0;B.fallen.splice(B.fallen.indexOf(o),1);B.fx.push({k:'heal',x:o.x,y:o.y,t0:now(),dur:900});floatText(o.x,o.y,'복귀!','#7fe0a8')}}
  else B.units.forEach(o=>{if(!o.dead&&!foe(o,u)&&man(o.x,o.y,u.x,u.y)<=2){const n=Math.round(o.max*.3);o.troops=Math.min(o.max,o.troops+n);B.fx.push({k:'heal',x:o.x,y:o.y,t0:now(),dur:900});floatText(o.x,o.y,'+'+fmt(n),'#7fe0a8')}})}
 else if(sk.type==='bolt'){const tg=B.units.filter(o=>!o.dead&&foe(o,u)).sort((a,b)=>man(a.x,a.y,u.x,u.y)-man(b.x,b.y,u.x,u.y)).slice(0,3);
  for(const o of tg){B.fx.push({k:'bolt',x:o.x,y:o.y,t0:now(),dur:500});await sleep(160);hurt(o,dmgCalc(u,o,sk.mul),u)}}
 await sleep(500);
}
function hitGate(g,u,mul=1){const n=Math.round((u.troops*.2+60)*u.atk/60*mul*(0.9+rnd()*.2));g.hp=Math.max(0,g.hp-n);floatText(g.x,g.y,'성문 -'+fmt(n),'#ffb27a');BEV.emit('gate:hit',{gate:B.gates.indexOf(g),x:g.x,y:g.y,dmg:n,hp:g.hp,max:g.max,by:uref(u)});
 if(u.side!=='e')u.mp=Math.min(100,u.mp+6);
 if(g.hp<=0){B.m[g.y][g.x]=mkTile('rubble');B.m[g.y][g.x].ex=1;floatText(g.x,g.y,'성문 돌파!','#f3d98f',-20);BEV.emit('gate:break',{gate:B.gates.indexOf(g),x:g.x,y:g.y,by:uref(u)});log(B.cfg.kind==='defense'?'성문이 부서졌습니다! 관청을 지키세요.':'성문을 돌파했습니다! 관청을 점령해야 성이 넘어옵니다.',B.cfg.kind==='defense'?'w':'g');computeVision()}}
async function doAttack(a,tg){
 setFace(a,tg.x-a.x,tg.y-a.y);
 await lunge(a,tg.x,tg.y);
 if(tg.g){hitGate(tg.g,a);return}
 const d=tg.u;
 if(a.cls==='heal'){const n=Math.round(d.max*.15*(a.grow?.heal||1)*(1+(a.tr?.heal||0)));d.troops=Math.min(d.max,d.troops+n);a.mp=Math.min(100,a.mp+8);floatText(d.x,d.y,'+'+fmt(n),'#7fe0a8');BEV.emit('heal',{healer:uref(a),target:uref(d),amount:n});B.fx.push({k:'heal',x:d.x,y:d.y,t0:now(),dur:800});return}
 const tc=tac(a,d);if(tc.label)floatText(d.x,d.y,tc.label+'!','#f3d98f',-34);
 BEV.emit('attack',{attacker:uref(a),target:uref(d),angle:tc.ang,surprise:tc.sur&&!a.hidF,ambush:tc.sur&&!!a.hidF,mul:tc.mul,noCounter:tc.noCounter,label:tc.label});
 hurt(d,dmgCalc(a,d,tc.mul),a);morOnAttack(d,tc);a.hid=false;a.hidF=false;await sleep(180);
 const dist=man(a.x,a.y,d.x,d.y);
 if(!d.dead)setFace(d,a.x-d.x,a.y-d.y);
 if(!tc.noCounter&&!d.dead&&d.stun<=0&&d.rng>=dist&&d.cls!=='heal'){BEV.emit('counter',{attacker:uref(d),target:uref(a)});await lunge(d,a.x,a.y);hurt(a,dmgCalc(d,a,.5),d)}
}
