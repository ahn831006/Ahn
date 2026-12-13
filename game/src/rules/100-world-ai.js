/* ---- AI ---- */
function aiTurn(ev){
 for(let o=1;o<4;o++){
  const own=W.cities.filter(c=>c.owner===o);if(!own.length)continue;
  own.forEach(c=>c.troops=Math.min(7000,c.troops+Math.round(75*SIZE[c.size].mul+rnd()*40)));
  if(W.t>=6)own.forEach(c=>{const f=fortsOf(c),border=ADJ[c.id].some(n=>W.cities[n].owner!==o);if(border&&f.tower<FORT.tower.max&&rnd()<.06)f.tower++;else if(border&&W.t>=20&&!f.bastion&&rnd()<.02)f.bastion=1});
  const opts=[];
  for(const c of own){if(c.troops<1500)continue;for(const n of ADJ[c.id]){const t=W.cities[n];if(t.owner===o||t.owner===BOSS)continue;
   if(t.owner===0&&(W.t<5||allied(o)||W.truce[o]>0))continue;
   const def=t.troops*(1+.2*t.b.wall*(1-t.wallDmg))*fortMul(t);const send=Math.round(c.troops*.7);const sc=send-def+(t.owner===NEU?250:0)+(t.owner===0?120:0);if(send>def*1.1)opts.push({c,t,send,sc})}}
  if(!opts.length||rnd()>.65)continue;
  opts.sort((a,b)=>b.sc-a.sc);const {c,t,send}=opts[0];c.troops-=send;
  if(t.owner===0)ev.push({kind:'defense',id:t.id,attack:{o,send,from:c.id}});
  else{const was=t.owner;const r=autoResolve(send,t);if(r.win){fortsFall(t,Math.floor(fortsOf(t).tower/2));t.owner=o;t.troops=r.att;t.morale=50;log(`${LORDS[o].name}군이 ${oName(was)}의 ${josa(t.name,'을','를')} 점령했습니다.`)}else{c.troops+=r.att}}
 }
}
function autoResolve(att,t,bonus=1){
 const aP=att*bonus*(0.85+rnd()*.3),dP=t.troops*(1+.2*t.b.wall*(1-t.wallDmg))*govDefMul(t)*fortMul(t)*(0.85+rnd()*.3);
 if(aP>dP){t.wallDmg=Math.min(.8,t.wallDmg+.3);return{win:true,att:Math.max(200,Math.round(att*(1-.55*dP/aP)))}}
 t.troops=Math.max(100,Math.round(t.troops*(1-.5*aP/dP)));return{win:false,att:Math.round(att*.4)}
}
