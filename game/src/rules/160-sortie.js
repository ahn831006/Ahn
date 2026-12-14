/* ---- sortie ---- */
async function sortie(tid,fromId,wander){
 if(busy)return;const T=W.cities[tid];
 const org=wander?[]:originsFor(tid);if(!wander&&!org.length)return;
 let from=fromId!=null&&org.some(o=>o.id===fromId)?fromId:(org.length?org.sort((a,b)=>b.troops-a.troops)[0].id:null);
 const pool=()=>wander?W.wander.troops:Math.max(0,W.cities[from].troops-W.cities[from].training-200);
 const gens=heroIds().filter(k=>!unconfirmedHero(k)&&!(T.owner===BOSS&&heroOf(k).bossTwin));let chosen=uniquePeople(gens.filter(k=>heroStatus(k).sortie).sort((a,b)=>R[b].lv-R[a].lv)).slice(0,MAX_PARTY);let amt=Math.min(pool(),4800);
 const known=T.scout>=W.t||ADJ[tid].some(n=>W.cities[n].owner===0)||wander;
 const body=()=>`${wander?'':`<p>출발 <select id="sFrom">${org.map(o=>`<option value="${o.id}" ${o.id===from?'selected':''}>${o.name} (출진 가능 ${fmt(Math.max(0,o.troops-o.training-200))})</option>`).join('')}</select></p>`}
  <p>대상 <b>${T.name}</b> · ${oName(T.owner)} · 수비 ${known?fmt(T.troops):'?'} · 성벽 Lv${T.b.wall}${known&&fortText(T)?' · '+fortText(T):''}${T.wallDmg?` (손상 ${Math.round(T.wallDmg*100)}%)`:''}</p>
  <p style="margin-bottom:2px">장수 선택 (최대 ${MAX_PARTY}명)</p><div class="chips" id="sGen">${gens.map(k=>{const hst=heroStatus(k),st=hst.sortie?'':hst.label,note=hst.sortie&&hst.label?' · '+hst.label:'';const gc=govOf(k);return`<span class="gchip ${chosen.includes(k)?'on':''} ${st?'off':''}" data-k="${k}">${medal(k)}<span>${heroOf(k).name} <small>Lv${R[k].lv} ${CLS[heroOf(k).cls].n}${st?' · '+st:note}${gc?' · '+gc.name+' 태수':''}</small></span></span>`}).join('')}</div>
  <p style="margin-bottom:2px">병력 <b id="sAmt">${fmt(amt)}</b> <small class="sub" id="sPer"></small></p><input type="range" id="sRng" min="0" max="${pool()}" step="100" value="${amt}">
  <p class="sub" id="sCost"></p>`;
 const upd=b=>{const per=chosen.length?Math.floor(amt/chosen.length):0;b.querySelector('#sAmt').textContent=fmt(amt);b.querySelector('#sPer').textContent=chosen.length?`장수당 ${fmt(per)}`:'장수를 고르세요';
  const govs=chosen.map(govOf).filter(Boolean);b.querySelector('#sCost').innerHTML=`식량 ${fmt(amt*.15)} 소모 · 전쟁 피로도 +6${W.fatigue+6>40?' <span class="bad">(민심 하락 구간)</span>':''}${govs.length?`<br><span class="bad">${govs.map(c=>c.name).join('·')} 태수가 출진해 이번 시간 내정이 멈춥니다</span>`:''}`};
 const wire=b=>{b.querySelectorAll('.gchip').forEach(ch=>ch.onclick=()=>{const k=ch.dataset.k;if(ch.classList.contains('off'))return;if(chosen.includes(k))chosen=chosen.filter(x=>x!==k);else if(chosen.length<MAX_PARTY)chosen.push(k);ch.classList.toggle('on',chosen.includes(k));upd(b)});
  const r=b.querySelector('#sRng');r.oninput=()=>{amt=+r.value;upd(b)};
  const f=b.querySelector('#sFrom');if(f)f.onchange=()=>{from=+f.value;b.querySelector('.mbody').innerHTML=body();amt=Math.min(pool(),amt);wire(b)};upd(b)};
 const i=await modal(T.owner===BOSS?'장각 토벌':'출진',body(),['직접 지휘','자동 전투','취소'],{onOpen:wire,validate:i=>i===2||(chosen.length>0&&amt>=200&&assignHeroes(chosen,'sortie',T.owner===BOSS).ok)});
 if(i===2)return;
 if(!assignHeroes(chosen,'sortie',T.owner===BOSS).ok||amt>pool()){log('편성할 수 없는 장수나 병력이 있어 출진을 취소했습니다.','w');return}
 if(!wander&&!takeFood(from,amt*.15)){log('보급망의 식량이 부족합니다.','w');return}
 const lowFood=wander?W.wander.food<amt*.15:supply(from).stock<amt*.15; // 출진 뒤 남은 식량이 한 번 더 나갈 만큼도 안 되면 사기가 낮다
 if(!commitTroops(from,wander,amt)){log('출진할 병력이 모자랍니다.','w');return}
 if(wander)W.wander.food=Math.max(0,W.wander.food-amt*.15);
 W.sortied=true;W.fatigue+=6;const tired=chosen.filter(k=>fatMul(k)<1).length;chosen.forEach(k=>{W.used[k]=1;addFat(k,FAT.sortie)});closeSide();
 const per=Math.floor(amt/chosen.length);
 let res;
 if(i===1){const bonus=(1+chosen.reduce((a,k)=>a+.025*R[k].lv,0)/chosen.length+.05*chosen.length)*(1-(1-FAT.mul)*tired/chosen.length);
  const r=autoResolve(amt,T,T.owner===BOSS?bonus*.8:bonus);res={win:r.win,pTroops:r.win?r.att:Math.round(r.att),eTroops:T.troops,wallDmg:T.wallDmg,dead:r.win?[]:[pick(chosen)],auto:true};
  if(r.win)chosen.forEach(k=>gainExp(k,GROW.autoWinExp))}
 else{const isBoss=T.owner===BOSS;
  const pu=chosen.map(k=>({key:k,troops:per}));
  const nd=clamp(Math.ceil(T.troops/(isBoss?1200:900)),1,5);const eu=[];
  const pool2=isBoss?[['장각','각',true],['장보','보'],['장량','량'],['황건 두령','황'],['황건 두령','황']]:T.owner>=1&&T.owner<4?lordGens(T.owner):T.owner===RAID?[['이민족 대인','만'],['기병','기'],['궁수','궁']]:T.owner===REBEL?[['반란 두목','란'],['폭도','민']]:[['수비장','수'],['부장','부'],['궁병장','궁']];
  for(let j=0;j<nd;j++){const g=pool2[j%pool2.length];eu.push(enemyGen(g,isBoss&&j===0?Math.round(T.troops*.4):Math.floor(T.troops*(isBoss?.6:1)/(isBoss?Math.max(1,nd-1):nd)),T.owner,isBoss&&j===0))}
  const au=isBoss&&W.alliance?lordGens(W.alliance.with).slice(0,2).map(g=>({g,troops:1200,o:W.alliance.with})):[];
  res=await runBattle({resume:{tid,from,wander,amt},lowFood,forts:{...fortsOf(T)},size:T.size,kind:isBoss?'boss':'siege',title:isBoss?`${T.name} 장각 토벌전`:`${T.name} 공성전`,pUnits:pu,eUnits:eu,aUnits:au,wall:T.b.wall,wallDmg:T.wallDmg,maxRound:isBoss?18:20});}
 await settleSortie(res,{tid,from,wander,amt});
}
async function settleSortie(res,{tid,from,wander,amt}){
 const T=W.cities[tid];
 res.dead.forEach(k=>W.injured[k]=3);
 W.fatigue+=Math.max(0,(amt-res.pTroops)/400);
 if(res.win){const was=T.owner;const wasBoss=was===BOSS;const wallLv0=T.b.wall;
  if(wander)W.wander=null;
  fortsFall(T,res.towers??Math.floor(fortsOf(T).tower/2));
  T.owner=0;T.troops=Math.max(200,res.pTroops);T.wallDmg=res.wallDmg;T.morale=45;T.rebel=0;T.fresh=true;T.food=Math.max(T.food,600);
  if(!mine().some(c=>c.id===W.capital&&c.owner===0))W.capital=T.id;
  {const sg=grantStrong(T,wallLv0);if(sg){saveRoster();log(`견고한 성을 점령해 ${itemText(sg)}을(를) 얻었습니다.`,'g')}}
  if(wasBoss){W.boss=null;W.gold+=3000;STATS.recruitTix=recruitTix()+RECRUIT_CFG.boss;{const bi=grantBoss();if(bi)log(`월드 보스 토벌 보상: ${itemText(bi)}`,'g')}const got=recruitHero({kind:'boss'});if(!got)saveRoster();log(`모집권 ${RECRUIT_CFG.boss}장을 얻었습니다.`,'g');if(!got)gainExp('lubu',300);gainBlueprint(BP.boss,'장각의 진영에서');
   await modal('장각 토벌!',`<p>황건적을 물리치고 ${josa(T.name,'을','를')} 되찾았습니다. 금화 +3,000.</p>${got?`<p>${medal(got,true)} <b>${heroOf(got).name}</b>${subj(heroOf(got).name)} ${got==='lubu'?'당신의 무용에 감복해':'뜻을 꺾고'} 합류했습니다. 개인 영지에 영구 보유됩니다.</p>`:''}${W.alliance?`<p>동맹 ${LORDS[W.alliance.with].name}도 기본 보상을 받았습니다. 이제 동맹을 해체하고 다시 경쟁할 수 있습니다.</p>`:''}`,['확인']);
   if(W.alliance){const o=W.alliance.with;W.cities.filter(c=>c.owner===o).sort((a,b)=>b.troops-a.troops)[0]&&(W.cities.filter(c=>c.owner===o).sort((a,b)=>b.troops-a.troops)[0].troops+=1000)}}
  else{
   const p=await modal(`${T.name} 점령`,`<p>관청을 점령해 ${josa(T.name,'을','를')} 차지했습니다${res.auto?' (자동 전투)':''}. 남은 병력 ${fmt(T.troops)}${T.wallDmg?` · 성벽 손상 ${Math.round(T.wallDmg*100)}%`:''}.</p><p>점령 직후의 방침을 정하세요.</p>`,['일반 점령','약탈 (금화 +900, 민심 25)','선정 (금화 -400, 민심 70)'],{validate:i=>i!==2||W.gold>=400});
   if(p===1){W.gold+=900;T.morale=25}else if(p===2){W.gold-=400;T.morale=70}
   if(rnd()<BP.city)gainBlueprint(1,`${T.name}의 관청에서`);
   const lordGone=was>=1&&was<4&&!W.cities.some(c=>c.owner===was);
   const gl=lordGone?recruitHero({kind:'lord',o:was}):null,gc=recruitHero({kind:'city',city:T});
   if(gl)await modal('인재 등용',`<p>${medal(gl,true)} 세력을 잃은 <b>${heroOf(gl).name}</b>${subj(heroOf(gl).name)} 휘하에 들어왔습니다. 개인 영지에 영구 보유됩니다.</p>`,['환영한다']);
   if(gc)await modal('인재 등용',`<p>${medal(gc,true)} ${T.name}의 명성을 듣고 <b>${heroOf(gc).name}</b>${subj(heroOf(gc).name)} 찾아왔습니다. 개인 영지에 영구 보유됩니다.</p><p class="sub">이번 시즌 성 점령 영입 ${W.recruits}/${RECRUIT_CAP}</p>`,['환영한다']);
  }
  log(`${josa(T.name,'을','를')} 점령했습니다!`,'g');
 }else{
  if(!wander&&W.cities[from].owner===0)W.cities[from].troops+=res.pTroops;else if(W.wander)W.wander.troops+=res.pTroops;
  if(res.towers!=null)fortsOf(T).tower=Math.min(fortsOf(T).tower,res.towers);
  T.troops=Math.max(100,res.eTroops);T.wallDmg=res.wallDmg;log(`${T.name} 공략 실패. 생존 병력 ${fmt(res.pTroops)} 귀환.`,'w');
 }
 {const fs=itemFirsts();if(fs.length){saveRoster();fs.forEach(([n,it])=>log(`최초 달성 · ${n}: ${itemText(it)}`,'g'))}} // 성장 아이템 rev1
 renderWorldUI();checkEnd();flushNotice();
}
