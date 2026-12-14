/* ---- 장수 상태 rev1 · docs/장수데이터_설계.md 5장 ----
   W.used(이번 시간 출진), W.injured(부상)는 기존 그대로 쓴다. 새 정보는 W.hs[k]={fat,def}, W.back 에 둔다.
   fat: 피로 0~100 · def: 마지막으로 방어전에 참전한 시간 · W.back: 직전 시간에 출진해 귀환 중인 장수 */
const DEF_PARTY=3;
const FAT={sortie:25,defend:15,rest:10,govRest:5,tired:60,max:90,mul:.9};
const hs=k=>{W.hs=W.hs||{};return W.hs[k]||(W.hs[k]={fat:0,def:0})};
const fatMul=k=>W&&hs(k).fat>=FAT.tired?FAT.mul:1;
const addFat=(k,n)=>{const h=hs(k);if(n>0)n*=growOf(k,'fat');h.fat=clamp(Math.round(h.fat+n),0,100)}; // 체력이 높으면 피로가 덜 쌓인다
function inBattle(k){return scene==='battle'&&!!B.units&&!B.done&&B.units.some(u=>u.side==='p'&&u.key===k)}
// 한 장수의 현재 상태. sortie: 출진 가능, defend: 방어전 참전 가능
function heroStatus(k){
 if(unconfirmedHero(k))return{code:'pending',label:'모집 저장 확인 중',sortie:false,defend:false};
 if(!W)return{code:'idle',label:'',sortie:true,defend:true};
 const h=hs(k),f=h.fat;
 if(W.injured[k])return{code:'hurt',label:`부상 ${W.injured[k]}시간`,sortie:false,defend:false};
 if(inBattle(k))return{code:'march',label:'출정 중',sortie:false,defend:false};
 if(W.used[k])return{code:'back',label:'귀환 중',sortie:false,defend:false};
 if(h.def===W.t)return{code:'guard',label:'방어 참전',sortie:false,defend:false};
 if((W.back||{})[k])return{code:'back',label:f>=FAT.max?'귀환 직후 · 탈진':'귀환 직후',sortie:f<FAT.max,defend:false};
 if(f>=FAT.max)return{code:'spent',label:`탈진 ${f}`,sortie:false,defend:true};
 if(f>=FAT.tired)return{code:'tired',label:`피로 ${f}`,sortie:true,defend:true};
 return{code:'idle',label:'',sortie:true,defend:true}}
// 같은 인물의 개체가 둘 이상이면 앞의 것만 남긴다 (순서 유지). 자동 선발에 쓴다
function uniquePeople(ids){const seen=new Set();return ids.filter(k=>{const p=pkOf(k);if(seen.has(p))return false;seen.add(p);return true})}
// 편성 검사. use: 'sortie'|'defend', vsBoss: 장각이 상대인 전투. 문제가 있으면 bad 에 [키, 이유] 를 담는다.
function assignHeroes(keys,use,vsBoss){
 const bad=[],seen=new Set(),people=new Set();
 keys.forEach(k=>{const st=heroOf(k)&&R[k]?.owned?heroStatus(k):null;
  if(!st)bad.push([k,'보유하지 않은 장수']);
  else if(seen.has(k))bad.push([k,'같은 장수를 두 번 편성']);
  else if(people.has(pkOf(k)))bad.push([k,'같은 인물은 한 전투에 한 명']);
  else if(!st[use])bad.push([k,st.label]);
  else if(vsBoss&&heroOf(k).bossTwin)bad.push([k,'장각 토벌전에는 출전할 수 없음']);
  seen.add(k);people.add(pkOf(k))});
 if(use==='sortie'&&keys.length>MAX_PARTY)bad.push(['','최대 '+MAX_PARTY+'명']);
 if(use==='defend'&&keys.length>DEF_PARTY)bad.push(['','최대 '+DEF_PARTY+'명']);
 return{ok:!bad.length,bad}}
// 병력을 한 곳에서만 뺀다. 출발지 보유량을 넘거나 200 미만이면 거절한다.
function commitTroops(from,wander,amt){
 amt=Math.floor(amt);const have=wander?W.wander.troops:Math.max(0,W.cities[from].troops-W.cities[from].training-200);
 if(!(amt>=200)||amt>have)return 0;
 if(wander)W.wander.troops-=amt;else W.cities[from].troops-=amt;return amt}
// 플레이어가 보유한 장수와 이름이 같은 적·동맹 장수는 다른 무장으로 바꿔 내보낸다.
const SPARE_GENS={1:[['조인','인'],['서황','황'],['악진','악'],['우금','금']],2:[['주태','태'],['정보','정'],['한당','한'],['능통','통']],3:[['순우경','순'],['국의','국'],['심배','심'],['봉기','봉']]};
function lordGens(o){const mine=new Set(heroIds().filter(k=>!unconfirmedHero(k)).map(k=>GENS[pkOf(k)].name));const spare=SPARE_GENS[o].filter(g=>!mine.has(g[0]));let i=0;
 return LORDS[o].gens.map(g=>mine.has(g[0])&&spare[i]?spare[i++]:g)}

