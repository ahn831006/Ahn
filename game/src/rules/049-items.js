/* ---- 성장 아이템 획득 rev1 (초안 · docs/성장아이템_획득.md) ----
   재설정권(ivTix)·다시 뽑기권(rerollTix)·각성 아이템(awkItem)·초기화권(resetTix)을 게임 진행으로 얻는다. 결제는 없다.
   지급 수량은 초안이다(ITEM_CFG). 저장소 주인 승인 전에는 확정값이 아니다.
   복사 방지: 한 번뿐인 보상과 시즌마다 한 번인 보상은 지급 기록(STATS.grants)에 열쇠를 남기고, 수량과 기록을 같은 저장에 함께 쓴다.
   시즌을 일찍 끝내 보상만 받는 것을 막으려고, 시즌 보상은 minTurn 시간 이상 진행한 시즌(또는 내가 천하통일한 시즌)에만 준다. */
const ITEM_CFG={
 minTurn:24,
 season:{ivTix:[2,1,1,0],rerollTix:[2,1,1,1],resetTix:[1,0,0,0],awkItem:[0,0,0,0]},   // 시즌 1~4위. 각성 아이템은 순위 보상에 넣지 않는다(시뮬레이션에서 너무 빨리 쌓였다)
 pity:{every:3,awkItem:1},                                                              // 보상을 받은 시즌 3번마다 각성 아이템 1개(순위와 무관)
 boss:{ivTix:1,rerollTix:1},bossAwkEvery:3,                                             // 월드 보스 토벌(시즌에 한 번). 세 번째 토벌마다 각성 아이템 1개
 strong:{rerollTix:1},strongWall:3,strongMax:2,                                         // 성벽 Lv3 이상인 성 점령(시즌에 두 번까지)
 firsts:{season1:{ivTix:2,rerollTix:2,resetTix:1},rank1:{awkItem:1},boss1:{awkItem:1},lv30:{awkItem:1},lv60:{awkItem:1},lv90:{awkItem:1},heroes10:{ivTix:3},city5:{rerollTix:2}},
 logKeep:30};
const ITEM_NAME={ivTix:'재설정권',rerollTix:'다시 뽑기권',awkItem:'각성 아이템',resetTix:'초기화권'};
const FIRST_NAME={season1:'첫 시즌 완주',rank1:'첫 시즌 1위',boss1:'첫 월드 보스 토벌',lv30:'첫 Lv30 장수',lv60:'첫 Lv60 장수',lv90:'첫 Lv90 장수',heroes10:'장수 10명 보유',city5:'한 시즌에 성 5개 보유'};
const itemText=it=>Object.entries(it||{}).filter(([,n])=>n>0).map(([k,n])=>`${ITEM_NAME[k]} ${n}`).join(' · ');
function normItems(){STATS.grants=STATS.grants&&typeof STATS.grants==='object'?STATS.grants:{};STATS.glog=Array.isArray(STATS.glog)?STATS.glog:[];STATS.itemSeasons=STATS.itemSeasons||0;STATS.bossKills=STATS.bossKills||0;
 STATS.gseq=STATS.gseq||0;STATS.glog.forEach(e=>{if(!e.id){e.id=++STATS.gseq;e.code=e.code||'old';e.seen=true}})} // rev2: 번호가 없던 예전 기록은 번호를 매기고 '이미 본 것'으로 둔다
// 아이템을 준다. once: 이 열쇠로는 한 번만 준다. 준 것이 없으면 null. 저장은 부르는 쪽이 한다(수량과 기록이 같은 저장에 들어간다)
function grantItems(src,items,once){
 normItems();if(once){if(STATS.grants[once])return null;STATS.grants[once]=1}
 const got={};for(const k in items){const n=items[k]|0;if(n>0&&ITEM_NAME[k]){STATS[k]=(STATS[k]||0)+n;got[k]=n}}
 if(!Object.keys(got).length)return null;
 STATS.glog.push({src,items:got,s:STATS.seasons||0,id:++STATS.gseq,code:once||'etc'}); /* rev2: id = 지급 기록 번호(중복 방지용, 계정에서 유일), code = 지급 사유 열쇠 */if(STATS.glog.length>ITEM_CFG.logKeep)STATS.glog.splice(0,STATS.glog.length-ITEM_CFG.logKeep);
 return got}
const sumItems=list=>list.filter(Boolean).reduce((a,it)=>{for(const k in it)a[k]=(a[k]||0)+it[k];return a},{});
// 시즌 정산 때 부른다(STATS.seasons 를 올리기 전). rank: 0~3, turns: 진행한 시간, unified: 내가 천하통일했는가
function grantSeason(rank,turns,unified){
 normItems();const key='season@'+(STATS.seasons||0);if(STATS.grants[key])return{items:null,short:false};
 if(turns<ITEM_CFG.minTurn&&!unified){STATS.grants[key]=1;return{items:null,short:true}}
 const S=ITEM_CFG.season,base={};for(const k in S)base[k]=S[k][rank]||0;
 const out=[grantItems('시즌 '+(rank+1)+'위',base,key)];STATS.itemSeasons++;
 if(STATS.itemSeasons%ITEM_CFG.pity.every===0)out.push(grantItems('시즌 누적 보상',{awkItem:ITEM_CFG.pity.awkItem},'pity@'+STATS.itemSeasons));
 out.push(grantItems(FIRST_NAME.season1,ITEM_CFG.firsts.season1,'first:season1'));
 if(rank===0)out.push(grantItems(FIRST_NAME.rank1,ITEM_CFG.firsts.rank1,'first:rank1'));
 return{items:sumItems(out),short:false}}
// 월드 보스를 토벌했을 때. 같은 시즌에는 한 번만
function grantBoss(){
 normItems();const key='boss@'+(STATS.seasons||0);if(STATS.grants[key])return null;
 const out=[grantItems('월드 보스 토벌',ITEM_CFG.boss,key)];STATS.bossKills++;
 if(STATS.bossKills%ITEM_CFG.bossAwkEvery===0)out.push(grantItems('월드 보스 누적 토벌',{awkItem:1},'bossAwk@'+STATS.bossKills));
 out.push(grantItems(FIRST_NAME.boss1,ITEM_CFG.firsts.boss1,'first:boss1'));return sumItems(out)}
// 성벽이 높은 성을 점령했을 때. 한 시즌에 strongMax 번까지, 같은 성은 한 번만
function grantStrong(city,wallLv){
 normItems();if(wallLv<ITEM_CFG.strongWall)return null;const s=STATS.seasons||0,cnt='strongN@'+s,n=STATS.grants[cnt]||0;
 if(n>=ITEM_CFG.strongMax||STATS.grants['strong@'+s+'@'+city.id])return null;
 const got=grantItems('견고한 성 점령 · '+city.name,ITEM_CFG.strong,'strong@'+s+'@'+city.id);if(got)STATS.grants[cnt]=n+1;return got}
// 최초 달성 보상. 조건을 채운 것만 한 번씩 준다. 준 것의 [이름, 아이템] 목록을 돌려준다
function itemFirsts(){
 normItems();const ids=heroIds(),top=ids.reduce((m,k)=>Math.max(m,R[k].lv||1),1),F=ITEM_CFG.firsts,out=[];
 const tryGive=(k,ok)=>{if(ok){const g=grantItems(FIRST_NAME[k],F[k],'first:'+k);if(g)out.push([FIRST_NAME[k],g])}};
 tryGive('lv30',top>=30);tryGive('lv60',top>=60);tryGive('lv90',top>=90);tryGive('heroes10',ids.length>=10);
 tryGive('city5',!!W&&W.cities.filter(c=>c.owner===0).length>=5);return out}
/* ---- 연출 연결 rev2 (2026-12-14 · docs/보상_연결규격.md) ----
   화면(GPT)은 여기서 읽기만 한다. 지급은 규칙이 이미 끝냈고, 화면은 '봤다'는 표시만 남긴다. 영구 저장에 들어간 기록만 내보낸다. */
const itemRow=e=>({id:e.id,code:e.code,reason:e.src,items:{...e.items},first:String(e.code).startsWith('first:'),season:(e.s||0)+1,seen:!!e.seen});
const itemLog=()=>{normItems();return STATS.glog.map(e=>({...itemRow(e),src:e.src}))};
// 영구 저장에 실제로 들어간 마지막 지급 번호. 저장 글이 바뀌지 않았으면 다시 풀지 않는다
let itemSavedRaw=null,itemSavedSeq=0;
function itemSavedUpTo(){let raw=null;try{raw=localStorage.getItem('cheonha.v1')}catch(e){}
 if(raw!==itemSavedRaw){itemSavedRaw=raw;itemSavedSeq=0;try{itemSavedSeq=JSON.parse(raw||'null')?.stats?.gseq||0}catch(e){}}return itemSavedSeq}
// 아직 보여 주지 않은 지급 기록(저장이 확인된 것만, 오래된 것부터)
function itemPending(){normItems();const top=heroHold?0:itemSavedUpTo();return STATS.glog.filter(e=>!e.seen&&e.id<=top).map(itemRow)}
// 화면이 보여 준 뒤 부른다. 번호 하나, 번호 배열, 또는 'all'. 표시만 바꾸고 아이템 수량은 건드리지 않는다. 돌려주는 값: 표시한 개수
function itemSeen(ids){normItems();const top=itemSavedUpTo(),want=ids==='all'?null:new Set([].concat(ids).map(Number));
 const list=STATS.glog.filter(e=>!e.seen&&e.id<=top&&(!want||want.has(e.id)));if(!list.length)return 0;
 const mark=()=>{list.forEach(e=>e.seen=true);return true};
 if(scene==='battle'||busy){mark();return list.length}   // 전투 중에는 표시만 해 두고 다음 자동 저장에 함께 적는다
 return heroTx(mark)?list.length:0}                       // 평소에는 장수 변경과 같은 방식으로 두 저장에 함께 적는다(다시 켜도 본 표시가 남는다)
// 저장이 끝난 자리에서 부른다. 저장이 확인된 새 지급 기록마다 item:grant 신호를 한 번 낸다(이 실행 동안 한 번. 다시 켜면 아직 보지 않은 것은 다시 나온다)
const itemTold=new Set();
function itemSync(){const out=itemPending().filter(r=>!itemTold.has(r.id));out.forEach(r=>{itemTold.add(r.id);BEV.emit('item:grant',r)});return out.length}
// 시즌 정산 기록. 정산과 같은 저장에 들어가고, 저장이 확인된 뒤 season:report 신호로 나간다
function seasonReportBuild({unifier,rank,my,bonus,tixWin,itemWin,firstWin,lv0,exp0,gid0}){
 const x=W.xp||{},need=l=>GROW.expPerLv/2*l*(l-1);
 return{season:STATS.seasons+1,turns:W.t,unifier:unifier==null?null:unifier,myRank:my+1,myCities:rank[my].n,
  ranks:rank.map((r,i)=>({rank:i+1,owner:r.o,name:r.o===0?'나':LORDS[r.o].name,cities:r.n,troops:r.tr,me:r.o===0})),
  recruitTix:{gain:tixWin,total:recruitTix()},
  items:{gain:{...(itemWin.items||{})},short:!!itemWin.short,grantIds:STATS.glog.filter(e=>e.id>gid0).map(e=>e.id),total:{ivTix:STATS.ivTix||0,rerollTix:STATS.rerollTix||0,resetTix:STATS.resetTix||0,awkItem:STATS.awkItem||0}},
  firsts:firstWin.map(([name,items])=>({name,items:{...items}})),
  exp:{seasonBonus:bonus,heroes:heroIds().map(k=>{const r=R[k],l0=x[k]?x[k].lv0:lv0[k],b=need(lv0[k])+exp0[k],now=need(r.lv)+r.exp;
   return{id:k,key:pkOf(k),name:heroOf(k).name,gain:(x[k]?x[k].gain:0)+Math.max(0,now-b),bonus:Math.max(0,now-b),lv0:l0,lv1:r.lv,exp:r.exp,expNeed:r.lv>=GROW.maxLv?0:expNeed(r.lv),up:r.lv-l0}})}}}
const seasonReport=()=>STATS.lastSeason?JSON.parse(JSON.stringify(STATS.lastSeason)):null;
expose({itemPending,itemSeen,itemSync,seasonReport,ITEM_CFG,ITEM_NAME,grantItems,grantSeason,grantBoss,grantStrong,itemFirsts,itemLog,itemText,normItems});
