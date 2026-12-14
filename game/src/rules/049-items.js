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
function normItems(){STATS.grants=STATS.grants&&typeof STATS.grants==='object'?STATS.grants:{};STATS.glog=Array.isArray(STATS.glog)?STATS.glog:[];STATS.itemSeasons=STATS.itemSeasons||0;STATS.bossKills=STATS.bossKills||0}
// 아이템을 준다. once: 이 열쇠로는 한 번만 준다. 준 것이 없으면 null. 저장은 부르는 쪽이 한다(수량과 기록이 같은 저장에 들어간다)
function grantItems(src,items,once){
 normItems();if(once){if(STATS.grants[once])return null;STATS.grants[once]=1}
 const got={};for(const k in items){const n=items[k]|0;if(n>0&&ITEM_NAME[k]){STATS[k]=(STATS[k]||0)+n;got[k]=n}}
 if(!Object.keys(got).length)return null;
 STATS.glog.push({src,items:got,s:STATS.seasons||0});if(STATS.glog.length>ITEM_CFG.logKeep)STATS.glog.splice(0,STATS.glog.length-ITEM_CFG.logKeep);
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
const itemLog=()=>(STATS.glog||[]).map(e=>({src:e.src,items:{...e.items},season:e.s}));
expose({ITEM_CFG,ITEM_NAME,grantItems,grantSeason,grantBoss,grantStrong,itemFirsts,itemLog,itemText,normItems});
