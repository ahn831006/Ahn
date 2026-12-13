/* ---- 장수 구조 rev1 · docs/장수데이터_설계.md ----
   국가·패시브·기술·인연은 ID → 데이터 표로 두고 장수는 ID만 가진다. 표에 없는 ID는 무시한다. */
const NATIONS={shu:{n:'촉',c:'#2f7560'},wei:{n:'위',c:'#3f5f9a'},wu:{n:'오',c:'#a8443a'},qun:{n:'군웅',c:'#7a6a4a'}};
const PASSIVES={},SKILLS={},BONDS={};
const HERO_KEYS={
 shu:['liubei','guanyu','zhangfei','zhaoyun','machao','huangzhong','zhuge','pangtong'],
 wei:['caocao','xiahoudun','xiahouyuan','zhangliao','dianwei','xuchu','simayi','guojia'],
 wu:['sunquan','sunce','zhouyu','huanggai','ganning','luxun','daqiao','xiaoqiao'],
 qun:['lubu','diaochan','dongzhuo','huatuo','yuanshao','zhangjiao']};
// 1차 기획값. 각 기술은 기존 판정 유형을 재사용한다.
Object.assign(GENS,{
 liubei:{name:'유비',h:'유',cls:'inf',atk:78,def:90,mv:4,rng:1,vis:4,lv0:3,sk:{name:'인덕의결의',type:'self',cost:70,r:1,mul:0.75,stun:1,desc:'인접 8칸 적에게 0.75배 피해, 1라운드 기절'}},
 machao:{name:'마초',h:'마',cls:'cav',atk:94,def:76,mv:7,rng:1,vis:4,lv0:3,sk:{name:'서량돌파',type:'line',cost:75,len:4,mul:1.35,desc:'직선 4칸 관통, 1.35배 피해'}},
 huangzhong:{name:'황충',h:'황',cls:'arc',atk:91,def:63,mv:3,rng:3,vis:6,lv0:3,sk:{name:'백발백중',type:'line',cost:75,len:5,mul:1.55,desc:'직선 5칸 관통, 1.55배 피해'}},
 pangtong:{name:'방통',h:'방',cls:'str',atk:78,def:58,mv:4,rng:2,vis:5,lv0:3,sk:{name:'연환화계',type:'area',cost:75,shape:'sq',r:1,range:3,mul:1.05,burn:2,desc:'거리 3 이내 3×3칸에 1.05배 피해, 화염 2라운드'}},
 caocao:{name:'조조',h:'조',cls:'cav',atk:88,def:85,mv:5,rng:1,vis:5,lv0:3,sk:{name:'패왕진격',type:'self',cost:80,r:2,mul:1.05,desc:'거리 2 이내 적에게 1.05배 피해'}},
 xiahoudun:{name:'하후돈',h:'돈',cls:'inf',atk:88,def:91,mv:4,rng:1,vis:3,lv0:3,sk:{name:'불굴의반격',type:'multi',cost:65,hits:2,mul:0.86,desc:'인접 적 하나에 0.86배 피해를 2회'}},
 xiahouyuan:{name:'하후연',h:'연',cls:'arc',atk:86,def:68,mv:5,rng:2,vis:5,lv0:3,sk:{name:'신속일사',type:'line',cost:60,len:4,mul:1.24,desc:'직선 4칸 관통, 1.24배 피해'}},
 zhangliao:{name:'장료',h:'료',cls:'cav',atk:91,def:82,mv:6,rng:1,vis:5,lv0:3,sk:{name:'합비기습',type:'multi',cost:75,hits:2,mul:0.95,desc:'인접 적 하나에 0.95배 피해를 2회'}},
 dianwei:{name:'전위',h:'전',cls:'inf',atk:93,def:86,mv:4,rng:1,vis:3,lv0:3,sk:{name:'결사호위',type:'self',cost:75,r:1,mul:1.45,desc:'인접 8칸 적에게 1.45배 피해'}},
 xuchu:{name:'허저',h:'저',cls:'inf',atk:91,def:94,mv:3,rng:1,vis:3,lv0:3,sk:{name:'호치의포효',type:'self',cost:80,r:1,mul:0.85,stun:1,desc:'인접 8칸 적에게 0.85배 피해, 1라운드 기절'}},
 simayi:{name:'사마의',h:'의',cls:'str',atk:80,def:61,mv:3,rng:2,vis:6,lv0:3,sk:{name:'낙일화진',type:'area',cost:85,shape:'sq',r:1,range:4,mul:1.21,burn:2,desc:'거리 4 이내 3×3칸에 1.21배 피해, 화염 2라운드'}},
 guojia:{name:'곽가',h:'가',cls:'str',atk:76,def:58,mv:5,rng:2,vis:6,lv0:3,sk:{name:'기책봉쇄',type:'self',cost:80,r:2,mul:0.43,stun:1,desc:'거리 2 이내 적에게 0.43배 피해, 1라운드 기절'}},
 sunquan:{name:'손권',h:'권',cls:'inf',atk:80,def:87,mv:4,rng:1,vis:5,lv0:3,sk:{name:'강동결진',type:'self',cost:65,r:1,mul:1.15,desc:'인접 8칸 적에게 1.15배 피해'}},
 sunce:{name:'손책',h:'책',cls:'cav',atk:95,def:76,mv:6,rng:1,vis:4,lv0:3,sk:{name:'소패왕의돌진',type:'line',cost:80,len:4,mul:1.5,desc:'직선 4칸 관통, 1.5배 피해'}},
 huanggai:{name:'황개',h:'개',cls:'inf',atk:84,def:93,mv:3,rng:1,vis:3,lv0:3,sk:{name:'고육지계',type:'self',cost:70,r:1,mul:1.3,desc:'인접 8칸 적에게 1.3배 피해'}},
 ganning:{name:'감녕',h:'감',cls:'inf',atk:92,def:80,mv:5,rng:1,vis:4,lv0:3,sk:{name:'백기야습',type:'multi',cost:80,hits:3,mul:0.66,desc:'인접 적 하나에 0.66배 피해를 3회'}},
 luxun:{name:'육손',h:'손',cls:'str',atk:80,def:62,mv:4,rng:2,vis:5,lv0:3,sk:{name:'이릉화계',type:'area',cost:85,shape:'sq',r:1,range:3,mul:1.19,burn:3,desc:'거리 3 이내 3×3칸에 1.19배 피해, 화염 3라운드'}},
 daqiao:{name:'대교',h:'대',cls:'heal',atk:42,def:60,mv:4,rng:2,vis:4,lv0:3,sk:{name:'봄의노래',type:'revive',cost:80,desc:'아군 하나 40% 복귀, 대상이 없으면 거리 2 이내 아군 30% 회복'}},
 xiaoqiao:{name:'소교',h:'소',cls:'str',atk:75,def:60,mv:4,rng:2,vis:6,lv0:3,sk:{name:'강동의불꽃',type:'area',cost:65,shape:'sq',r:1,range:3,mul:1.02,burn:1,desc:'거리 3 이내 3×3칸에 1.02배 피해, 화염 1라운드'}},
 diaochan:{name:'초선',h:'초',cls:'str',atk:70,def:61,mv:5,rng:2,vis:5,lv0:3,sk:{name:'경국지무',type:'self',cost:70,r:1,mul:0.64,stun:1,desc:'인접 8칸 적에게 0.64배 피해, 1라운드 기절'}},
 dongzhuo:{name:'동탁',h:'탁',cls:'inf',atk:86,def:95,mv:3,rng:1,vis:3,lv0:3,sk:{name:'폭군의위세',type:'self',cost:85,r:2,mul:1.11,desc:'거리 2 이내 적에게 1.11배 피해'}},
 yuanshao:{name:'원소',h:'소',cls:'inf',atk:82,def:83,mv:4,rng:1,vis:4,lv0:3,sk:{name:'명문진군',type:'line',cost:65,len:3,mul:1.25,desc:'직선 3칸 관통, 1.25배 피해'}},
 zhangjiao:{name:'장각',h:'각',cls:'str',atk:81,def:58,mv:4,rng:2,vis:5,lv0:3,sk:{name:'황천의불길',type:'area',cost:85,shape:'sq',r:1,range:4,mul:1.07,burn:2,desc:'거리 4 이내 3×3칸에 1.07배 피해, 화염 2라운드'}},
});
const START_KEYS=['liubei','guanyu','zhangfei','zhaoyun','zhuge','huatuo'];
/* 영입 rev1 · type: boss 장각 토벌(표 순서대로 한 명씩) · size 대도시 이상 점령 · city 연고 성 점령 · lord 그 세력의 마지막 성을 직접 점령 */
const RECRUIT={lubu:{type:'boss'},zhangjiao:{type:'boss'},zhouyu:{type:'size'},
 caocao:{type:'lord',lord:1},sunquan:{type:'lord',lord:2},yuanshao:{type:'lord',lord:3},
 machao:{type:'city',city:'장안'},diaochan:{type:'city',city:'장안'},huangzhong:{type:'city',city:'강릉'},ganning:{type:'city',city:'강릉'},pangtong:{type:'city',city:'양양'},
 xuchu:{type:'city',city:'허창'},guojia:{type:'city',city:'허창'},xiahoudun:{type:'city',city:'진류'},xiahouyuan:{type:'city',city:'한중'},
 zhangliao:{type:'city',city:'수춘'},daqiao:{type:'city',city:'수춘'},dianwei:{type:'city',city:'완'},simayi:{type:'city',city:'낙양'},dongzhuo:{type:'city',city:'낙양'},
 luxun:{type:'city',city:'건업'},sunce:{type:'city',city:'건업'},huanggai:{type:'city',city:'시상'},xiaoqiao:{type:'city',city:'시상'}};
const RECRUIT_CAP=2; // 한 시즌에 성 점령(size·city)으로 영입할 수 있는 장수 수. 보스·세력 멸망 영입은 세지 않는다
for(const n in HERO_KEYS)HERO_KEYS[n].forEach(k=>{const g=GENS[k];g.nation=n;g.c=g.c||NATIONS[n].c;g.passive=g.passive||null;g.skills=g.skills||[];g.bonds=g.bonds||[];g.officer=null;g.draft=!!g.draft;
 g.recruit=START_KEYS.includes(k)?{type:'start'}:RECRUIT[k]||{type:'none'}});
GENS.zhangjiao.bossTwin=true; // 월드 보스 장각과 같은 인물. 장각 토벌전에는 출전할 수 없다
const ORDER=Object.values(HERO_KEYS).flat();
const MAX_PARTY=5; // 한 번 출진에 데려가는 장수 수 (편성 rev1: 4 → 5)
const defaultR=k=>({lv:GENS[k].lv0,exp:0,owned:GENS[k].recruit.type==='start'});
const recruitText=k=>{const r=GENS[k].recruit;return r.type==='boss'?(k==='lubu'?'월드 보스 장각 토벌 시 합류':'여포 합류 뒤 장각을 다시 토벌하면 합류'):r.type==='size'?'대도시를 점령하면 등용':r.type==='city'?`${r.city} 점령 시 등용`:r.type==='lord'?`${LORDS[r.lord].name} 세력의 마지막 성을 직접 점령하면 합류`:'영입 조건 미정'};
// 사건에 맞는, 아직 조건 영입을 받지 않은 장수를 순서대로 돌려준다. ev: {kind:'boss'} | {kind:'city',city} | {kind:'lord',o}
function recruitCands(ev){const un=ORDER.filter(k=>!claimed(k)),t=k=>GENS[k].recruit;   // 모집 rev1: 보유가 아니라 '조건 영입을 받았는가'로 판단한다
 if(ev.kind==='boss')return un.filter(k=>t(k).type==='boss');
 if(ev.kind==='lord')return un.filter(k=>t(k).type==='lord'&&t(k).lord===ev.o);
 const big=ev.city.size==='l'||ev.city.size==='c';
 return[...un.filter(k=>t(k).type==='city'&&t(k).city===ev.city.name),...(big?un.filter(k=>t(k).type==='size'):[])]}
// 조건에 맞는 장수 한 명을 영구 보유로 바꾸고 키를 돌려준다. 없거나 시즌 상한에 걸리면 null
function recruitHero(ev){
 if(ev.kind==='city'&&(W.recruits||0)>=RECRUIT_CAP)return null;
 const k=recruitCands(ev)[0];if(!k)return null;
 STATS.rewards[k]=true;addHero(k);if(ev.kind==='city')W.recruits=(W.recruits||0)+1;saveRoster();return k} // 개체 rev1: 첫 개체로 얻는다(id = 키)
const subj=n=>josa(n,'이','가').slice(n.length);
const CLS={cav:{n:'기병',f:3,hl:3},inf:{n:'보병',f:2,hl:2},str:{n:'책사',f:2,hl:2},heal:{n:'의원',f:2,hl:2},arc:{n:'궁병',f:2,hl:2}};
const SIZE={s:{n:'소도시',mul:1,pop:18000,r:11},m:{n:'중도시',mul:1.2,pop:26000,r:13},l:{n:'대도시',mul:1.45,pop:36000,r:15},c:{n:'황도급',mul:1.7,pop:46000,r:17}};
const CITY_DEF=[['계',700,95,'m'],['업',640,205,'l'],['북해',830,235,'s'],['진류',660,315,'s'],['낙양',525,295,'c'],['장안',380,285,'c'],['허창',605,385,'c'],['서주',790,355,'m'],['한중',300,385,'s'],['완',520,430,'m'],['수춘',725,455,'m'],['양양',500,515,'l'],['건업',835,525,'l'],['성도',195,515,'l'],['강릉',455,595,'m'],['시상',690,595,'m']];
const ROADS=[[0,1],[0,2],[1,2],[1,3],[1,4],[2,7],[3,4],[3,6],[3,7],[4,5],[4,6],[4,9],[5,8],[6,9],[6,10],[7,10],[7,12],[8,13],[8,11],[9,11],[10,12],[10,15],[11,14],[13,14],[14,15],[12,15]];
const ADJ=CITY_DEF.map(()=>[]);ROADS.forEach(([a,b])=>{ADJ[a].push(b);ADJ[b].push(a)});
const LORDS=[
 {name:'나',color:'#3aa877'},
 {name:'조조',color:'#3f6fd1',gens:[['하후돈','하'],['장료','료'],['허저','허'],['전위','전']]},
 {name:'손권',color:'#c9463a',gens:[['감녕','감'],['태사자','자'],['여몽','몽'],['황개','황']]},
 {name:'원소',color:'#9a5cd0',gens:[['안량','안'],['문추','추'],['장합','합'],['고람','람']]},
];
const NEU=-1,RAID=7,REBEL=8,BOSS=9;
const OWN={[-1]:{name:'중립',color:'#8a8272'},7:{name:'이민족',color:'#3f7f7f'},8:{name:'반란군',color:'#7a5230'},9:{name:'황건적',color:'#e2b326'}};
const oName=o=>o>=0&&o<4?(o===0?'아군':LORDS[o].name):OWN[o].name;
const oColor=o=>o>=0&&o<4?LORDS[o].color:OWN[o].color;
const BLD=[['office','관청','민심 목표치 +5'],['farm','농장','시간당 식량 생산'],['market','시장','시간당 금화 수입'],['barracks','병영','한 번에 뽑는 병력'],['wall','성벽','성문 내구도·방어'],['store','창고','식량 비축 한도']];
const bCost=lv=>Math.round(250*Math.pow(lv,1.45)/50)*50;
const SEASON_H=48;

