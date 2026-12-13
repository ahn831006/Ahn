/* ---------------- data ---------------- */
const GENS={
 guanyu:{name:'관우',h:'관',cls:'cav',atk:96,def:84,mv:6,rng:1,vis:4,lv0:5,c:'#2f7a4f',sk:{name:'청룡승천',type:'line',len:5,cost:80,mul:1.5,desc:'한 방향 5칸 직선 위의 모든 적을 관통한다'}},
 zhangfei:{name:'장비',h:'장',cls:'inf',atk:94,def:92,mv:4,rng:1,vis:3,lv0:4,c:'#4a3a2a',sk:{name:'장판교의 포효',type:'self',r:2,cost:70,mul:.5,stun:1,desc:'2칸 안의 적에게 피해를 주고 한 턴 기절시킨다'}},
 zhaoyun:{name:'조운',h:'조',cls:'cav',atk:92,def:82,mv:7,rng:1,vis:5,lv0:4,c:'#5a7fa8',sk:{name:'칠진칠출',type:'multi',hits:3,cost:60,mul:.7,desc:'인접한 적 하나를 세 번 연속 공격한다'}},
 zhuge:{name:'제갈량',h:'량',cls:'str',atk:74,def:60,mv:4,rng:2,vis:6,lv0:5,c:'#6a5a8a',sk:{name:'동남풍',type:'area',range:4,shape:'sq',r:1,cost:80,mul:1.3,burn:2,desc:'4칸 안의 3×3 지역에 화공. 2라운드 동안 불길이 남는다'}},
 huatuo:{name:'화타',h:'화',cls:'heal',atk:40,def:56,mv:4,rng:2,vis:4,lv0:3,c:'#4f7d6a',sk:{name:'회생',type:'revive',cost:70,desc:'쓰러진 아군 한 부대를 40% 병력으로 복귀시킨다. 없으면 2칸 안 아군을 30% 회복'}},
 lubu:{name:'여포',h:'여',cls:'cav',atk:100,def:80,mv:6,rng:1,vis:4,lv0:8,c:'#8a2a2a',sk:{name:'천하무쌍',type:'self',r:1,cost:70,mul:1.6,desc:'주변 8칸의 적 전체에 강력한 피해'}},
 zhouyu:{name:'주유',h:'유',cls:'str',atk:80,def:62,mv:4,rng:2,vis:5,lv0:6,c:'#a8443a',sk:{name:'적벽대화',type:'area',range:3,shape:'dia',r:2,cost:90,mul:1.1,burn:3,desc:'3칸 안의 마름모 지역에 큰불. 3라운드 지속'}},
};
