/* ---- 장수 대사 rev1 · docs/전투이벤트.md 5장 ----
   LINES[상황][장수 키 또는 '*'] = [대사, ...]. '*' 는 누구에게나 쓰는 대사다.
   상황 이름은 전투 이벤트 이름과 맞춘다. 대사 내용은 누구나 더할 수 있다. 표에 없으면 대사 없음(null). */
const LINE_SITUATIONS=['battle:start','attack','skill','surprise','ambush','rear','kill','hurt','retreat','leader:down','chain','morale:low','rout','rally','duel:challenge','duel:accept','duel:refuse','duel:win','duel:lose','victory','defeat'];
const LINES={
 'battle:start':{'*':['전군, 진격하라!'],guanyu:['관운장이 여기 있다!'],zhangfei:['연인 장비가 왔다!']},
 'surprise':{'*':['지금이다, 쳐라!']},
 'ambush':{'*':['숲에서 나와라!']},
 'rear':{'*':['등을 보였구나!']},
 'kill':{'*':['적이 무너졌다!']},
 'retreat':{'*':['물러난다… 다음을 기약하자.']},
 'victory':{'*':['우리가 이겼다!']},
 'defeat':{'*':['분하다…']},
};
// 상황과 장수에 맞는 대사 하나. pickFn 을 주면 그 함수로 고른다(테스트용). 전장 난수(rnd)는 쓰지 않는다.
function lineFor(situation,key,pickFn){const t=LINES[situation];if(!t)return null;const a=(key&&t[key]&&t[key].length?t[key]:t['*'])||[];if(!a.length)return null;
 return pickFn?pickFn(a):a[Math.floor(Math.random()*a.length)]}
expose({LINES,LINE_SITUATIONS,lineFor});
