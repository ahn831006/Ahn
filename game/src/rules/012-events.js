/* ---- 전투 이벤트 rev1 · docs/전투이벤트.md ----
   규칙 코드가 "무슨 일이 일어났는지"를 알리는 창구다. 화면·연출 코드는 BEV.on 으로 받아서 그린다.
   이벤트는 알림일 뿐이다. 받는 쪽이 값을 바꿔도 규칙 결과는 달라지지 않는다. */
const BEV={
 _h:{},_log:[],
 // 구독. type 에 '*' 를 주면 모든 이벤트를 받는다. 돌려주는 함수를 부르면 구독이 끝난다.
 on(type,fn){(this._h[type]=this._h[type]||[]).push(fn);return()=>{this._h[type]=(this._h[type]||[]).filter(f=>f!==fn)}},
 emit(type,d){let round=0;try{round=B.round||0}catch(err){}const e={type,round,...d};this._log.push(e);if(this._log.length>300)this._log.shift();
  for(const fn of[...(this._h[type]||[]),...(this._h['*']||[])]){try{fn(e)}catch(err){console.error('전투 이벤트 처리 오류',type,err)}}return e},
 // 최근 이벤트(최대 300개). 테스트와 디버깅용
 recent(n=50){return this._log.slice(-n)},clear(){this._log.length=0}};
// 이벤트에 싣는 부대 요약. 원본 부대 객체가 아니라 그 순간의 값을 복사한 것이다.
const uref=u=>u?{id:u.id,key:u.key?pkOf(u.key):null,hid:u.key||null,variant:u.key?(R[u.key]?.variant||null):null,name:u.name,side:u.side,cls:u.cls,boss:!!u.boss,x:u.x,y:u.y,troops:u.troops,max:u.max,fdx:u.fdx??null,fdy:u.fdy??null}:null;
// 조각마다 시험용 진입점(window.__game)에 값을 더할 때 쓴다. main 의 한 줄을 여럿이 고치지 않기 위함이다.
const EXPOSE=[];const expose=o=>{EXPOSE.push(o)};
expose({BEV});
