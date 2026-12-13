/* ---------------- persistence ---------------- */
let R,STATS;
function loadRoster(){
 let d=null;try{d=JSON.parse(localStorage.getItem('cheonha.v1')||'null')}catch(e){}
 R={};ORDER.forEach(k=>R[k]=defaultR(k));
 if(d&&d.roster)Object.keys(d.roster).forEach(k=>{if(GENS[k]||GENS[d.roster[k]?.key])R[k]=d.roster[k]}); // 개체 rev1: '키#번호' 칸도 읽는다
 STATS=(d&&d.stats)||{seasons:0,wins:0,best:0};
 normStats();Object.keys(R).forEach(k=>{normR(k);normInst(k)});
}
// 저장하고, 실제로 그 내용이 들어갔는지 확인까지 한다. 전투 중·처리 중 여부를 따지지 않는다(시즌 정산용).
function saveRosterStrict(){try{const s=JSON.stringify({roster:R,stats:STATS});localStorage.setItem('cheonha.v1',s);return localStorage.getItem('cheonha.v1')===s}catch(e){return false}}
function saveRoster(){if(scene==='battle'||busy)return;try{localStorage.setItem('cheonha.v1',JSON.stringify({roster:R,stats:STATS}))}catch(e){}}
