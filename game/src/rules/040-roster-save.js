/* ---------------- persistence ---------------- */
let R,STATS;
function loadRoster(){
 let d=null;try{d=JSON.parse(localStorage.getItem('cheonha.v1')||'null')}catch(e){}
 R={};ORDER.forEach(k=>R[k]=defaultR(k));
 if(d&&d.roster)Object.keys(d.roster).forEach(k=>{if(GENS[k]||GENS[d.roster[k]?.key])R[k]=d.roster[k]}); // 개체 rev1: '키#번호' 칸도 읽는다
 STATS=(d&&d.stats)||{seasons:0,wins:0,best:0};
 Object.keys(R).forEach(k=>{normR(k);normInst(k)});
}
function saveRoster(){if(scene==='battle'||busy)return;try{localStorage.setItem('cheonha.v1',JSON.stringify({roster:R,stats:STATS}))}catch(e){}}
