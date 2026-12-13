/* ---------------- persistence ---------------- */
let R,STATS;
function loadRoster(){
 let d=null;try{d=JSON.parse(localStorage.getItem('cheonha.v1')||'null')}catch(e){}
 R={};ORDER.forEach(k=>R[k]=defaultR(k));
 if(d&&d.roster)ORDER.forEach(k=>{if(d.roster[k])R[k]=d.roster[k]});
 STATS=(d&&d.stats)||{seasons:0,wins:0,best:0};
}
function saveRoster(){if(scene==='battle'||busy)return;try{localStorage.setItem('cheonha.v1',JSON.stringify({roster:R,stats:STATS}))}catch(e){}}
const lvMul=k=>1+0.03*((R[k]?.lv||1)-1);
