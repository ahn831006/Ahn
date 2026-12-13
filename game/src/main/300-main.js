
function start(data){
 loadRoster();genMountains();resize();
 if(data&&data.W&&data.R){W=data.W;R=data.R;}else W=newWorld();
 showTitle();requestAnimationFrame(frame);
}
window.claude?.hot?.snapshot?.(()=>({W,R}));
window.__game={get visibleLabels(){return plates.map(p=>({id:p.u.id,x:p.x,y:p.top+p.h/2}))},get W(){return W},get B(){return B},get R(){return R},computeVision,unitAt,defendCity,loseCity,endTurn,sortie,endPlayerPhase,battleTap,iso,camB,camW,govActive,govPlan,govStep,setGov,foodProd,goldProd,renderWorldUI,OFFICERS,doAttack,TAC,tac,angleOf,setFace,markHidden,enemySees,FORT,BP,GATE_SIZE,fortsOf,fortMul,fortBlock,buildFort,gainBlueprint,towerFire,towersAlive,bastionMul,get STATS(){return STATS},autoResolve,MAX_PARTY,DEF_PARTY,FAT,heroStatus,assignHeroes,commitTroops,lordGens,recruitHero,recruitCands,RECRUIT_CAP,GENS,ORDER,NATIONS,HERO_KEYS,normalizeSave,govModal};
EXPOSE.forEach(o=>Object.defineProperties(window.__game,Object.getOwnPropertyDescriptors(o)));
window.claude?.hot?.ready?window.claude.hot.ready(start):start(window.claude?.hot?.data??{});
