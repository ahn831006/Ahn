const $=s=>document.querySelector(s);
const cv=$('#cv'),ctx=cv.getContext('2d');
let DPR=1,VW=0,VH=0;
const portrait=()=>VH>VW;
function resize(){const turned=VW>0&&portrait()!==(innerHeight>innerWidth);DPR=Math.min(2,window.devicePixelRatio||1);VW=innerWidth;VH=innerHeight;cv.width=Math.round(VW*DPR);cv.height=Math.round(VH*DPR);sizeMini();
 if(turned&&scene==='battle'){
  renderBTop();renderActs(B.anim);
  if(!B.anim){
   if(portrait())frameArmy(true);
   else if(!B.units.some(u=>u.side==='p'&&!u.dead&&onScreen(u.x,u.y)))frameArmy();
  }
 }else if(turned&&scene==='world'&&sel>=0&&portrait())focusCity(W.cities[sel]);
}
addEventListener('resize',resize);
const topRO=new ResizeObserver(()=>{const h=$('#top').hidden?0:$('#top').getBoundingClientRect().height;document.documentElement.style.setProperty('--topH',Math.round(h)+'px')});topRO.observe($('#top'));

