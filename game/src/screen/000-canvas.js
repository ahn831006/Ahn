const $=s=>document.querySelector(s);
const cv=$('#cv'),ctx=cv.getContext('2d');
let DPR=1,VW=0,VH=0;
function resize(){DPR=Math.min(2,window.devicePixelRatio||1);VW=innerWidth;VH=innerHeight;cv.width=Math.round(VW*DPR);cv.height=Math.round(VH*DPR);sizeMini();}
addEventListener('resize',resize);
const topRO=new ResizeObserver(()=>{const h=$('#top').hidden?0:$('#top').getBoundingClientRect().height;document.documentElement.style.setProperty('--topH',Math.round(h)+'px')});topRO.observe($('#top'));

