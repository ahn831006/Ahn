/* ---- 전투 부대 그리기 rev1 (전투 화면 전면 개선) ----
   한 부대 = 장수 1명 + 병사 대열. 병사 수는 남은 병력 비율을 따르고, 장수가 움직이면 병사가 뒤따른다.
   그림 상태(RIGS)는 화면용이다. 부대 데이터에 넣지 않으므로 저장되지 않고 규칙에도 영향을 주지 않는다.
   병사 그림: battle-soldiers.webp (4×4, 160px, 오른쪽을 봄. 0행 보병 · 1행 붉은 보병 · 2행 기병 · 3행 궁병)
   장수 그림: battle-figures.webp (서 있는 모습), battle-march.webp (움직이는 모습). 둘 다 왼쪽을 본다. */
const solImg=new Image(),marchImg=new Image();
solImg.src='asset:battle-soldiers.webp';marchImg.src='asset:battle-march.webp';
// 진영 색. 아군 청록, 적군 붉은색, 동맹 푸른색. 병사 그림의 녹색 천을 이 색으로 바꾼다
const SIDE_HUE={p:{h:158,s:.5,ring:'84,243,159',flag:['#17806a','#7ff0cf']},e:{h:4,s:.58,ring:'255,104,89',flag:['#a82a1a','#ffb199']},a:{h:214,s:.52,ring:'150,170,255',flag:['#3a55b0','#b9c8ff']}};
const SOLSHEET={};
function rgb2hsl(r,g,b){r/=255;g/=255;b/=255;const mx=Math.max(r,g,b),mn=Math.min(r,g,b),l=(mx+mn)/2;if(mx===mn)return[0,0,l];const d=mx-mn,s=l>.5?d/(2-mx-mn):d/(mx+mn);
 const h=mx===r?((g-b)/d+(g<b?6:0)):mx===g?(b-r)/d+2:(r-g)/d+4;return[h*60,s,l]}
function hsl2rgb(h,s,l){h=((h%360)+360)%360/360;const q=l<.5?l*(1+s):l+s-l*s,p=2*l-q,f=t=>{t=(t+1)%1;return t<1/6?p+(q-p)*6*t:t<.5?q:t<2/3?p+(q-p)*(2/3-t)*6:p};return[f(h+1/3)*255,f(h)*255,f(h-1/3)*255]}
// 병사 그림 한 장을 진영 색으로 다시 칠한다. 녹색 천(색상 52~150도)만 바꾸고 갑옷·살·말은 그대로 둔다
function tintSoldiers(side){
 const cv2=document.createElement('canvas');cv2.width=solImg.naturalWidth;cv2.height=solImg.naturalHeight;const x=cv2.getContext('2d',{willReadFrequently:true});x.drawImage(solImg,0,0);
 try{const d=x.getImageData(0,0,cv2.width,cv2.height),a=d.data,T2=SIDE_HUE[side],rowH=cv2.height/4;
  for(let i=0;i<a.length;i+=4){if(a[i+3]<8)continue;const row=Math.floor((i/4/cv2.width)/rowH);if(row===1)continue; // 붉은 보병 줄은 그대로
   const [h,s,l]=rgb2hsl(a[i],a[i+1],a[i+2]);if(h<52||h>150)continue;const w=clamp((s-.07)/.07,0,1)*clamp((h-52)/10,0,1)*clamp((150-h)/15,0,1);if(w<=0)continue;
   const [r,g,b]=hsl2rgb(T2.h+(h-80)*.25,clamp(Math.max(s*2.4,T2.s),0,.72),clamp(l*1.06,0,1));a[i]=lerp(a[i],r,w);a[i+1]=lerp(a[i+1],g,w);a[i+2]=lerp(a[i+2],b,w)}
  x.putImageData(d,0,0);
  if(side==='e'){x.clearRect(0,0,cv2.width,rowH);x.drawImage(solImg,0,rowH,cv2.width,rowH,0,0,cv2.width,rowH)} // 적 보병은 원래의 붉은 보병 그림을 쓴다
 }catch(e){}
 return cv2}
function solSheet(side){if(!solImg.naturalWidth)return null;return SOLSHEET[side]||(SOLSHEET[side]=tintSoldiers(side))}
// 병사 종류: 그림 줄, 동작별 칸, 키(전장 좌표), 발 구르는 빠르기, 걷는 빠르기(px/초)
const SOLK={inf:{row:0,idle:[0],run:[1,2],atk:[3],h:24,rate:9,sp:92},cav:{row:2,idle:[0],run:[1,2],atk:[3],h:32,rate:12,sp:150},arc:{row:3,idle:[0],run:[2,3],atk:[1],h:24,rate:9,sp:92}};
// 대열: [앞뒤, 좌우] (한 칸을 1로 본 값. 앞이 +). 앞줄부터 채운다
const FORM={
 inf:[[.33,-.29],[.37,0],[.33,.29],[-.31,-.29],[-.35,0],[-.31,.29]],
 cav:[[.32,-.25],[.32,.25],[-.33,-.25],[-.33,.25]],
 arc:[[.33,-.29],[.37,0],[.33,.29],[-.32,-.17],[-.32,.17]],
 gd:[[.31,-.27],[.31,.27],[-.33,0]]};
const solKindOf=u=>u.cls==='cav'?'cav':u.cls==='arc'?'arc':'inf';
const formOf=u=>u.cls==='cav'?FORM.cav:u.cls==='arc'?FORM.arc:u.cls==='inf'?FORM.inf:FORM.gd;
// 장수 그림. 움직이는 그림이 있는 장수: 관우 장비 조운 제갈량 유비 여포 화타 장각. 없으면 병종별 무명 장수 그림
const MARCH_CELL={guanyu:0,zhangfei:1,zhaoyun:2,zhuge:3,liubei:4,lubu:5,huatuo:6,zhangjiao:7};
const MOUNTED={guanyu:1,zhaoyun:1,lubu:1};
function heroArt(u){
 const k=portraitKey(u),gen=u.cls==='cav'?8:9,S=(i)=>({img:figures,sx:i%4*181+2,sy:Math.floor(i/4)*181+1,sw:177}),M=(i)=>({img:marchImg,sx:i%4*168+1,sy:Math.floor(i/4)*168+1,sw:166});
 const st=HERO_CELL[k]!=null?S(HERO_CELL[k]):k==='zhangjiao'?S(7):MARCH_CELL[k]!=null?M(MARCH_CELL[k]):S(gen);
 const mv=MARCH_CELL[k]!=null?M(MARCH_CELL[k]):HERO_CELL[k]!=null?S(HERO_CELL[k]):M(gen);
 const mounted=!!MOUNTED[k]||(HERO_CELL[k]==null&&MARCH_CELL[k]==null&&u.cls==='cav');
 return{st,mv,mounted,h:u.boss?50:mounted?48:40}}
/* ---- 부대 그림 상태 ---- */
let RIGS=new WeakMap();
function facingOf(u){const r=RIGS.get(u);if(r&&r.lookAt&&(r.lookAt[0]||r.lookAt[1]))return r.lookAt;const fx=u.fdx??(u.side==='e'?1:-1),fy=u.fdy??0;return[fx,fy]}
function rigOf(u){let r=RIGS.get(u);if(!r){r=mkRig(u);RIGS.set(u,r)}return r}
function mkRig(u){
 const [ax,ay]=unitPoint(u),slots=formOf(u),n=slots.length;
 const r={kind:solKindOf(u),n,ax,ay,pax:ax,pay:ay,spd:0,state:'idle',flash:0,kx:0,ky:0,alpha:1,deadT:u.dead?-1:0,big:false,dir:[0,0],F:[32,16],face:1,atkT:0,ph:Math.random()*6,art:heroArt(u),sol:[]};
 for(let i=0;i<n;i++)r.sol.push({i,slot:i,x:ax,y:ay,ph:Math.random(),st:'idle',a:1,z:0,vz:0,vx:0,vy:0,rot:0,fd:1,face:1,mv:false,t:0,gone:u.dead,born:0,init:true});
 return r}
const liveSol=r=>r.sol.filter(m=>!m.gone&&m.st!=='dead'&&m.st!=='fly');
// 남은 병력에 맞는 병사 수. 살아 있는 부대는 최소 1명
const wantSol=(u,r)=>u.dead||u.troops<=0?0:clamp(Math.ceil(r.n*u.troops/u.max),1,r.n);
function rigStep(u,r,s){
 const [ax,ay]=unitPoint(u);
 const jump=!r.shown||Math.hypot(ax-r.ax,ay-r.ay)>70;          // 순간 이동(배치·되돌리기·시험)이나 보이지 않는 동안에는 그대로 따라 붙는다
 r.spd=s>0&&!jump?lerp(r.spd,Math.hypot(ax-r.ax,ay-r.ay)/s,.4):0;r.pax=r.ax;r.pay=r.ay;r.ax=ax;r.ay=ay;
 r.flash=Math.max(0,r.flash-s*5);r.atkT=Math.max(0,r.atkT-s);
 r.kx*=Math.pow(.002,s);r.ky*=Math.pow(.002,s);if(Math.abs(r.kx)+Math.abs(r.ky)<.2)r.kx=r.ky=0;
 // 격파·붕괴: 병사가 흩어지고 장수가 물러나며 사라진다. 되살아나면(회생) 대열을 다시 세운다
 if(u.dead){if(!r.deadT){r.deadT=ST.t||1;rigRout(u,r)}r.alpha=r.deadT<0?0:Math.max(0,1-(ST.t-r.deadT)/750)}
 else if(r.deadT){r.deadT=0;r.alpha=1;r.sol.forEach(m=>{Object.assign(m,{gone:true,st:'idle',a:0,z:0,rot:0})})}
 const [fx,fy]=facingOf(u),F=[(fx-fy)*32,(fx+fy)*16],Rv=[(-fy-fx)*32,(fx-fy)*16],face=(fx-fy)>=0?1:-1;r.face=face;r.F=F;
 // 병사 수를 병력에 맞춘다: 줄면 쓰러지고(큰 피해면 튕겨 나간다), 늘면 다시 채운다. 남은 병사는 앞줄부터 다시 선다
 const L=liveSol(r),want=wantSol(u,r);
 if(L.length>want){let n=L.length-want;const pool=L.slice();while(n-->0&&pool.length){const m=pool.splice(Math.floor(Math.random()*pool.length),1)[0];
   if(!fxOn()||!r.shown){m.gone=true}else if(r.big){m.st='fly';m.vx=r.dir[0]*rr(40,110)+rr(-20,20);m.vy=r.dir[1]*rr(20,55)+rr(-14,14);m.vz=rr(90,170);m.rv=rr(-9,9)}else{m.st='dead';m.t=0;m.fd=r.dir[0]<0?-1:1}}
  liveSol(r).sort((a,b)=>a.slot-b.slot).forEach((m,i)=>m.slot=i)}
 else if(L.length<want&&!u.dead){const used=new Set(L.map(m=>m.slot));for(const m of r.sol){if(liveSol(r).length>=want)break;if(!m.gone&&m.st!=='dead'&&m.st!=='fly')continue;let sl=0;while(used.has(sl))sl++;used.add(sl);
   Object.assign(m,{gone:false,st:'idle',slot:sl,a:m.init?1:0,born:m.init?0:.35,z:0,rot:0,init:false,x:ax+slotX(sl),y:ay+slotY(sl)})}}
 function slotX(sl){const q=formOf(u)[sl]||[0,0];return q[0]*F[0]+q[1]*Rv[0]}
 function slotY(sl){const q=formOf(u)[sl]||[0,0];return q[0]*F[1]+q[1]*Rv[1]}
 const K=SOLK[r.kind],run=r.state==='run'||r.spd>20;
 for(const m of r.sol){
  if(m.gone)continue;
  if(m.st==='dead'){m.t+=s;m.rot=Math.min(1.45,m.t/.2*1.45)*m.fd;if(m.t>.9)m.a-=s*1.6;if(m.a<=0)m.gone=true;continue}
  if(m.st==='fly'){m.x+=m.vx*s;m.y+=m.vy*s;m.z+=m.vz*s;m.vz-=520*s;m.rot+=(m.rv||0)*s;if(m.z<=0&&m.vz<0){m.z=0;fxDust(m.x,m.y,1,.7);m.st='dead';m.t=.2;m.fd=m.vx<0?-1:1;m.rot=1.45*m.fd}continue}
  if(u.dead){m.a=Math.max(0,m.a-s*2);if(m.a<=0)m.gone=true;continue}
  if(m.born>0){m.born-=s;m.a=Math.min(1,m.a+s*3)}
  const tx=ax+slotX(m.slot)+r.kx,ty=ay+slotY(m.slot)+r.ky;
  if(jump){m.x=tx;m.y=ty;m.mv=false;m.face=face;continue}
  const dx=tx-m.x,dy=ty-m.y,d=Math.hypot(dx,dy),sp=Math.max(K.sp,r.spd*1.18);
  if(d>1.2){const v=Math.min(d,sp*s);m.x+=dx/d*v;m.y+=dy/d*v;m.mv=d>3||run;if(Math.abs(dx)>1)m.face=dx>0?1:-1}else{m.mv=false;m.face=face}
  m.ph+=s*(m.mv?K.rate:1.1)}
 r.ph+=s*(run?13:1.6)}
// 부대가 무너질 때: 병사는 튕겨 나가거나 쓰러지고, 붕괴(사기 0)면 등을 돌려 달아난다
function rigRout(u,r){
 const shown=r.shown&&fxOn();
 for(const m of liveSol(r)){if(!shown){m.gone=true;continue}
  if(u.routed){m.st='fly';m.vx=-r.F[0]*rr(1.2,2.6)+rr(-20,20);m.vy=-r.F[1]*rr(1.2,2.6)+rr(-12,12);m.vz=rr(30,70);m.rv=0}
  else{m.st='fly';m.vx=r.dir[0]*rr(30,100)+rr(-30,30);m.vy=r.dir[1]*rr(15,50)+rr(-18,18);m.vz=rr(80,160);m.rv=rr(-9,9)}}
 if(shown){fxRing(r.ax,r.ay,62,u.side==='e'?'#ffb38a':'#ffe9a8',4,.55);fxDust(r.ax,r.ay,10,1.6);ST.slow=Math.max(ST.slow,240)}}
/* ---- 그리기 ---- */
function drawFigure(c,img,sx,sy,sw,x,y,h,flip,alpha=1,rot=0,add=0){
 if(!img||!(img.naturalWidth||img.width))return;const w=h;
 c.save();c.translate(x,y);if(rot){c.translate(0,-h*.3);c.rotate(rot);c.translate(0,h*.3)}if(flip)c.scale(-1,1);c.globalAlpha*=alpha;c.drawImage(img,sx,sy,sw,sw,-w/2,-h*.95,w,h);
 if(add>0){c.globalCompositeOperation='lighter';c.globalAlpha*=add;c.drawImage(img,sx,sy,sw,sw,-w/2,-h*.95,w,h)}
 c.restore()}
function drawSoldier(c,u,r,m,dim){
 const K=SOLK[r.kind],sheet=solSheet(u.side);if(!sheet||m.gone)return;
 const down=m.st==='dead'||m.st==='fly';const seq=down?K.idle:(r.atkT>0&&!m.mv)?K.atk:m.mv?K.run:K.idle;const fr=seq[Math.floor(m.ph)%seq.length];
 const bob=down?0:(m.mv?Math.abs(Math.sin(m.ph*3.1))*1.3:Math.sin(ST.t/520+m.ph*6)*.4);
 const hop=r.atkT>0&&!down?Math.sin(Math.min(1,r.atkT/.22)*Math.PI)*2.2:0;
 const yy=m.y-bob-(m.z||0),xx=m.x+hop*m.face;
 if(m.st!=='dead'){c.fillStyle=`rgba(0,0,0,${.26*m.a*dim})`;c.beginPath();c.ellipse(m.x,m.y+.5,K.h*.27,K.h*.095,0,0,7);c.fill()}
 drawFigure(c,sheet,fr*160,K.row*160,160,xx,yy,K.h,m.face<0,m.a*dim*(m.st==='dead'?.85:1),m.rot||0,down?0:r.flash*.85)}
function drawHero(c,u,r,x,y,dim){
 const A=r.art,run=r.state==='run'||r.spd>20,atk=r.atkT>0,pose=run||atk?A.mv:A.st;
 const bob=run?Math.abs(Math.sin(r.ph))*(A.mounted?2.2:1.6):Math.sin(r.ph)*.5;
 const lean=atk?-.16*Math.sin(Math.min(1,r.atkT/.26)*Math.PI)*r.face:run?-.04*r.face:0;
 const gone=u.dead?1-r.alpha:0,gx=u.routed?-r.F[0]*gone*1.1:r.dir[0]*gone*15,gy=u.routed?-r.F[1]*gone*1.1:r.dir[1]*gone*7;
 x+=gx;y+=gy;
 c.fillStyle=`rgba(0,0,0,${.3*r.alpha*dim})`;c.beginPath();c.ellipse(x,y+1,A.h*.3,A.h*.1,0,0,7);c.fill();
 drawFigure(c,(u.routed?A.mv:pose).img,(u.routed?A.mv:pose).sx,(u.routed?A.mv:pose).sy,(u.routed?A.mv:pose).sw,x,y-bob,A.h,u.routed?r.face<0:r.face>0,r.alpha*dim,lean+(u.dead&&!u.routed?gone*.45*(r.dir[0]<0?-1:1):0),r.flash*.8)}
// 군기의 깃대. 깃발(이름표)은 모든 부대 그림 위에 따로 그린다 (drawPlate)
const BANNER_Y=52; // 발에서 깃발 아래쪽까지의 높이
function drawFlag(c,u,r,x,y,dim){
 const px=x-r.face*7;c.save();c.globalAlpha*=r.alpha*dim;c.strokeStyle='#2b1d0c';c.lineWidth=1.5;c.beginPath();c.moveTo(px,y-4);c.lineTo(px,r.ay-BANNER_Y-2);c.stroke();
 c.strokeStyle='rgba(255,225,160,.5)';c.lineWidth=.5;c.beginPath();c.moveTo(px-.5,y-4);c.lineTo(px-.5,r.ay-BANNER_Y-2);c.stroke();c.restore()}
// 발밑 표시: 진영 색 고리, 선택된 부대는 금색으로 맥동, 방어 태세는 푸른 띠
function drawUnitBase(c,u,r,dim){
 const x=r.ax,y=r.ay,col=SIDE_HUE[u.side].ring,sel=B.selU===u;
 c.save();c.translate(x,y);c.scale(1,.5);c.globalAlpha=r.alpha*dim;
 const g=c.createRadialGradient(0,0,3,0,0,31);g.addColorStop(0,`rgba(${col},.3)`);g.addColorStop(1,`rgba(${col},0)`);c.fillStyle=g;c.beginPath();c.arc(0,0,31,0,7);c.fill();
 c.strokeStyle=sel?'#ffe594':`rgba(${col},.72)`;c.lineWidth=sel?2.4+Math.sin(ST.t/150)*.8:1.3;c.beginPath();c.arc(0,0,sel?27+Math.sin(ST.t/150)*1.2:25,0,7);c.stroke();
 if(r.F){const fa=Math.atan2(r.F[1]*2,r.F[0]);c.strokeStyle=sel?'#fff3c4':`rgba(${col},1)`;c.lineWidth=3.4;c.lineCap='round';c.beginPath();c.arc(0,0,sel?27:25,fa-.42,fa+.42);c.stroke();c.lineCap='butt'}
 if(u.defend){c.strokeStyle='rgba(150,210,255,.85)';c.lineWidth=2.2;c.setLineDash([5,4]);c.beginPath();c.arc(0,0,29.5,0,7);c.stroke();c.setLineDash([])}
 c.restore()}
// 기절: 머리 위를 도는 별
function drawStun(c,u,r){const x=r.ax,y=r.ay-r.art.h-4;for(let i=0;i<3;i++){const a=ST.t/260+i*2.09,sx=x+Math.cos(a)*9,sy=y+Math.sin(a)*2.6;c.fillStyle='#ffe07a';c.strokeStyle='rgba(60,30,0,.8)';c.lineWidth=.5;c.beginPath();for(let j=0;j<10;j++){const q=j%2?1.1:2.6,b=j/10*6.283+ST.t/300;c.lineTo(sx+Math.cos(b)*q,sy+Math.sin(b)*q)}c.closePath();c.fill();c.stroke()}}
// 한 부대의 그릴 것들을 깊이 값과 함께 모은다. 깊이는 부대가 선 칸이 정하고, 같은 부대 안에서는 아래쪽이 앞이다
function unitFigures(c,u,r,out){
 const dim=u.acted&&u.side==='p'&&B.phase==='p'&&!u.dead?.74:1,band=u.fx+u.ox+u.fy+u.oy;
 const hx=r.ax+r.kx,hy=r.ay+r.ky;
 if(r.alpha>0)out.push({d:band,y:hy+.5,f:()=>{drawFlag(c,u,r,hx,hy,dim);drawHero(c,u,r,hx,hy,dim)}});
 for(const m of r.sol){if(m.gone)continue;out.push({d:band,y:m.st==='dead'?m.y-30:m.y,f:()=>drawSoldier(c,u,r,m,dim)})}}
// 이름표 = 머리 위의 군기. 왼쪽 칸은 진영 색 바탕에 장수의 한 글자(고른 부대는 이름 전체), 오른쪽 칸은 병력 숫자와 병력·기력 막대.
// 사기가 높거나 낮으면 오른쪽에 작은 화살표, 방어 태세면 왼쪽에 마름모. 머리 위에 두어 "이 숫자가 누구 것인지" 헷갈리지 않게 한다
function drawPlate(c,u,r,scale){
 const sel=u===B.selU,x=r.ax+r.kx*.5,h=11.5*scale,col=sel?'#ffda74':unitColor(u),fc=SIDE_HUE[u.side].flag,mor=MORALE.on?morOf(u):70;
 const one=/^[가-힣]$/.test(u.h||'')?u.h:(u.name||'?').slice(0,1),label=sel?u.name:one;
 c.save();c.globalAlpha=u.acted&&u.side==='p'&&B.phase==='p'?.82:1;
 c.font=`900 ${7*scale}px "Noto Serif KR",serif`;const wl=Math.max(11.5*scale,c.measureText(label).width+5*scale),wn=27*scale,w=wl+wn,bot=r.ay-BANNER_Y,top=bot-h,x0=x-w/2;
 c.beginPath();c.roundRect(x0,top,w,h,2.4*scale);c.fillStyle='rgba(9,13,15,.9)';c.fill();
 c.save();c.clip();const g=c.createLinearGradient(0,top,0,bot);g.addColorStop(0,fc[0]);g.addColorStop(1,shade(fc[0],.62));c.fillStyle=g;c.fillRect(x0,top,wl,h);c.restore();
 c.strokeStyle=col;c.lineWidth=(sel?1.2:.75)*scale;c.beginPath();c.roundRect(x0,top,w,h,2.4*scale);c.stroke();
 c.textBaseline='middle';c.textAlign='center';c.fillStyle='#fff8e6';c.fillText(label,x0+wl/2,top+h*.52);
 c.font=`800 ${7.3*scale}px "Noto Sans KR",system-ui,sans-serif`;c.fillStyle=u.side==='e'?'#ffdcd4':'#f2fff7';c.fillText(fmt(u.troops),x0+wl+wn/2,top+h*.4);
 const bx=x0+wl+1.8*scale,bw=wn-3.6*scale,by=bot-3.3*scale;c.fillStyle='rgba(0,0,0,.7)';c.fillRect(bx,by,bw,2.4*scale);c.fillStyle=unitColor(u);c.fillRect(bx,by,bw*clamp(u.troops/u.max,0,1),1.5*scale);c.fillStyle='#7ba2ff';c.fillRect(bx,by+1.6*scale,bw*clamp(u.mp/100,0,1),.8*scale);
 if(MORALE.on&&(mor>=MORALE.high||mor<MORALE.low)){const up=mor>=MORALE.high;c.fillStyle=up?'#ffd76a':mor<MORALE.shaken?'#ff5d47':'#ffa46b';const mx=x0+w+3.4*scale,my=top+h*.5,q=2.5*scale;c.beginPath();if(up){c.moveTo(mx,my-q);c.lineTo(mx+q,my+q*.7);c.lineTo(mx-q,my+q*.7)}else{c.moveTo(mx,my+q);c.lineTo(mx+q,my-q*.7);c.lineTo(mx-q,my-q*.7)}c.closePath();c.fill();c.strokeStyle='rgba(0,0,0,.7)';c.lineWidth=.5;c.stroke()}
 if(u.defend){const mx=x0-3.6*scale,my=top+h*.5,q=2.6*scale;c.fillStyle='#9fd3ff';c.beginPath();c.moveTo(mx,my-q);c.lineTo(mx+q*.8,my);c.lineTo(mx,my+q);c.lineTo(mx-q*.8,my);c.closePath();c.fill();c.strokeStyle='rgba(0,0,0,.7)';c.lineWidth=.5;c.stroke()}
 c.restore();
 plates.push({x,top,w,h,u})}
