/* ---- 전투 부대 그리기 rev2 (전투 화면 전면 개선) ----
   rev2 (2차 개선): 진영 색 테두리, 좁힌 대열, 이웃 부대가 붙으면 대열을 더 모음, 방향별(4방향) 그림 연결 준비(HERO_SHEETS · SOLDIER_SHEETS)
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
const SOLK={inf:{row:0,idle:[0],run:[1,2],atk:[3],h:22,rate:9,sp:92},cav:{row:2,idle:[0],run:[1,2],atk:[3],h:29,rate:12,sp:150},arc:{row:3,idle:[0],run:[2,3],atk:[1],h:22,rate:9,sp:92}};
// 대열: [앞뒤, 좌우] (한 칸을 1로 본 값. 앞이 +). 앞줄부터 채운다
// rev2: 대열이 자기 칸 안에 들어오게 좁혔다(옆 칸 부대와 병사가 섞이지 않게)
const FORM={
 inf:[[.29,-.24],[.32,0],[.29,.24],[-.27,-.24],[-.3,0],[-.27,.24]],
 cav:[[.28,-.21],[.28,.21],[-.29,-.21],[-.29,.21]],
 arc:[[.29,-.24],[.32,0],[.29,.24],[-.28,-.15],[-.28,.15]],
 gd:[[.27,-.23],[.27,.23],[-.29,0]]};
// 그림 둘레에 진영 색 테두리를 두른 사본. 빽빽한 전열에서도 병사와 장수가 한 명씩 구분된다. rad: 원본 그림 기준 굵기(px)
const OUTLINE={p:'rgba(52,196,154,.8)',e:'rgba(236,88,68,.8)',a:'rgba(120,146,240,.8)'};
function outlineSheet(img,color,rad){
 const w=img.naturalWidth||img.width,h=img.naturalHeight||img.height;if(!w)return null;
 try{const o=document.createElement('canvas');o.width=w;o.height=h;const x=o.getContext('2d');
  for(let i=0;i<12;i++){const a=i/12*6.283;x.drawImage(img,Math.cos(a)*rad,Math.sin(a)*rad)}
  x.globalCompositeOperation='source-in';x.fillStyle=color;x.fillRect(0,0,w,h);x.globalCompositeOperation='source-over';x.drawImage(img,0,0);return o}catch(e){return null}}
const SIDE_ART=new Map();
function sideArt(img,side,rad){if(!img||!(img.naturalWidth||img.width))return img;let m=SIDE_ART.get(img);if(!m)SIDE_ART.set(img,m={});return m[side]||(m[side]=outlineSheet(img,OUTLINE[side],rad)||img)}
/* ---- 방향별 그림 (4방향 그림 연결 준비 · docs/그래픽_요청.md A·B 규격) ----
   그림 파일이 오면 game/assets/ 에 넣고 아래 표에 한 줄씩 적으면 된다. 표에 없는 장수·병종은 지금의 임시 그림을 쓴다.
   한 장 = 가로 6칸 × 세로 2칸. 장수: 서 있기 2 · 이동 4 / 공격 3 · 피격 1 · 필살기 2. 병사: 서 있기 2 · 이동 4 / 공격 3 · 쓰러짐 2.
   그림은 오른쪽을 본다. se = 화면 아래쪽을 보는 앞모습, ne = 화면 위쪽을 보는 뒷모습. 왼쪽은 뒤집어 쓴다. */
// 적는 법(파일 이름 앞에 그림 표기 "asset" 과 쌍점을 붙인다. 여기 주석에 그대로 쓰면 빌드가 없는 파일을 찾으므로 풀어서 적는다):
//   HERO_SHEETS:    guanyu:{se:'<asset표기>hero-guanyu-se.webp', ne:'<asset표기>hero-guanyu-ne.webp'},
//   SOLDIER_SHEETS: inf:{se:'<asset표기>soldier-inf-se.webp', ne:'<asset표기>soldier-inf-ne.webp'},   (inf · cav · arc · guard)
// foot: 한 칸 높이에서 발이 닿는 위치(0~1, 위에서부터). 그림마다 발 높이가 다르면 적는다. 없으면 .91
//   예: guanyu:{ne:..., foot:233/256}  (관우 NE 시트는 256칸의 233px 에 발이 있다)
const HERO_SHEETS={guanyu:{ne:'asset:hero-guanyu-ne.webp',foot:233/256}};
const SOLDIER_SHEETS={};
const DIR_ART={hero:{},sol:{}},DIR_FOOT={hero:{},sol:{}};
for(const [kind,tbl] of [['hero',HERO_SHEETS],['sol',SOLDIER_SHEETS]])for(const k in tbl){
 for(const d of ['se','ne'])if(tbl[k][d]){const im=new Image();im.src=tbl[k][d];(DIR_ART[kind][k]=DIR_ART[kind][k]||{})[d]=im}
 if(tbl[k].foot)DIR_FOOT[kind][k]=tbl[k].foot}
function setDirSheet(kind,key,dir,img){(DIR_ART[kind][key]=DIR_ART[kind][key]||{})[dir]=img}
const DIR_FR={hero:{idle:[0,1],move:[2,3,4,5],attack:[6,7,8],hit:[9],skill:[10,11]},sol:{idle:[0,1],move:[2,3,4,5],attack:[6,7,8],fall:[9,10]}};
const DIR_CELL={hero:54,sol:33}; // 한 칸을 전장에 그리는 높이. 규격의 인물 크기(장수 180/256, 병사 86/128)가 지금 그림과 같은 크기로 나온다
// 바라보는 칸 방향 → 그림 방향과 좌우 뒤집기
const dirOf=(fx,fy)=>({d:fx+fy>0?'se':'ne',flip:fx-fy<0});
// 방향별 그림에서 한 칸을 고른다. k: 되풀이 동작은 흐른 칸 수, 한 번 하는 동작은 진행도 0~1. 한 방향만 있으면 그것으로 대신한다. 없으면 null
function dirFrame(kind,key,dir,anim,k){
 const S=DIR_ART[kind][key];if(!S)return null;const img=S[dir]||S.se||S.ne,w=img&&(img.naturalWidth||img.width);if(!w)return null;
 const fr=DIR_FR[kind][anim]||DIR_FR[kind].idle,loop=anim==='idle'||anim==='move',i=fr[loop?Math.floor(Math.max(0,k))%fr.length:Math.min(fr.length-1,Math.floor(clamp(k,0,.999)*fr.length))],cw=w/6;
 return{img,sx:i%6*cw,sy:Math.floor(i/6)*cw,sw:cw,cell:i,dir:S[dir]?dir:S.se?'se':'ne'}}
// 방향별 병사 그림의 녹색 천(색상 95~145도)을 진영 색으로 바꾼 사본
const DIR_TINT=new Map();
function tintDir(img,side){let m=DIR_TINT.get(img);if(!m)DIR_TINT.set(img,m={});if(m[side])return m[side];
 const w=img.naturalWidth||img.width,h=img.naturalHeight||img.height,cv2=document.createElement('canvas');cv2.width=w;cv2.height=h;const x=cv2.getContext('2d',{willReadFrequently:true});x.drawImage(img,0,0);
 try{const d=x.getImageData(0,0,w,h),a=d.data,T2=SIDE_HUE[side];for(let i=0;i<a.length;i+=4){if(a[i+3]<8)continue;const [hh,ss,ll]=rgb2hsl(a[i],a[i+1],a[i+2]);if(hh<95||hh>145||ss<.25)continue;const [r,g,b]=hsl2rgb(T2.h,Math.max(ss,T2.s),ll);a[i]=r;a[i+1]=g;a[i+2]=b}x.putImageData(d,0,0)}catch(e){}
 return m[side]=cv2}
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
 return{st,mv,mounted,h:u.boss?50:mounted?46:38}}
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
 if(r.atkT>(r.atkSeen||0)+.001)r.atkMax=r.atkT; // 방금 시작한 공격·필살기 동작의 길이
 r.flash=Math.max(0,r.flash-s*5);r.atkT=Math.max(0,r.atkT-s);r.atkSeen=r.atkT;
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
 r.sq=lerp(r.sq??1,(r.crowd||0)>=2?.8:r.crowd===1?.9:1,jump?1:1-Math.pow(.01,s)); // 이웃 부대가 붙어 있으면 대열을 가운데로 모은다
 function slotX(sl){const q=formOf(u)[sl]||[0,0];return(q[0]*F[0]+q[1]*Rv[0])*r.sq}
 function slotY(sl){const q=formOf(u)[sl]||[0,0];return(q[0]*F[1]+q[1]*Rv[1])*r.sq}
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
function drawFigure(c,img,sx,sy,sw,x,y,h,flip,alpha=1,rot=0,add=0,foot=.95){
 if(!img||!(img.naturalWidth||img.width))return;const w=h;
 c.save();c.translate(x,y);if(rot){c.translate(0,-h*.3);c.rotate(rot);c.translate(0,h*.3)}if(flip)c.scale(-1,1);c.globalAlpha*=alpha;c.drawImage(img,sx,sy,sw,sw,-w/2,-h*foot,w,h);
 if(add>0){c.globalCompositeOperation='lighter';c.globalAlpha*=add;c.drawImage(img,sx,sy,sw,sw,-w/2,-h*foot,w,h)}
 c.restore()}
// 병사 그림(진영 색 + 테두리)을 화면에 그리는 크기에 가깝게 미리 줄여 둔다. 매 화면 큰 그림을 줄여 그리는 비용이 없어진다(rev2 · 최적화)
const SOLSMALL={};
function solSmall(side){
 if(SOLSMALL[side])return SOLSMALL[side];const t=solSheet(side);if(!t)return null;
 const o=sideArt(t,side,3.4),w=o.width||o.naturalWidth,sm=document.createElement('canvas');sm.width=sm.height=w/2;const x=sm.getContext('2d');x.imageSmoothingQuality='high';x.drawImage(o,0,0,w/2,w/2);
 return SOLSMALL[side]=sm}
function drawSoldier(c,u,r,m,dim){
 const K=SOLK[r.kind];if(m.gone)return;
 const down=m.st==='dead'||m.st==='fly',atk=r.atkT>0&&!m.mv&&!down;
 const bob=down?0:(m.mv?Math.abs(Math.sin(m.ph*3.1))*1.2:Math.sin(ST.t/520+m.ph*6)*.35);
 const hop=atk?Math.sin(Math.min(1,r.atkT/.22)*Math.PI)*2:0,yy=m.y-bob-(m.z||0),xx=m.x+hop*m.face;
 if(m.st!=='dead'){c.fillStyle=`rgba(0,0,0,${.26*m.a*dim})`;c.beginPath();c.ellipse(m.x,m.y+.5,K.h*.27,K.h*.095,0,0,7);c.fill()}
 // 방향별 그림이 등록되어 있으면 그것을 쓴다
 const [fx,fy]=facingOf(u),D=dirOf(fx,fy),df=dirFrame('sol',u.cls==='str'||u.cls==='heal'?'guard':r.kind,D.d,down?'fall':atk?'attack':m.mv?'move':'idle',down?Math.min(.99,(m.t||0)/.3+.5):atk?1-r.atkT/.36:m.mv?m.ph:ST.t/700+m.ph);
 if(df){drawFigure(c,sideArt(tintDir(df.img,u.side),u.side,2.6),df.sx,df.sy,df.sw,xx,yy,DIR_CELL.sol,m.mv?m.face<0:D.flip,m.a*dim*(m.st==='dead'?.85:1),down?m.rot||0:0,down?0:r.flash*.85,.91);return}
 const sheet=solSmall(u.side);if(!sheet)return;const q=sheet.width/4;
 const seq=down?K.idle:atk?K.atk:m.mv?K.run:K.idle,fr=seq[Math.floor(m.ph)%seq.length];
 drawFigure(c,sheet,fr*q,K.row*q,q,xx,yy,K.h*(r.sq<.86?.95:1),m.face<0,m.a*dim*(m.st==='dead'?.85:1),m.rot||0,down?0:r.flash*.85)}
function drawHero(c,u,r,x,y,dim){
 const A=r.art,run=r.state==='run'||r.spd>20,atk=r.atkT>0,pose=run||atk||u.routed?A.mv:A.st;
 const bob=run?Math.abs(Math.sin(r.ph))*(A.mounted?2.2:1.6):Math.sin(r.ph)*.5;
 const lean=atk?-.16*Math.sin(Math.min(1,r.atkT/.26)*Math.PI)*r.face:run?-.04*r.face:0;
 // 쓰러질 때는 맞은 쪽으로 밀려나고, 붕괴하면 등을 돌려 달아난다
 const gone=u.dead?1-r.alpha:0;x+=u.routed?-r.F[0]*gone*1.1:r.dir[0]*gone*15;y+=u.routed?-r.F[1]*gone*1.1:r.dir[1]*gone*7;
 c.fillStyle=`rgba(0,0,0,${.3*r.alpha*dim})`;c.beginPath();c.ellipse(x,y+1,A.h*.3,A.h*.1,0,0,7);c.fill();
 const fall=u.dead&&!u.routed?gone*.45*(r.dir[0]<0?-1:1):0;
 // 방향별 그림이 등록되어 있으면 그것을 쓴다(바라보는 쪽에 따라 앞모습·뒷모습, 동작별 칸)
 const [fx,fy]=u.routed?[-facingOf(u)[0],-facingOf(u)[1]]:facingOf(u),D=dirOf(fx,fy),anim=atk?((r.atkMax||0)>=.6?'skill':'attack'):r.flash>.45?'hit':run||u.routed?'move':'idle';
 // 장수는 앞모습(se)이 도착하기 전에는 뒷모습을 아래 방향에 쓰지 않고 임시 그림을 쓴다(모든 장수 공통).
 const key=typeof artKey==='function'?artKey(u):null;
 const df=D.d==='se'&&!DIR_ART.hero[key]?.se?null:dirFrame('hero',key,D.d,anim,anim==='attack'||anim==='skill'?1-r.atkT/Math.max(.36,r.atkMax||.36):anim==='move'?r.ph/1.6:ST.t/650);
 r.shownArt=df?{dir:df.dir,flip:D.flip,anim,cell:df.cell}:{dir:'side',flip:r.face>0,anim:run||atk?'move':'idle'};
 if(df){drawFigure(c,sideArt(df.img,u.side,3.6),df.sx,df.sy,df.sw,x,y-bob,DIR_CELL.hero,D.flip,r.alpha*dim,fall,r.flash*.8,DIR_FOOT.hero[key]??.91);return}
 drawFigure(c,sideArt(pose.img,u.side,2.5),pose.sx,pose.sy,pose.sw,x,y-bob,A.h,u.routed?r.face<0:r.face>0,r.alpha*dim,lean+fall,r.flash*.8)}
// 군기의 깃대. 깃발(이름표)은 모든 부대 그림 위에 따로 그린다 (drawPlate)
const BANNER_Y=52; // 발에서 깃발 아래쪽까지의 높이
function drawFlag(c,u,r,x,y,dim){
 const px=x-r.face*7;c.save();c.globalAlpha*=r.alpha*dim;c.strokeStyle='#2b1d0c';c.lineWidth=1.5;c.beginPath();c.moveTo(px,y-4);c.lineTo(px,r.ay-BANNER_Y-2);c.stroke();
 c.strokeStyle='rgba(255,225,160,.5)';c.lineWidth=.5;c.beginPath();c.moveTo(px-.5,y-4);c.lineTo(px-.5,r.ay-BANNER_Y-2);c.stroke();c.restore()}
// 발밑 표시: 진영 색 고리, 선택된 부대는 금색으로 맥동, 방어 태세는 푸른 띠
function drawUnitBase(c,u,r,dim){
 const x=r.ax,y=r.ay,col=SIDE_HUE[u.side].ring,sel=B.selU===u;
 c.save();c.translate(x,y);c.scale(1,.5);c.globalAlpha=r.alpha*dim;
 const g=c.createRadialGradient(0,0,3,0,0,31);g.addColorStop(0,`rgba(${col},.34)`);g.addColorStop(.75,`rgba(${col},.2)`);g.addColorStop(1,`rgba(${col},0)`);c.fillStyle=g;c.beginPath();c.arc(0,0,31,0,7);c.fill();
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
