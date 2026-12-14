/* ---------------- camera & input ---------------- */
let scene='title';
const camW={x:520,y:360,z:1},camB={x:0,y:0,z:1};
const cam=()=>scene==='battle'?camB:camW;
const ptrs=new Map();let drag=null,pinch=null;
cv.addEventListener('pointerdown',e=>{realmFlight++;cv.setPointerCapture(e.pointerId);ptrs.set(e.pointerId,{x:e.clientX,y:e.clientY});const c=cam();
 if(ptrs.size===1)drag={x:e.clientX,y:e.clientY,moved:false,cx:c.x,cy:c.y};
 else if(ptrs.size===2){const p=[...ptrs.values()];pinch={d:Math.max(1,Math.hypot(p[0].x-p[1].x,p[0].y-p[1].y)),z:c.z,at:toWorld((p[0].x+p[1].x)/2,(p[0].y+p[1].y)/2)};if(drag)drag.moved=true}});
cv.addEventListener('pointermove',e=>{if(!ptrs.has(e.pointerId))return;ptrs.set(e.pointerId,{x:e.clientX,y:e.clientY});const c=cam();
 if(ptrs.size===2&&pinch){const p=[...ptrs.values()];const d=Math.hypot(p[0].x-p[1].x,p[0].y-p[1].y);c.z=clamp(pinch.z*d/pinch.d,zMin(),2.4);
 if(scene==='world'){
 c.x=pinch.at[0]-(p[0].x+p[1].x-VW)/(2*c.z);c.y=pinch.at[1]-(p[0].y+p[1].y-VH)/(2*c.z);clampCam();
 }return}
 if(drag){const dx=e.clientX-drag.x,dy=e.clientY-drag.y;if(Math.hypot(dx,dy)>7)drag.moved=true;if(drag.moved){c.x=drag.cx-dx/c.z;c.y=drag.cy-dy/c.z;clampCam()}}});
const pup=e=>{if(!ptrs.has(e.pointerId))return;ptrs.delete(e.pointerId);if(ptrs.size===1&&scene==='world'&&pinch)drag={...Array.from(ptrs.values())[0],cx:camW.x,cy:camW.y,moved:true};
 if(ptrs.size<2)pinch=null;
 if(ptrs.size===0){if(drag&&!drag.moved&&e.type!=='pointercancel'){if(scene==='world')worldTap(e.clientX,e.clientY);else if(scene==='battle')battleTap(e.clientX,e.clientY)}drag=null}};
cv.addEventListener('pointerup',pup);cv.addEventListener('pointercancel',pup);
// 지도는 pointerup에서 성을 연다. 이어지는 합성 click이 새 창의 닫기·내정 버튼을 누르지 않게 한다.
cv.addEventListener('touchend',e=>{if(scene==='world'&&e.cancelable)e.preventDefault()},{passive:false});
cv.addEventListener('wheel',e=>{e.preventDefault();realmFlight++;const c=cam();const z0=c.z;c.z=clamp(c.z*(e.deltaY<0?1.12:1/1.12),zMin(),2.4);
 const wx=(e.clientX-VW/2)/z0+c.x,wy=(e.clientY-VH/2)/z0+c.y;c.x=wx-(e.clientX-VW/2)/c.z;c.y=wy-(e.clientY-VH/2)/c.z;clampCam()},{passive:false});
function zMin(){return scene==='battle'?0.45:Math.max(.27,Math.min((VW-72)/640,(VH-190)/500,1.05))}
function clampCam(){const c=cam();if(scene==='world'){c.x=clamp(c.x,0,1000);c.y=clamp(c.y,0,portrait()?720+VH/(3*c.z):720)}else if(B.N){const w=B.N*TW/2;c.x=clamp(c.x,-w,w);c.y=clamp(c.y,portrait()?-VH/(4*c.z):-40,B.N*TH)}}
const toWorld=(sx,sy)=>{const c=cam();return[(sx-VW/2)/c.z+c.x,(sy-VH/2)/c.z+c.y]};

/* ================= WORLD ================= */
let W=null,busy=false,sel=-1;
const LAND=[[60,150],[150,95],[260,70],[380,95],[470,70],[560,40],[650,30],[760,28],[870,70],[905,130],[870,175],[800,185],[790,205],[880,215],[915,260],[880,300],[860,330],[905,370],[880,420],[905,470],[935,520],[905,570],[870,620],[800,665],[700,700],[560,712],[420,705],[300,690],[180,650],[100,590],[50,500],[35,400],[45,280]];
const RIVERS=[[[250,250],[330,235],[420,262],[520,262],[600,258],[700,262],[760,240],[815,205]],[[120,470],[200,545],[300,560],[380,590],[470,628],[580,640],[690,628],[770,575],[860,540],[925,520]],[[360,455],[420,475],[470,500],[500,560]]];
let MOUNT=[];
function genMountains(){let s=7;const r=()=>(s=s*16807%2147483647)/2147483647;MOUNT=[];
 const zones=[[60,320,250,560,26],[560,120,620,260,9],[230,330,450,420,10],[420,640,560,700,6]];
 zones.forEach(([x0,y0,x1,y1,n])=>{for(let i=0;i<n*3&&MOUNT.length<200;i++){const x=x0+r()*(x1-x0),y=y0+r()*(y1-y0);if(CITY_DEF.some(c=>Math.hypot(c[1]-x,c[2]-y)<42))continue;MOUNT.push([x,y,10+r()*14])}});}

function newWorld(){
 const cities=CITY_DEF.map(([name,x,y,size],id)=>{const S=SIZE[size];return{id,name,x,y,size,owner:NEU,
  troops:{s:900,m:1400,l:2000,c:2600}[size]+ri(-200,300),food:1800,b:{office:1,farm:1,market:1,barracks:1,wall:size==='c'?2:1,store:1},
  morale:ri(55,70),pop:S.pop,wallDmg:0,rebel:0,warned:false,training:0,scout:0,fresh:false,gov:null,policy:'bal',forts:{tower:0,bastion:0}}});
 let starts=[];
 for(let tries=0;tries<300&&starts.length<4;tries++){starts=[];const ids=[...cities.keys()].sort(()=>rnd()-.5);
  for(const id of ids){if(starts.length<4&&starts.every(s=>gdist(s,id)>=3))starts.push(id)}}
 if(starts.length<4){starts=[...cities.keys()].sort(()=>rnd()-.5).slice(0,4)}
 starts.forEach((id,o)=>{const c=cities[id];c.owner=o;c.troops=3200;c.food=2500;c.morale=65});
 return{t:1,season:(STATS.seasons||0)+1,gold:2600,fatigue:0,cities,capital:starts[0],alliance:null,allyCd:0,truce:{},boss:null,raids:[],used:{},injured:{},
  wander:null,sortied:false,hunted:false,reserve:800,elim:{},eventsDone:{},over:false,uniqueTaken:{},hs:{},back:{},recruits:0};
}
function gdist(a,b){const d=new Array(16).fill(-1);d[a]=0;const q=[a];while(q.length){const x=q.shift();for(const n of ADJ[x])if(d[n]<0){d[n]=d[x]+1;q.push(n)}}return d[b]}
const mine=()=>W.cities.filter(c=>c.owner===0);
function comps(owner){const seen=new Set(),out=[];
 for(const c of W.cities){if(c.owner!==owner||seen.has(c.id))continue;const comp=[];const q=[c.id];seen.add(c.id);
  while(q.length){const x=q.shift();comp.push(x);for(const n of ADJ[x])if(!seen.has(n)&&W.cities[n].owner===owner){seen.add(n);q.push(n)}}out.push(comp)}return out}
const compOf=id=>comps(W.cities[id].owner).find(cp=>cp.includes(id))||[id];
const foodCap=c=>2500+2000*(c.b.store-1);
const foodProd=c=>(70+55*c.b.farm)*SIZE[c.size].mul*(0.5+c.morale/200)*Math.min(1,c.pop/SIZE[c.size].pop+.3)*polMul(c,'food');
const foodUse=c=>c.troops*0.04;
const goldProd=c=>(45+40*c.b.market)*SIZE[c.size].mul*(0.5+c.morale/200)*polMul(c,'gold');

