const TW=64,TH=32,HZ=12;
let B={};
function mkTile(t,h=0){return{t,h,fire:0,v:rnd(),ex:0}}
function genMap(kind){
 const N=kind==='boss'?20:22;const m=[];for(let y=0;y<N;y++){m.push([]);for(let x=0;x<N;x++)m[y].push(mkTile('plain'))}
 const inW=(x,y)=>kind!=='boss'&&x<=8&&y<=8;
 const blob=(cx,cy,n,t)=>{for(let i=0;i<n;i++){const x=clamp(cx+ri(-2,2),0,N-1),y=clamp(cy+ri(-2,2),0,N-1);if(inW(x,y))continue;m[y][x]=mkTile(t,t==='hill'?1:0)}};
 for(let i=0;i<8;i++)blob(ri(0,N-1),ri(0,N-1),ri(4,8),'forest');
 const hills=kind==='boss'?[[6,11],[12,5],[14,14]]:[[14,6],[6,14],[15,15]];hills.forEach(([x,y])=>blob(x,y,5,'hill'));
 const rs=kind==='boss'?19:25;
 for(let x=0;x<N;x++){const y=rs-x;if(y>=0&&y<N&&!inW(x,y))m[y][x]=mkTile('water')}
 const road=(x,y)=>{if(x<0||y<0||x>=N||y>=N)return;const t=m[y][x];m[y][x]=mkTile(t.t==='water'?'bridge':'road')};
 if(kind==='boss'){[[9,10],[10,9],[4,15],[15,4]].forEach(([x,y])=>m[y][x]=mkTile('bridge'));for(let i=10;i<N;i++)road(i,i);for(let i=2;i<10;i++)road(i,i)}
 else{
  for(let y=0;y<8;y++)for(let x=0;x<8;x++)m[y][x]=mkTile('town');
  for(let i=0;i<=8;i++){m[i][8]=mkTile('wall',2);m[8][i]=mkTile('wall',2)}
  m[4][8]=mkTile('gate',2);m[8][4]=mkTile('gate',2);
  for(let x=9;x<=19;x++)road(x,4);for(let y=4;y<=19;y++)road(19,y);for(let y=9;y<=19;y++)road(4,y);for(let x=4;x<=19;x++)road(x,19);
  m[13][12]=mkTile('bridge');
  for(let x=2;x<8;x++)m[4][x]=mkTile('road');for(let y=2;y<8;y++)m[y][4]=mkTile('road');
  for(let y=0;y<8;y++)for(let x=0;x<8;x++){if(m[y][x].t!=='town')continue;if(man(x,y,2,2)<=1)continue;if(rnd()<.28)m[y][x]=mkTile('house')}
  m[2][2]=mkTile('office');
  [[7,4],[4,7],[5,5],[6,2],[2,6],[3,3]].forEach(([x,y])=>{if(m[y][x].t==='house')m[y][x]=mkTile('town')});
 }
 return{N,m};
}
function enemyGen(g,troops,owner,boss){const [name,h,isBoss]=g;const bo=boss||isBoss;
 return{generic:{name,h,cls:bo?'str':pick(['cav','inf','inf','arc']),atk:bo?92:ri(66,84),def:bo?82:ri(60,80),mv:4,rng:1,vis:4,boss:bo},troops,owner}}
function mkUnit(spec,side,color){
 let u;
 if(spec.key){const g=heroOf(spec.key);const m=lvMul(spec.key)*fatMul(spec.key);u={key:spec.key,name:g.name,h:g.h,cls:g.cls,atk:g.atk*m*growOf(spec.key,'atk'),def:g.def*m*growOf(spec.key,'def'),mv:g.mv+traitVal(spec.key,'march'),rng:g.rng,vis:g.vis+traitVal(spec.key,'scout'),sk:heroSkill(spec.key),lv:R[spec.key].lv,tr:traitMap(spec.key),awk:R[spec.key].awk||0,grow:{tac:growOf(spec.key,'tac'),mp:growOf(spec.key,'mp'),heal:growOf(spec.key,'heal'),mor:growOf(spec.key,'mor')}}}
 else{const g=spec.generic||{};const ally=spec.g;
  if(ally){u={name:ally[0],h:ally[1],cls:pick(['cav','inf']),atk:82,def:78,mv:5,rng:1,vis:4}}
  else{u={name:g.name,h:g.h,cls:g.cls,atk:g.atk,def:g.def,mv:g.cls==='cav'?6:g.mv,rng:g.cls==='arc'?2:g.rng,vis:g.vis,boss:g.boss};if(g.boss){u.sk={name:'태평요술',type:'bolt',cost:50,mul:.9,desc:'적 부대 셋에게 낙뢰'};u.mv=3}}}
 Object.assign(u,{id:B.uid++,side,color,troops:Math.max(50,Math.round(spec.troops)),max:Math.max(50,Math.round(spec.troops)),mp:(u.awk||0)>=3?AWK.mp:30,x:0,y:0,fx:0,fy:0,acted:false,moved:false,defend:false,stun:0,dead:false,ox:0,oy:0,dmgDealt:0});
 return u;
}
function runBattle(cfg){
 return new Promise(res=>{
  seed=SIM.seed?SIM.seed:(seed+Date.now())%2147483646+1;
  const {N,m}=genMap(cfg.kind);
  stageReset();
  B={cfg,N,m,uid:1,units:[],round:1,phase:'p',state:'idle',selU:null,reach:null,hl:new Map(),fx:[],vis:new Uint8Array(N*N),
   gates:[],maxRound:cfg.maxRound||20,done:false,fallen:[],resolve:res,office:cfg.kind==='boss'?null:[2,2],skipCut:B.skipCut||false,preview:null,undo:null};
  if(cfg.kind!=='boss'){const gx=gateMax(cfg.wall||1)*(GATE_SIZE[cfg.size]||1),gm=Math.round(gx*(1-(cfg.wallDmg||0)));[[8,4],[4,8]].forEach(([x,y])=>B.gates.push({x,y,hp:gm,max:Math.round(gx)}));
   B.towers=[];for(let i=0;i<Math.min(cfg.forts?.tower||0,B.gates.length);i++)B.towers.push({gate:i});B.bastion=!!cfg.forts?.bastion}else{B.towers=[];B.bastion=false}
  const pCol=LORDS[0].color;
  const eCol=o=>oColor(o);
  const pu=cfg.pUnits.map(s=>mkUnit(s,'p',pCol));
  const eu=cfg.eUnits.map(s=>mkUnit(s,'e',eCol(s.owner)));
  const au=(cfg.aUnits||[]).map(s=>mkUnit(s,'a',oColor(s.o)));
  const spawn=(units,cands)=>{const free=cands.filter(([x,y])=>passable(x,y)&&!B.units.some(u=>u.x===x&&u.y===y));units.forEach((u,i)=>{const p=free[i]||free[0];u.x=u.fx=p[0];u.y=u.fy=p[1];B.units.push(u)})};
  const zone=(x0,x1,y0,y1,cx,cy)=>{const a=[];for(let y=y0;y<=y1;y++)for(let x=x0;x<=x1;x++)a.push([x,y]);return a.sort((p,q)=>man(p[0],p[1],cx,cy)-man(q[0],q[1],cx,cy))};
  const inner=[[2,2],[7,4],[4,7],[5,5],[6,2],[2,6],[3,3]];
  if(cfg.kind==='siege'){spawn(pu,zone(15,N-1,15,N-1,19,19));spawn(eu,[[7,4],[4,7],[2,2],[5,5],[3,3],[6,2],[2,6]].filter(([x,y])=>passable(x,y)));
   eu.forEach(u=>{u.guard=true;u.post=[u.x,u.y]})}
  else if(cfg.kind==='defense'){spawn(pu,inner.filter(([x,y])=>passable(x,y)));spawn(eu,zone(15,N-1,15,N-1,19,19))}
  else{spawn(pu,zone(14,N-1,14,N-1,17,17));spawn(au,zone(15,N-1,9,13,17,11));spawn(eu,zone(0,6,0,6,3,3))}
  if(cfg.kind==='defense')for(let y=0;y<=8;y++)for(let x=0;x<=8;x++)m[y][x].ex=1;
  computeVision();
  B.units.forEach(u=>{const f=B.units.filter(o=>foe(o,u)).sort((a,b)=>man(a.x,a.y,u.x,u.y)-man(b.x,b.y,u.x,u.y))[0];if(f)setFace(u,f.x-u.x,f.y-u.y)});markHidden('p');
  const p0=pu[0];const s=iso(p0.x,p0.y,0);camB.x=s[0];camB.y=s[1]-32;camB.z=camHome();
  initMorale(cfg);duelInit();
  scene='battle';showBattleUI();setHint(objText());checkpoint();
  turnBanner(cfg.title,'#f3d98f',cfg.kind==='siege'?'공성전 · 아래에서 위로 진격':cfg.kind==='defense'?'방어전 · 관청을 지켜라':'토벌전 · 적장을 쓰러뜨려라');
  BEV.emit('battle:start',{kind:cfg.kind,title:cfg.title,size:B.N,units:B.units.map(uref),towers:B.towers.length,bastion:B.bastion});
  if(B.towers.length||B.bastion)log(`${cfg.kind==='defense'?'아군':'적'} 방어 시설: ${[B.towers.length?`방어탑 ${B.towers.length}기(성문 근처 ${FORT.tower.rng}칸 사격, 성문이 부서지면 무너짐)`:'',B.bastion?`보루(관청 주변 수비 +${Math.round(FORT.bastion.def*100)}%)`:''].filter(Boolean).join(', ')}`,cfg.kind==='defense'?'g':'w');
  log(cfg.kind==='siege'?'성문을 부수고 관청(금색 깃발)을 점령하세요. 성 안은 시야가 닿아야 보입니다.':cfg.kind==='defense'?'관청을 지키세요. 적을 섬멸하거나 15라운드를 버티면 승리합니다.':'장각을 쓰러뜨리면 승리합니다.');
 });
}
const inB=(x,y)=>x>=0&&y>=0&&x<B.N&&y<B.N;
const T=(x,y)=>B.m[y][x];
const passable=(x,y)=>inB(x,y)&&!['water','wall','gate','house'].includes(T(x,y).t);
const unitAt=(x,y)=>B.units.find(u=>!u.dead&&u.x===x&&u.y===y);
const foe=(a,b)=>(a.side==='e')!==(b.side==='e');
const gateAt=(x,y)=>B.gates.find(g=>g.x===x&&g.y===y&&g.hp>0);
const gateOwner=()=>B.cfg.kind==='defense'?'p':'e';
function iso(x,y,h){return[(x-y)*TW/2,(x+y)*TH/2-h*HZ]}
function tcost(u,x,y){const t=T(x,y).t;if(['water','wall','gate','house'].includes(t))return 99;if(t==='forest')return CLS[u.cls].f;if(t==='hill')return CLS[u.cls].hl;return 1}
const DIRS=[[1,0],[-1,0],[0,1],[0,-1]];
function reach(u,forAI){
 const N=B.N,dist=new Float32Array(N*N).fill(1e9),prev=new Int32Array(N*N).fill(-1);const k=(x,y)=>y*N+x;
 const hostiles=B.units.filter(o=>!o.dead&&foe(o,u)&&(forAI||u.side!=='p'||unitVisible(o)));
 const zoc=new Uint8Array(N*N);hostiles.forEach(o=>DIRS.forEach(([dx,dy])=>{if(inB(o.x+dx,o.y+dy))zoc[k(o.x+dx,o.y+dy)]=1}));
 const blocked=new Uint8Array(N*N);B.units.forEach(o=>{if(!o.dead&&foe(o,u)&&(forAI||u.side!=='p'||unitVisible(o)))blocked[k(o.x,o.y)]=1});
 dist[k(u.x,u.y)]=0;const q=[[u.x,u.y]];
 while(q.length){let bi=0;for(let i=1;i<q.length;i++)if(dist[k(...q[i])]<dist[k(...q[bi])])bi=i;const [x,y]=q.splice(bi,1)[0];const d=dist[k(x,y)];
  if(zoc[k(x,y)]&&!(x===u.x&&y===u.y))continue;
  for(const [dx,dy] of DIRS){const nx=x+dx,ny=y+dy;if(!inB(nx,ny)||blocked[k(nx,ny)])continue;const c=tcost(u,nx,ny);if(c>=99)continue;const nd=d+c;if(nd>u.mv||nd>=dist[k(nx,ny)])continue;dist[k(nx,ny)]=nd;prev[k(nx,ny)]=k(x,y);q.push([nx,ny])}}
 const tiles=[];for(let y=0;y<N;y++)for(let x=0;x<N;x++){if(dist[k(x,y)]>=1e9)continue;const o=unitAt(x,y);if(o&&o!==u)continue;tiles.push([x,y])}
 return{dist,prev,tiles,path:(x,y)=>{const p=[];let c=k(x,y);while(c>=0&&c!==k(u.x,u.y)){p.unshift([c%N,Math.floor(c/N)]);c=prev[c]}return p}};
}
function los(x0,y0,x1,y1){let dx=Math.abs(x1-x0),dy=-Math.abs(y1-y0),sx=x0<x1?1:-1,sy=y0<y1?1:-1,e=dx+dy,x=x0,y=y0;
 while(!(x===x1&&y===y1)){const e2=2*e;if(e2>=dy){e+=dy;x+=sx}if(e2<=dx){e+=dx;y+=sy}if(x===x1&&y===y1)break;const t=T(x,y).t;if(t==='wall'||(t==='gate'&&gateAt(x,y)))return false}return true}
function computeVision(){
 const N=B.N;B.vis.fill(0);
 const viewers=B.units.filter(u=>!u.dead&&u.side!=='e');
 for(const v of viewers){const r=v.vis+(T(v.x,v.y).h>0?2:0);
  for(let y=Math.max(0,v.y-r);y<=Math.min(N-1,v.y+r);y++)for(let x=Math.max(0,v.x-r);x<=Math.min(N-1,v.x+r);x++){
   if((x-v.x)**2+(y-v.y)**2>r*r+1)continue;if(B.vis[y*N+x])continue;if(los(v.x,v.y,x,y)){B.vis[y*N+x]=1;T(x,y).ex=1}}}
 if(B.cfg.kind==='defense')for(let y=0;y<8;y++)for(let x=0;x<8;x++)B.vis[y*N+x]=1;
}
function unitVisible(u){if(u.side!=='e')return true;if(!B.vis[u.y*B.N+u.x])return false;
 if(T(u.x,u.y).t==='forest')return B.units.some(v=>!v.dead&&v.side!=='e'&&man(v.x,v.y,u.x,u.y)<=2);return true}
const tdef=t=>({forest:.2,hill:.15,town:.1,office:.25,bridge:-.1}[t.t]||0);
