/* ---- player input ---- */
function battleTap(sx,sy){
 if(skipCutNow())return; // 필살기 컷인은 화면을 누르면 건너뛴다
 if(B.done||B.phase!=='p'||B.anim)return;
 const tile=pickTile(sx,sy);if(!tile)return;const [x,y]=tile;const u=unitAt(x,y);const vu=u&&unitVisible(u)?u:null;
 if(B.state==='idle'||B.state==='info'){
  if(vu&&vu.side==='p'&&!vu.acted){selectUnit(vu)}else if(vu){showUnit(vu);B.selU=null;B.state='info';B.hl.clear();renderActs()}else{B.selU=null;B.state='idle';B.hl.clear();hideUnit();renderActs()}
  return}
 const s=B.selU;
 if(B.state==='move'){
  if(x===s.x&&y===s.y){openActions();return}
  if(B.hl.get(x+','+y)==='m'){doMove(s,x,y);return}
  if(vu&&vu.side==='p'&&!vu.acted&&vu!==s){selectUnit(vu);return}
  // direct attack shortcut: tap a target in range from current pos
  const tg=attackTargetsFrom(s,s.x,s.y).find(t=>t.x===x&&t.y===y);if(tg){B.state='attack';execAttack(s,tg);return}
  cancelSel();return}
 if(B.state==='attack'){const tg=attackTargetsFrom(s,s.x,s.y).find(t=>t.x===x&&t.y===y);if(tg){execAttack(s,tg)}return}
 if(B.state==='skill'){skillTap(s,x,y);return}
}
function pickTile(sx,sy){const [wx,wy]=toWorld(sx,sy);let best=null;
 const us=B.units.filter(u=>!u.dead&&unitVisible(u)).sort((a,b)=>(b.x+b.y)-(a.x+a.y));
 if(['idle','info','move'].includes(B.state)){
  const plate=plates.find(p=>us.includes(p.u)&&Math.abs(wx-p.x)<=p.w/2&&wy>=p.top&&wy<=p.top+p.h);
  if(plate)return [plate.u.x,plate.u.y];
 }
 for(const u of us){
  const [cx,cy]=unitPoint(u);
  if(Math.abs(wx-cx)<=15&&wy>=cy-(u.boss?50:42)&&wy<=cy+5)return[u.x,u.y];
 }
 // The visible door extends below the roof tile. Keep unit hits first.
 if(B.state==='move'||B.state==='attack'){
  for(const g of B.gates){
   if(g.hp<=0||B.hl.get(g.x+','+g.y)!=='a'||!B.vis[g.y*B.N+g.x])continue;
   const [gx,gy]=iso(g.x,g.y,2);
   if(Math.abs(wx-gx-(g.x===8?8:-8))<10&&wy>gy+4&&wy<gy+34)return[g.x,g.y];
  }
 }
 for(let s=2*B.N-2;s>=0;s--)for(let x=Math.min(B.N-1,s);x>=0&&s-x<B.N;x--){const y=s-x;const t=T(x,y);const h=(t.ex||B.vis[y*B.N+x])?t.h:0;const [cx,cy]=iso(x,y,h);
  if(Math.abs(wx-cx)/(TW/2)+Math.abs(wy-cy)/(TH/2)<=1){return[x,y]}}return best}
// Choose only from currently visible legal moves. Prefer a straight advance;
 // allow one half-tile sideways when the centre lane is blocked.
function forwardTile(u){
 const sign=defending()?1:-1;
 let best=null,score=0;
 for(const [x,y] of B.reach.tiles){
  const dx=x-u.x,dy=y-u.y,side=Math.abs(dx-dy),depth=(dx+dy)*sign;
  if(depth<=0||side>1||!B.vis[y*B.N+x]||B.hl.get(x+','+y)!=='m')continue;
  const value=depth-2*side;
  if(!best||value>score){best=[x,y];score=value}
 }
 return best;
}
function selectUnit(u){B.selU=u;B.state='move';B.reach=reach(u);B.undo={x:u.x,y:u.y};B.hl.clear();
 B.reach.tiles.forEach(([x,y])=>B.hl.set(x+','+y,'m'));attackTargetsFrom(u,u.x,u.y).forEach(t=>B.hl.set(t.x+','+t.y,u.cls==='heal'?'h':'a'));
 showUnit(u);renderActs();setHint(portrait()?'파란 칸 이동 · 빨간 칸 공격':'파란 칸으로 이동 · 빨간 칸은 바로 공격 · 제자리를 누르면 행동 선택');
 if(portrait()&&!onScreen(u.x,u.y))centerOn(u.x,u.y)}
function cancelSel(){if(B.selU&&B.selU.moved&&B.undo){const u=B.selU;u.x=u.fx=B.undo.x;u.y=u.fy=B.undo.y;u.moved=false;computeVision()}B.selU=null;B.state='idle';B.hl.clear();hideUnit();renderActs();setHint(objText())}
async function doMove(u,x,y){B.anim=true;B.hl.clear();renderActs(true);const p=B.reach.path(x,y);await moveAnim(u,p);u.moved=true;B.anim=false;openActions();if(portrait()&&!onScreen(u.x,u.y))centerOn(u.x,u.y)}
function openActions(){const u=B.selU;B.state='act';B.hl.clear();attackTargetsFrom(u,u.x,u.y).forEach(t=>B.hl.set(t.x+','+t.y,u.cls==='heal'?'h':'a'));renderActs();showUnit(u);const tips=attackTargetsFrom(u,u.x,u.y).filter(t=>t.u&&u.cls!=='heal').map(t=>{const l=tac(u,t.u).label;return l?`${t.u.name} ${l}`:''}).filter(Boolean);setHint(`${u.name}: 행동을 고르세요${tips.length?' · '+tips.join(', ')+' 가능':u.hid?' · 적에게 들키지 않음':''}`)}
async function execAttack(u,tg){B.anim=true;B.hl.clear();renderActs(true);await attackCmd(u,tg);finishAct(u)} /* attackCmd: 조건이 맞으면 일기토를 먼저 연다(rules/215) */
function finishAct(u){u.acted=!grantChain(u);B.anim=false;B.selU=null;B.state='idle';B.hl.clear();computeVision();hideUnit();renderActs();setHint(objText());checkBattle();checkpoint();
 if(!B.done&&B.units.every(o=>o.dead||o.side!=='p'||o.acted))setHint('모든 부대가 행동했습니다. 턴 종료를 누르세요.');
 if(!B.done&&u.chain&&!u.acted)setHint(chainHint(u))}
function skillTargets(u){const sk=u.sk;const out=[];
 if(sk.type==='line')DIRS.forEach(([dx,dy])=>{skillArea(u,sk,u.x+dx,u.y+dy).forEach(p=>out.push(p))});
 else if(sk.type==='multi')attackTargetsFrom(u,u.x,u.y).filter(t=>t.u&&man(u.x,u.y,t.x,t.y)===1).forEach(t=>out.push([t.x,t.y]));
 else if(sk.type==='area'){for(let y=u.y-sk.range;y<=u.y+sk.range;y++)for(let x=u.x-sk.range;x<=u.x+sk.range;x++)if(inB(x,y)&&man(x,y,u.x,u.y)<=sk.range&&T(x,y).ex)out.push([x,y])}
 return out}
function enterSkill(){const u=B.selU;if(!u||!u.sk||u.mp<u.sk.cost)return;B.state='skill';B.preview=null;B.hl.clear();
 if(u.sk.type==='self'||u.sk.type==='revive'){skillArea(u,u.sk).forEach(([x,y])=>B.hl.set(x+','+y,'s'));if(u.sk.type==='revive')for(let y=u.y-2;y<=u.y+2;y++)for(let x=u.x-2;x<=u.x+2;x++)if(inB(x,y)&&man(x,y,u.x,u.y)<=2)B.hl.set(x+','+y,'s');setHint(`${u.sk.name}: 발동 버튼을 누르세요`)}
 else{skillTargets(u).forEach(([x,y])=>B.hl.set(x+','+y,'t'));setHint(u.sk.type==='line'?'방향을 고르세요 (금색 줄 위 아무 칸)':u.sk.type==='multi'?'인접한 적을 고르세요':'불을 놓을 중심 칸을 고르세요 · 한 번 더 누르면 발동')}
 renderActs()}
function skillTap(u,x,y){const sk=u.sk;const key=x+','+y;
 if(sk.type==='self'||sk.type==='revive'){if(x===u.x&&y===u.y)fireSkill(u,x,y);return}
 if(B.hl.get(key)!=='t'&&B.hl.get(key)!=='s'){return}
 if(sk.type==='line'){fireSkill(u,x,y);return}
 if(sk.type==='multi'){fireSkill(u,x,y);return}
 if(sk.type==='area'){if(B.preview&&B.preview[0]===x&&B.preview[1]===y){fireSkill(u,x,y);return}
  B.preview=[x,y];B.hl.clear();skillTargets(u).forEach(([a,b])=>B.hl.set(a+','+b,'t'));skillArea(u,sk,x,y).forEach(([a,b])=>B.hl.set(a+','+b,'s'));renderActs();setHint('같은 칸을 한 번 더 누르거나 발동 버튼')}}
async function fireSkill(u,x,y){B.anim=true;B.hl.clear();renderActs(true);await doSkill(u,x,y);finishAct(u)}
