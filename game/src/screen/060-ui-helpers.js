/* ---------------- ui helpers ---------------- */
function log(msg,cls=''){
 if(scene==='world'){
  realmNotes.push(Math.min(W.t,SEASON_H)+'시 · '+msg);
  if(realmNotes.length>24)realmNotes.shift();
 }
 const el=document.createElement('div');el.textContent=msg;if(cls)el.className=cls;const L=$('#log');L.appendChild(el);while(L.children.length>4)L.firstChild.remove();setTimeout(()=>el.remove(),scene==='world'?4200:9000)}
// Portrait indices remain stable when the recruitment order changes.
const FACE={...Object.fromEntries("liubei machao huangzhong pangtong caocao xiahoudun xiahouyuan zhangliao dianwei xuchu simayi guojia sunquan sunce huanggai ganning luxun daqiao xiaoqiao diaochan dongzhuo yuanshao".split(" ").map((k,i)=>[k,i+8])),guanyu:0,zhangfei:1,zhaoyun:2,zhuge:3,huatuo:4,lubu:5,zhouyu:6,zhangjiao:7};
function faceStyle(i){if(i>=8)return (i-8)%5*25+"% "+Math.floor((i-8)/5)*25+"%";return (i%4)*100/3+'% '+Math.floor(i/4)*100+'%'}
function portraitKey(u){return u.boss?'zhangjiao':u.key?pkOf(u.key):u.key} // 개체 id → 인물 키 (그림은 인물 기준)
function medal(k,big){
 const g=heroOf(k),i=FACE[pkOf(k)];
 if(Number.isInteger(i))return `<span class="med face${i>=8?' extra':''}${big?' big':''}" role="img" aria-label="${g?.name||'장각'}" style="--face:${faceStyle(i)}"></span>`;
 return `<span class="med${big?' big':''}" style="--c:${g.c}">${g.h}</span>`}
function medalRaw(h,c,big){return `<span class="med${big?' big':''}" style="--c:${c}">${h}</span>`}
function modal(title,html,buttons,opts={}){
 return new Promise(res=>{
  const m=$('#modal'),b=$('#mbox');m.hidden=false;
  b.innerHTML=`<h2>${title}</h2><div class="mbody">${html}</div><div class="mbtns">${buttons.map((t,i)=>`<button data-i="${i}" class="${i===0?'pri':''}">${t}</button>`).join('')}</div>`;
  opts.onOpen&&opts.onOpen(b);
  b.querySelectorAll('.mbtns button').forEach(btn=>btn.onclick=()=>{const i=+btn.dataset.i;if(opts.validate&&!opts.validate(i))return;m.hidden=true;res(i)});
 });
}

