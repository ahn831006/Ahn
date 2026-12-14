// 개인 영지 · 터치 영역, 전장 진입 전 모집과 진행 중인 시즌의 보호
const {chromium}=require('playwright');
const {pathToFileURL}=require('node:url');
const {resolve}=require('node:path');
const assert=require('node:assert/strict');
(async()=>{
 const browser=await chromium.launch(),errors=[];
 try{
  const p=await browser.newPage({viewport:{width:390,height:844},hasTouch:true,reducedMotion:'reduce'});
  p.setDefaultTimeout(9000);
  p.on('pageerror',e=>errors.push(e.message));
  const tap=s=>p.locator(s).first().tap();
  const place=k=>tap('.esPlace[data-es='+k+']');
  const close=()=>tap('.mbtns button');
  const save=()=>p.evaluate(()=>[localStorage['cheonha.v1'],localStorage['cheonha.campaign.v1']]);
  await p.goto(pathToFileURL(resolve(__dirname,'../index.html')).href);
  const before=await save();
  await tap('#tEstate');
  for(const [width,height] of [[320,568],[412,915],[844,390],[390,844]]){
   await p.setViewportSize({width,height});
   assert.equal(await p.locator('.esPlace').count(),5);
   assert.deepEqual(await p.locator('#estate button').evaluateAll(btns=>btns.filter(b=>{
    const r=b.getBoundingClientRect();
    return r.left<0||r.right>innerWidth+1||r.top<0||r.bottom>innerHeight+1||
     !b.contains(document.elementFromPoint(r.left+r.width/2,r.top+r.height/2));
   }).map(b=>b.dataset.es)),[],width+'px');
  }
  await place('keep');await tap('.mbtns [data-i="1"]');
  await tap('[data-es=stash]');await tap('.esItem summary');
  assert.equal(await p.locator('.esItem').count(),6);await close();
  await tap('[data-es=collection]');assert.ok(await p.isVisible('[data-list=missing][aria-pressed=true]'));await close();
  await place('forge');assert.equal(await p.locator('[data-work]').count(),0);await close();
  await tap('[data-es=back]');assert.deepEqual(await save(),before);
  // 타이틀에서 모집해도 빈 시즌 저장이 생기지 않는다.
  await p.evaluate(()=>__game.heroTx(()=>{__game.STATS.recruitTix=10;return true}));
  await tap('#tEstate');await place('draw');
  const seeded=await save();
  await p.evaluate(()=>{
   const prev=Storage.prototype.setItem;
   window.unblock=()=>Storage.prototype.setItem=prev;
   Storage.prototype.setItem=function(k,v){if(k==='cheonha.v1')throw Error('quota');return prev.call(this,k,v)};
  });
  await tap('#rc10');assert.deepEqual(await save(),seeded);
  assert.equal(await p.locator('#rcSeen').count(),0);
  await p.evaluate(()=>unblock());await tap('#rc10');await tap('#rcSeen');await close();
  assert.equal(await p.textContent('#esCount'),'16/100');
  assert.equal(await p.textContent('#esTickets'),'0장');
  assert.equal((await save())[1],undefined);
  await tap('[data-es=record]');assert.ok(await p.isVisible('.rwHistory'));await close();
  await p.reload();await tap('#tEstate');
  assert.equal(await p.textContent('#esCount'),'16/100');
  await tap('[data-es=enter]');await p.waitForSelector('#bEstate');
  await p.waitForFunction(()=>localStorage['cheonha.campaign.v1']);
  const active=await save();
  await p.reload();await tap('#tEstate');await place('train');await close();
  assert.deepEqual(await save(),active);
  await place('train');await tap('.mbtns [data-i="1"]');
  assert.ok(await p.isVisible('[data-hc-filter=grow][aria-pressed=true]'));
  await tap('[data-grow=guanyu]');await tap('#gAuto');
  assert.equal(await p.textContent('#gFree'),'0');
  await close();await close();
  const [perm,season]=(await save()).map(s=>JSON.parse(s));
  assert.equal(perm.roster.guanyu.free,0);assert.equal(season.R.guanyu.free,0);
  assert.equal(perm.stats.hv,season.STATS.hv);
  assert.equal(season.W.t,JSON.parse(active[1]).W.t);
  await place('forge');await tap('[data-work]');await p.waitForSelector('#side.expanded [data-fort]');
  assert.equal(await p.isVisible('#estate'),false);
  await tap('#bEstate');await place('hall');await close();await tap('[data-es=enter]');
  assert.ok(await p.isVisible('#bEstate'));
  // 전투 도중 저장된 게임은 장수 변경을 받지 않고 정확히 그 전투로 이어진다.
  await tap('#manage');await tap('[data-atk]');
  await p.getByText('직접 지휘',{exact:true}).tap();
  await p.waitForFunction(()=>JSON.parse(localStorage['cheonha.campaign.v1']).battle);
  const battle=await save();
  await p.reload();await tap('#tEstate');await place('draw');
  assert.equal(await p.textContent('.mbtns [data-i="1"]'),'전투 이어하기');
  assert.deepEqual(await save(),battle);
  assert.equal(await p.locator('#rc10:visible').count(),0);
  await tap('.mbtns [data-i="1"]');await p.waitForSelector('#bEndP');
  assert.deepEqual(await p.evaluate(()=>[__game.B.round,__game.B.cfg.kind]),[1,'siege']);
  assert.deepEqual(errors,[]);
  console.log('개인 영지 · 건물 5곳, 저장 실패와 재접속, 성장, 성 내정 복귀 통과');
 }finally{await browser.close()}
})();
