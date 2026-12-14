// 장수 카드 · 검색, 필터, 중복 장수 선택, 성장 화면 복귀와 저장 불변 검사
const {chromium}=require('playwright');
const {pathToFileURL}=require('node:url');
const {resolve}=require('node:path');
const assert=require('node:assert/strict');
(async()=>{
 const b=await chromium.launch(),errors=[];
 try{
  const p=await b.newPage({viewport:{width:390,height:844},hasTouch:true});
  p.setDefaultTimeout(8000);p.on('pageerror',e=>errors.push(e.message));
  await p.goto(pathToFileURL(resolve(__dirname,'../index.html')).href);
  await p.tap('#goBtn');
  const mage=await p.evaluate(()=>{
   const g=__game;
   g.W.injured.zhaoyun=2;
   g.addHero('lubu');
   const m=g.addHero('lubu',{variant:'lubu_mage',iv:Object.fromEntries(g.IV.keys.map(k=>[k,.1]))});
   for(let i=0;i<92;i++)g.addHero(g.ORDER[i%g.ORDER.length],{iv:{}});
   g.R[m].lv=70;g.R[m].lock=true;g.R[m].exp=50;
   g.checkpoint();
   return m;
  });
  const snapshot=()=>p.evaluate(()=>[localStorage['cheonha.campaign.v1'],localStorage['cheonha.v1']]);
  const before=await snapshot();
  await p.tap('#bGen');
  assert.equal(await p.locator('[data-grow]').count(),100);
  await p.selectOption('#hcSort','grade');
  assert.equal(await p.locator('.hcCard').first().getAttribute('data-grade'),'SSSS');
  await p.selectOption('#hcSort','lv');
  assert.equal(await p.locator('.hcCard').first().getAttribute('data-grow'),mage);
  await p.tap('[data-hc-filter="locked"]');
  assert.equal(await p.locator('.hcCard').count(),1);
  await p.fill('#hcQuery','없는장수');
  assert.ok(await p.isVisible('.hcEmpty'));
  await p.tap('.hcEmpty button');
  await p.fill('#hcQuery','청룡승천');
  assert.equal(await p.locator('.hcCard:not([data-grow^="guanyu"])').count(),0);
  assert.ok(await p.locator('.hcCard').count()>1);
  await p.fill('#hcQuery','여포');await p.tap('#hcLayout');
  await p.tap('[data-grow="'+mage+'"]');
  assert.match(await p.innerText('.hGrowth'),/마법사 여포/);
  await p.tap('.mbtns button');
  assert.equal(await p.inputValue('#hcQuery'),'여포');
  assert.equal(await p.inputValue('#hcSort'),'lv');
  assert.ok(await p.isVisible('.hcCompact'));
  await p.fill('#hcQuery','');
  await p.tap('[data-hc-filter="ready"]');
  assert.equal(await p.locator('[data-grow="zhaoyun"]').count(),0);
  await p.tap('[data-hc-filter="all"]');
  await p.tap('#hcLayout');
  const top=()=>p.locator('#mbox').evaluate(el=>el.scrollTop);
  await p.locator('#mbox').evaluate(el=>el.scrollTop=1300);
  const id=await p.evaluate(()=>document.elementFromPoint(100,360).closest('[data-grow]').dataset.grow);
  const pos=await top();
  await p.tap('[data-grow="'+id+'"]');await p.tap('.mbtns button');
  assert.ok(Math.abs(await top()-pos)<3);
  for(const [width,height] of [[320,568],[390,844],[412,915],[844,390]]){
   await p.setViewportSize({width,height});
   for(let i=0;i<2;i++){
    await p.tap('#hcLayout');
    assert.ok(await p.evaluate(()=>['#mbox','.hcTools','.hcCard'].every(s=>[...document.querySelectorAll(s)].every(el=>el.scrollWidth<=el.clientWidth+1))),width+' 가로 넘침');
   }
  }
  assert.deepEqual(await snapshot(),before);
  assert.deepEqual(errors,[]);console.log('hero cards: ok');
 }finally{await b.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
