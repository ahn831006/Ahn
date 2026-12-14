// 동일한 10장으로 공개 순서, 등급 효과, 저장 및 재접속을 확인한다.
const {chromium}=require('playwright');
const assert=require('node:assert/strict');
const {pathToFileURL}=require('node:url');
const path=require('node:path');
(async()=>{
 const browser=await chromium.launch();
 try{
  const p=await browser.newPage({viewport:{width:390,height:844},hasTouch:true});
  const errors=[];
  p.on('pageerror',e=>errors.push(e.message));
  await p.goto(pathToFileURL(path.resolve(__dirname,'../index.html')).href);
  await p.tap('#goBtn');
  const count=await p.evaluate(()=>{
   const g=__game,f=g.recruitInfo().pool;
   g.heroTx(()=>{g.STATS.recruitTix=20;return true});
   const seq=[];
   for(const [hero,stars] of [['machao',0],['guanyu',1],['caocao',2],['zhouyu',3],['lubu',4],['liubei',0],['zhuge',1],['huatuo',0],['daqiao',0],['zhaoyun',0]]){
    seq.push((f.indexOf(hero)+.1)/f.length);
    if(hero==='lubu')seq.push(.02);
    for(let j=0;j<4;j++)stars>j?seq.push(.03):seq.push(.65,.45);
   }
   g.recruitRng=()=>seq.shift()??.65;
   window.signals=0;g.BEV.on('recruit:result',()=>signals++);
   return g.heroIds().length;
  });
  await p.tap('#bGen');await p.tap('#rcOpen');
  // 한 프레임 뒤에 완료된 상태라도 관찰할 수 있도록 DOM 변화마다 기록한다.
  await p.evaluate(()=>{
   window.framesSeen=[];
   const m=document.getElementById('mbox');
   const obs=new MutationObserver(()=>{
    const panel=m.querySelector('.rvStage');
    if(!panel)return;
    const opened=panel.querySelectorAll('.rvOpen').length;
    if(framesSeen.length===opened)framesSeen.push({
     sealed:panel.querySelectorAll('.rvBack').length,
     named:panel.querySelectorAll('.rvFront').length,
     name:panel.querySelector('.rvWho strong')?.textContent||'',
     rank:panel.querySelector('.rvRank')?.textContent||'',
     rare:!!panel.querySelector('.rvRare'),
     summary:!!m.querySelector('#rcSeen'),
     overflow:m.scrollWidth>m.clientWidth+1||m.scrollHeight>m.clientHeight+1
    });
   });obs.observe(m,{childList:true,subtree:true});
  });
  await p.tap('#rc10');
  const stored=await p.evaluate(()=>__game.recruitPending()[0]);
  assert.deepEqual(stored.results.slice(0,5).map(x=>x.grade),['B','S','SS','SSS','SSSS']);
  await p.waitForSelector('#rcSeen',{timeout:35000});
  const list=await p.evaluate(()=>framesSeen);
  assert.equal(list.length,11);
  for(const [i,x] of list.entries()){
   const card=stored.results[i-1];
   assert.deepEqual(x,{sealed:10-i,named:i,name:card?.name||'',rank:card?.grade||'',rare:!!(card?.rare||card?.grade.startsWith('S')),summary:false,overflow:false});
  }
  assert.deepEqual(await p.evaluate(()=>__game.recruitPending()[0]),stored);
  assert.deepEqual(await p.evaluate(()=>[signals,__game.heroIds().length,__game.STATS.recruitTix]),[1,count+10,10]);
  await p.tap('#rcSeen');await p.tap('#rc10');
  await p.tap('#rcNext');await p.waitForSelector('.rvOpen');
  const again=await p.evaluate(()=>__game.recruitPending());
  await p.reload();await p.tap('#resumeBtn');await p.tap('#bGen');await p.tap('#rcOpen');
  assert.deepEqual(await p.evaluate(()=>__game.recruitPending()),again);
  assert.equal(await p.locator('.rvStage').count(),0);
  assert.equal(await p.locator('[data-pick]').count(),10);
  assert.deepEqual(await p.evaluate(()=>[__game.heroIds().length,__game.STATS.recruitTix]),[count+20,0]);
  assert.deepEqual(errors,[]);console.log('reveal: ok');
 }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1})
