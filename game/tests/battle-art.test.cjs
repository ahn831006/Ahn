const {chromium} = require('playwright');
const assert = require('node:assert/strict');
const {pathToFileURL} = require('node:url');
const path = require('node:path');

// 세로 전환 직후에는 innerWidth만 바뀌고 캔버스와 카메라는 이전 화면일 수 있다.
async function resizeBattle(page,width,height){
  await page.setViewportSize({width,height});
  await page.waitForFunction(([w,h])=>{
    const cv=document.querySelector('#cv'),dpr=Math.min(devicePixelRatio,2);
    return innerWidth===w && innerHeight===h &&
      cv.width===Math.round(w*dpr) && cv.height===Math.round(h*dpr);
  },[width,height]);
  await page.evaluate(()=>new Promise(resolve=>requestAnimationFrame(()=>requestAnimationFrame(()=>resolve()))));
}

(async () => {
  const browser = await chromium.launch();
  try {
    const page = await browser.newPage({viewport:{width:844,height:390},hasTouch:true});
    await page.goto(pathToFileURL(path.resolve(__dirname,'../index.html')).href);
    const portraits = page.locator('#troster .face');
    assert.equal(await portraits.count(),6);
    assert.equal(await portraits.first().getAttribute('aria-label'),'유비');
    await page.click('#goBtn');
    await page.evaluate(() => {
      for(let i=0; i<16 && document.querySelector('#modal').hidden; i++) __game.sortie(i);
    });
    await page.getByText('직접 지휘',{exact:true}).click();
    await page.waitForFunction(() => __game.visibleLabels.length > 0);
    for(const [width,height] of [[844,390],[390,844]]) {
      await resizeBattle(page,width,height);
      const allies = await page.evaluate(() => __game.B.units.filter(u=>u.side==='p').map(u=>u.id));
      const labels = await page.evaluate(() => {
        const {visibleLabels,camB:c} = __game;
        return visibleLabels.map(({id,x,y})=>({id,x:(x-c.x)*c.z+innerWidth/2,y:(y-c.y)*c.z+innerHeight/2}));
      });
      assert.deepEqual(labels.map(l=>l.id).sort(),allies.sort(),'시야 밖 적 이름표 노출');
      for(const {id,x,y} of labels) {
        await page.touchscreen.tap(x,y);
        assert.equal(await page.evaluate(()=>__game.B.selU?.id),id);
        assert.ok(await page.isVisible('#ucard .face'));
        await page.click('#aC');
      }
    }
    console.log('passed battle labels and fog');
    // Place the first general on each approach and tap the red door, below the roof.
    await resizeBattle(page,844,390);
    for(const [x,y] of [[8,4],[4,8]]) {
      if(y===8)await page.click('#bSkip');
      const {hp,id} = await page.evaluate(([x,y])=>{
        const {B,camB,iso,computeVision}=__game;
        const u=B.units.find(o=>o.side==='p');
        u.x=u.fx=x+(x===8?1:0);
        u.y=u.fy=y+(y===8?1:0);
        u.acted=false;
        computeVision();
        const [gx,gy]=iso(x,y,2);
        Object.assign(camB,{x:gx,y:gy,z:1.5});
        return {hp:B.gates.find(g=>g.x===x&&g.y===y).hp,id:u.id};
      },[x,y]);
      await page.waitForFunction(id=>__game.visibleLabels.some(l=>l.id===id),id);
      await page.touchscreen.tap(422+(x===8?48:-48),252);
      await page.waitForFunction(id=>__game.B.selU?.id===id,id,{timeout:2500});
      // Discard the previous hit before testing the effects toggle.
      await page.evaluate(()=>{__game.B.fx.length=0});
      await page.touchscreen.tap(422+(x===8?12:-12),228);
      await page.waitForFunction(([x,y,hp])=>{
        const b=__game.B;
        return !b.anim && b.gates.find(g=>g.x===x&&g.y===y).hp<hp;
      },[x,y,hp],{timeout:3500});
      const impact = await page.evaluate(()=>__game.B.fx.some(f=>f.k==='impact'));
      assert.equal(impact,y!==8);
    }
    console.log('passed both gate doors');
  } finally {
    await browser.close();
  }
})().catch(e=>{console.error(e);process.exitCode=1});
