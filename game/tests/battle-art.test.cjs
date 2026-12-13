const {chromium} = require('playwright');
const assert = require('node:assert/strict');
const {pathToFileURL} = require('node:url');
const path = require('node:path');

(async () => {
  const browser = await chromium.launch();
  try {
    const page = await browser.newPage({viewport:{width:844,height:390},hasTouch:true});
    await page.goto(pathToFileURL(path.resolve(__dirname,'../index.html')).href);
    await page.click('#goBtn');
    await page.evaluate(() => {
      for(let i=0; i<16 && document.querySelector('#modal').hidden; i++) __game.sortie(i);
    });
    await page.getByText('직접 지휘',{exact:true}).click();
    await page.waitForFunction(() => __game.visibleLabels.length > 0);
    for(const [width,height] of [[844,390],[390,844]]) {
      await page.setViewportSize({width,height});
      await page.waitForFunction(w => innerWidth===w,width);
      const allies = await page.evaluate(() => __game.B.units.filter(u=>u.side==='p').map(u=>u.id));
      const labels = await page.evaluate(() => {
        const {visibleLabels,camB:c} = __game;
        return visibleLabels.map(({id,x,y})=>({id,x:(x-c.x)*c.z+innerWidth/2,y:(y-c.y)*c.z+innerHeight/2}));
      });
      assert.deepEqual(labels.map(l=>l.id).sort(),allies.sort(),'시야 밖 적 이름표 노출');
      for(const {id,x,y} of labels) {
        await page.touchscreen.tap(x,y);
        assert.equal(await page.evaluate(()=>__game.B.selU?.id),id);
        await page.click('#aC');
      }
    }
    console.log('passed battle labels and fog');
  } finally {
    await browser.close();
  }
})().catch(e=>{console.error(e);process.exitCode=1});
