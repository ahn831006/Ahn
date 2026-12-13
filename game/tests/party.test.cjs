// rev1: 출진 장수 5명 편성을 확인한다. 실행: node game/tests/party.test.cjs
const { chromium } = require('playwright');
const assert = require('node:assert/strict');
const path = require('node:path');
const { pathToFileURL } = require('node:url');
const PAGE = pathToFileURL(path.resolve(__dirname, '../index.html')).href;

async function openSortie(p, owner) {
  // 수도와 이어진 성 하나를 owner 소유로 바꾸고 출진 창을 연다.
  return p.evaluate(async owner => {
    const g = __game, W = g.W;
    for (const c of W.cities) {
      if (c.owner === 0) continue;
      c.owner = owner; c.troops = 3000;
      g.sortie(c.id);
      await new Promise(r => setTimeout(r, 60));
      if (!document.querySelector('#modal').hidden && document.querySelector('#sGen')) return c.id;
      c.owner = -1;
    }
    return -1;
  }, owner);
}

(async () => {
  const browser = await chromium.launch();
  const errors = [];
  for (const [kind, owner, vp] of [['siege', -1, { width: 844, height: 390 }], ['boss', 9, { width: 390, height: 844 }]]) {
    const p = await browser.newPage({ viewport: vp });
    p.on('pageerror', e => errors.push(e.message));
    await p.goto(PAGE);
    await p.evaluate(() => localStorage.clear());
    await p.reload();
    await p.waitForTimeout(400);
    await p.click('#goBtn');
    await p.waitForTimeout(300);
    await p.evaluate(() => { const g = __game; ['machao', 'huangzhong', 'pangtong'].forEach(k => g.R[k].owned = true); g.W.alliance = { with: 1 }; });
    assert.equal(await p.evaluate(() => __game.MAX_PARTY), 5);
    assert.ok((await openSortie(p, owner)) >= 0, '출진 창이 열려야 한다');
    assert.match(await p.innerText('#mbox'), /최대 5명/);
    assert.equal(await p.locator('#sGen .gchip.on').count(), 5, '기본 선택은 5명');
    const sixth = p.locator('#sGen .gchip:not(.on):not(.off)').first();
    await sixth.click();
    assert.equal(await p.locator('#sGen .gchip.on').count(), 5, '여섯 번째는 선택되지 않는다');
    assert.equal(await p.evaluate(() => document.documentElement.scrollWidth), vp.width, '출진 창이 화면 폭을 넘지 않는다');
    await p.click('.mbtns button >> nth=0'); // 직접 지휘
    await p.waitForTimeout(1200);
    const b = await p.evaluate(() => {
      const u = __game.B.units;
      return { p: u.filter(x => x.side === 'p').length, a: u.filter(x => x.side === 'a').length, cells: new Set(u.map(x => x.x + ',' + x.y)).size, n: u.length, keys: u.filter(x => x.side === 'p').map(x => x.key) };
    });
    assert.equal(b.p, 5, kind + ': 아군 부대 5개');
    assert.equal(new Set(b.keys).size, 5, kind + ': 같은 장수가 두 번 나오지 않는다');
    assert.equal(b.cells, b.n, kind + ': 모든 부대가 서로 다른 칸에 선다');
    if (kind === 'boss') assert.equal(b.a, 2, '보스전은 동맹 2부대가 더해진다');
    await p.close();
  }
  assert.deepEqual(errors, [], '페이지 오류가 없어야 한다: ' + errors.join(' | '));
  console.log('party test: ok');
  await browser.close();
})().catch(e => { console.error(e); process.exit(1); });
