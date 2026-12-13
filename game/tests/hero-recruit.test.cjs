// rev1: 장수 영입 규칙과 영구 보유·성장을 확인한다. 실행: node game/tests/hero-recruit.test.cjs
const { chromium } = require('playwright');
const assert = require('node:assert/strict');
const path = require('node:path');
const { pathToFileURL } = require('node:url');
const PAGE = pathToFileURL(path.resolve(__dirname, '../index.html')).href;

async function clickThrough(p, n = 14) {
  for (let k = 0; k < n; k++) {
    await p.waitForTimeout(150);
    if (!(await p.$eval('#modal', m => !m.hidden))) continue;
    const btns = await p.$$('.mbtns button');
    const labels = await Promise.all(btns.map(b => b.textContent()));
    const i = labels.findIndex(l => l.includes('나중에') || l.includes('자동'));
    await btns[i >= 0 ? i : 0].click();
  }
}

(async () => {
  const browser = await chromium.launch();
  const ctx = await browser.newContext({ viewport: { width: 1280, height: 720 } });
  const errors = [];
  const p = await ctx.newPage();
  p.on('pageerror', e => errors.push(e.message));
  await p.goto(PAGE);
  await p.evaluate(() => localStorage.clear());
  await p.reload();
  await p.waitForTimeout(400);
  await p.click('#goBtn');
  await p.waitForTimeout(300);

  // 1. 영입 표: 시작 장수 6명 외 24명 모두 영입 경로가 있고, 연고 성은 지도에 있는 성이다
  const tbl = await p.evaluate(() => {
    const g = __game, names = g.W.cities.map(c => c.name), by = {};
    g.ORDER.forEach(k => { const r = g.GENS[k].recruit; (by[r.type] = by[r.type] || []).push(k); });
    return { n: Object.fromEntries(Object.entries(by).map(([t, a]) => [t, a.length])), badCity: g.ORDER.filter(k => g.GENS[k].recruit.type === 'city' && !names.includes(g.GENS[k].recruit.city)), cap: g.RECRUIT_CAP };
  });
  assert.deepEqual(tbl.n, { start: 6, city: 18, size: 1, lord: 3, boss: 2 });
  assert.deepEqual(tbl.badCity, []);

  // 2. 규칙: 보스는 여포 → 장각 순, 세력 멸망은 그 군주, 성 점령은 연고 장수 먼저, 시즌 상한
  const r = await p.evaluate(() => {
    const g = __game, W = g.W, city = n => W.cities.find(c => c.name === n), out = {};
    const snap = JSON.stringify(g.R), rec = W.recruits;
    out.boss = [g.recruitHero({ kind: 'boss' }), g.recruitHero({ kind: 'boss' }), g.recruitHero({ kind: 'boss' })];
    out.lord = [g.recruitHero({ kind: 'lord', o: 1 }), g.recruitHero({ kind: 'lord', o: 1 }), g.recruitHero({ kind: 'lord', o: 3 })];
    out.cands = g.recruitCands({ kind: 'city', city: city('낙양') });
    out.none = g.recruitCands({ kind: 'city', city: city('북해') });
    out.big = g.recruitCands({ kind: 'city', city: city('업') });
    out.c1 = g.recruitHero({ kind: 'city', city: city('장안') });
    out.c2 = g.recruitHero({ kind: 'city', city: city('장안') });
    out.c3 = g.recruitHero({ kind: 'city', city: city('낙양') });
    out.count = W.recruits;
    Object.assign(g.R, JSON.parse(snap)); W.recruits = rec; // 되돌린다
    return out;
  });
  assert.deepEqual(r.boss, ['lubu', 'zhangjiao', null]);
  assert.deepEqual(r.lord, ['caocao', null, 'yuanshao']);
  assert.deepEqual(r.cands, ['simayi', 'dongzhuo', 'zhouyu'], '낙양: 연고 장수 먼저, 그다음 대도시 영입');
  assert.deepEqual(r.none, [], '연고 장수가 없는 소도시');
  assert.deepEqual(r.big, ['zhouyu'], '연고 장수가 없는 대도시');
  assert.deepEqual([r.c1, r.c2, r.c3], ['machao', 'diaochan', null], '한 번에 한 명, 시즌 상한 ' + tbl.cap + '명');
  assert.equal(r.count, tbl.cap);

  // 3. 실제 점령으로 영입: 자동 전투로 이웃 성을 점령하면 그 성의 연고 장수가 합류한다
  const target = await p.evaluate(async () => {
    const g = __game, W = g.W;
    for (const c of W.cities) {
      if (c.owner === 0) continue;
      const keep = [c.owner, c.troops];
      c.owner = -1; c.troops = 100;
      g.sortie(c.id);
      await new Promise(r => setTimeout(r, 60));
      if (!document.querySelector('#modal').hidden && document.querySelector('#sGen')) {
        g.GENS.pangtong.recruit = { type: 'city', city: c.name }; // 시험용으로 방통의 연고를 이 성으로 둔다
        g.ORDER.forEach(k => { const t = g.GENS[k].recruit; if (k !== 'pangtong' && t.type === 'city' && t.city === c.name) t.city = '-'; });
        return c.name;
      }
      [c.owner, c.troops] = keep;
    }
    return null;
  });
  assert.ok(target, '출진 창이 열려야 한다');
  await p.click('.mbtns button >> nth=1'); // 자동 전투
  let seen = '';
  for (let k = 0; k < 14; k++) {
    await p.waitForTimeout(150);
    if (!(await p.$eval('#modal', m => !m.hidden))) continue;
    seen += await p.innerText('#mbox');
    await p.click('.mbtns button >> nth=0');
  }
  assert.match(seen, /인재 등용/);
  assert.match(seen, /방통/);
  const got = await p.evaluate(() => ({ owned: __game.R.pangtong.owned, rec: __game.W.recruits, saved: JSON.parse(localStorage.getItem('cheonha.v1')).roster.pangtong }));
  assert.ok(got.owned); assert.equal(got.rec, 1);
  assert.ok(got.saved && got.saved.owned, '영입 즉시 영구 저장');

  // 4. 영구 성장: 새 장수의 레벨·경험치가 다시 열어도 남는다
  await p.evaluate(() => { __game.R.pangtong.lv = 7; __game.R.pangtong.exp = 33; __game.renderWorldUI(); });
  await p.waitForTimeout(200);
  await p.evaluate(() => __game.endTurn()).catch(() => {});
  await clickThrough(p);
  const p2 = await ctx.newPage();
  p2.on('pageerror', e => errors.push(e.message));
  await p2.goto(PAGE);
  await p2.waitForTimeout(400);
  assert.deepEqual(await p2.evaluate(() => { const r = __game.R.pangtong; return { lv: r.lv, exp: r.exp, owned: r.owned }; }), { lv: 7, exp: 33, owned: true }); /* 성장 rev1: 세 값만 비교 */
  assert.match(await p2.innerText('#troster'), /방통/, '타이틀 보유 장수 목록에 표시');

  assert.deepEqual(errors, [], '페이지 오류가 없어야 한다: ' + errors.join(' | '));
  console.log('hero-recruit test: ok');
  await browser.close();
})().catch(e => { console.error(e); process.exit(1); });
