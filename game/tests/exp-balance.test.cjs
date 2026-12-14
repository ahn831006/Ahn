// rev1: 경험치 rev2 — 설정값(GROW) 한 곳으로 성장 속도가 정해지는지, 예전 저장이 손해 보지 않는지(레벨·경험치가 줄지 않고 넘친 경험치는 레벨로 돌아오는지)
const assert = require('node:assert/strict');
const path = require('node:path');
const { pathToFileURL } = require('node:url');
const { chromium } = require('playwright');
(async () => {
  const browser = await chromium.launch();
  try {
    const p = await browser.newPage({ viewport: { width: 390, height: 844 } });
    const errors = []; p.on('pageerror', e => errors.push(e.message));
    const PAGE = pathToFileURL(path.resolve(__dirname, '../index.html')).href;
    await p.goto(PAGE);
    // 예전 저장: 관우 Lv5 경험치 500(예전 필요량 600), 장비 Lv30 경험치 3599(예전 필요량 3600), 조운 Lv99 경험치 11000
    await p.evaluate(() => { localStorage.clear(); localStorage.setItem('cheonha.v1', JSON.stringify({ roster: { guanyu: { lv: 5, exp: 500, owned: true }, zhangfei: { lv: 30, exp: 3599, owned: true }, zhaoyun: { lv: 99, exp: 11000, owned: true } }, stats: { seasons: 3 } })); });
    await p.reload(); await p.waitForTimeout(300);
    const r = await p.evaluate(() => { const g = __game, R = g.R, G = g.GROW, v = k => ({ lv: R[k].lv, exp: R[k].exp, free: R[k].free, need: g.heroView(k).expNeed });
      return { G: { per: G.expPerLv, mul: G.battleExpMul, auto: G.autoWinExp, season: G.seasonExp }, gy: v('guanyu'), zf: v('zhangfei'), zy: v('zhaoyun') }; });
    assert.equal(typeof r.G.per, 'number'); assert.ok(r.G.mul > 0 && r.G.auto > 0 && r.G.season.length === 4, '설정 네 값이 있다');
    // 손해 없음: 레벨은 그대로이거나 오르고, 남은 경험치는 다음 레벨 필요량보다 작다. 쓴 경험치 합(새 기준)은 가진 경험치를 넘지 않는다
    const walk = (lv, exp, per) => { let free = 0; while (lv < 100 && exp >= lv * per) { exp -= lv * per; lv++; free += 3 } return { lv, exp, free } };
    for (const [k, lv0, exp0] of [['gy', 5, 500], ['zf', 30, 3599], ['zy', 99, 11000]]) {
      const w = walk(lv0, exp0, r.G.per); assert.ok(r[k].lv >= lv0, k + ' 레벨이 줄지 않는다');
      assert.equal(r[k].lv, w.lv, k + ' 넘친 경험치는 레벨로'); if (r[k].lv < 100) { assert.equal(r[k].exp, w.exp); assert.ok(r[k].exp < r[k].need); assert.equal(r[k].need, r[k].lv * r.G.per) }
      assert.equal(r[k].free, (lv0 - 1) * 3 + w.free, k + ' 오른 레벨만큼 자유 능력치');
    }
    // 다시 불러도 또 오르지 않는다(한 번만)
    await p.evaluate(() => __game.heroTx(() => true)); await p.reload(); await p.waitForTimeout(300);
    assert.deepEqual(await p.evaluate(() => ['guanyu', 'zhangfei'].map(k => [__game.R[k].lv, __game.R[k].exp])), [[r.gy.lv, r.gy.exp], [r.zf.lv, r.zf.exp]], '재접속해도 같다');
    // 설정을 바꾸면 필요 경험치가 바로 바뀐다(수치는 한 곳)
    const t = await p.evaluate(() => { const g = __game, R = g.R; R.huatuo.lv = 10; R.huatuo.exp = 0; const a = g.heroView('huatuo').expNeed; const old = g.GROW.expPerLv; g.GROW.expPerLv = 77; const b = g.heroView('huatuo').expNeed;
      const up = g.gainExp('huatuo', 770); const c = [up, R.huatuo.lv, R.huatuo.exp]; g.GROW.expPerLv = old; return { a, b, c, old } });
    assert.equal(t.a, 10 * t.old); assert.equal(t.b, 770); assert.deepEqual(t.c, [true, 11, 0]);
    assert.deepEqual(errors, []); console.log('exp-balance: ok');
  } finally { await browser.close(); }
})().catch(e => { console.error(String(e).slice(0, 700)); process.exitCode = 1; });
