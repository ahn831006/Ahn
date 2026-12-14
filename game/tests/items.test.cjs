// rev1: 성장 아이템 획득 — 시즌 보상, 짧은 시즌 차단, 누적 보상, 보스·견고한 성·최초 달성, 중복 지급 방지, 저장과 예전 저장 호환
// 실행: node tools/test.cjs items
const assert = require('node:assert/strict');
const path = require('node:path');
const { pathToFileURL } = require('node:url');
const { chromium } = require('playwright');
(async () => {
  const browser = await chromium.launch();
  try {
    const p = await browser.newPage({ viewport: { width: 390, height: 844 } });
    const errors = []; p.on('pageerror', e => errors.push(e.message));
    await p.goto(pathToFileURL(path.resolve(__dirname, '../index.html')).href);
    await p.evaluate(() => localStorage.clear()); await p.reload(); await p.click('#goBtn');
    const r = await p.evaluate(() => {
      const g = __game, S = g.STATS, C = g.ITEM_CFG, have = () => [S.ivTix || 0, S.rerollTix || 0, S.awkItem || 0, S.resetTix || 0], o = {};
      o.start = have();
      // 짧은 시즌(24시간 미만)은 보상이 없고, 같은 시즌에 다시 불러도 주지 않는다
      o.short = g.grantSeason(0, 10, false); o.shortAgain = g.grantSeason(0, 48, false).items; o.afterShort = have();
      // 시즌 1: 4위 완주 → 시즌 보상 + 첫 완주
      S.seasons = 1; o.s1 = g.grantSeason(3, 48, false).items; o.s1Again = g.grantSeason(0, 48, false).items; o.after1 = have();
      // 시즌 2: 1위 → 순위 보상 + 첫 1위
      S.seasons = 2; o.s2 = g.grantSeason(0, 48, false).items;
      // 시즌 3: 4위 → 누적 보상(3번째)
      S.seasons = 3; o.s3 = g.grantSeason(3, 48, false).items; o.after3 = have();
      // 보스: 시즌에 한 번, 첫 토벌, 두 번째 토벌마다 각성 아이템
      o.b1 = g.grantBoss(); o.b1Again = g.grantBoss(); S.seasons = 4; o.b2 = g.grantBoss();
      // 견고한 성: 성벽 Lv3 이상, 같은 성 한 번, 시즌에 두 번까지
      const c = g.W.cities; o.st = [g.grantStrong(c[1], 2), g.grantStrong(c[1], 3), g.grantStrong(c[1], 3), g.grantStrong(c[2], 4), g.grantStrong(c[3], 5)].map(x => x ? x.rerollTix : 0);
      // 최초 달성: 조건을 채운 것만, 한 번만
      o.f0 = g.itemFirsts().map(x => x[0]); const k = g.heroIds()[0]; g.R[k].lv = 61; o.f1 = g.itemFirsts().map(x => x[0]); o.f2 = g.itemFirsts().length;
      o.log = g.itemLog().length; o.final = have(); o.grants = Object.keys(S.grants).length;
      g.heroTx(() => true); return o;
    });
    assert.deepEqual(r.start, [0, 0, 0, 0]);
    assert.deepEqual([r.short, r.shortAgain, r.afterShort], [{ items: null, short: true }, null, [0, 0, 0, 0]], '짧은 시즌은 보상 없음, 다시 불러도 없음');
    assert.deepEqual(r.s1, { rerollTix: 3, ivTix: 2, resetTix: 1 }, '4위 완주 + 첫 완주'); assert.equal(r.s1Again, null, '같은 시즌 중복 지급 없음');
    assert.deepEqual(r.s2, { ivTix: 2, rerollTix: 2, resetTix: 1, awkItem: 1 }, '1위 보상 + 첫 1위');
    assert.deepEqual(r.s3, { rerollTix: 1, awkItem: 1 }, '세 번째 보상 시즌의 누적 각성 아이템');
    assert.deepEqual(r.b1, { ivTix: 1, rerollTix: 1, awkItem: 1 }, '보스 + 첫 토벌'); assert.equal(r.b1Again, null);
    assert.deepEqual(r.b2, { ivTix: 1, rerollTix: 1 }, '두 번째 토벌에는 각성 아이템이 없다(세 번째마다)');
    assert.deepEqual(r.st, [0, 1, 0, 1, 0], '견고한 성: Lv3 이상, 같은 성 한 번, 시즌 두 번');
    assert.deepEqual([r.f0, r.f1, r.f2], [[], ['첫 Lv30 장수', '첫 Lv60 장수'], 0]);
    assert.ok(r.log > 5 && r.grants > 8);
    // 저장과 재접속: 수량과 기록이 함께 남고, 다시 받아지지 않는다
    await p.reload();
    const again = await p.evaluate(() => { const g = __game, S = g.STATS; return { have: [S.ivTix, S.rerollTix, S.awkItem, S.resetTix], boss: g.grantBoss(), first: g.itemFirsts().length, log: g.itemLog().length }; });
    assert.deepEqual(again, { have: r.final, boss: null, first: 0, log: r.log }, '재접속 뒤 수량·기록 유지, 중복 지급 없음');
    // 예전 저장(기록 칸이 없는 저장)도 읽힌다
    await p.evaluate(() => { const k = Object.keys(localStorage).find(k => { try { return JSON.parse(localStorage[k]).stats } catch (e) { return false } }); const d = JSON.parse(localStorage[k]); delete d.stats.grants; delete d.stats.glog; delete d.stats.itemSeasons; delete d.stats.bossKills; localStorage[k] = JSON.stringify(d); });
    await p.reload();
    assert.deepEqual(await p.evaluate(() => { const S = __game.STATS; return [typeof S.grants, Array.isArray(S.glog), S.itemSeasons, S.ivTix]; }), ['object', true, 0, r.final[0]], '예전 저장 호환');
    assert.deepEqual(errors, []); console.log('items: ok');
  } finally { await browser.close(); }
})().catch(e => { console.error(e); process.exitCode = 1; });
