// rev1 (GPT 재검토 2026-12-15 제안): 마지막 합의 저장은 됐는데 확인 읽기만 실패한 경우
//  씨앗 1(승)·2(패) × '저장 다시 시도' / '저장 불러오기' — 이어하기 두 번 뒤에도 사기는 승리 때 한 번(본인 +morSelf, 다른 아군 +morAll), 패배 때 변화 없음
//  + 불러온 뒤 첫 이어하기에서 사기 반영 직후의 자동 저장까지 실패해도 다음 이어하기에서 한 번만 반영
//  시험에서만 B.dz 와 발생 확률을 고정한다(게임 코드는 그대로)
const assert = require('node:assert/strict');
const path = require('node:path');
const { pathToFileURL } = require('node:url');
const { chromium } = require('playwright');
const PAGE = pathToFileURL(path.resolve(__dirname, '../index.html')).href;
const KEY = 'cheonha.campaign.v1';
const btn = (p, n) => p.locator('#dActions button').filter({ hasText: new RegExp('^' + n) });
const hooks = k => { const S = Storage.prototype, set0 = S.setItem, get0 = S.getItem; window.__st = { armDone: true, verifyFail: false, failSets: 0, sets: 0 };
  S.setItem = function (a, v) { if (a === k) { if (__st.failSets > 0) { __st.failSets--; throw Error('quota'); } __st.sets++;
      if (__st.armDone && JSON.parse(v).battle?.duels?.[0]?.done) { __st.armDone = false; __st.verifyFail = true; } }
    return set0.call(this, a, v); };
  S.getItem = function (a) { if (a === k && __st.verifyFail) { __st.verifyFail = false; throw Error('read'); } return get0.call(this, a); }; };
const morOf = p => p.evaluate(() => Object.fromEntries(__game.B.units.filter(u => u.side !== 'e').map(u => [u.id, u.mor])));
const storedRec = p => p.evaluate(k => JSON.parse(localStorage.getItem(k)).battle.duels[0], KEY);
async function resume(p) { await p.reload(); await p.click('#resumeBtn'); await p.waitForFunction(() => __game.scene === 'battle'); await p.waitForTimeout(100); }
async function run(browser, dz, way, failAfterApply = false) {
  const p = await browser.newPage({ viewport: { width: 390, height: 844 }, hasTouch: true }); p.setDefaultTimeout(15000);
  const errors = []; p.on('pageerror', e => errors.push(e.message));
  await p.goto(PAGE); await p.evaluate(() => localStorage.clear()); await p.reload(); await p.click('#goBtn'); await p.waitForTimeout(200);
  await p.evaluate(() => { const g = __game; for (const c of g.W.cities) { if (c.owner === 0) continue; g.sortie(c.id); if (!document.querySelector('#modal').hidden) break; } });
  await p.getByText('직접 지휘', { exact: true }).click(); await p.waitForFunction(() => __game.scene === 'battle');
  await p.evaluate(dz => { const g = __game, B = g.B, a = B.units.find(u => u.id === 1), d = B.units.find(u => u.id === 6);
    for (let y = 14; y < 20; y++) for (let x = 14; x < 20; x++) Object.assign(B.m[y][x], { t: 'plain', h: 0 });
    B.units.filter(u => u !== a && u !== d && u.x >= 15 && u.x <= 17 && u.y >= 15 && u.y <= 17).forEach((u, k) => { u.x = u.fx = 19; u.y = u.fy = 14 + k; });
    a.x = a.fx = 16; a.y = a.fy = 17; d.x = d.fx = 16; d.y = d.fy = 16; d.guard = false; g.computeVision(); g.markHidden('p');
    B.dz = dz; g.DUEL_CFG.chance = 1; g.checkpoint(); }, dz);
  const m0 = await morOf(p), cfg = await p.evaluate(() => ({ ...__game.DUEL_CFG }));
  await p.evaluate(hooks, KEY);
  await p.evaluate(() => { const g = __game, B = g.B, a = B.units.find(u => u.id === 1), d = B.units.find(u => u.id === 6); window.__done = false; g.attackCmd(a, { u: d, x: d.x, y: d.y }).then(() => { window.__done = true; g.checkpoint(); }); });
  await btn(p, '자동 · 연출 없이').click();
  await btn(p, '저장 다시 시도').waitFor();
  const tag = `dz${dz} ${way}${failAfterApply ? ' +반영 뒤 저장 실패' : ''}`;
  let rec = await p.evaluate(() => JSON.parse(JSON.stringify(__game.duels[0])));
  assert.deepEqual([rec.done, rec.applied], [true, false], tag + ': 실패 화면에서는 끝났지만 아직 반영 전');
  assert.deepEqual(await morOf(p), m0, tag + ': 실패 화면에서 사기 변화 없음');
  assert.deepEqual((await storedRec(p)).picks, rec.picks, tag + ': 실제로는 저장돼 있다');
  const win = rec.win;
  assert.equal(win, dz === 1 ? 1 : -1, tag + ': 씨앗 1은 승리, 2는 패배');
  const want = Object.fromEntries(Object.keys(m0).map(id => [id, Math.min(100, m0[id] + (win > 0 ? (+id === rec.a ? cfg.morSelf : cfg.morAll) : 0))]));
  if (way === 'retry') {
    const sets = await p.evaluate(() => __st.sets);
    await btn(p, '저장 다시 시도').click();
    await p.waitForFunction(() => window.__done);
    assert.equal(await p.evaluate(() => __st.sets) > sets, true, tag + ': 공격 뒤 자동 저장');
    assert.deepEqual(await morOf(p), want, tag + ': 사기 한 번');
  } else {
    await btn(p, '저장 불러오기').click();
    await Promise.all([p.waitForEvent('load'), btn(p, '타이틀로').click()]);
    if (failAfterApply) { await p.evaluate(hooks, KEY); await p.evaluate(() => { __st.armDone = false; __st.failSets = 1; }); }
    await p.click('#resumeBtn'); await p.waitForFunction(() => __game.scene === 'battle'); await p.waitForTimeout(100);
    assert.deepEqual(await morOf(p), want, tag + ': 이어하면 사기 한 번');
    if (failAfterApply) assert.equal((await storedRec(p)).applied, false, tag + ': 반영 직후 저장이 실패했다');
  }
  for (let i = 0; i < 2; i++) {
    await resume(p);
    assert.deepEqual(await morOf(p), want, `${tag}: 이어하기 ${i + 1}번째에도 사기 한 번`);
    const st = await storedRec(p);
    assert.deepEqual([st.picks, st.done, st.win, st.applied], [rec.picks, true, win, true], `${tag}: 저장 기록 ${i + 1}`);
  }
  assert.deepEqual(errors, [], tag); await p.close();
}
(async () => {
  const browser = await chromium.launch();
  try {
    for (const dz of [1, 2]) for (const way of ['retry', 'restore']) await run(browser, dz, way);
    await run(browser, 1, 'restore', true);
    console.log('duel-lastround: ok');
  } finally { await browser.close(); }
})().catch(e => { console.error(String(e.stack || e).slice(0, 900)); process.exitCode = 1; });
