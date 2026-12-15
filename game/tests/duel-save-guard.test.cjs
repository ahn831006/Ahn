// rev1: 일기토 저장 보호 (GPT 검토 2026-12-15 반영)
//  1. 디스크가 이 탭이 마지막으로 확인한 저장과 다르면(다른 탭·도중 삭제 등) 덮어쓰지 않는다. 필드가 빠진 예전 저장으로 이어한 경우는 자기 저장이므로 쓴다
//  2. 쓰기는 됐는데 확인 읽기만 실패했으면, 다시 시도할 때 쓰지 않고 이미 저장된 것으로 넘어간다
//  3. 저장을 읽을 수 없으면 덮어쓰지 않고 그렇게 알린다
//  4. 본편 일기토 동안 뒤쪽 화면은 inert, 대화상자 이름은 본편 전투 이름
const assert = require('node:assert/strict');
const path = require('node:path');
const { pathToFileURL } = require('node:url');
const { chromium } = require('playwright');
const PAGE = pathToFileURL(path.resolve(__dirname, '../index.html')).href;
const KEY = 'cheonha.campaign.v1';
const btn = (p, n) => p.locator('#dActions button').filter({ hasText: new RegExp('^' + n) });
async function setup(browser) {
  const p = await browser.newPage({ viewport: { width: 390, height: 844 }, hasTouch: true }); p.setDefaultTimeout(9000);
  const errors = []; p.on('pageerror', e => errors.push(e.message));
  await p.goto(PAGE); await p.evaluate(() => localStorage.clear()); await p.reload(); await p.click('#goBtn'); await p.waitForTimeout(200);
  await p.evaluate(() => { const g = __game, w = g.W; for (const c of w.cities) { if (c.owner === 0) continue; g.sortie(c.id); if (!document.querySelector('#modal').hidden) break; } });
  await p.getByText('직접 지휘', { exact: true }).click(); await p.waitForFunction(() => __game.scene === 'battle');
  await p.evaluate(() => { const g = __game, B = g.B, a = B.units.find(u => u.side === 'p' && u.key && ['inf', 'cav'].includes(u.cls)), d = B.units.find(u => u.side === 'e' && !u.boss);
    for (let y = 14; y < 20; y++) for (let x = 14; x < 20; x++) Object.assign(B.m[y][x], { t: 'plain', h: 0 });
    const others = B.units.filter(u => u !== a && u !== d && u.x >= 15 && u.x <= 17 && u.y >= 15 && u.y <= 17); let k = 0; others.forEach(u => { u.x = u.fx = 19; u.y = u.fy = 14 + k++; });
    a.x = a.fx = 16; a.y = a.fy = 17; d.x = d.fx = 16; d.y = d.fy = 16; d.guard = false; g.computeVision(); g.markHidden('p'); g.DUEL_CFG.chance = 1; g.checkpoint();
    window.__pair = [a.id, d.id]; window.__done = false;
    g.attackCmd(a, { u: d, x: d.x, y: d.y }).then(() => { window.__done = true; }); });
  await btn(p, '승부 시작').click();
  // 저장소 감시: 쓰기 횟수, 다음 확인 읽기 한 번 실패, 읽기 전부 실패
  await p.evaluate(k => { const S = Storage.prototype, set0 = S.setItem, get0 = S.getItem; window.__st = { sets: 0, armVerify: false, failGet: false, verifyArmed: false };
    window.__raw = () => get0.call(localStorage, k); window.__put = v => set0.call(localStorage, k, v);
    S.setItem = function (a, v) { if (a === k) { __st.sets++; if (__st.armVerify) { __st.armVerify = false; __st.verifyArmed = true; } } return set0.call(this, a, v); };
    S.getItem = function (a) { if (a === k && (__st.failGet || __st.verifyArmed)) { __st.verifyArmed = false; throw Error('read'); } return get0.call(this, a); }; }, KEY);
  return { p, errors };
}
const pick = p => p.evaluate(() => { const f = __game.duelFoeMove(__game.duels[0]); return f === 0 ? 2 : f === 1 ? 0 : f === 2 ? 1 : 0; });
const choose = async (p, m) => btn(p, ['공격', '방어', '집중'][m]).click();
const raw = p => p.evaluate(() => __raw());
(async () => {
  const browser = await chromium.launch();
  try {
    // ---- 4. inert · 이름 (일기토가 열린 상태) ----
    let { p, errors } = await setup(browser);
    const a11y = await p.evaluate(() => ({ label: document.querySelector('#duel').getAttribute('aria-label'), bg: [...document.body.children].filter(e => e.id !== 'duel').every(e => e.inert) }));
    assert.notEqual(a11y.label, '호로관 일기토 연습', '본편에서는 연습 이름을 쓰지 않는다');
    assert.match(a11y.label, /일기토$/);
    assert.equal(a11y.bg, true, '뒤쪽 화면은 입력을 받지 않는다');

    // ---- 1a. 더 늦은 시각의 다른 저장: 덮어쓰지 않는다 ----
    const base = await raw(p);
    const newer = await p.evaluate(b => { const d = JSON.parse(b); d.W.t += 11; d.battle = null; return JSON.stringify(d); }, base);
    await p.evaluate(v => __put(v), newer);
    const m1 = await pick(p); await choose(p, m1);
    assert.match(await p.innerText('#dText'), /일기토 저장을 확인하지 못했습니다/);
    assert.match(await p.innerText('#dText'), /저장 내용이 달라 덮어쓰지 않았습니다/);
    assert.equal(await raw(p), newer, '다른 저장은 그대로');
    await btn(p, '저장 다시 시도').click();
    assert.equal(await raw(p), newer, '다시 시도해도 덮어쓰지 않는다');
    assert.match(await p.innerText('#dTip'), /이번에도/);
    assert.doesNotMatch(await p.innerText('#dTip'), /마지막 저장 지점으로 돌아갑니다/, '저장 지점이 있다고 단정하지 않는다');
    // 다른 저장이 사라지고 원래(공격 전) 저장이 돌아오면 이어서 저장된다
    await p.evaluate(v => __put(v), base);
    await btn(p, '저장 다시 시도').click();
    assert.doesNotMatch(await p.innerText('#dText'), /확인하지 못했습니다/);
    assert.deepEqual(JSON.parse(await raw(p)).battle.duels[0].picks, [m1]);
    assert.deepEqual(errors, []); await p.close();

    // ---- 1b. 이 탭이 마지막으로 확인한 저장과 다른 저장은 어떤 것이든 덮어쓰지 않는다 (GPT 재검토 사례) ----
    const variants = {
      '같은 시각·라운드의 다른 합': (d, g) => { const r = d.battle.duels[0]; r.picks = [(g.duelFoeMove(g.duels[0]) + 1) % 3]; r.foe = [g.duelFoeMove(g.duels[0])]; },
      '더 이른 시각·장수 기록 번호가 큰 세계 지도': d => { d.W.t -= 1; d.battle = null; d.STATS.hv = (d.STATS.hv || 0) + 3; },
      '같은 시각·같은 지도·전투 전·모집권 123': d => { d.battle = null; d.STATS.hv = (d.STATS.hv || 0) + 3; d.W.recruits = 123; },
      '일기토 씨앗만 다름': d => { d.battle.dz = 9876; },
      '도중에 지워짐': () => null,
    };
    for (const [name, change] of Object.entries(variants)) {
      ({ p, errors } = await setup(browser));
      const other = await p.evaluate(([b, src]) => { const d = JSON.parse(b), out = (0, eval)('(' + src + ')')(d, __game); if (out === null) { localStorage.removeItem('cheonha.campaign.v1'); return null; } const v = JSON.stringify(d); __put(v); return v; }, [await raw(p), change.toString()]);
      await choose(p, await pick(p));
      assert.match(await p.innerText('#dText'), /저장 내용이 달라 덮어쓰지 않았습니다/, name);
      assert.equal(await raw(p), other, name + ': 그대로 둔다');
      assert.deepEqual(errors, [], name); await p.close();
    }

    // ---- 1c. 예전 저장(필드가 빠진 v1)으로 이어하면 정규화된 값이 원문과 달라도 자기 저장이므로 저장된다 ----
    for (const drop of ['W.recruits', 'W.cities[0].forts', 'R.pangtong']) {
      const p2 = await browser.newPage({ viewport: { width: 390, height: 844 }, hasTouch: true }); p2.setDefaultTimeout(9000);
      const err2 = []; p2.on('pageerror', e => err2.push(e.message));
      await p2.goto(PAGE); await p2.evaluate(() => localStorage.clear()); await p2.reload(); await p2.click('#goBtn'); await p2.waitForTimeout(200);
      await p2.evaluate(() => { const g = __game, w = g.W; for (const c of w.cities) { if (c.owner === 0) continue; g.sortie(c.id); if (!document.querySelector('#modal').hidden) break; } });
      await p2.getByText('직접 지휘', { exact: true }).click(); await p2.waitForFunction(() => __game.scene === 'battle');
      const pair = await p2.evaluate(() => { const g = __game, B = g.B, a = B.units.find(u => u.side === 'p' && u.key && ['inf', 'cav'].includes(u.cls)), d = B.units.find(u => u.side === 'e' && !u.boss);
        for (let y = 14; y < 20; y++) for (let x = 14; x < 20; x++) Object.assign(B.m[y][x], { t: 'plain', h: 0 });
        const others = B.units.filter(u => u !== a && u !== d && u.x >= 15 && u.x <= 17 && u.y >= 15 && u.y <= 17); let k = 0; others.forEach(u => { u.x = u.fx = 19; u.y = u.fy = 14 + k++; });
        a.x = a.fx = 16; a.y = a.fy = 17; d.x = d.fx = 16; d.y = d.fy = 16; d.guard = false; g.checkpoint(); return [a.id, d.id]; });
      await p2.evaluate(([k, drop]) => { const d = JSON.parse(localStorage.getItem(k)); (0, eval)('(d => { delete d.' + drop + '; })')(d); localStorage.setItem(k, JSON.stringify(d)); }, [KEY, drop]);
      await p2.reload(); await p2.click('#resumeBtn'); await p2.waitForFunction(() => __game.scene === 'battle');
      await p2.evaluate(([aid, did]) => { const g = __game, B = g.B, a = B.units.find(u => u.id === aid), d = B.units.find(u => u.id === did); g.computeVision(); g.markHidden('p'); g.DUEL_CFG.chance = 1; g.attackCmd(a, { u: d, x: d.x, y: d.y }); }, pair);
      await btn(p2, '승부 시작').click();
      const m = await pick(p2); await choose(p2, m);
      assert.doesNotMatch(await p2.innerText('#dText'), /확인하지 못했습니다/, drop + ' 가 빠진 예전 저장도 첫 합이 저장된다');
      assert.deepEqual(await p2.evaluate(k => JSON.parse(localStorage.getItem(k)).battle.duels[0].picks, KEY), [m], drop);
      assert.deepEqual(err2, [], drop); await p2.close();
    }

    // ---- 2. 쓰기 뒤 확인 읽기만 실패 → 다시 시도는 쓰지 않고 넘어간다 ----
    ({ p, errors } = await setup(browser));
    await p.evaluate(() => { __st.armVerify = true; });
    const m3 = await pick(p); await choose(p, m3);
    assert.match(await p.innerText('#dText'), /일기토 저장을 확인하지 못했습니다/);
    assert.deepEqual(JSON.parse(await raw(p)).battle.duels[0].picks, [m3], '실제로는 저장돼 있다');
    const sets0 = await p.evaluate(() => __st.sets);
    await btn(p, '저장 다시 시도').click();
    assert.doesNotMatch(await p.innerText('#dText'), /확인하지 못했습니다/, '이미 저장돼 있으면 결과로 넘어간다');
    assert.equal(await p.evaluate(() => __st.sets), sets0, '같은 값을 다시 쓰지 않는다');
    assert.deepEqual(await p.evaluate(() => __game.duels[0].picks), [m3], '같은 합을 다시 계산하지 않는다');
    assert.deepEqual(errors, []); await p.close();

    // ---- 3. 저장을 읽을 수 없음 → 쓰지 않고 알린다 ----
    ({ p, errors } = await setup(browser));
    const base4 = await raw(p);
    await p.evaluate(() => { __st.failGet = true; });
    const sets1 = await p.evaluate(() => __st.sets);
    const m4 = await pick(p); await choose(p, m4);
    assert.match(await p.innerText('#dText'), /저장 기록을 확인할 수 없습니다/);
    assert.equal(await p.evaluate(() => __st.sets), sets1, '읽지 못하면 쓰지 않는다');
    await p.evaluate(() => { __st.failGet = false; });
    assert.equal(await raw(p), base4);
    await btn(p, '저장 다시 시도').click();
    assert.deepEqual(JSON.parse(await raw(p)).battle.duels[0].picks, [m4], '읽기가 돌아오면 저장된다');
    // 일기토를 끝까지 하고 닫으면 inert·이름이 돌아온다
    await btn(p, '끝까지 건너뛰기').click();
    await p.waitForFunction(() => window.__done);
    const back = await p.evaluate(() => ({ label: document.querySelector('#duel').getAttribute('aria-label'), inert: [...document.body.children].filter(e => e.inert).map(e => e.id) }));
    assert.equal(back.label, '호로관 일기토 연습', '닫으면 이름을 되돌린다');
    assert.deepEqual(back.inert, [], '닫으면 inert 를 되돌린다');
    assert.deepEqual(errors, []); await p.close();
    console.log('duel-save-guard: ok');
  } finally { await browser.close(); }
})().catch(e => { console.error(String(e.stack || e).slice(0, 900)); process.exitCode = 1; });
