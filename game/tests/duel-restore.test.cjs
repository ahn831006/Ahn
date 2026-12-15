// rev2 (시안, 저장소 주인 결정 전): 일기토 저장이 계속 막힐 때 '저장 불러오기' — GPT 검토(2026-12-15) 반영
//  1. 전투 저장이 있을 때: 단추 → 확인(시점 표시)·취소 → 타이틀로. 실패한 합은 저장되지 않고 무승부도 아니다. 같은 쌍의 기록은 정확히 한 건, 상대 수 그대로
//  2. 확인 화면을 띄운 뒤 저장이 바뀌면 불러오지 않고 바뀐 시점으로 다시 묻는다
//  3. 전투 저장이 한 번도 안 됐으면 세계 지도 저장으로 돌아간다
//  4. 저장이 없으면 / 읽을 수 없으면 불러오기 단추가 없다
//  5. 확인 화면에서 Tab 으로 뒤쪽 전투 화면에 초점이 빠지지 않는다
const assert = require('node:assert/strict');
const path = require('node:path');
const { pathToFileURL } = require('node:url');
const { chromium } = require('playwright');
const PAGE = pathToFileURL(path.resolve(__dirname, '../index.html')).href;
const KEY = 'cheonha.campaign.v1';
const btn = (p, n) => p.locator('#dActions button').filter({ hasText: new RegExp('^' + n) });
const labels = p => p.locator('#dActions button').allInnerTexts();
// blockFirst: 세계 지도 저장만 남기고 전투 첫 저장부터 막기, blockAll: 처음부터 아무것도 저장하지 않기
async function setup(browser, { blockFirst = false, blockAll = false } = {}) {
  const p = await browser.newPage({ viewport: { width: 390, height: 844 }, hasTouch: true }); p.setDefaultTimeout(9000);
  const errors = []; p.on('pageerror', e => errors.push(e.message));
  await p.goto(PAGE); await p.evaluate(() => localStorage.clear()); await p.reload();
  await p.evaluate(k => { const S = Storage.prototype, set0 = S.setItem, get0 = S.getItem; window.__st = { block: false, failGet: false };
    window.__raw = () => get0.call(localStorage, k); window.__put = v => set0.call(localStorage, k, v);
    S.setItem = function (a, v) { if (a === k && __st.block) throw Error('quota'); return set0.call(this, a, v); };
    S.getItem = function (a) { if (a === k && __st.failGet) throw Error('read'); return get0.call(this, a); }; }, KEY);
  if (blockAll) await p.evaluate(() => { __st.block = true; });   // 처음부터 아무것도 저장되지 않는다
  await p.click('#goBtn'); await p.waitForTimeout(200);
  if (blockFirst) await p.evaluate(() => { __game.checkpoint(); __st.block = true; });   // 세계 지도 저장만 남기고 막는다
  await p.evaluate(() => { const g = __game, w = g.W; for (const c of w.cities) { if (c.owner === 0) continue; g.sortie(c.id); if (!document.querySelector('#modal').hidden) break; } });
  await p.getByText('직접 지휘', { exact: true }).click(); await p.waitForFunction(() => __game.scene === 'battle');
  const pair = await p.evaluate(() => { const g = __game, B = g.B, a = B.units.find(u => u.side === 'p' && u.key && ['inf', 'cav'].includes(u.cls)), d = B.units.find(u => u.side === 'e' && !u.boss);
    for (let y = 14; y < 20; y++) for (let x = 14; x < 20; x++) Object.assign(B.m[y][x], { t: 'plain', h: 0 });
    const others = B.units.filter(u => u !== a && u !== d && u.x >= 15 && u.x <= 17 && u.y >= 15 && u.y <= 17); let k = 0; others.forEach(u => { u.x = u.fx = 19; u.y = u.fy = 14 + k++; });
    a.x = a.fx = 16; a.y = a.fy = 17; d.x = d.fx = 16; d.y = d.fy = 16; d.guard = false; g.computeVision(); g.markHidden('p'); g.DUEL_CFG.chance = 1; g.checkpoint();
    window.__done = false; g.attackCmd(a, { u: d, x: d.x, y: d.y }).then(() => { window.__done = true; g.checkpoint(); }); return [a.id, d.id]; });
  await btn(p, '승부 시작').click();
  return { p, errors, pair };
}
const stored = p => p.evaluate(k => JSON.parse(window.__raw ? __raw() : localStorage.getItem(k)), KEY); // 다시 불러온 뒤에는 감시가 없다
const lose = p => p.evaluate(() => { const g = __game, f = g.duelFoeMove(g.duels[0]); return f === 0 ? 2 : f === 1 ? 0 : f === 2 ? 1 : 0; });
const morOf = p => p.evaluate(() => Object.fromEntries(__game.B.units.filter(u => u.side !== 'e').map(u => [u.id, u.mor])));
// 이 쌍의 기록이 정확히 한 건이고 합이 하나도 없다(빈 배열로 통과하지 않게)
function oneEmpty(duels, [a, d], msg) {
  assert.equal(duels.length, 1, msg + ': 기록 한 건');
  const r = duels[0]; assert.deepEqual([r.a, r.d, r.picks, r.foe, r.scores, r.done, r.win], [a, d, [], [], [0, 0], false, 0], msg);
}
(async () => {
  const browser = await chromium.launch();
  try {
    // ---- 1. 전투 저장이 있을 때 ----
    let { p, errors, pair } = await setup(browser);
    const mor0 = await morOf(p), plan = await p.evaluate(() => __game.duelFoeMove(__game.duels[0]));
    oneEmpty((await stored(p)).battle.duels, pair, '일기토 시작 때 저장');
    await p.evaluate(() => { __st.block = true; });
    const first = await lose(p); await btn(p, ['공격', '방어', '집중'][first]).click();
    assert.match(await p.innerText('#dText'), /일기토 저장을 확인하지 못했습니다/);
    assert.deepEqual(await labels(p), ['저장 다시 시도', '저장 불러오기'], '저장이 있으면 불러오기 단추');
    assert.match(await p.innerText('#dTip'), /마지막 저장을 불러올 수/);
    await btn(p, '저장 다시 시도').click();
    assert.deepEqual(await labels(p), ['저장 다시 시도', '저장 불러오기']);
    assert.match(await p.innerText('#dTip'), /이번에도/);
    await btn(p, '저장 불러오기').click();
    assert.match(await p.innerText('#dText'), /마지막 저장을 불러올까요/);
    assert.match(await p.innerText('#dText'), /\d+시간 · 전투 \d+라운드/, '저장 시점');
    assert.match(await p.innerText('#dTip'), /무승부로 바꾸지는 않습니다/);
    assert.match(await p.innerText('#dTip'), /타이틀/);
    assert.deepEqual(await labels(p), ['타이틀로', '취소']);
    // 5. Tab 이 일기토 밖으로 나가지 않는다
    assert.equal(await p.evaluate(() => document.activeElement.textContent), '취소', '기본 초점은 취소');
    for (let i = 0; i < 8; i++) { await p.keyboard.press(i % 2 ? 'Shift+Tab' : 'Tab'); await p.keyboard.press('Tab');
      assert.equal(await p.evaluate(() => { const e = document.activeElement; return e === document.body || !!e.closest('#duel'); }), true, 'Tab 초점이 뒤쪽 화면으로 빠지지 않는다'); }
    await btn(p, '취소').click();
    assert.deepEqual(await labels(p), ['저장 다시 시도', '저장 불러오기'], '취소하면 저장 실패 화면');
    assert.deepEqual(await p.evaluate(() => __game.duels[0].picks), [first], '취소해도 고른 수는 유지');
    oneEmpty((await stored(p)).battle.duels, pair, '실패한 합은 저장에 없다');
    assert.equal(await p.evaluate(() => window.__done), false);
    await btn(p, '저장 불러오기').click();
    await Promise.all([p.waitForEvent('load'), btn(p, '타이틀로').click()]);
    const after = await stored(p);
    oneEmpty(after.battle.duels, pair, '불러온 뒤에도 실패한 합은 없고 무승부도 아니다');
    assert.deepEqual(Object.fromEntries(after.battle.units.filter(u => u.side !== 'e').map(u => [u.id, u.mor])), mor0, '사기 그대로');
    assert.equal(await p.isVisible('#resumeBtn'), true);
    await p.click('#resumeBtn'); await p.waitForFunction(() => __game.scene === 'battle');
    oneEmpty(await p.evaluate(() => JSON.parse(JSON.stringify(__game.duels))), pair, '이어하면 그 합을 고르기 전');
    assert.equal(await p.evaluate(() => __game.duelFoeMove(__game.duels[0])), plan, '상대의 수는 그대로(다시 뽑기 없음)');
    assert.deepEqual(errors, []); await p.close();

    // ---- 2. 확인 화면을 띄운 뒤 저장이 바뀌면 다시 묻는다 ----
    ({ p, errors, pair } = await setup(browser));
    await p.evaluate(() => { __st.block = true; });
    await btn(p, ['공격', '방어', '집중'][await lose(p)]).click();
    await btn(p, '저장 불러오기').click();
    const shown = await p.innerText('#dText');
    const later = await p.evaluate(() => { const d = JSON.parse(__raw()); d.W.t += 2; const v = JSON.stringify(d); __put(v); return d.W.t; });
    await btn(p, '타이틀로').click();
    assert.equal(await p.evaluate(() => __game.scene), 'battle', '바뀐 저장은 묻지 않고 불러오지 않는다');
    assert.match(await p.innerText('#dTip'), /저장이 바뀌어/);
    assert.match(await p.innerText('#dText'), new RegExp(later + '시간'), '바뀐 시점을 보여 준다');
    assert.notEqual(await p.innerText('#dText'), shown);
    await Promise.all([p.waitForEvent('load'), btn(p, '타이틀로').click()]);
    assert.equal((await stored(p)).W.t, later, '다시 확인한 저장을 불러온다');
    assert.deepEqual(errors, []); await p.close();

    // ---- 3. 전투 저장이 한 번도 안 됐으면 세계 지도로 ----
    ({ p, errors, pair } = await setup(browser, { blockFirst: true }));
    assert.equal((await stored(p)).battle, null, '디스크에는 세계 지도 저장뿐');
    await btn(p, ['공격', '방어', '집중'][await lose(p)]).click();
    assert.match(await p.innerText('#dText'), /일기토 저장을 확인하지 못했습니다/);
    await btn(p, '저장 불러오기').click();
    assert.match(await p.innerText('#dText'), /\d+시간 · 세계 지도/);
    await Promise.all([p.waitForEvent('load'), btn(p, '타이틀로').click()]);
    await p.click('#resumeBtn'); await p.waitForTimeout(300);
    assert.equal(await p.evaluate(() => __game.scene), 'world', '세계 지도에서 이어진다');
    assert.deepEqual(errors, []); await p.close();

    // ---- 4a. 처음부터 저장이 한 번도 안 됐을 때 ----
    ({ p, errors, pair } = await setup(browser, { blockAll: true }));
    assert.equal(await p.evaluate(() => __raw()), null);
    const m4 = await lose(p); await btn(p, ['공격', '방어', '집중'][m4]).click();
    assert.deepEqual(await labels(p), ['저장 다시 시도'], '저장이 없으면 불러오기 단추가 없다');
    assert.match(await p.innerText('#dTip'), /돌아갈 저장이 없습니다/);
    await p.evaluate(() => { __st.block = false; }); await btn(p, '저장 다시 시도').click();
    assert.doesNotMatch(await p.innerText('#dText'), /확인하지 못했습니다/, '저장되면 합이 이어진다');
    assert.deepEqual((await stored(p)).battle.duels[0].picks, [m4]);
    assert.deepEqual(errors, []); await p.close();

    // ---- 4b. 저장을 읽을 수 없을 때 ----
    ({ p, errors, pair } = await setup(browser));
    await p.evaluate(() => { __st.failGet = true; });
    await btn(p, ['공격', '방어', '집중'][await p.evaluate(() => 0)]).click();
    assert.deepEqual(await labels(p), ['저장 다시 시도'], '읽을 수 없으면 불러오기 단추가 없다');
    assert.match(await p.innerText('#dText'), /저장 기록을 확인할 수 없습니다/);
    assert.match(await p.innerText('#dTip'), /불러오기를 할 수 없습니다/);
    assert.deepEqual(errors, []); await p.close();

    // ---- 4c. 도중에 저장이 지워졌을 때: 덮어쓰지 않고, 불러오기 단추도 없다 ----
    ({ p, errors, pair } = await setup(browser));
    await p.evaluate(() => localStorage.removeItem('cheonha.campaign.v1'));
    await btn(p, ['공격', '방어', '집중'][await lose(p)]).click();
    assert.match(await p.innerText('#dText'), /저장 내용이 달라 덮어쓰지 않았습니다/);
    assert.deepEqual(await labels(p), ['저장 다시 시도']);
    assert.match(await p.innerText('#dTip'), /돌아갈 저장이 없습니다/);
    assert.equal(await p.evaluate(() => __raw()), null, '지워진 채로 둔다');
    assert.deepEqual(errors, []); await p.close();

    // ---- 6. 망가진 전투 저장: 미리보기·이어하기 모두 거부하고, 장수 상태(R·STATS)를 바꾸지 않는다 ----
    // ok: 이어하기가 나와야 하는 경우(예전 저장의 빠진 칸)
    for (const [name, broke, ok] of [
      ['부대 원소 null', d => { d.battle.units[0] = null; }],
      ['fallen 없음 + 장수 기록 번호 15', d => { delete d.battle.fallen; d.STATS.hv = 15; }],
      ['관우 traits 객체 + 장수 기록 번호 15 + Lv55', d => { d.STATS.hv = 15; d.R.guanyu.lv = 55; d.R.guanyu.traits = {}; }],
      ['관우 traits 객체(기록 번호 그대로)', d => { d.R.guanyu.traits = {}; }],
      ['일기토 기록 [null]', d => { d.battle.duels = [null]; }],
      ['점수 빠진 끝난 일기토', d => { const a = d.battle.units.find(u => u.side === 'p' && !u.dead), e = d.battle.units.find(u => u.side === 'e' && !u.dead);
        d.battle.duels = [{ a: a.id, d: e.id, at: 1, picks: [0, 0], foe: [2, 2], charged: [false, false], done: true, win: 1, applied: false }]; }],
      ['살아 있는 아군이 선 지도 칸 null', d => { const a = d.battle.units.find(u => u.side === 'p' && !u.dead); d.battle.m[a.y][a.x] = null; }],
      // 형식은 맞지만 서로 모순인 기록(GPT 1032): 같은 쌍 두 번, 점수와 다른 승패
      ['같은 일기토 기록 두 번', d => { const a = d.battle.units.find(u => u.side === 'p' && !u.dead), e = d.battle.units.find(u => u.side === 'e' && !u.dead);
        const r = { a: a.id, d: e.id, at: 1, picks: [0, 0, 0], foe: [2, 2, 2], scores: [3, 0], charged: [false, true], done: true, win: 1, applied: false }; d.battle.duels = [r, { ...r }]; }],
      ['점수는 3:0 인데 승패가 패배', d => { const a = d.battle.units.find(u => u.side === 'p' && !u.dead), e = d.battle.units.find(u => u.side === 'e' && !u.dead);
        d.battle.duels = [{ a: a.id, d: e.id, at: 1, picks: [0, 0, 0], foe: [2, 2, 2], scores: [3, 0], charged: [false, true], done: true, win: -1, applied: false }]; }],
      ['끝나지 않았는데 승리', d => { const a = d.battle.units.find(u => u.side === 'p' && !u.dead), e = d.battle.units.find(u => u.side === 'e' && !u.dead);
        d.battle.duels = [{ a: a.id, d: e.id, at: 1, picks: [0, 0], foe: [2, 2], scores: [2, 0], charged: [false, true], done: false, win: 1, applied: false }]; }],
      ['정상: 끝난 일기토(3:0 승리·반영 전)', d => { const a = d.battle.units.find(u => u.side === 'p' && !u.dead), e = d.battle.units.find(u => u.side === 'e' && !u.dead);
        d.battle.duels = [{ a: a.id, d: e.id, at: 1, picks: [0, 0, 0], foe: [2, 2, 2], scores: [3, 0], charged: [false, true], done: true, win: 1, applied: false }]; }, true],
      ['정상: 3합 동점 뒤 연장 대기', d => { const a = d.battle.units.find(u => u.side === 'p' && !u.dead), e = d.battle.units.find(u => u.side === 'e' && !u.dead);
        d.battle.duels = [{ a: a.id, d: e.id, at: 1, picks: [0, 1, 1], foe: [1, 0, 1], scores: [1, 1], charged: [false, false], done: false, win: 0, applied: false }]; }, true],
      ['예전 저장: 관우 traits 빠짐', d => { delete d.R.guanyu.traits; }, true],
      ['예전 저장: duels·dz 없음', d => { delete d.battle.duels; delete d.battle.dz; }, true],
    ]) {
      p = await browser.newPage({ viewport: { width: 390, height: 844 }, hasTouch: true }); p.setDefaultTimeout(9000);
      errors = []; p.on('pageerror', e => errors.push(e.message));
      await p.goto(PAGE); await p.evaluate(() => localStorage.clear()); await p.reload(); await p.click('#goBtn'); await p.waitForTimeout(200);
      await p.evaluate(() => { const g = __game, w = g.W; for (const c of w.cities) { if (c.owner === 0) continue; g.sortie(c.id); if (!document.querySelector('#modal').hidden) break; } });
      await p.getByText('직접 지휘', { exact: true }).click(); await p.waitForFunction(() => __game.scene === 'battle');
      await p.evaluate(() => __game.checkpoint());
      const before = await p.evaluate(() => ({ hv: __game.STATS.hv || 0, lv: __game.R.guanyu?.lv, mor: __game.B.units.map(u => u.mor) }));
      await p.evaluate(([k, src]) => { const d = JSON.parse(localStorage.getItem(k)); (0, eval)('(' + src + ')')(d); localStorage.setItem(k, JSON.stringify(d)); }, [KEY, broke.toString()]);
      await p.reload(); await p.waitForTimeout(200);
      const t = await p.evaluate(() => ({ resume: !document.querySelector('#resumeBtn').hidden, hv: __game.STATS.hv || 0, lv: __game.R.guanyu?.lv, point: __game.savedPoint(), roster: document.querySelector('#troster').textContent }));
      if (ok) {
        assert.equal(t.resume, true, name + ': 예전 저장은 이어하기가 나온다');
        assert.equal(typeof t.point.raw, 'string', name + ': 불러오기 미리보기도 허용');
        await p.click('#resumeBtn'); await p.waitForFunction(() => __game.scene === 'battle'); await p.waitForTimeout(200);
      } else {
        assert.equal(t.resume, false, name + ': 이어하기 없음');
        assert.equal(t.point.raw, undefined, name + ': 불러오기 미리보기도 거부');
        assert.deepEqual([t.hv, t.lv], [before.hv, before.lv], name + ': 거부한 저장의 장수 기록 번호·레벨을 반영하지 않는다');
        assert.doesNotMatch(t.roster, /Lv55/, name + ': 타이틀 장수 목록도 그대로');
      }
      assert.deepEqual(errors, [], name); await p.close();
    }

    // ---- 7. structuredClone 이 없는 브라우저: 정상 저장은 그대로 이어한다 ----
    p = await browser.newPage({ viewport: { width: 390, height: 844 }, hasTouch: true }); p.setDefaultTimeout(9000);
    errors = []; p.on('pageerror', e => errors.push(e.message));
    await p.addInitScript(() => { window.structuredClone = undefined; });
    await p.goto(PAGE); await p.evaluate(() => localStorage.clear()); await p.reload(); await p.click('#goBtn'); await p.waitForTimeout(200);
    await p.evaluate(() => { const g = __game, w = g.W; for (const c of w.cities) { if (c.owner === 0) continue; g.sortie(c.id); if (!document.querySelector('#modal').hidden) break; } });
    await p.getByText('직접 지휘', { exact: true }).click(); await p.waitForFunction(() => __game.scene === 'battle');
    await p.evaluate(() => __game.checkpoint()); await p.reload(); await p.waitForTimeout(200);
    const sc = await p.evaluate(() => ({ none: typeof structuredClone, resume: !document.querySelector('#resumeBtn').hidden, raw: typeof __game.savedPoint().raw }));
    assert.deepEqual(sc, { none: 'undefined', resume: true, raw: 'string' }, 'structuredClone 없이도 이어하기·미리보기');
    await p.click('#resumeBtn'); await p.waitForFunction(() => __game.scene === 'battle');
    assert.deepEqual(errors, []); await p.close();
    console.log('duel-restore: ok');
  } finally { await browser.close(); }
})().catch(e => { console.error(String(e.stack || e).slice(0, 900)); process.exitCode = 1; });
