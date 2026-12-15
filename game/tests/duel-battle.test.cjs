// rev1: 본편 전투의 일기토 — 발생 조건(인접·시야·병종·보스·횟수), 전투 정지와 복귀, 승리 때 사기 한 번만, 연출 방식과 무관한 결과, 저장·재접속으로 다시 뽑지 못하는지
const assert = require('node:assert/strict');
const path = require('node:path');
const { pathToFileURL } = require('node:url');
const { chromium } = require('playwright');
const PAGE = pathToFileURL(path.resolve(__dirname, '../index.html')).href;
const btn = (p, n) => p.locator('#dActions button').filter({ hasText: new RegExp('^' + n) });
async function open(browser) {
  const p = await browser.newPage({ viewport: { width: 390, height: 844 }, hasTouch: true }); p.setDefaultTimeout(9000);
  const errors = []; p.on('pageerror', e => errors.push(e.message));
  await p.goto(PAGE); await p.evaluate(() => localStorage.clear()); await p.reload(); await p.click('#goBtn'); await p.waitForTimeout(200);
  return { p, errors };
}
// 같은 씨앗의 시험 전투. 관우(기병)와 수비장을 맞붙여 세운다
const start = p => p.evaluate(() => {
  const g = __game; g.SIM.seed = 4242; g.simSeed(4242);
  const eUnits = [['수비장', '수'], ['부장', '부'], ['궁병장', '궁']].map((n, i) => g.enemyGen(n, 3000 + i * 200, 1, false));
  void g.runBattle({ kind: 'siege', title: '시험 공성', pUnits: ['guanyu', 'zhangfei', 'zhaoyun', 'zhuge', 'huatuo'].map(k => ({ key: k, troops: 1500 })), eUnits, wall: 1, wallDmg: 0, maxRound: 20, size: 'm', forts: { tower: 0, bastion: 0 } });
  const B = g.B, put = (u, x, y) => { u.x = u.fx = x; u.y = u.fy = y; }, P = k => B.units.find(u => u.key === k), E = B.units.filter(u => u.side === 'e');
  for (let y = 9; y < 21; y++) for (let x = 9; x < 21; x++) if (['forest', 'hill'].includes(B.m[y][x].t)) Object.assign(B.m[y][x], { t: 'plain', h: 0 });
  put(P('guanyu'), 16, 17); put(P('zhangfei'), 17, 17); put(P('zhaoyun'), 19, 19); put(P('zhuge'), 16, 15); put(P('huatuo'), 16, 19);
  put(E[0], 16, 16); put(E[1], 17, 16); put(E[2], 12, 10); E.forEach(e => { e.guard = false; });
  B.skipCut = true; B.phase = 'p'; g.computeVision(); g.markHidden('p'); g.DUEL_CFG.chance = 1;
});
const snap = p => p.evaluate(() => { const g = __game, B = g.B; return { round: B.round, phase: B.phase, scene: g.scene, mor: B.units.map(u => [u.id, u.mor]), troops: B.units.map(u => [u.id, u.troops]), pos: B.units.map(u => [u.id, u.x, u.y]), duels: JSON.parse(JSON.stringify(g.duels)) }; });
const attack = p => p.evaluate(() => { const g = __game, B = g.B, a = B.units.find(u => u.key === 'guanyu'), d = B.units.filter(u => u.side === 'e')[0]; window.__done = false; window.__atk = g.attackCmd(a, { u: d, x: d.x, y: d.y }).then(() => { window.__done = true }); });
(async () => {
  const browser = await chromium.launch();
  try {
    // ---- 1. 발생 조건 ----
    let { p, errors } = await open(browser); await start(p);
    const cond = await p.evaluate(() => { const g = __game, B = g.B, P = k => B.units.find(u => u.key === k), E = B.units.filter(u => u.side === 'e'), w = (a, d) => g.duelWanted(a, d);
      const r = { adj: w(P('guanyu'), E[0]), far: w(P('guanyu'), E[2]), str: w(P('zhuge'), E[0]), foeSide: w(E[0], P('guanyu')), heal: w(P('huatuo'), E[0]) };
      const N = B.N, keep = B.vis[E[0].y * N + E[0].x]; B.vis[E[0].y * N + E[0].x] = 0; r.unseen = w(P('guanyu'), E[0]); B.vis[E[0].y * N + E[0].x] = keep;
      E[0].boss = true; r.boss = w(P('guanyu'), E[0]); E[0].boss = false;
      g.DUEL_CFG.on = false; r.off = w(P('guanyu'), E[0]); g.DUEL_CFG.on = true;
      g.DUEL_CFG.chance = 0; r.zero = w(P('guanyu'), E[0]); g.DUEL_CFG.chance = 1; return r; });
    assert.deepEqual(cond, { adj: true, far: false, str: false, foeSide: false, heal: false, unseen: false, boss: false, off: false, zero: false }, '인접·시야·병종·보스·설정');
    // ---- 2. 직접 고르기: 전투가 멈추고, 끝나면 그대로 돌아와 원래 공격을 한다 ----
    const before = await snap(p); await attack(p); await btn(p, '승부 시작').waitFor();
    assert.equal(await p.evaluate(() => document.querySelector('#duel').classList.contains('inBattle') && getComputedStyle(document.querySelector('#dExit')).display === 'none'), true, '도중에 나갈 수 없다');
    assert.deepEqual(await p.evaluate(() => [...document.querySelectorAll('#duel .fighter strong')].map(e => e.textContent)), ['관우', '수비장'], '전투에 나온 장수가 나온다');
    await p.keyboard.press('Escape'); assert.equal(await p.evaluate(() => document.querySelector('#duel').hidden), false);
    const during = await snap(p); assert.deepEqual([during.round, during.troops, during.pos, during.mor], [before.round, before.troops, before.pos, before.mor], '일기토 중에는 전투가 그대로다');
    await btn(p, '승부 시작').click();
    // 상대의 수를 미리 읽어 이기는 수만 고른다(시험용). 3합을 모두 이긴다
    for (let i = 0; i < 3; i++) {
      const pick = await p.evaluate(() => { const g = __game, rec = g.duels[0], f = g.duelFoeMove(rec); return f === 0 ? 1 : f === 1 ? 2 : f === 2 ? 0 : 1; });
      await btn(p, ['공격', '방어', '집중'][pick]).click(); await btn(p, '연출 건너뛰기').click();
      await p.locator('#dActions button').filter({ hasText: /^(다음 합|결과 확인)/ }).click();
    }
    assert.match(await p.innerText('#dText'), /관우 승리/); assert.equal(await p.evaluate(() => window.__done), false, '전장으로 누르기 전에는 공격이 진행되지 않는다');
    await btn(p, '전장으로').click(); await p.waitForFunction(() => window.__done);
    const cfg = await p.evaluate(() => ({ ...__game.DUEL_CFG }));
    const after = await snap(p); const m0 = Object.fromEntries(before.mor), m1 = Object.fromEntries(after.mor);
    const side = await p.evaluate(() => Object.fromEntries(__game.B.units.map(u => [u.id, [u.side, u.key || '']])));
    assert.equal(await p.evaluate(() => document.querySelector('#duel').hidden && __game.scene === 'battle'), true, '전투 화면으로 복귀');
    assert.deepEqual([after.duels[0].scores, after.duels[0].win, after.duels[0].applied, after.duels[0].done], [[3, 0], 1, true, true]);
    for (const id in side) { if (side[id][0] === 'e') continue; const want = side[id][1] === 'guanyu' ? cfg.morSelf : cfg.morAll; assert.ok(m1[id] - m0[id] >= want - 1 && m1[id] - m0[id] <= want, `아군 사기 +${want} (${side[id][1]}: ${m0[id]} → ${m1[id]})`); }
    const e0 = after.troops.find(t => t[0] === Object.keys(side).map(Number).filter(i => side[i][0] === 'e')[0]), e0b = before.troops.find(t => t[0] === e0[0]);
    assert.ok(e0[1] < e0b[1], '원래 공격이 이어서 진행됐다');
    // 같은 쌍은 다시 열리지 않고, 횟수 상한 때문에 다른 쌍도 열리지 않는다. 사기도 다시 오르지 않는다
    const again = await p.evaluate(async () => { const g = __game, B = g.B, P = k => B.units.find(u => u.key === k), E = B.units.filter(u => u.side === 'e'); const r = [g.duelWanted(P('guanyu'), E[0]), g.duelWanted(P('zhangfei'), E[1])];
      const m = P('zhaoyun').mor; await g.attackCmd(P('guanyu'), { u: E[0], x: E[0].x, y: E[0].y }); g.duelResume(); return [...r, P('zhaoyun').mor - m, g.duels.length]; });
    assert.deepEqual(again, [false, false, 0, 1], '중복 없음');
    assert.deepEqual(errors, []); await p.close();
    // ---- 3. 보여 주는 방식이 달라도 결과가 같다: 자동(연출 전부) / 자동(연출 없이) / 화면 없음(빠른 진행) / 같은 수를 직접 고름 ----
    const results = {};
    for (const mode of ['watch', 'noshow', 'fast', 'manual']) {
      ({ p, errors } = await open(browser)); await start(p);
      if (mode === 'fast') await p.evaluate(() => { __game.SIM.fast = true });
      await attack(p);
      if (mode === 'watch') { await btn(p, '자동 대결').click(); await btn(p, '전장으로').waitFor({ timeout: 20000 }); await btn(p, '전장으로').click(); }
      if (mode === 'noshow') await btn(p, '자동 · 연출 없이').click();
      if (mode === 'manual') { await btn(p, '승부 시작').click();
        for (let i = 0; i < 4; i++) { if (await p.evaluate(() => __game.duels[0].done)) break; const pick = await p.evaluate(() => __game.duelAutoPick(__game.duels[0]));
          await btn(p, ['공격', '방어', '집중', '필살기'][pick]).click(); await btn(p, '연출 건너뛰기').click(); await p.locator('#dActions button').filter({ hasText: /^(다음 합|연장전 시작|결과 확인)/ }).click(); }
        await btn(p, '전장으로').click(); }
      await p.waitForFunction(() => window.__done, null, { timeout: 20000 });
      const s = await snap(p); results[mode] = { d: s.duels[0], mor: s.mor, troops: s.troops }; assert.deepEqual(errors, [], mode); await p.close();
    }
    for (const mode of ['noshow', 'fast', 'manual']) assert.deepEqual(results[mode], results.watch, `연출 방식(${mode})과 무관하게 결과·사기·병력이 같다`);
    // ---- 4. 저장과 재접속: 실제 출진으로 시작한 전투에서 한 합을 겨룬 뒤 껐다 켠다 ----
    for (const blockSave of [false, true]) {
    ({ p, errors } = await open(browser));
    await p.evaluate(() => { const g = __game, w = g.W; for (const c of w.cities) { if (c.owner === 0) continue; g.sortie(c.id); if (!document.querySelector('#modal').hidden) break; } });
    await p.getByText('직접 지휘', { exact: true }).click(); await p.waitForFunction(() => __game.scene === 'battle');
    const place = () => p.evaluate(() => { const g = __game, B = g.B, a = B.units.find(u => u.side === 'p' && u.key && ['inf', 'cav'].includes(u.cls)), d = B.units.find(u => u.side === 'e' && !u.boss);
      for (let y = 14; y < 20; y++) for (let x = 14; x < 20; x++) Object.assign(B.m[y][x], { t: 'plain', h: 0 });
      const others = B.units.filter(u => u !== a && u !== d && u.x >= 15 && u.x <= 17 && u.y >= 15 && u.y <= 17); let k = 0; others.forEach(u => { u.x = u.fx = 19; u.y = u.fy = 14 + k++; });
      a.x = a.fx = 16; a.y = a.fy = 17; d.x = d.fx = 16; d.y = d.fy = 16; d.guard = false; g.computeVision(); g.markHidden('p'); g.DUEL_CFG.chance = 1; g.checkpoint(); return [a.id, d.id]; });
    const [aid, did] = await place();
    const atk2 = () => p.evaluate(([aid, did]) => { const g = __game, B = g.B, a = B.units.find(u => u.id === aid), d = B.units.find(u => u.id === did); window.__done = false; g.attackCmd(a, { u: d, x: d.x, y: d.y }).then(() => { window.__done = true; g.checkpoint(); }); }, [aid, did]);
    const stored = () => p.evaluate(() => JSON.parse(localStorage.getItem('cheonha.campaign.v1')).battle);
    const resume = async () => { await p.reload(); await p.click('#resumeBtn'); await p.waitForFunction(() => __game.scene === 'battle'); await p.evaluate(() => { __game.DUEL_CFG.chance = 1 }); };
    const win = () => p.evaluate(() => { const g = __game, f = g.duelFoeMove(g.duels[0]); return f === 0 ? 1 : f === 1 ? 2 : f === 2 ? 0 : 1; });
    const lose = () => p.evaluate(() => { const g = __game, f = g.duelFoeMove(g.duels[0]); return f === 0 ? 2 : f === 1 ? 0 : f === 2 ? 1 : 0; });
    const mor0 = await p.evaluate(() => Object.fromEntries(__game.B.units.filter(u => u.side !== 'e').map(u => [u.id, u.mor])));
    await atk2(); await btn(p, '승부 시작').click();
    if (blockSave) await p.evaluate(() => {
      const orig = Storage.prototype.setItem;
      window.__unblock = () => { Storage.prototype.setItem = orig; };
      Storage.prototype.setItem = function(k, v) {
        if (k === 'cheonha.campaign.v1') throw Error('quota');
        return orig.call(this, k, v);
      };
    });
    const first = await lose(); await btn(p, ['공격', '방어', '집중'][first]).click();                 // 첫 합을 일부러 진다
    if (blockSave) {
    for (let i = 0; i < 2; i++) {
      await btn(p, '저장 다시 시도').click();
      assert.deepEqual(await p.locator('#dActions button').allInnerTexts(), ['저장 다시 시도', '저장 불러오기']); // 결과·다음 수는 열지 않는다(불러오기 시안: duel-restore.test)
      assert.deepEqual((await snap(p)).duels[0].picks, [first]);
      assert.deepEqual((await stored()).duels[0].picks, []);
      assert.equal(await p.evaluate(() => window.__done), false);
    }
    await p.evaluate(() => window.__unblock());
    await btn(p, '저장 다시 시도').click();
    }
    let st = await stored(); assert.deepEqual([st.duels.length, st.duels[0].picks, st.duels[0].scores, st.duels[0].applied], [1, [first], [0, 1], false], '고르는 즉시 저장에 적힌다');
    const plan = await p.evaluate(() => __game.duelFoeMove(__game.duels[0]));
    await resume();                                                                                  // 연출 도중에 끈다
    let live = await p.evaluate(() => JSON.parse(JSON.stringify(__game.duels)));
    assert.deepEqual([live[0].picks, live[0].foe, live[0].scores, live[0].done], [st.duels[0].picks, st.duels[0].foe, [0, 1], false], '진 합은 다시 켜도 그대로다');
    assert.equal(await p.evaluate(() => __game.duelFoeMove(__game.duels[0])), plan, '상대의 다음 수도 바뀌지 않는다');
    assert.equal(await p.evaluate(([aid, did]) => { const g = __game, B = g.B, o = B.units.find(u => u.side === 'p' && u.key && u.id !== aid && ['inf', 'cav'].includes(u.cls)); return o ? g.duelWanted(o, B.units.find(u => u.id === did)) : false; }, [aid, did]), false, '다른 장수로 새로 걸 수 없다');
    await atk2(); assert.match(await p.innerText('#dText'), /이어서 겨룬다/); await btn(p, '승부 시작').click();
    for (let i = 0; i < 3; i++) { if (await p.evaluate(() => __game.duels[0].done)) break; await btn(p, ['공격', '방어', '집중'][await win()]).click(); await btn(p, '연출 건너뛰기').click(); if (i < 2 && !(await p.evaluate(() => __game.duels[0].done))) await p.locator('#dActions button').filter({ hasText: /^(다음 합|연장전 시작)/ }).click(); }
    // 1패 뒤 2승 → 2 대 1 승리. '결과 확인'을 누르기 전에(공격·자동 저장 전에) 끈다
    st = await stored(); assert.deepEqual([st.duels[0].done, st.duels[0].win, st.duels[0].scores, st.duels[0].applied], [true, 1, [2, 1], false]);
    assert.deepEqual(Object.fromEntries(st.units.filter(u => u.side !== 'e').map(u => [u.id, u.mor])), mor0, '저장된 부대 사기는 아직 오르기 전이다');
    await resume();
    const morOf = () => p.evaluate(() => Object.fromEntries(__game.B.units.filter(u => u.side !== 'e').map(u => [u.id, u.mor])));
    const cfg4 = await p.evaluate(() => ({ ...__game.DUEL_CFG }));
    const up = await morOf(); for (const id in mor0) assert.equal(up[id] - mor0[id], +id === aid ? cfg4.morSelf : cfg4.morAll, '다시 켜면 사기가 한 번 반영된다');
    st = await stored(); assert.equal(st.duels[0].applied, true, '반영한 뒤 저장한다');
    await resume(); assert.deepEqual(await morOf(), up, '또 켜도 두 번 오르지 않는다');
    assert.equal(await p.evaluate(([aid, did]) => { const g = __game, B = g.B; return g.duelWanted(B.units.find(u => u.id === aid), B.units.find(u => u.id === did)); }, [aid, did]), false, '끝난 일기토는 다시 열리지 않는다');
    assert.deepEqual(errors, []); await p.close();
    }
    console.log('duel-battle: ok');
  } finally { await browser.close(); }
})().catch(e => { console.error(String(e.stack || e).slice(0, 900)); process.exitCode = 1; });
