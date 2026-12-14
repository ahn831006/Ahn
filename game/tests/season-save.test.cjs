// rev1: 시즌 종료 저장 (GPT 교차 검증). 영구 저장이 확인된 뒤에만 시즌 진행 저장을 지우고, 보상은 한 번만 준다.
//  A 정상 종료 · B 마지막 쓰기 한 번 실패 후 재시도 · C 연속 실패 중 강제 종료 후 재접속 · D 장수 변경 확인 중(heroHold)에 시즌 종료 · E 보상 중복 방지
// 실행: node tools/test.cjs season-save
const { chromium } = require('playwright');
const assert = require('node:assert/strict');
let PER = 120; // 레벨당 필요 경험치 계수. 게임 설정(GROW.expPerLv)에서 읽어 온다
const path = require('node:path');
const { pathToFileURL } = require('node:url');
const PAGE = pathToFileURL(path.resolve(__dirname, '../index.html')).href;

(async () => {
  const browser = await chromium.launch();
  const errors = [];
  const perm = p => p.evaluate(() => JSON.parse(localStorage.getItem('cheonha.v1')));
  const camp = p => p.evaluate(() => JSON.parse(localStorage.getItem('cheonha.campaign.v1')));
  const title = p => p.evaluate(() => (document.querySelector('#modal').hidden ? '' : document.querySelector('#mbox h2').textContent));
  // 새 판을 열고 시즌이 끝날 조건(49시간째)의 진행 저장을 만들어 둔다
  const fresh = async () => {
    const p = await browser.newPage({ viewport: { width: 1280, height: 720 } });
    p.on('pageerror', e => errors.push(e.message));
    await p.goto(PAGE); await p.evaluate(() => localStorage.clear()); await p.reload(); await p.waitForTimeout(400); PER = await p.evaluate(() => __game.GROW.expPerLv);
    await p.click('#goBtn'); await p.waitForTimeout(400);
    await p.evaluate(() => { const g = __game; g.W.t = 49; g.checkpoint(); });
    const c = await camp(p); assert.equal(c.W.t, 49, '준비: 49시간째 진행 저장');
    return p;
  };
  const failPerm = (p, on) => p.evaluate(on => { if (on) { const real = Storage.prototype.setItem; window.__real = real; Storage.prototype.setItem = function (k, v) { if (k === 'cheonha.v1') throw new Error('quota'); return real.call(this, k, v); }; } else Storage.prototype.setItem = window.__real; }, on);
  const before = p => p.evaluate(() => { const r = __game.R.guanyu; return { lv: r.lv, exp: r.exp, free: r.free }; });
  // 보상 경험치를 한 번 준 결과를 테스트 쪽에서 따로 계산한다
  const once = (b, bonus) => { let { lv, exp, free } = b; exp += bonus; while (exp >= lv * PER) { exp -= lv * PER; lv++; free += 3; } return { lv, exp, free }; };
  const bonusOf = async p => +(await p.innerText('#mbox')).match(/경험치 \+(\d+)/)[1];
  const gy = async p => { const r = (await perm(p)).roster.guanyu; return { lv: r.lv, exp: r.exp, free: r.free }; };

  // A. 정상 종료
  let p = await fresh(); let b0 = await before(p);
  await p.evaluate(() => { window.__lv = 0; __game.BEV.on('hero:levelup', () => window.__lv++); __game.checkEnd(); });
  await p.waitForTimeout(200);
  assert.match(await title(p), /시즌|천하통일/);
  let bonus = await bonusOf(p);
  assert.equal((await perm(p)).stats.seasons, 1); assert.equal(await camp(p), null, '저장이 확인된 뒤 시즌 진행 저장을 지운다');
  { const tix = (await perm(p)).stats.recruitTix, shown = +(await p.innerText('#mbox')).match(/모집권 (\d+)장/)[1]; assert.ok([1, 2, 3].includes(tix), '시즌 순위별 모집권 1~3장'); assert.equal(shown, tix, '안내한 수와 받은 수가 같다'); } // 모집 rev1
  assert.deepEqual(await gy(p), once(b0, bonus), '보상 경험치는 한 번');
  // E. 보상 중복 방지: 지워졌어야 할 시즌 진행 저장이 남아 있어도(지우기 전 종료) 다시 정산되지 않는다
  await p.evaluate(() => { const g = __game; localStorage.setItem('cheonha.campaign.v1', JSON.stringify({ v: 1, W: { ...g.W, over: false }, R: g.R, STATS: { ...g.STATS, seasons: 0 }, sel: -1, seed: 1, camW: {}, camB: {}, battle: null })); });
  await p.reload(); await p.waitForTimeout(400);
  assert.equal(await p.evaluate(() => document.querySelector('#resumeBtn').hidden), true, '끝난 시즌의 진행 저장은 이어하기에 나오지 않는다');
  assert.equal((await perm(p)).stats.seasons, 1); assert.deepEqual(await gy(p), once(b0, bonus), '다시 켜도 보상은 한 번');
  await p.close();

  // B. 마지막 영구 저장이 한 번 실패 → [저장 다시 시도]
  p = await fresh(); b0 = await before(p);
  await failPerm(p, true);
  await p.evaluate(() => { window.__lv = 0; __game.BEV.on('hero:levelup', () => window.__lv++); __game.checkEnd(); });
  await p.waitForTimeout(200);
  assert.equal(await title(p), '저장 실패');
  assert.equal((await perm(p)).stats.seasons, 0, '저장 전에는 기록이 없다'); assert.equal((await camp(p)).W.t, 49, '시즌 진행 저장이 남아 있어 복구할 수 있다');
  assert.equal(await p.evaluate(() => window.__lv), 0, '저장 전에는 이벤트를 내지 않는다');
  await failPerm(p, false);
  await p.click('.mbtns button'); await p.waitForTimeout(200);
  assert.match(await title(p), /시즌|천하통일/); bonus = await bonusOf(p);
  assert.equal((await perm(p)).stats.seasons, 1); assert.equal(await camp(p), null); assert.deepEqual(await gy(p), once(b0, bonus), '재시도해도 보상은 한 번');
  await p.click('.mbtns button'); await p.waitForTimeout(300);
  assert.match(await p.innerText('#trec'), /1시즌 참가/); assert.equal(await p.evaluate(() => document.querySelector('#resumeBtn').hidden), true);
  await p.close();

  // C. 연속 실패 → 재시도해도 실패 → 강제 종료 → 재접속 → 이어하기에서 한 번만 정산
  p = await fresh(); b0 = await before(p);
  await failPerm(p, true);
  await p.evaluate(() => __game.checkEnd()); await p.waitForTimeout(200);
  for (let i = 0; i < 3; i++) { assert.equal(await title(p), '저장 실패'); await p.click('.mbtns button'); await p.waitForTimeout(120); }
  assert.equal(await title(p), '저장 실패', '저장이 안 되는 동안에는 계속 묻는다'); assert.equal((await camp(p)).W.t, 49);
  await p.reload(); await p.waitForTimeout(400);                               // 강제 종료 후 다시 켬 (저장 차단도 풀림)
  assert.equal((await perm(p)).stats.seasons, 0, '시즌 기록은 아직 0'); assert.deepEqual(await gy(p), b0, '보상은 아직 없다');
  assert.equal(await p.evaluate(() => document.querySelector('#resumeBtn').hidden), false, '이어하기가 남아 있다');
  await p.click('#resumeBtn'); await p.waitForTimeout(400);
  assert.match(await title(p), /시즌|천하통일/, '이어하면 시즌이 바로 마무리된다'); bonus = await bonusOf(p);
  assert.equal((await perm(p)).stats.seasons, 1); assert.equal(await camp(p), null); assert.deepEqual(await gy(p), once(b0, bonus), '재접속 뒤에도 보상은 한 번');
  await p.close();

  // D. 장수 변경이 '확인 중'일 때 시즌이 끝나도 후보가 사라지지 않는다 (특성 다시 뽑기 + 초기 능력치 후보)
  for (const how of ['retry', 'kill']) {
    p = await fresh();
    await p.evaluate(() => { const g = __game, R = g.R.guanyu; g.heroTx(() => { R.lv = 30; R.free = 87; R.traits = []; g.STATS.rerollTix = 2; return true; }); g.ivRoll('guanyu', 'pow', .07); }); // 무력 후보 +7% 대기
    const offer0 = await p.evaluate(() => __game.traitOffer('guanyu'));
    await p.evaluate(() => { const real = Storage.prototype.setItem; window.__real = real; let n = 0; Storage.prototype.setItem = function (k, v) { if (++n >= 2) throw new Error('quota'); return real.call(this, k, v); }; });
    const r = await p.evaluate(() => { const g = __game; const out = g.rerollTraits('guanyu'); return { out, hold: g.heroHold, tix: g.STATS.rerollTix, offer: g.traitOffer('guanyu') }; });
    assert.deepEqual([r.out, r.hold, r.tix], [false, true, 1], '다시 뽑기가 확인 중 상태');
    await p.evaluate(() => __game.checkEnd()); await p.waitForTimeout(200);
    assert.equal(await title(p), '저장 실패');
    if (how === 'retry') {
      await p.evaluate(() => { Storage.prototype.setItem = window.__real; });
      await p.click('.mbtns button'); await p.waitForTimeout(200);
      assert.match(await title(p), /시즌|천하통일/);
    } else {
      await p.reload(); await p.waitForTimeout(400);
      await p.click('#resumeBtn'); await p.waitForTimeout(400);
      assert.match(await title(p), /시즌|천하통일/);
    }
    const s = await perm(p), R = s.roster.guanyu;
    assert.equal(s.stats.seasons, 1); const won = (s.stats.glog || []).reduce((a, e) => a + (e.items.rerollTix || 0), 0); // 성장 아이템 rev1: 시즌 보상으로 받은 만큼은 뺀다
    assert.ok(won >= 1 && (s.stats.glog || []).filter(e => /^시즌 \d위$/.test(e.src)).length === 1, how + ': 시즌 보상은 한 번만 기록된다');
    assert.equal(s.stats.rerollTix - won, 1, how + ': 다시 뽑기권은 한 장만 줄었다'); assert.equal(R.rr, 1);
    assert.deepEqual(R.ivPend, { stat: 'pow', old: 0, value: .07 }, how + ': 초기 능력치 후보가 남아 있다');
    assert.deepEqual(await p.evaluate(() => __game.traitOffer('guanyu')), r.offer, how + ': 다시 뽑은 특성 후보가 그대로다'); assert.notDeepEqual(r.offer, offer0);
    assert.equal(await p.evaluate(() => __game.heroHold), false);
    await p.close();
  }

  assert.deepEqual(errors, [], '페이지 오류가 없어야 한다: ' + errors.join(' | '));
  console.log('season-save test: ok');
  await browser.close();
})().catch(e => { console.error(e); process.exit(1); });
