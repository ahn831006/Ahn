// rev1: 실제로 1~48턴을 진행해 시즌을 끝내는 회귀 테스트 (GPT 교차 검증 4).
//  R1 마지막 영구 저장만 실패 → 강제 종료 → 이어하기: 마지막 턴을 다시 하지 않고 바로 정산, 보상 한 번
//  R2 끝 무렵 모든 저장이 차단 → 안내가 실제 복구 위치를 정확히 말한다 → 강제 종료 → 이어하기는 그 지점 → 끝까지 진행해 정상 정산
// 실행: node tools/test.cjs season-real   (턴을 실제로 넘기므로 다른 테스트보다 오래 걸린다)
const { chromium } = require('playwright');
const assert = require('node:assert/strict');
let PER = 120; // 레벨당 필요 경험치 계수. 게임 설정(GROW.expPerLv)에서 읽어 온다
const path = require('node:path');
const { pathToFileURL } = require('node:url');
const PAGE = pathToFileURL(path.resolve(__dirname, '../index.html')).href;
const END = /시즌|천하통일|저장 실패/;

// 턴 종료를 누르고, 뜨는 창을 넘긴다(방어전은 자동, 나머지는 첫 버튼). 시즌 종료 창이 뜨면 그 제목을 돌려준다
async function playTurn(p) {
  const t0 = await p.evaluate(() => __game.W.t);
  let calm = 0;
  for (let i = 0; i < 600; i++) {
    const s = await p.evaluate(() => { const m = document.querySelector('#modal'); return { open: !m.hidden, h: m.hidden ? '' : document.querySelector('#mbox h2').textContent, t: __game.W.t }; });
    if (s.open) {
      if (END.test(s.h)) return s.h;
      await p.evaluate(() => { const b = [...document.querySelectorAll('.mbtns button')]; (b.find(x => /자동|나중에/.test(x.textContent)) || b[0]).click(); });
      calm = 0;
    } else if (s.t !== t0) { if (++calm >= 5) return ''; } else if (i % 25 === 0) await p.evaluate(() => { __game.endTurn(); });
    await p.waitForTimeout(30);
  }
  throw new Error('턴이 끝나지 않았다 (t=' + t0 + ')');
}
const perm = p => p.evaluate(() => JSON.parse(localStorage.getItem('cheonha.v1')));
const camp = p => p.evaluate(() => JSON.parse(localStorage.getItem('cheonha.campaign.v1')));
const title = p => p.evaluate(() => (document.querySelector('#modal').hidden ? '' : document.querySelector('#mbox h2').textContent));
const block = (p, keys) => p.evaluate(keys => { const real = window.__real || Storage.prototype.setItem; window.__real = real; Storage.prototype.setItem = function (k, v) { if (keys.includes(k)) throw new Error('quota'); return real.call(this, k, v); }; }, keys);
const once = (b, bonus) => { let { lv, exp, free } = b; exp += bonus; while (exp >= lv * PER) { exp -= lv * PER; lv++; free += 3; } return { lv, exp, free }; };
const hero = r => ({ lv: r.lv, exp: r.exp, free: r.free });

(async () => {
  const browser = await chromium.launch();
  const errors = [];
  const start = async () => {
    const p = await browser.newPage({ viewport: { width: 390, height: 844 } });   // 세로형 기준
    p.on('pageerror', e => errors.push(e.message));
    await p.goto(PAGE); await p.evaluate(() => localStorage.clear()); await p.reload(); await p.waitForTimeout(400); PER = await p.evaluate(() => __game.GROW.expPerLv);
    await p.click('#goBtn'); await p.waitForTimeout(400);
    return p;
  };
  // from 시간째부터 keys 저장을 막고 시즌이 끝날 때까지 턴을 넘긴다
  const playToEnd = async (p, from, keys) => {
    let head = '', turns = 0;
    while (!head) { const t = await p.evaluate(() => __game.W.t); if (keys && t >= from) await block(p, keys); head = await playTurn(p); turns++; assert.ok(turns <= 60, '60턴 안에 끝나야 한다'); }
    return { head, turns };
  };

  // R1. 마지막 영구 저장만 실패
  let p = await start();
  let r = await playToEnd(p, 47, ['cheonha.v1']);
  assert.equal(r.head, '저장 실패', `실제 ${r.turns}턴 진행 뒤 저장 실패 창`);
  let c = await camp(p), s = await perm(p);
  assert.ok(c && !c.W.over, '시즌 마지막 상태가 진행 저장에 있다');
  const endT = await p.evaluate(() => __game.W.t);
  assert.equal(c.W.t, endT, '진행 저장은 종료 조건에 닿은 그 시점이다 (한 턴 전이 아니다)');
  assert.ok(c.W.t > 48 || Object.values(c.W.cities.reduce((a, x) => (a[x.owner] = (a[x.owner] || 0) + 1, a), {})).some(n => n === 16), '종료 조건을 만족하는 상태');
  assert.equal(s.stats.seasons, 0);
  assert.match(await p.innerText('#endWhere'), /마지막 턴을 다시 하지 않고 시즌이 바로 마무리/);
  const b0 = hero(c.R.guanyu);
  await p.reload(); await p.waitForTimeout(400);                                   // 강제 종료 후 다시 켬
  assert.equal(await p.evaluate(() => document.querySelector('#resumeBtn').hidden), false);
  await p.click('#resumeBtn'); await p.waitForTimeout(500);
  assert.match(await title(p), /시즌|천하통일/, '이어하기를 누르면 턴을 다시 넘기지 않고 바로 정산된다');
  assert.equal(await p.evaluate(() => __game.W.t), endT, '48턴으로 돌아가지 않았다');
  let bonus = +(await p.innerText('#mbox')).match(/경험치 \+(\d+)/)[1];
  s = await perm(p);
  assert.equal(s.stats.seasons, 1); assert.deepEqual(hero(s.roster.guanyu), once(b0, bonus), '보상은 한 번'); assert.equal(await camp(p), null);
  await p.click('.mbtns button'); await p.waitForTimeout(300);
  assert.match(await p.innerText('#trec'), /1시즌 참가/);
  await p.close();

  // R2. 끝 무렵 모든 저장이 차단
  p = await start();
  r = await playToEnd(p, 46, ['cheonha.v1', 'cheonha.campaign.v1']);
  assert.equal(r.head, '저장 실패');
  c = await camp(p);
  const where = await p.innerText('#endWhere');
  assert.ok(c && c.W.t < await p.evaluate(() => __game.W.t), '진행 저장은 차단 전의 지점에 머물러 있다');
  assert.match(where, new RegExp(`마지막으로 저장된 지점은 ${c.W.t}시간째`), '안내가 실제 복구 위치를 말한다: ' + where);
  assert.match(where, /그 뒤의 진행은 다시 해야/);
  await p.click('.mbtns button'); await p.waitForTimeout(150);
  assert.equal(await title(p), '저장 실패', '여전히 막혀 있으면 다시 묻는다');
  const savedT = c.W.t, b1 = hero(c.R.guanyu);
  await p.reload(); await p.waitForTimeout(400);
  assert.equal((await perm(p)).stats.seasons, 0);
  await p.click('#resumeBtn'); await p.waitForTimeout(500);
  assert.equal(await title(p), '', '종료 조건 전의 지점이므로 바로 정산되지 않는다');
  assert.equal(await p.evaluate(() => __game.W.t), savedT, '안내한 지점으로 돌아왔다');
  r = await playToEnd(p);                                                          // 저장이 되는 상태로 끝까지
  assert.match(r.head, /시즌|천하통일/, '남은 턴을 진행하면 정상 정산');
  s = await perm(p);
  assert.equal(s.stats.seasons, 1); assert.equal(await camp(p), null);
  assert.ok(s.roster.guanyu.lv > b1.lv || s.roster.guanyu.exp !== b1.exp, '보상이 들어갔다');
  await p.close();

  assert.deepEqual(errors, [], '페이지 오류가 없어야 한다: ' + errors.join(' | '));
  console.log('season-real test: ok');
  await browser.close();
})().catch(e => { console.error(e); process.exit(1); });
