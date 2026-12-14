// rev1: 일기토 rev2 — 전투와 같은 소리 설정을 쓰는지, 합을 겨룰 때 말발굽·타격 소리가 불리는지, 소리를 끄면 나지 않는지, 세로 화면에서 오류 없이 끝까지 가는지
const assert = require('node:assert/strict');
const path = require('node:path');
const { pathToFileURL } = require('node:url');
const { chromium } = require('playwright');
(async () => {
  const browser = await chromium.launch();
  try {
    const p = await browser.newPage({ viewport: { width: 390, height: 844 }, hasTouch: true });
    p.setDefaultTimeout(9000); const errors = []; p.on('pageerror', e => errors.push(e.message));
    await p.goto(pathToFileURL(path.resolve(__dirname, '../index.html')).href);
    await p.evaluate(() => localStorage.removeItem('cheonha.sound.v1')); await p.reload();
    const btn = n => p.locator('#duel button').filter({ hasText: new RegExp('^' + n) });
    await p.click('#duelBtn'); await p.evaluate(() => { Math.random = () => 0; __game.soundLog(true); });
    assert.equal(await p.innerText('#dSound'), '소리 켜짐', '기본은 켜짐');
    await btn('여포에게 접근').click(); await btn('도전 수락').click(); await btn('집중').waitFor();
    await btn('공격').click(); await btn('다음 합').waitFor();
    const s1 = await p.evaluate(() => __game.soundPlayed);
    assert.ok(s1.includes('hoof') && s1.includes('hit') && s1.includes('slash'), '맞붙을 때 말발굽·베기·타격 소리: ' + s1.join(','));
    await p.click('#dSound');
    assert.deepEqual(await p.evaluate(() => [__game.sound.on, document.querySelector('#dSound').textContent, JSON.parse(localStorage['cheonha.sound.v1']).on]), [false, '소리 꺼짐', false], '일기토 단추가 전투와 같은 설정을 끈다');
    await p.evaluate(() => __game.soundLog(true)); await btn('다음 합').click(); await btn('공격').click(); await btn('다음 합').waitFor();
    assert.equal(await p.evaluate(() => __game.soundPlayed.length), 0, '끄면 소리가 나지 않는다');
    await btn('다음 합').click(); await btn('공격').click();
    await p.locator('#duel button').filter({ hasText: /^(연장전 시작|결과 확인)/ }).first().click();
    if (await btn('공격').count()) { await btn('공격').click(); await btn('결과 확인').click(); }
    assert.match(await p.innerText('#dText'), /승리|무승부/);
    await p.evaluate(() => localStorage.removeItem('cheonha.sound.v1'));
    assert.deepEqual(errors, []); console.log('duel-stage: ok');
  } finally { await browser.close(); }
})().catch(e => { console.error(String(e).slice(0, 600)); process.exitCode = 1; });
