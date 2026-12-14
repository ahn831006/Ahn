// rev1: 성장 아이템 획득량 시뮬레이션. 지급표는 game/src/rules/049-items.js 의 ITEM_CFG 를 그대로 읽는다.
// 사용: node tools/item-sim.cjs [반복 수=4000]
// 가정(실측이 아님): 이용자 유형별 시즌 순위 분포, 보스 토벌 확률, 견고한 성 점령 수, 주력 장수의 시즌당 경험치.
const fs = require('fs'), path = require('path');
const src = fs.readFileSync(path.join(__dirname, '../game/src/rules/049-items.js'), 'utf8');
const C = eval('(' + /const ITEM_CFG=(\{[\s\S]*?\n logKeep:\d+\})/.exec(src)[1].replace(/\/\/[^\n]*/g, '') + ')');
const RUNS = +process.argv[2] || 4000, KEYS = ['ivTix', 'rerollTix', 'awkItem', 'resetTix'];
const TYPES = {
  '초보': { rank: [.10, .25, .35, .30], boss: .30, strong: [.6, .3, .1], exp: 1500, short: .05 },
  '보통': { rank: [.35, .35, .20, .10], boss: .60, strong: [.3, .4, .3], exp: 3000, short: .02 },
  '숙련': { rank: [.70, .20, .08, .02], boss: .90, strong: [.1, .3, .6], exp: 5000, short: 0 },
};
const expTo = lv => 60 * lv * (lv - 1);            // expNeed(lv)=lv*120 의 누적: Lv1 → lv
let seed = 12345; const rnd = () => (seed = (seed * 1664525 + 1013904223) >>> 0) / 4294967296;
const pick = p => { let r = rnd(), i = 0; for (; i < p.length - 1; i++) { if ((r -= p[i]) < 0) break; } return i; };
function run(T, N) {
  const have = { ivTix: 0, rerollTix: 0, awkItem: 0, resetTix: 0 }, add = it => { for (const k in it) have[k] += it[k]; };
  let itemSeasons = 0, bossKills = 0, f = {}, exp = 0; const awkAt = [], snap = {};
  const first = k => { if (!f[k]) { f[k] = 1; add(C.firsts[k]); } };
  for (let s = 1; s <= N; s++) {
    exp += T.exp; const lv = Math.floor((1 + Math.sqrt(1 + exp / 15)) / 2);
    if (lv >= 30) first('lv30'); if (lv >= 60) first('lv60'); if (lv >= 90) first('lv90');
    if (s >= 3) first('heroes10'); if (rnd() < (T.rank[0] + T.rank[1])) first('city5');
    for (let i = 0, n = pick(T.strong); i < Math.min(n, C.strongMax); i++) add(C.strong);
    if (rnd() < T.boss) { add(C.boss); bossKills++; if (bossKills % C.bossAwkEvery === 0) have.awkItem++; first('boss1'); }
    if (rnd() >= T.short) { const r = pick(T.rank); for (const k of KEYS) have[k] += C.season[k][r] || 0; itemSeasons++; if (itemSeasons % C.pity.every === 0) have.awkItem += C.pity.awkItem; first('season1'); if (r === 0) first('rank1'); }
    // 주력 장수 한 명의 각성: 레벨 조건(30·60·90)과 아이템이 모두 될 때
    while (awkAt.length < 3 && lv >= [30, 60, 90][awkAt.length] && have.awkItem - awkAt.length >= 1) awkAt.push(s);
    if (s === 10 || s === 30 || s === 100) snap[s] = { ...have };
  }
  return { snap, awkAt, lvSeason: [30, 60, 90].map(l => Math.ceil(expTo(l) / T.exp)) };
}
const avg = a => a.reduce((x, y) => x + y, 0) / a.length;
console.log('지급표(초안)', JSON.stringify(C.season), '누적', JSON.stringify(C.pity), '보스', JSON.stringify(C.boss), '· 반복', RUNS);
console.log('\n| 유형 | 시즌 | 재설정권 | 다시 뽑기권 | 각성 아이템 | 초기화권 |\n|---|---|---|---|---|---|');
const out = {};
for (const [name, T] of Object.entries(TYPES)) {
  const rs = []; for (let i = 0; i < RUNS; i++) rs.push(run(T, 300)); out[name] = { rs, T };
  for (const s of [10, 30, 100]) console.log(`| ${name} | ${s} | ${KEYS.map(k => avg(rs.map(r => r.snap[s][k])).toFixed(1)).join(' | ')} |`);
}
console.log('\n| 유형 | 가정: 시즌당 경험치 | Lv30·60·90 도달 시즌 | 첫 각성 아이템을 얻는 시즌(평균) | 1차 각성 | 2차 각성 | 3차 각성 | 100시즌 각성 아이템 ÷ 전원 3차(93개) |\n|---|---|---|---|---|---|---|---|');
for (const [name, { rs, T }] of Object.entries(out)) {
  const firstItem = avg(rs.map(r => { seed = seed; return r; }).map(r => r.awkAt[0] || 300));
  const a = i => avg(rs.map(r => r.awkAt[i] || 300)).toFixed(1);
  console.log(`| ${name} | ${T.exp} | ${rs[0].lvSeason.join(' · ')} | ${rs[0].lvSeason[0] <= firstItem ? 'Lv30 과 같은 시즌(최초 달성 보상)' : firstItem.toFixed(1)} | ${a(0)} | ${a(1)} | ${a(2)} | ${(avg(rs.map(r => r.snap[100].awkItem)) / 93 * 100).toFixed(0)}% |`);
}
