// rev1: 경험치 조정안 비교. 실제 48턴 시즌을 잰 자료(docs/data/경험치_측정.jsonl)에서 시즌을 뽑아 Lv30·60·90 도달 시즌을 센다.
// 사용: node tools/exp-sim.cjs [반복=2000]
// 자료 한 줄 = 한 시즌. hs: [장수, 시즌 보상, 자동 전투 승리, 직접 지휘 전투] 경험치(기존 수치 기준). tier: 그 시즌을 시작할 때 맞춰 둔 장수 레벨(0=새 계정)
const fs = require('fs'), path = require('path');
const rows = fs.readFileSync(path.join(__dirname, '../docs/data/경험치_측정.jsonl'), 'utf8').split('\n').filter(l => l.startsWith('{')).map(l => JSON.parse(l));
const N = +process.argv[2] || 2000;
// 안: per = 레벨당 필요 경험치 계수(기존 120), season·auto·battle = 출처별 배율(기존 1)
const PLANS = {
  '기존': { per: 120, season: 1, auto: 1, battle: 1 },
  'A 필요 경험치 감소 (120→16)': { per: 16, season: 1, auto: 1, battle: 1 },
  'B 획득 경험치 증가 (×7.5)': { per: 120, season: 7.5, auto: 7.5, battle: 7.5 },
  'C 함께 (120→40, 전투·시즌 ×2.5, 자동 승리 40→160)': { per: 40, season: 2.5, auto: 4, battle: 2.5 },
};
let s = 12345; const rnd = () => (s = (s * 16807) % 2147483647) / 2147483647;
const tierOf = lv => lv < 30 ? 0 : lv < 60 ? 30 : lv < 85 ? 60 : 85;
const pool = {}; rows.forEach(r => (pool[r.tier + '|' + r.detail] = pool[r.tier + '|' + r.detail] || []).push(r));
// who: 'top' = 그 시즌에 가장 많이 받은 장수(주력), 'avg' = 시작 6명 평균, 'bench' = 출전하지 않아 시즌 보상만 받는 장수
function gainOf(r, P, who) {
  const g = h => h[1] * P.season + h[2] * P.auto + h[3] * P.battle;
  if (who === 'bench') return Math.min(...r.hs.map(h => h[1])) * P.season;
  const v = r.hs.map(g); return who === 'top' ? Math.max(...v) : v.reduce((a, b) => a + b, 0) / v.length;
}
function run(P, detail, who) {
  let lv = 1, exp = 0; const at = {};
  for (let season = 1; season <= 600 && lv < 90; season++) {
    const list = pool[tierOf(lv) + '|' + detail], r = list[Math.floor(rnd() * list.length)];
    exp += gainOf(r, P, who);
    while (lv < 100 && exp >= lv * P.per) { exp -= lv * P.per; lv++ }
    for (const L of [30, 60, 90]) if (lv >= L && !at[L]) at[L] = season;
  }
  return [30, 60, 90].map(L => at[L] || 601);
}
const q = (a, p) => a.slice().sort((x, y) => x - y)[Math.floor((a.length - 1) * p)];
console.log(`자료 ${rows.length}시즌 · 반복 ${N}회 · 값은 도달 시즌의 중앙값(10%~90%)`);
for (const who of ['top', 'avg', 'bench']) {
  console.log(`\n### ${who === 'top' ? '주력 장수(그 시즌 최고 획득)' : who === 'avg' ? '시작 6명 평균' : '출전하지 않는 장수(시즌 보상만)'}`);
  console.log('| 안 | 방식 | 1차(Lv30) | 2차(Lv60) | 3차(Lv90) |\n|---|---|---|---|---|');
  for (const name in PLANS) for (const detail of [false, true]) {
    const rs = Array.from({ length: N }, () => run(PLANS[name], detail, who));
    const cell = i => { const a = rs.map(r => r[i]); return q(a, .5) > 600 ? '600 초과' : `${q(a, .5)} (${q(a, .1)}~${q(a, .9)})` };
    console.log(`| ${name} | ${detail ? '직접 지휘(AI 조작)' : '자동 전투'} | ${cell(0)} | ${cell(1)} | ${cell(2)} |`);
  }
}
