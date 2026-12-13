#!/usr/bin/env node
// rev1: game/src 의 조각들을 이어 붙여 단일 파일 game/index.html 을 만든다.
// 사용: node tools/build.cjs [출력 경로]   (기본 game/index.html)
//  - 조각 순서는 game/src/manifest.json 이 정한다. 조각은 그대로 이어 붙일 뿐 내용을 바꾸지 않는다.
//  - 소스 안의 asset:이름.webp 는 game/assets/이름.webp 를 data URI 로 바꿔 넣는다.
const fs = require('fs');
const path = require('path');
const root = path.resolve(__dirname, '..');
const src = path.join(root, 'game', 'src');
const out = path.resolve(process.argv[2] || path.join(root, 'game', 'index.html'));
const read = f => fs.readFileSync(path.join(src, f), 'utf8');
const chomp = s => (s.endsWith('\n') ? s.slice(0, -1) : s);
const manifest = JSON.parse(read('manifest.json'));
const MIME = { '.webp': 'image/webp', '.png': 'image/png', '.jpg': 'image/jpeg', '.svg': 'image/svg+xml' };

const seen = new Set();
for (const f of manifest.scripts) {
  if (seen.has(f)) throw new Error('manifest 에 같은 파일이 두 번 있습니다: ' + f);
  seen.add(f);
}
// manifest 에 없는 조각이 남아 있으면 빠뜨린 것이므로 멈춘다
const walk = d => fs.readdirSync(d, { withFileTypes: true }).flatMap(e => (e.isDirectory() ? walk(path.join(d, e.name)) : [path.join(d, e.name)]));
const stray = walk(src).map(f => path.relative(src, f).split(path.sep).join('/')).filter(f => f.endsWith('.js') && !seen.has(f));
if (stray.length) throw new Error('manifest.json 의 scripts 에 없는 조각: ' + stray.join(', '));

const script = manifest.scripts.map(f => chomp(read(f))).join('\n');
const style = manifest.styles.map(f => chomp(read(f))).join('\n');
let html = read(manifest.template);
for (const [mark, body] of [['/*{{STYLE}}*/', style], ['/*{{SCRIPT}}*/', script]]) {
  if (html.split(mark).length !== 2) throw new Error('틀 파일에 ' + mark + ' 가 정확히 한 번 있어야 합니다');
  html = html.replace(mark, () => body);
}
const used = new Set();
html = html.replace(/asset:([A-Za-z0-9_-]+\.[a-z]+)/g, (m, name) => {
  const p = path.join(root, 'game', 'assets', name);
  if (!fs.existsSync(p)) throw new Error('그림 파일이 없습니다: game/assets/' + name);
  used.add(name);
  return 'data:' + (MIME[path.extname(name)] || 'application/octet-stream') + ';base64,' + fs.readFileSync(p).toString('base64');
});
fs.mkdirSync(path.dirname(out), { recursive: true });
fs.writeFileSync(out, html);
console.log(`build: 조각 ${manifest.scripts.length}개, 그림 ${used.size}개 → ${path.relative(root, out)} (${(html.length / 1024).toFixed(0)}KB)`);
