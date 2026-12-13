// rev1: 조각 파일들은 한 스크립트로 이어 붙으므로, 맨 바깥의 이름이 겹치면 뒤의 것이 앞의 것을 말없이 덮는다.
// 같은 이름의 함수·상수가 두 번 정의되지 않았는지 확인한다. (모집 recruit 와 징병 recruit 가 겹쳤던 일의 재발 방지)
// 실행: node tools/test.cjs names
const fs = require('node:fs');
const path = require('node:path');
const assert = require('node:assert/strict');
const SRC = path.resolve(__dirname, '../src');
const manifest = JSON.parse(fs.readFileSync(path.join(SRC, 'manifest.json'), 'utf8'));
const files = (Array.isArray(manifest) ? manifest : manifest.files || manifest.scripts || Object.values(manifest).find(Array.isArray)).filter(f => f.endsWith('.js'));
const seen = new Map(), dup = [];
for (const f of files) {
  for (const line of fs.readFileSync(path.join(SRC, f), 'utf8').split('\n')) {
    const m = line.match(/^(?:async\s+)?function\s+([A-Za-z_$][\w$]*)|^(?:const|let|var)\s+([A-Za-z_$][\w$]*)/);
    if (!m) continue; const name = m[1] || m[2];
    if (seen.has(name)) dup.push(`${name}: ${seen.get(name)} 와 ${f}`); else seen.set(name, f);
  }
}
assert.ok(files.length > 20, '조각 목록을 읽었다');
assert.deepEqual(dup, [], '맨 바깥 이름이 겹친다');
console.log(`names test: ok (${seen.size}개 이름, 조각 ${files.length}개)`);
