// 세계 지도와 도로, 세력별 표시 설정
const names =
    "서량 장안 진양 업 북평 성도 한중 낙양 허창 진류 하비 강릉 양양 장사 건업 회계".split(
      " ",
    ),
  pos = [
    [12, 24],
    [31, 30],
    [48, 16],
    [64, 26],
    [84, 13],
    [11, 67],
    [26, 50],
    [46, 37],
    [57, 54],
    [72, 41],
    [87, 48],
    [40, 71],
    [44, 54],
    [54, 85],
    [75, 65],
    [79, 84],
  ],
  roads =
    "0-1 0-6 1-6 1-2 1-7 2-3 2-7 3-4 3-9 3-7 4-9 5-6 5-11 6-12 7-12 7-8 8-9 8-12 8-14 9-10 10-14 11-12 11-13 12-13 13-14 14-15"
      .split(" ")
      .map((s) => s.split("-").map(Number)),
  lords = ["중립", "아군", "조조", "손권", "원소"],
  colors = ["#cec2a5", "#53dfff", "#ff7061", "#70e099", "#cf99ff"],
  pick = (a) => a[Math.floor(Math.random() * a.length)],
  btn = (t, f, c = "", d = false) =>
    '<button class="' +
    c +
    '" onclick="' +
    f +
    '" ' +
    (d ? "disabled" : "") +
    ">" +
    t +
    "</button>",
  adj = (i) =>
    roads
      .filter((a) => a.includes(i))
      .flat()
      .filter((j) => i !== j);
let s,
  C,
  B,
  idx,
  zoom = false;
// 시즌 초기화와 보급망 계산
function fresh() {
  B = null;
  let corners = [0, 5, 4, 15],
    home = pick(corners);
  C = names.map((n, i) => ({
    o: 0,
    t: 100 + (i % 3) * 40,
    m: 75,
    f: 350,
    l: [1, 1, 1, 1, 1, 1],
  }));
  [home, ...corners.filter((i) => i !== home)].forEach((j, k) =>
    Object.assign(C[j], { o: k + 1, t: 460, f: 900 }),
  );
  s = {
    h: 0,
    g: 850,
    a: 0,
    c: C,
    idx: home,
    raid: 8,
    logs: [
      "반짝이는 성이 출발지입니다. 길로 이어진 이웃 성을 눌러 출진하세요.",
    ],
    exp: Number(localStorage.heroXP || 0),
    band: 260,
  };
  render(home);
}
const own = (o = 1) =>
    C.map((c, i) => (c.o === o ? i : -1)).filter((i) => i >= 0),
  net = (i) => {
    let a = [i];
    for (let j of a)
      for (let k of adj(j)) if (!a.includes(k) && C[k].o === C[i].o) a.push(k);
    return a;
  },
  sum = (a, f) => a.reduce((r, j) => r + f(C[j]), 0),
  food = (i) => sum(net(i), (c) => c.f),
  rate = (c) => 55 * c.l[0] - Math.ceil(c.t / 6),
  cap = (c) => 1000 * c.l[5],
  log = (t) => {
    s.logs.unshift(s.h + "시 · " + t);
    s.logs.length = 25;
  },
  lev = () => Math.min(10, 1 + Math.floor(s.exp / 3), 2 + Math.floor(s.h / 5));
function distribute(a, v) {
  let left = Math.min(sum(a, cap), Math.max(0, v)),
    total = sum(a, cap);
  for (let j of a) {
    let c = C[j];
    c.f = Math.floor((left * cap(c)) / total);
    total -= cap(c);
    left -= c.f;
  }
}
function spend(i, v) {
  if (food(i) < v) return false;
  distribute(net(i), food(i) - v);
  return true;
}
function source(i) {
  return adj(i)
    .filter((j) => C[j].o === 1)
    .sort((a, b) => C[b].t - C[a].t)[0];
}
function dialog(t) {
  modal.innerHTML = t + "<hr>" + btn("닫기", "modal.close()");
  modal.showModal();
}
function help() {
  dialog(
    "<h2>천하쟁패 · 군주 수첩</h2>" +
      "<p>48턴 안에 16개 성을 통일하거나 종료 시 가장 많은 성을 보유하세요. 동률이면 총 병력으로 비교합니다." +
      "</p>전투 중에는 확대 후 밀어서 전장을 살펴보세요. 각 기술은 전투당 한 번 쓸 수 있습니다. " +
      "근접 공격 시 반격을 받습니다." +
      "</p>" +
      "<p>아군 성에서 건설과 징병을 한 뒤 인접 성을 선택하세요. 출진하면 한 시간이 흐릅니다. " +
      "직접 전투 중에는 시간이 멈춥니다." +
      "<p>연결된 성끼리 식량을 공유합니다. " +
      "식량난과 무리한 출진은 민심을 떨어뜨립니다. " +
      "민심 0이면 반란으로 성을 잃습니다." +
      "</p>장수단 레벨은 전투 승리 3회마다 오릅니다. " +
      "전장 상한은 5시간마다 한 단계씩 열립니다. " +
      "이 기기에 자동 저장합니다.<hr>" +
      btn("새 시즌 준비", "resetAsk()"),
  );
}
function resetAsk() {
  modal.innerHTML =
    "진행 중인 시즌을 종료할까요? 장수단 경험치는 유지됩니다.<hr>" +
    btn("새 시즌 시작", "modal.close();fresh()", "gold") +
    btn("취소", "modal.close()");
}
function record() {
  dialog(
    "<h2>전황 기록</h2>" +
      lords
        .slice(1)
        .map((n, k) => n + " " + own(k + 1).length + "성")
        .join(" · ") +
      "<hr>" +
      s.logs.join("<br>"),
  );
}
// 성과 도로 표시, 내정 명령
function castle(i) {
  let [x, y] = pos[i],
    c = C[i],
    a = colors[c.o];
  return (
    '<button class="city ' +
    (idx === i ? "active" : "") +
    '" style="left:' +
    x +
    "%;top:" +
    y +
    '%" onclick="render(' +
    i +
    ')"><svg viewBox="0 0 72 56"><ellipse cx="35" cy="48" rx="33" ry="7" fill="#0007"/><g stroke="#392319" stroke-width="1.7"><path fill="' +
    a +
    '" d="M34 22V1L60 6 34 13"/>' +
    '<path fill="#813f23" d="M18 22h34v22H18z"/>' +
    '<path fill="#233238" stroke="#f4c778" d="M8 25Q24 24 34 13Q47 24 62 25L54 29H16Z"/>' +
    '<path fill="#dbc397" d="M5 32h62V48H5Z"/>' +
    '<path fill="' +
    a +
    '" d="M1 30L16 22 29 30 25 34H5ZM42 30L56 22 71 30 67 34H46ZM12 37L35 25 59 37 53 40H18Z"/>' +
    '<path fill="#33251a" d="M28 50V44Q35 35 42 44V50"/></g></svg><span style="border-bottom:3px solid ' +
    a +
    '">' +
    names[i] +
    (c.o === 1 && c.m < 35 ? " !" : "") +
    "</span></button>"
  );
}
function world() {
  let lines = roads
    .map(([i, j]) => {
      let active = C[i].o === 1 && C[j].o === 1;
      return (
        '<line x1="' +
        pos[i][0] +
        '%" y1="' +
        pos[i][1] +
        '%" x2="' +
        pos[j][0] +
        '%" y2="' +
        pos[j][1] +
        '%" stroke="' +
        (active ? "#72fcff" : "#ffe1a7") +
        '" stroke-width="' +
        (active ? 4 : 2) +
        '" stroke-dasharray="' +
        (active ? "none" : "6 3") +
        '"/>'
      );
    })
    .join("");
  return (
    '<div id="map"><svg width="100%" height="100%" style="filter:drop-shadow(0 1px 2px #241507)">' +
    lines +
    "</svg>" +
    names.map((_, i) => castle(i)).join("") +
    '<div class="legend">' +
    lords
      .map((n, k) => '<span style="color:' + colors[k] + '">◆ ' + n + "</span>")
      .join("　") +
    "</div></div>"
  );
}
const buildings = ["농장", "시장", "병영", "성벽", "관청", "창고"],
  desc = [
    "식량 +55/h",
    "금 +45/h",
    "징병 +60",
    "방어 +40",
    "민심 회복 +2",
    "비축 +1000",
  ];
function panel() {
  let c = C[idx],
    a = net(idx),
    j = source(idx),
    mine = own(),
    out = !mine.length,
    local = c.o === 1,
    can = out || j != null,
    near = can || local;
  let h =
    "<div class=row><h2>" +
    names[idx] +
    '</h2><b style="color:' +
    colors[c.o] +
    '">' +
    lords[c.o] +
    "</b><small class=end>" +
    (near ? "병력 " + c.t : "정찰 범위 밖") +
    "</small></div>";
  if (local) {
    let r = sum(a, rate);
    h +=
      '<article>민심 <b class="' +
      (c.m < 35 ? "warn" : "") +
      '">' +
      c.m +
      "</b>　성벽 Lv." +
      c.l[3] +
      "　비축 " +
      c.f +
      "<br>" +
      (a.length === 1 ? "자체 수급" : a.length + "성 연결") +
      " · 식량 " +
      food(idx) +
      " (" +
      (r >= 0 ? "+" : "") +
      r +
      "/h)" +
      (r < 0 ? " · " + Math.ceil(food(idx) / -r) + "시간 후 고갈" : "") +
      "</article><div class=row>" +
      btn("징병 +" + c.l[2] * 60, "build(6)") +
      btn("구휼 +25", "build(7)") +
      "</div><small>징병 80금 · 식량 60 / 구휼 식량 100</small><hr><div class=grid>" +
      buildings
        .map((n, k) =>
          btn(
            n +
              " " +
              c.l[k] +
              "<br><small>" +
              (c.l[k] >= 4 ? "최대" : c.l[k] * 100 + "금") +
              "</small>",
            "build(" + k + ")",
            "",
            c.l[k] >= 4,
          ),
        )
        .join("") +
      "</div>" +
      btn("건물 효과", "effects()");
  } else {
    h +=
      "<article>" +
      (out
        ? "유랑군 " + s.band + "명 · 새 거점을 점령하세요"
        : can
          ? names[j] +
            "에서 " +
            Math.floor(C[j].t * 0.75) +
            "명 출진<br>식량 80 소모 · 1시간 경과"
          : "아군 영토와 연결된 성부터 점령하세요.") +
      "</article>";
    if (can && (!s.a || c.o !== s.a))
      h +=
        "<div class=row>" +
        btn("직접 지휘", "attack(true)", "gold") +
        btn("자동 전투", "attack(false)") +
        "</div>";
    if (c.o > 1)
      h +=
        "<p>" +
        btn(
          s.a === c.o ? "동맹 해체" : "동맹 제안",
          "ally(" + c.o + ")",
          "",
          s.a && s.a !== c.o,
        ) +
        "</p>";
  }
  return h;
}
function effects() {
  dialog(
    "<h2>내정 효과</h2>" +
      buildings.map((n, i) => n + " · 단계당 " + desc[i]).join("<br>") +
      "<p>징병 때마다 민심이 8 떨어집니다. 출진 시 출발 도시의 민심이 14 떨어집니다.</p>",
  );
}
function ally(o) {
  if (s.a && s.a !== o) return;
  s.a = s.a ? 0 : o;
  log(lords[o] + (s.a ? " 동맹 체결" : " 동맹 해체"));
  render();
}
function build(k) {
  let c = C[idx],
    cost = k === 6 ? 80 : k === 7 ? 0 : c.l[k] * 100;
  if (s.g < cost || !spend(idx, k === 6 ? 60 : k === 7 ? 100 : 0))
    return dialog("금화나 식량이 부족합니다.");
  s.g -= cost;
  if (k === 6) {
    c.t += 60 * c.l[2];
    c.m = Math.max(0, c.m - 8);
  } else if (k === 7) c.m = Math.min(100, c.m + 25);
  else c.l[k]++;
  render();
}
// 한 시간마다 생산, 반란, AI 행동, 돌발 사건을 순서대로 처리한다.
function turn() {
  s.h++;
  let seen = [];
  for (let i of own())
    if (!seen.includes(i)) {
      let a = net(i),
        v = food(i) + sum(a, rate);
      seen.push(...a);
      distribute(a, v);
      for (let j of a) {
        let c = C[j];
        s.g += 45 * c.l[1];
        c.m = Math.min(100, c.m + 2 * c.l[4] - (v < 0 ? 22 : 0));
        if (c.m <= 2 * c.l[4]) {
          c.o = 0;
          c.t = 120;
          c.m = 55;
          log(names[j] + " 반란 발생!");
        }
      }
    }
  if (!own().length) {
    s.band += 50;
    if (!s.logs[0].includes("유랑군"))
      log("유랑군 · 원하는 성을 눌러 재기하세요.");
  }
  for (let o of [2, 3, 4]) {
    let cities = own(o);
    if (!cities.length) continue;
    cities.forEach((i) => (C[i].t += 12));
    if (s.h % 3 !== o - 2) continue;
    let pairs = cities
      .flatMap((i) =>
        adj(i)
          .filter((j) => C[j].o !== o && !(C[j].o === 1 && s.a === o))
          .map((j) => [i, j]),
      )
      .sort(([a, b], [c, d]) => C[c].t - C[d].t - C[a].t + C[b].t);
    if (!pairs.length) continue;
    let [i, j] = pairs[0],
      n = Math.floor(C[i].t * 0.68),
      c = C[j];
    if (n > c.t + 40 * c.l[3]) {
      C[i].t -= n;
      c.t = Math.max(60, n - c.t);
      c.o = o;
      c.m = 60;
      log(lords[o] + "의 " + names[j] + " 점령");
    }
  }
  if (s.h === s.raid) {
    s.boss = true;
    log("장각 출현! 동맹과 토벌하세요.");
  }
  if (s.h === 16 || s.h === 32) {
    let i = pick(own(rank()[0]));
    if (i != null) {
      C[i].t = Math.ceil(C[i].t * 0.55);
      log("오환 침공 · " + names[i] + " 병력 감소");
    }
  }
}
function rank() {
  return [1, 2, 3, 4].sort(
    (a, b) =>
      own(b).length - own(a).length ||
      sum(own(b), (c) => c.t) - sum(own(a), (c) => c.t),
  );
}
function pass() {
  turn();
  render();
}
function attack(manual, boss = false) {
  let j = source(idx),
    n = s.band;
  if (!boss && own().length) {
    if (j == null || C[j].t < 60 || !spend(j, 80))
      return dialog("출발 성에 병력 60과 연결 식량 80이 필요합니다.");
    n = Math.floor(C[j].t * 0.75);
    C[j].t -= n;
    C[j].m = Math.max(0, C[j].m - 14);
  }
  if (manual) return battle(n, boss);
  let c = C[idx],
    d = c.t + c.l[3] * 40;
  resolve(n + lev() * 5 > d, n, false);
}
function resolve(win, n, boss) {
  B = null;
  zoom = false;
  if (win) {
    s.exp++;
    localStorage.heroXP = s.exp;
    if (boss) {
      s.boss = false;
      s.g += 800;
      s.exp += 2;
      localStorage.heroXP = s.exp;
    } else {
      let c = C[idx];
      c.o = 1;
      c.m = 55;
      c.t = Math.max(50, Math.floor(n * 0.7));
      s.band = 220;
    }
  } else if (!own().length) s.band = 160;
  log((boss ? "장각 토벌" : names[idx] + " 공성") + (win ? " 성공" : " 실패"));
  if (own().length < 16) turn();
  render();
  dialog(
    "<h2>" +
      (win ? "승리" : "퇴각") +
      "</h2>" +
      (win
        ? boss
          ? "장각 토벌 · 800금과 경험치 3 획득"
          : names[idx] + " 확보 · 경험치 1 획득"
        : "부대를 재정비하세요. 장수는 유지됩니다."),
  );
}
// 전술 지도는 12×12칸이며 왼쪽 위부터 행 단위로 번호를 붙인다.
const cells = Array.from({ length: 144 }, (_, i) => i),
  dist = (a, b) =>
    Math.abs((a % 12) - (b % 12)) + Math.abs(((a / 12) | 0) - ((b / 12) | 0)),
  around = (i) =>
    [i - 12, i + 12, i + 1, i - 1].filter(
      (j) => j >= 0 && j < 144 && dist(i, j) === 1,
    ),
  heroes = ["관우", "장비", "제갈량", "화타"],
  skills = ["청룡승천", "장판교 포효", "화계", "회생"],
  gate = 54,
  hall = 30;
function battle(n, boss) {
  B = {
    n,
    boss,
    r: 1,
    u: 0,
    gate: boss ? 0 : 45 + C[idx].l[3] * 15,
    seen: [],
    msg: "푸른 칸을 눌러 이동하세요.",
    units: [125, 126, 136, 139, ...(boss ? [66, 53, 55] : [89, 79, 42])].map(
      (p, k) => ({
        p,
        k,
        h:
          k < 4
            ? Math.min(140, 65 + Math.floor(n / 6) + lev() * 2) +
              (boss && s.a ? 45 : 0)
            : boss
              ? k === 4
                ? 220
                : 60
              : Math.min(140, 30 + Math.floor(C[idx].t / 6)),
      }),
    ),
  };
  render();
}
const live = () => B.units.filter((u) => u.h > 0),
  friends = () => live().filter((u) => u.k < 4),
  enemy = () => live().filter((u) => u.k >= 4),
  wall = (i) =>
    !B.boss && Math.floor(i / 12) === 4 && (i !== gate || B.gate > 0),
  forest = (i) => [63, 64, 80, 81, 98, 38].includes(i),
  visible = (i) =>
    friends().some(
      (u) =>
        dist(u.p, i) <= (forest(i) ? 2 : 4) && (B.boss || !B.gate || i >= 48),
    ),
  unit = (i) => live().find((u) => u.p === i);
function moves(u) {
  let a = [u.p],
    q = [u.p];
  for (let step = 0; step < 3; step++) {
    let next = [];
    for (let i of q)
      if (i === u.p || !enemy().some((e) => dist(e.p, i) === 1))
        for (let j of around(i))
          if (!a.includes(j) && !wall(j) && !unit(j)) {
            a.push(j);
            next.push(j);
          }
    q = next;
  }
  return a.slice(1);
}
const range = (u) => (u.k >= 2 ? 3 : 1);
function board() {
  let a = B.units[B.u],
    m = a.done || a.moved ? [] : moves(a);
  return (
    '<div id=board style="' +
    (zoom ? "min-width:1100px;min-height:680px" : "") +
    '">' +
    '<svg viewBox="0 0 840 514">' +
    "<defs>" +
    '<clipPath id="land">' +
    '<path d="M420 15L828 255L420 495L12 255Z"/></clipPath></defs>' +
    '<image href="map.webp" width="840" height="514" clip-path="url(#land)" preserveAspectRatio="xMidYMid slice"/>' +
    cells
      .map((i) => {
        let x = i % 12,
          y = (i / 12) | 0,
          v = visible(i),
          u = v && unit(i),
          g = gate === i && B.gate,
          goal = !B.boss && i === hall;
        if (v && !B.seen.includes(i)) B.seen.push(i);
        let col = !v
          ? B.seen.includes(i)
            ? "#304446"
            : "#152831"
          : wall(i)
            ? g
              ? "#935126"
              : "#515a61"
            : goal
              ? "#e6a436"
              : m.includes(i)
                ? "#259b91"
                : forest(i)
                  ? "#294f42"
                  : (x + y) % 2
                    ? "#857e52"
                    : "#7b784e";
        let txt = u
          ? u.k < 4
            ? heroes[u.k]
            : B.boss && u.k === 4
              ? "장각"
              : "수비"
          : g && v
            ? "성문"
            : v && wall(i)
              ? "▥"
              : goal
                ? "관청"
                : v && forest(i)
                  ? "♠"
                  : "";
        return (
          '<g data-i="' +
          i +
          '" transform="translate(' +
          (420 + (x - y) * 34) +
          " " +
          (35 + (x + y) * 20) +
          ')" onclick="tap(' +
          i +
          ')"><polygon points="-34,0 0,-20 34,0 0,20" stroke="' +
          (m.includes(i) ? "#9effda" : "#18262280") +
          '" fill-opacity="' +
          (v ? 0.78 : 0.97) +
          '" fill="' +
          col +
          '"/>' +
          (u
            ? '<circle cy="-3" r="19" fill="' +
              (u.k >= 4 ? "#91352b" : u.done ? "#3f4a51" : "#164975") +
              '" stroke="' +
              (u === a ? "#fff188" : "#e7be82") +
              '" stroke-width="' +
              (u === a ? 4 : 1.6) +
              '"/>'
            : "") +
          '<text text-anchor="middle" fill="white" stroke="#14191e" stroke-width="3" paint-order="stroke" font-weight="bold" font-size="14" y="' +
          (u || g ? -3 : 5) +
          '">' +
          txt +
          "</text>" +
          ((u || g) && v
            ? '<text text-anchor="middle" y="11" fill="white" font-size="13">' +
              (u ? u.h : g) +
              "</text>"
            : "") +
          "</g>"
        );
      })
      .join("") +
    "</svg></div>"
  );
}
// 부대 선택, 이동, 공격과 기술 처리
function tap(i) {
  let a = B.units[B.u],
    t = unit(i);
  if (t && t.k < 4) {
    B.u = t.k;
    B.msg = t.done
      ? "이번 턴 행동 완료"
      : "이동하거나 사거리 안의 적을 누르세요.";
  } else if (a.done) B.msg = "다른 장수를 선택하거나 턴을 종료하세요.";
  else if (!a.moved && moves(a).includes(i)) {
    a.p = i;
    a.moved = true;
    B.msg =
      i === hall ? "턴 종료로 점령하세요." : "적이나 성문을 눌러 공격하세요.";
  } else if (
    visible(i) &&
    dist(i, a.p) <= range(a) &&
    (t || (i === gate && B.gate))
  ) {
    let dmg = 28 + lev() * 2;
    if (t) {
      t.h -= dmg;
      if (t.h > 0 && dist(i, a.p) === 1) a.h -= 9;
    } else B.gate = Math.max(0, B.gate - dmg);
    return done(a, "공격 완료 · 피해 " + dmg);
  } else B.msg = "이동 또는 공격 범위를 벗어났습니다.";
  render();
}
function skill() {
  let a = B.units[B.u],
    k = a.k,
    targets = enemy()
      .filter((e) => visible(e.p) && dist(a.p, e.p) <= [5, 2, 4, 0][k])
      .sort((x, y) => dist(x.p, a.p) - dist(y.p, a.p));
  if (k === 3) {
    let dead = B.units.find((u) => u.k < 4 && u.h <= 0 && !unit(u.p));
    if (dead) dead.h = 50;
    else friends().forEach((u) => (u.h = Math.min(150, u.h + 35)));
  } else if (!targets.length) {
    B.msg = "범위 내에 보이는 적이 없습니다.";
    return render();
  } else if (k === 0) {
    let t = targets[0];
    targets
      .filter((e) => e.p % 12 === t.p % 12 || e === t)
      .forEach((e) => (e.h -= 85));
  } else
    targets.forEach((e) => {
      e.h -= k === 1 ? 35 : 52;
      if (k === 1) e.stun = true;
    });
  a.used = true;
  done(a, skills[k] + " 발동");
  if (!k) {
    let el = document.createElement("div");
    el.id = "fx";
    document.body.append(el);
    setTimeout(() => el.remove(), 1250);
  }
}
function done(a, msg) {
  a.done = true;
  B.msg = msg;
  if (B.boss && !enemy().length) return resolve(true, B.n, true);
  if (!friends().length) return resolve(false, B.n, B.boss);
  B.u = (friends().find((u) => !u.done) || friends()[0]).k;
  render();
}
function endRound() {
  if (!B.boss && !B.gate && friends().some((u) => u.p === hall))
    return resolve(true, B.n, false);
  for (let e of enemy()) {
    if (e.stun) {
      e.stun = false;
      continue;
    }
    let t = friends().sort((x, y) => dist(e.p, x.p) - dist(e.p, y.p))[0];
    if (!t) break;
    for (let j = 0; j < 2 && dist(e.p, t.p) > 1; j++) {
      let p = around(e.p)
        .filter((i) => !wall(i) && !unit(i) && dist(i, t.p) < dist(e.p, t.p))
        .sort((a, b) => Math.abs((a % 12) - 6) - Math.abs((b % 12) - 6))[0];
      if (p == null) break;
      e.p = p;
    }
    if (dist(e.p, t.p) === 1) t.h -= B.boss ? 28 : 18;
  }
  if (!friends().length || ++B.r > 12) return resolve(false, B.n, B.boss);
  friends().forEach((u) => (u.done = u.moved = false));
  B.u = friends()[0].k;
  B.msg = "새 턴 · 장수를 선택하세요.";
  render();
}
function tactics() {
  let a = B.units[B.u];
  return (
    "<h2>" +
    (B.boss ? "장각 토벌" : names[idx] + " 공성전") +
    " · " +
    B.r +
    "/12</h2><small>" +
    (B.boss
      ? "모든 적을 쓰러뜨리세요."
      : B.gate
        ? "성문을 열고 관청까지 이동하세요."
        : "관청 위에서 턴을 종료하세요.") +
    "</small><article>" +
    B.msg +
    "</article><div class=grid>" +
    friends()
      .map((u) =>
        btn(
          heroes[u.k] + (u.done ? " ✓" : " " + u.h),
          "tap(" + u.p + ")",
          a === u ? "gold" : "",
        ),
      )
      .join("") +
    "</div><p>일반 공격 " +
    range(a) +
    "칸 · 이동 3칸<br><small>" +
    [
      "가까운 적과 같은 세로줄에 피해",
      "2칸 이내 기절",
      "4칸 이내 광역 피해",
      "아군 부활 또는 전체 회복",
    ][a.k] +
    "</small></p><div class=row>" +
    btn(skills[a.k], "skill()", "", a.used || a.done) +
    btn("턴 종료", "endRound()", "gold") +
    btn(zoom ? "축소" : "확대", "zoom=!zoom;render()") +
    btn("퇴각", "resolve(false,B.n,B.boss)") +
    "</div>"
  );
}
// 화면을 그리기 전에 현재 시즌과 진행 중인 전투를 함께 저장한다.
function render(i = idx) {
  idx = i;
  s.idx = i;
  s.b = B || null;
  s.c = C;
  localStorage.cheon48 = JSON.stringify(s);
  let over = s.h >= 48 || own(rank()[0]).length === 16,
    head =
      "<header><strong>천하쟁패</strong><b>◷ " +
      (48 - s.h) +
      "시간</b> <span>금 " +
      s.g +
      "</span> <span>성 " +
      own().length +
      "/16</span><span class=end></span>" +
      btn("기록", "record()") +
      btn("도움말", "help()") +
      "</header>";
  let side = over
    ? "<h2>시즌 종료</h2>" +
      rank()
        .map(
          (o, k) =>
            "<p>" +
            (k + 1) +
            "위　" +
            lords[o] +
            " · " +
            own(o).length +
            "성 · " +
            sum(own(o), (c) => c.t) +
            "명</p>",
        )
        .join("") +
      btn("다음 시즌", "fresh()", "gold")
    : B
      ? tactics()
      : "<div class=row>" +
        btn("1시간 진행 ›", "pass()", "gold") +
        btn("내 성", "render(own()[0]??idx)") +
        "</div><p><small>" +
        s.logs[0] +
        "</small></p>" +
        (s.boss
          ? btn("장각 토벌 " + (s.a ? "· 동맹 지원" : ""), "attack(true,true)")
          : "") +
        "<hr>" +
        panel() +
        "<hr><small>장수단 Lv." +
        (1 + Math.floor(s.exp / 3)) +
        " · 전장 적용 Lv." +
        lev() +
        "<br>동맹 " +
        (lords[s.a] || "없음").replace("중립", "없음") +
        " · 자동 저장</small>";
  let old = document.querySelector("main"),
    x = old?.scrollLeft,
    y = old?.scrollTop,
    w = old?.scrollWidth;
  app.innerHTML =
    head +
    "<main>" +
    (B ? board() : world()) +
    "</main><aside>" +
    side +
    "</aside>";
  if (B) {
    let main = document.querySelector("main");
    main.scrollLeft =
      w === main.scrollWidth ? x : (main.scrollWidth - main.clientWidth) * 0.4;
    main.scrollTop =
      w === main.scrollWidth
        ? y
        : Math.max(0, (main.scrollHeight - main.clientHeight) * 0.7);
  }
}
if (localStorage.cheon48) {
  s = JSON.parse(localStorage.cheon48);
  C = s.c;
  B = s.b;
  render(s.idx);
} else fresh();
