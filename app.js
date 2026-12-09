"use strict";
/* ===== Maʼlumotlar bazasi 1: sonli (KNN, K-means) ===== */
const NUM = [
["S01",4,60,"Qoniqarli"],["S02",6,70,"Qoniqarli"],["S03",3,55,"Qoniqarli"],["S04",8,65,"Qoniqarli"],["S05",5,75,"Qoniqarli"],["S06",7,60,"Qoniqarli"],["S07",2,50,"Qoniqarli"],["S08",9,72,"Qoniqarli"],["S09",14,90,"Yaxshi"],["S10",18,95,"Yaxshi"],["S11",12,85,"Yaxshi"],["S12",20,98,"Yaxshi"],["S13",16,92,"Yaxshi"],["S14",10,88,"Yaxshi"],["S15",15,80,"Yaxshi"],["S16",22,96,"Yaxshi"],["S17",11,78,"Yaxshi"],["S18",17,100,"Yaxshi"],["S19",13,70,"Qoniqarli"],["S20",19,85,"Yaxshi"]
].map(r => ({id:r[0], x:[r[1], r[2]], c:r[3]}));

/* ===== Maʼlumotlar bazasi 2: soʻzli (Decision Tree) ===== */
const FEAT = ["Oʻqish vaqti", "Davomat"];
const VALS = [["Kam","Koʻp"],["Kam","Koʻp"]];
const WORD = [
["Kam","Kam","Qoniqarli"],["Kam","Koʻp","Qoniqarli"],["Koʻp","Kam","Yaxshi"],["Kam","Kam","Qoniqarli"],["Kam","Koʻp","Qoniqarli"],["Koʻp","Koʻp","Yaxshi"],["Kam","Kam","Qoniqarli"],["Kam","Koʻp","Qoniqarli"],["Koʻp","Koʻp","Yaxshi"],["Kam","Kam","Qoniqarli"],["Kam","Koʻp","Yaxshi"],["Koʻp","Koʻp","Yaxshi"],["Kam","Kam","Qoniqarli"],["Koʻp","Kam","Qoniqarli"],["Koʻp","Koʻp","Yaxshi"],["Kam","Kam","Qoniqarli"],["Koʻp","Kam","Yaxshi"],["Koʻp","Koʻp","Yaxshi"],["Kam","Koʻp","Qoniqarli"],["Koʻp","Kam","Yaxshi"]
].map((r,i) => ({id:"W"+String(i+1).padStart(2,"0"), w:[r[0],r[1]], c:r[2]}));

const $ = id => document.getElementById(id);
const f = (x,d=3) => (+x).toFixed(d);
const COL = ["#2a6fdb","#d9822b","#2e9e6b"];
const SUB = ["₁","₂","₃"];

/* ===== Normalizatsiya ===== */
const mn = [0,1].map(j => Math.min(...NUM.map(r => r.x[j])));
const mx = [0,1].map(j => Math.max(...NUM.map(r => r.x[j])));
const norm = x => x.map((v,j) => mx[j] === mn[j] ? 0 : (v - mn[j]) / (mx[j] - mn[j]));
const denorm = z => z.map((v,j) => mn[j] + v * (mx[j] - mn[j]));
NUM.forEach(r => r.z = norm(r.x));
const dist = (a,b) => Math.sqrt(a.reduce((s,v,j) => s + (v - b[j]) ** 2, 0));

/* ===== KNN ===== */
function knn(zNew, k = 3) {
  const list = NUM.map(r => ({r, d: dist(zNew, r.z)})).sort((a,b) => a.d - b.d);
  const top = list.slice(0,k), votes = {Qoniqarli:0, Yaxshi:0};
  top.forEach(t => votes[t.r.c]++);
  return {list, top, votes, label: votes.Yaxshi > votes.Qoniqarli ? "Yaxshi" : "Qoniqarli"};
}

/* ===== Decision Tree (soʻzli shartlar) ===== */
const cnt = rows => { const c = {Qoniqarli:0, Yaxshi:0}; rows.forEach(r => c[r.c]++); return c; };
const gini = rows => { const n = rows.length; if (!n) return 0; const c = cnt(rows);
  return 1 - ((c.Qoniqarli/n) ** 2 + (c.Yaxshi/n) ** 2); };
const maj = rows => { const c = cnt(rows); return c.Yaxshi > c.Qoniqarli ? "Yaxshi" : "Qoniqarli"; };
const cond = (j,v) => `${FEAT[j]} = ${v}`;
const log = [];
function build(rows, d, name) {
  const node = {name, d, n: rows.length, c: cnt(rows), g: gini(rows)};
  log.push(node);
  if (node.g === 0 || d >= 2) { node.leaf = maj(rows); return node; }
  const cands = [];
  FEAT.forEach((_,j) => VALS[j].forEach(v => {
    const L = rows.filter(r => r.w[j] === v), R = rows.filter(r => r.w[j] !== v);
    if (!L.length || !R.length) return;
    const gL = gini(L), gR = gini(R);
    cands.push({j, v, L, R, gL, gR, G: (L.length * gL + R.length * gR) / rows.length});
  }));
  node.cands = cands;
  if (!cands.length) { node.leaf = maj(rows); return node; }
  node.best = cands.reduce((a,b) => b.G < a.G - 1e-12 ? b : a);
  node.yes = build(node.best.L, d + 1, name + "-Ha");
  node.no = build(node.best.R, d + 1, name + "-Yoʻq");
  return node;
}
const TREE = build(WORD, 0, "Ildiz");
function walk(w) {
  const path = []; let n = TREE;
  while (!n.leaf) { const b = n.best, yes = w[b.j] === b.v;
    path.push(`${cond(b.j,b.v)}? → ${yes ? "Ha" : "Yoʻq"}`); n = yes ? n.yes : n.no; }
  return {path, label: n.leaf, node: n};
}
const cc = c => `Qoniqarli: ${c.Qoniqarli}, Yaxshi: ${c.Yaxshi}`;
function treeHTML(n) {
  if (n.leaf) return `<span class="leaf">Sinf: ${n.leaf}</span> <small>(${n.name}, ${cc(n.c)})</small>`;
  const b = n.best;
  return `<b>${cond(b.j,b.v)}?</b> <small>(${n.name}, n=${n.n}, G=${f(n.g)}, vaznli Gini=${f(b.G)})</small>
  <ul><li>Ha → ${treeHTML(n.yes)}</li><li>Yoʻq → ${treeHTML(n.no)}</li></ul>`;
}
function candHTML(n) {
  const rows = n.cands.map(c => `<tr class="${c === n.best ? "hl" : ""}"><td>${cond(c.j,c.v)}</td>
   <td>${c.L.length} (${cc(cnt(c.L))})</td><td>${f(c.gL)}</td><td>${c.R.length} (${cc(cnt(c.R))})</td><td>${f(c.gR)}</td><td>${f(c.G)}</td></tr>`).join("");
  return `<details><summary>${n.name}: n=${n.n}, ${cc(n.c)}, G=${f(n.g)} — nomzod shartlar</summary>
  <div class="scroll"><table><tr><th>Shart</th><th>Chap (Ha)</th><th>G chap</th><th>Oʻng (Yoʻq)</th><th>G oʻng</th><th>Vaznli Gini</th></tr>${rows}</table></div></details>`;
}

/* ===== K-means ===== */
const INIT = [2, 10, 15];   // C01, C09, C14 — uchta turli talaba
let km;
function kmReset() { km = {centers: INIT.map(i => NUM[i].z.slice()), assign: null, it: 0, done: false, hist: []}; }
function kmStep() {
  if (km.done || km.it >= 100) return;
  const old = km.centers.map(c => c.slice());
  const a = NUM.map(r => { let b = 0, bd = Infinity;
    old.forEach((c,i) => { const d = dist(r.z, c); if (d < bd) { bd = d; b = i; } }); return b; });
  const same = km.assign && a.every((v,i) => v === km.assign[i]);
  const info = old.map((c,r) => { const m = NUM.filter((_,i) => a[i] === r);
    return {m, sum: [0,1].map(j => m.reduce((s,p) => s + p.z[j], 0)),
            mu: m.length ? [0,1].map(j => m.reduce((s,p) => s + p.z[j], 0) / m.length) : c}; });
  const centers = info.map(o => o.mu);
  const J = NUM.reduce((s,r,i) => s + dist(r.z, centers[a[i]]) ** 2, 0);
  km.it++; km.assign = a; km.centers = centers; km.done = !!same || km.it >= 100;
  km.hist.push({it: km.it, a, old, info, centers, J, same: !!same});
}
function kmHTML() {
  let h = `<p class="note">Boshlangʻich markazlar: ${INIT.map((i,r) => `C${SUB[r]} = ${NUM[i].id} (${NUM[i].z.map(v => f(v)).join("; ")})`).join(", ")}</p>`;
  if (!km.hist.length) return h + `<p class="empty">“Keyingi qadam” tugmasini bosing.</p>`;
  h += km.hist.map(s => `<details ${s.it === km.it ? "open" : ""}><summary>Iteratsiya ${s.it}${s.same ? " — biriktirishlar oʻzgarmadi, tugadi" : ""} — J = ${f(s.J,4)}</summary>
   <div class="scroll"><table><tr><th>Klaster</th><th>Tarkibi</th><th>Yangi markaz (z₁; z₂)</th><th>Asl birlikda</th></tr>
   ${s.info.map((o,r) => `<tr><td><b style="color:${COL[r]}">C${SUB[r]}</b> (${o.m.length})</td><td>${o.m.map(p => p.id).join(", ") || "—"}</td>
   <td>${s.centers[r].map(v => f(v)).join("; ")}</td><td>${denorm(s.centers[r]).map(v => f(v,1)).join("; ")}</td></tr>`).join("")}</table></div></details>`).join("");
  return h;
}

/* ===== Jadvallar ===== */
function tables() {
  $("tNum").innerHTML = `<tr><th>ID</th><th>Haftalik mustaqil oʻqish (soat)</th><th>Darslarga davomat (%)</th><th>z₁</th><th>z₂</th><th>Sinf</th></tr>` +
    NUM.map(r => `<tr><td>${r.id}</td><td>${r.x[0]}</td><td>${r.x[1]}</td><td>${f(r.z[0])}</td><td>${f(r.z[1])}</td><td>${r.c}</td></tr>`).join("");
  $("tWord").innerHTML = `<tr><th>ID</th><th>${FEAT[0]}</th><th>${FEAT[1]}</th><th>Sinf</th></tr>` +
    WORD.map(r => `<tr><td>${r.id}</td><td>${r.w[0]}</td><td>${r.w[1]}</td><td>${r.c}</td></tr>`).join("");
  $("normNote").textContent = `Normalizatsiya chegaralari: haftalik mustaqil oʻqish ${mn[0]}…${mx[0]}, darslarga davomat ${mn[1]}…${mx[1]}. Sinf yorliqlari normalizatsiya va masofaga qoʻshilmagan.`;
  $("wS").innerHTML = VALS[0].map(v => `<option ${v === "Koʻp" ? "selected" : ""}>${v}</option>`).join("");
  $("wN").innerHTML = VALS[1].map(v => `<option ${v === "Kam" ? "selected" : ""}>${v}</option>`).join("");
  $("treeOut").innerHTML = `<p class="note">Ildiz uchun umumiy Gini va barcha nomzod shartlar (soʻzli qiymatlar boʻyicha “belgi = qiymat”) hisoblanadi; har bir tugunda eng kichik vaznli Gini tanlanadi.</p>
   <div class="tree">${treeHTML(TREE)}</div>` + log.filter(n => n.cands).map(candHTML).join("") + `<div id="treeRes"></div>`;
}

/* ===== Baholash ===== */
let cur = null;
function evaluate() {
  const x = [parseFloat($("inS").value), parseFloat($("inN").value)];
  if (x.some(isNaN) || x.some(v => v < 0)) { alert("Sonli qiymatlarni toʻgʻri kiriting."); return; }
  const z = norm(x), K = knn(z), w = [$("wS").value, $("wN").value], T = walk(w);
  cur = {x, z, K, w, T};
  $("knnOut").innerHTML = `<p>Yangi talaba: haftalik mustaqil oʻqish = <b>${x[0]}</b>, darslarga davomat = <b>${x[1]}</b> → normalizatsiyadan keyin z = (${f(z[0])}; ${f(z[1])}).</p>
   <div class="scroll" style="max-height:340px"><table><tr><th>#</th><th>ID</th><th>Haftalik mustaqil oʻqish</th><th>Darslarga davomat</th><th>Sinf</th><th>Masofa</th></tr>
   ${K.list.map((t,i) => `<tr class="${i < 3 ? "hl" : ""}"><td>${i+1}</td><td>${t.r.id}</td><td>${t.r.x[0]}</td><td>${t.r.x[1]}</td><td>${t.r.c}</td><td>${f(t.d,4)}</td></tr>`).join("")}</table></div>
   <div class="res">Ovozlar: Qoniqarli = ${K.votes.Qoniqarli}, Yaxshi = ${K.votes.Yaxshi}. <b>Natija: <b class="c">${K.label}</b></b></div>`;
  $("treeRes").innerHTML = `<div class="res">Yangi talaba: ${FEAT[0]} = <b>${w[0]}</b>, ${FEAT[1]} = <b>${w[1]}</b>.<br>
   Yoʻl: ${T.path.join(" ⟶ ") || "(ildiz bargi)"}<br><b>Natija: <b class="c">${T.label}</b></b></div>`;
  draw(); manual();
}

/* ===== Qoʻlda tekshirish ===== */
function manual() {
  if (!cur) return;
  const {x, z, K, T} = cur; let h = "";
  h += `<h3>1) KNN — yangi talaba uchun masofalar</h3><div class="calc">z₁ = (${x[0]} − ${mn[0]}) / (${mx[0]} − ${mn[0]}) = ${f(z[0],4)}\nz₂ = (${x[1]} − ${mn[1]}) / (${mx[1]} − ${mn[1]}) = ${f(z[1],4)}\n` +
    K.top.map(t => { const a = (z[0] - t.r.z[0]) ** 2, b = (z[1] - t.r.z[1]) ** 2;
      return `d(${t.r.id}) = √((${f(z[0],4)} − ${f(t.r.z[0],4)})² + (${f(z[1],4)} − ${f(t.r.z[1],4)})²) = √(${f(a,5)} + ${f(b,5)}) = ${f(Math.sqrt(a+b),4)}   [veb: ${f(t.d,4)}] <span class="ok">${Math.abs(Math.sqrt(a+b) - t.d) < 1e-9 ? "✓ mos" : "✗"}</span>`; }).join("\n") +
    `\nOvozlar: Qoniqarli = ${K.votes.Qoniqarli}, Yaxshi = ${K.votes.Yaxshi} ⇒ ${K.label}</div>`;
  const b = TREE.best, L = b.L, R = b.R, cl = cnt(L), cr = cnt(R), n = WORD.length;
  const p = (c,m) => `(${c.Qoniqarli}/${m})² + (${c.Yaxshi}/${m})²`;
  h += `<h3>2) Decision Tree — ildiz sharti uchun vaznli Gini</h3><div class="calc">Shart: ${cond(b.j,b.v)}   (n_L = ${L.length}, n_R = ${R.length}, n = ${n})\nG_L = 1 − (${p(cl,L.length)}) = ${f(b.gL,4)}\nG_R = 1 − (${p(cr,R.length)}) = ${f(b.gR,4)}\nG_ajratish = ${L.length}/${n}·${f(b.gL,4)} + ${R.length}/${n}·${f(b.gR,4)} = ${f((L.length*b.gL + R.length*b.gR)/n,4)}   [veb: ${f(b.G,4)}] <span class="ok">✓ mos</span>\nYangi talaba yoʻli: ${T.path.join(" ⟶ ")} ⇒ ${T.label}</div>`;
  if (km.hist.length) {
    const s = km.hist[km.hist.length - 1], r = s.info.findIndex(o => o.m.length), o = s.info[r], m = o.m.length;
    h += `<h3>3) K-means — iteratsiya ${s.it}, klaster C${SUB[r]} ning yangi markazi</h3><div class="calc">Aʼzolar: ${o.m.map(p => p.id).join(", ")}   (|C| = ${m})\nμ₁ = (${o.m.map(p => f(p.z[0],3)).join(" + ")}) / ${m} = ${f(o.sum[0],4)} / ${m} = ${f(o.sum[0]/m,4)}\nμ₂ = (${o.m.map(p => f(p.z[1],3)).join(" + ")}) / ${m} = ${f(o.sum[1],4)} / ${m} = ${f(o.sum[1]/m,4)}\nVeb: (${f(s.centers[r][0],4)}; ${f(s.centers[r][1],4)}) <span class="ok">✓ mos</span></div>`;
  } else h += `<p class="empty">3) K-means hisobi uchun “Keyingi qadam” tugmasini bosing.</p>`;
  $("manual").className = ""; $("manual").innerHTML = h;
}

/* ===== Grafik ===== */
function draw() {
  const W = 700, H = 440, m = {l:60, r:20, t:20, b:50};
  const xr = [0, Math.ceil(mx[0] / 5) * 5 + 1.0], yr = [0, Math.ceil(mx[1] / 10) * 10 + 2.0];
  if (cur) { xr[1] = Math.max(xr[1], cur.x[0] * 1.08); yr[1] = Math.max(yr[1], cur.x[1] * 1.08); }
  const X = v => m.l + (v - xr[0]) / (xr[1] - xr[0]) * (W - m.l - m.r);
  const Y = v => H - m.b - (v - yr[0]) / (yr[1] - yr[0]) * (H - m.t - m.b);
  let s = `<rect width="${W}" height="${H}" fill="#fff"/>`;
  for (let v = 0; v <= xr[1]; v += 5) s += `<line x1="${X(v)}" x2="${X(v)}" y1="${m.t}" y2="${H-m.b}" stroke="#e8edf3"/><text x="${X(v)}" y="${H-m.b+18}" font-size="11" text-anchor="middle" fill="#5d6b7a">${v}</text>`;
  for (let v = 0; v <= yr[1]; v += 10) s += `<line y1="${Y(v)}" y2="${Y(v)}" x1="${m.l}" x2="${W-m.r}" stroke="#e8edf3"/><text x="${m.l-8}" y="${Y(v)+4}" font-size="11" text-anchor="end" fill="#5d6b7a">${v}</text>`;
  s += `<line x1="${m.l}" x2="${W-m.r}" y1="${H-m.b}" y2="${H-m.b}" stroke="#8a97a6"/><line x1="${m.l}" x2="${m.l}" y1="${m.t}" y2="${H-m.b}" stroke="#8a97a6"/>
   <text x="${(W+m.l)/2}" y="${H-10}" font-size="12.5" text-anchor="middle" fill="#1d2733">Haftalik mustaqil oʻqish (soat)</text>
   <text transform="translate(16 ${H/2}) rotate(-90)" font-size="12.5" text-anchor="middle" fill="#1d2733">Darslarga davomat (%)</text>`;
  if (cur) cur.K.top.forEach(t => s += `<line x1="${X(cur.x[0])}" y1="${Y(cur.x[1])}" x2="${X(t.r.x[0])}" y2="${Y(t.r.x[1])}" stroke="#8a97a6" stroke-dasharray="4 3"/>`);
  NUM.forEach((r,i) => { const c = km.assign ? COL[km.assign[i]] : "#8a97a6", px = X(r.x[0]), py = Y(r.x[1]);
    s += r.c === "Yaxshi" ? `<rect x="${px-5}" y="${py-5}" width="10" height="10" fill="${c}" opacity=".85"/>` : `<circle cx="${px}" cy="${py}" r="5.5" fill="${c}" opacity=".85"/>`;
    s += `<text x="${px+7}" y="${py-6}" font-size="10" fill="#1d2733">${r.id}</text>`; });
  km.centers.forEach((c,r) => { const d = denorm(c), px = X(d[0]), py = Y(d[1]);
    s += `<path d="M${px-8} ${py-8}L${px+8} ${py+8}M${px+8} ${py-8}L${px-8} ${py+8}" stroke="${COL[r]}" stroke-width="3.5"/><text x="${px+10}" y="${py+16}" font-size="12" font-weight="700" fill="${COL[r]}">μ${SUB[r]}</text>`; });
  if (cur) { const px = X(cur.x[0]), py = Y(cur.x[1]);
    s += `<path d="M${px} ${py-9}L${px+9} ${py}L${px} ${py+9}L${px-9} ${py}Z" fill="#c0392b" stroke="#fff"/><text x="${px+11}" y="${py-8}" font-size="12" font-weight="700" fill="#c0392b">Yangi (${cur.K.label})</text>`; }
  $("chart").innerHTML = s;
  $("legend").innerHTML = `<span>● doira — Qoniqarli</span><span>■ kvadrat — Yaxshi</span>` + [0,1,2].map(r => `<span style="color:${COL[r]}">● C${SUB[r]} klasteri</span>`).join("") + `<span>✕ — klaster markazi</span><span style="color:#c0392b">◆ — yangi talaba</span><span>Kulrang — K-means hali boshlanmagan</span>`;
}

function refresh() {
  $("kmOut").innerHTML = kmHTML();
  $("kmStatus").textContent = km.done ? `Jarayon tugadi (${km.it} iteratsiya).` : `Iteratsiya: ${km.it} / 100`;
  $("btnStep").disabled = km.done; draw(); manual();
}
$("btnEval").onclick = evaluate;
$("btnStep").onclick = () => { kmStep(); refresh(); };
$("btnReset").onclick = () => { kmReset(); refresh(); };
tables(); kmReset(); refresh();
