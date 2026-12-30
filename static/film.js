/* The architecture film: one token's walk through the model that is open in Study, step by step, in 3D.
   The small canvas engine (boxes, pegs, lines, painter's sort) is the one from the "Ten local model
   architectures" film; the scenes here are driven by the model's own layers, tensors and, where the engine can
   run it, its own numbers. World units: x right, y up, z towards the viewer. */
(() => {
const TAU = Math.PI * 2;
const clamp = (v, a = 0, b = 1) => Math.max(a, Math.min(b, v));
const ease = (t, a, b) => { const k = clamp((t - a) / (b - a)); return k * k * (3 - 2 * k); };
const mix = (a, b, k) => a + (b - a) * k;
const rnd = i => { const s = Math.sin(i * 127.1 + 11.7) * 43758.5453; return s - Math.floor(s); };
const hex = h => [1, 3, 5].map(i => parseInt(h.slice(i, i + 2), 16));
const blend = (a, b, k) => { const p = hex(a), q = hex(b); return "#" + p.map((v, i) => Math.round(mix(v, q[i], k)).toString(16).padStart(2, "0")).join(""); };
const FACE = '"Segoe UI", system-ui, sans-serif';

class Film {
  constructor(canvas) { this.cv = canvas; this.g = canvas.getContext("2d"); this.dy = 0; this.dp = 0; this.out = []; this.over = []; this.hits = []; this.dark = true; this.accent = "#338ced"; this.cache = {}; }
  size(w, h, dpr) { this.W = w; this.H = h; this.dpr = dpr; this.cv.width = Math.round(w * dpr); this.cv.height = Math.round(h * dpr); }
  theme(dark, accent) {
    this.dark = dark; this.accent = accent;
    this.ink = dark ? "#f2f2ef" : "#1a1a19"; this.mute = dark ? "#9a9a96" : "#66665f";
    this.kind = this.palette(accent);
  }
  palette(A) {
    return this.cache[A + this.dark] ||= this.dark
      ? { n: ["#3b3b39", "#2a2a29", "#171716"], l: ["#deded9", "#b9b9b3", "#83837d"], a: [blend(A, "#000000", .35), A, blend(A, "#000000", .55)], m: [blend(A, "#1e1e1d", .72), blend(A, "#1e1e1d", .55), blend(A, "#000000", .8)] }
      : { n: ["#ffffff", "#e8e7e1", "#cdccc5"], l: ["#63635f", "#41413e", "#252523"], a: [blend(A, "#ffffff", .5), A, blend(A, "#000000", .35)], m: [blend(A, "#ffffff", .86), blend(A, "#ffffff", .68), blend(A, "#ffffff", .4)] };
  }
  camera(view, art, drift) {
    const y = clamp(.34 + this.dy + drift, -1.35, 1.35), p = clamp(.5 + this.dp, .1, 1.3);
    this.sy = Math.sin(y); this.cy = Math.cos(y); this.sp = Math.sin(p); this.cp = Math.cos(p);
    let x0 = 1e9, x1 = -1e9, y0 = 1e9, y1 = -1e9;
    for (const a of [0, 3]) for (const b of [1, 4]) for (const c of [2, 5]) { const X = view[a] * this.cy - view[c] * this.sy, Z = view[a] * this.sy + view[c] * this.cy, Y = -view[b] * this.cp + Z * this.sp; x0 = Math.min(x0, X); x1 = Math.max(x1, X); y0 = Math.min(y0, Y); y1 = Math.max(y1, Y); }
    this.S = Math.min(art[2] / (x1 - x0), art[3] / (y1 - y0)); this.ox = art[0] + art[2] / 2 - this.S * (x0 + x1) / 2; this.oy = art[1] + art[3] / 2 - this.S * (y0 + y1) / 2;
    this.lw = clamp(this.S * .04, 1, 2.2);
  }
  P(x, y, z) { return [this.ox + this.S * (x * this.cy - z * this.sy), this.oy + this.S * (-y * this.cp + (x * this.sy + z * this.cy) * this.sp)]; }
  begin(t) { this.t = t; this.still = false; this.al = 1; }
  // --- drawing list -------------------------------------------------------
  B(x, y, z, w, h, d, k = "n", o = {}) {
    let al = this.al * (o.al ?? 1), Y = y;
    if (!this.still) { const e = ease(this.t, .02 * (x + 8), .02 * (x + 8) + .45); al *= e; Y += (1 - e) * .8; }
    if (al < .01 || h <= 0 || w <= 0) return;
    this.out.push({ x0: x - w / 2, x1: x + w / 2, y0: Y, y1: Y + h, z0: z - d / 2, z1: z + d / 2, k, ...o, al, pal: o.col ? this.palette(o.col) : this.kind });
  }
  pegs(cx, y, cz, cols, rows, cell, f, o = {}) { const e = this.still ? 1 : ease(this.t, .1, .7); this.out.push({ x0: cx - cols * cell / 2, x1: cx + cols * cell / 2, y0: y, y1: y + (o.top || 1), z0: cz - rows * cell / 2, z1: cz + rows * cell / 2, al: this.al * e, pegs: { cols, rows, cell, f }, pal: this.kind }); }
  line(pts, o = {}) { this.over.push({ pts, ...o, al: this.al * (o.al ?? 1) * (this.still ? 1 : ease(this.t, .3, .8)) }); }
  arc(a, b, up, o = {}) { const n = 22, p = []; for (let i = 0; i <= n; i++) { const k = i / n; p.push([mix(a[0], b[0], k), mix(a[1], b[1], k) + up * 4 * k * (1 - k), mix(a[2], b[2], k)]); } this.line(p, o); }
  text(s, x, y, z, o = {}) { this.over.push({ s: String(s), x, y, z, ...o, al: this.al * (o.al ?? 1) * (this.still ? 1 : ease(this.t, .35, .85)) }); }
  // --- painting -----------------------------------------------------------
  quad(p, fill, lw) { const g = this.g; g.beginPath(); g.moveTo(...p[0]); for (let i = 1; i < p.length; i++) g.lineTo(...p[i]); g.closePath(); if (fill) { g.fillStyle = fill; g.fill(); } if (lw) { g.lineWidth = lw; g.stroke(); } }
  cube(x0, x1, y0, y1, z0, z1, K, lw) {
    const P = (a, b, c) => this.P(a, b, c);
    if (Math.abs(this.sy) > .02) { const s = this.sy > 0 ? x1 : x0; this.quad([P(s, y1, z0), P(s, y1, z1), P(s, y0, z1), P(s, y0, z0)], K[2], lw); }
    this.quad([P(x0, y1, z1), P(x1, y1, z1), P(x1, y0, z1), P(x0, y0, z1)], K[1], lw);
    this.quad([P(x0, y1, z0), P(x1, y1, z0), P(x1, y1, z1), P(x0, y1, z1)], K[0], lw);
  }
  plane(o, u, v, w, h, fn) { const g = this.g, D = this.dpr; g.save(); g.setTransform(D * (u[0] - o[0]) / w / 100, D * (u[1] - o[1]) / w / 100, D * (v[0] - o[0]) / h / 100, D * (v[1] - o[1]) / h / 100, D * o[0], D * o[1]); fn(g, w * 100, h * 100); g.restore(); }
  paint(b) {
    const g = this.g; g.globalAlpha = b.al; g.strokeStyle = this.ink; g.lineJoin = "round"; g.setLineDash([]);
    if (b.pegs) { const { cols, rows, cell, f } = b.pegs, s = cell * .39, thin = clamp(this.S * cell * .05, .5, 1.2); for (let r = 0; r < rows; r++) for (let q = 0; q < cols; q++) { const c = this.sy > 0 ? q : cols - 1 - q, i = r * cols + c, v = f(i, c, r); if (!v) continue; const x = b.x0 + (c + .5) * cell, z = b.z0 + (r + .5) * cell; g.strokeStyle = v[1] == "a" ? this.ink : this.mute; g.globalAlpha = b.al * (v[2] ?? 1); this.cube(x - s, x + s, b.y0, b.y0 + v[0], z - s, z + s, b.pal[v[1]], thin); } return; }
    const lw = Math.min(this.lw, this.S * (b.y1 - b.y0) * .22 + .35) * (b.lw || 1);
    if (b.ghost) { g.setLineDash([this.S * .12, this.S * .1]); g.strokeStyle = this.mute; const P = (a, c, d) => this.P(a, c, d), { x0, x1, y0, y1, z0, z1 } = b, s = this.sy > 0 ? x1 : x0; this.quad([P(x0, y1, z1), P(x1, y1, z1), P(x1, y0, z1), P(x0, y0, z1)], null, lw); this.quad([P(x0, y1, z0), P(x1, y1, z0), P(x1, y1, z1), P(x0, y1, z1)], null, lw); this.quad([P(s, y1, z0), P(s, y1, z1), P(s, y0, z1), P(s, y0, z0)], null, lw); g.setLineDash([]); return; }
    this.cube(b.x0, b.x1, b.y0, b.y1, b.z0, b.z1, b.pal[b.k], lw);
    if (b.layer != null) { const pts = []; for (const x of [b.x0, b.x1]) for (const y of [b.y0, b.y1]) for (const z of [b.z0, b.z1]) pts.push(this.P(x, y, z)); this.hits.push([Math.min(...pts.map(p => p[0])), Math.max(...pts.map(p => p[0])), Math.min(...pts.map(p => p[1])), Math.max(...pts.map(p => p[1])), b.layer]); }
    const w = b.x1 - b.x0, h = b.y1 - b.y0;
    if (b.t != null) this.plane(this.P(b.x0, b.y1, b.z1), this.P(b.x1, b.y1, b.z1), this.P(b.x0, b.y0, b.z1), w, h, (q, W, H) => {
      const L = [].concat(b.t); let fs = Math.min(H * .7 / L.length, b.fs ? b.fs * 100 : 1e9); q.font = `600 ${fs}px ${FACE}`; const m = Math.max(...L.map(s => q.measureText(s).width)); if (m > W * .88) { fs *= W * .88 / m; q.font = `600 ${fs}px ${FACE}`; }
      q.fillStyle = b.k == "a" ? "#111111" : b.k == "l" ? (this.dark ? "#111111" : "#ffffff") : this.ink; q.textAlign = "center"; q.textBaseline = "middle"; L.forEach((s, i) => q.fillText(s, W / 2, H / 2 + (i - (L.length - 1) / 2) * fs * 1.14)); });
  }
  sort(a) {   // paint order for separated boxes: whatever lies beyond a dividing plane goes first
    for (const b of a) { let x0 = 1e9, x1 = -1e9, y0 = 1e9, y1 = -1e9; for (const x of [b.x0, b.x1]) for (const y of [b.y0, b.y1]) for (const z of [b.z0, b.z1]) { const p = this.P(x, y, z); x0 = Math.min(x0, p[0]); x1 = Math.max(x1, p[0]); y0 = Math.min(y0, p[1]); y1 = Math.max(y1, p[1]); } b.b = [x0, x1, y0, y1]; b.key = (b.x0 + b.x1) * this.sy * this.cp + (b.z0 + b.z1) * this.cy * this.cp + (b.y0 + b.y1) * this.sp; b.v = 0; b.beh = []; }
    a.sort((p, q) => p.key - q.key); const e = 1e-4;
    for (let i = 0; i < a.length; i++) for (let j = i + 1; j < a.length; j++) { const p = a[i], q = a[j]; if (p.b[1] <= q.b[0] || q.b[1] <= p.b[0] || p.b[3] <= q.b[2] || q.b[3] <= p.b[2]) continue; let s = 0, n = 0; const ax = (p0, p1, q0, q1, sg) => { if (p1 <= q0 + e) { s += sg; n++; } else if (q1 <= p0 + e) { s -= sg; n++; } }; ax(p.x0, p.x1, q.x0, q.x1, this.sy >= 0 ? 1 : -1); ax(p.y0, p.y1, q.y0, q.y1, 1); ax(p.z0, p.z1, q.z0, q.z1, 1); if (!n || Math.abs(s) != n) continue; s > 0 ? q.beh.push(p) : p.beh.push(q); }
    const r = [], go = b => { if (b.v) return; b.v = 1; b.beh.forEach(go); r.push(b); }; a.forEach(go); return r;
  }
  render() {
    const g = this.g, D = this.dpr; g.setTransform(D, 0, 0, D, 0, 0); g.globalAlpha = 1; g.clearRect(0, 0, this.W, this.H); this.hits = [];
    for (const b of this.sort(this.out)) this.paint(b);
    g.lineCap = "round";
    for (const o of this.over) {
      if (o.al < .01) continue; g.globalAlpha = o.al;
      if (o.pts) {
        const p = o.pts.map(q => this.P(...q)); g.strokeStyle = o.k == "a" ? this.accent : o.k == "m" ? this.mute : this.ink; g.lineWidth = this.lw * (o.w || 1.1); g.setLineDash(o.dash ? [5, 5] : []); g.beginPath(); p.forEach((q, i) => i ? g.lineTo(...q) : g.moveTo(...q)); g.stroke(); g.setLineDash([]);
        if (o.dot != null) { const f = clamp(o.dot) * (p.length - 1), i = Math.min(p.length - 2, Math.floor(f)), k = f - i; g.fillStyle = this.ink; g.beginPath(); g.arc(mix(p[i][0], p[i + 1][0], k), mix(p[i][1], p[i + 1][1], k), Math.max(2.4, this.S * .075), 0, TAU); g.fill(); }
      } else { const q = this.P(o.x, o.y, o.z), fs = clamp(this.S * (o.sz || .38), 11, 12 + 14 * (o.sz || .38)); g.font = `${o.big ? 700 : 500} ${fs}px ${FACE}`; g.textAlign = o.a || "center"; g.textBaseline = "middle"; g.fillStyle = o.k == "a" ? (this.dark ? this.accent : blend(this.accent, "#000000", .4)) : o.k == "m" ? this.mute : this.ink; let X = q[0]; const m = g.measureText(o.s).width; if (g.textAlign == "center") X = clamp(X, m / 2 + 6, this.W - m / 2 - 6); else if (g.textAlign == "left") X = Math.max(6, Math.min(X, this.W - m - 6)); else X = Math.min(this.W - 6, Math.max(X, m + 6)); g.fillText(o.s, X, q[1]); }
    }
    this.out = []; this.over = [];
  }
}

// ---------------------------------------------------------------- shared pieces
const vis = s => String(s).replace(/\n/g, "↵").replace(/ /g, "·");
const num = n => Number(n).toLocaleString();
/* a vector: one bar per number, height = size, colour = sign */
function vector(f, x, z, values, o = {}) {
  const n = values.length, cell = o.cell || .3, big = Math.max(...values.map(Math.abs)) || 1, grow = o.grow ?? 1;
  f.pegs(x, o.y || 0, z, n, 1, cell, i => [.06 + (o.h || 1.2) * Math.abs(values[i]) / big * grow, values[i] >= 0 ? "a" : "l", o.al ?? 1], { top: (o.h || 1.2) + .1 });
  if (o.label) f.text(o.label, x, (o.y || 0) - .1, z + .55, { sz: .3, k: "m", al: o.al ?? 1 });
}
const sample = (seed, n, spread = 1) => Array.from({ length: n }, (_, i) => (rnd(seed * 31 + i) - .5) * 2 * spread);
const matrix = (f, x, z, label, sub, o = {}) => { f.B(x, o.y || 0, z, o.w || 1.8, o.h || 1.8, .3, o.k || "n", { t: label, fs: .36, al: o.al }); if (sub) f.text(sub, x, (o.y || 0) + (o.h || 1.8) + .35, z, { sz: .28, k: "m", al: o.al }); };
const flow = (f, a, b, t, o = {}) => f.line([a, b], { k: "m", dot: (t * (o.speed || .6)) % 1, al: o.al, w: .8 });

/* ---------------------------------------------------------------- scenes: (film, seconds, data) -> view box
   data: { tokens, real (numbers of this layer, or null), layer (settings of this layer), op, o (overview) } */
const SCENES = {
  tokens(f, t, d) {
    const toks = d.tokens.slice(-9), widths = toks.map(k => clamp(.45 + .26 * [...vis(k.text)].length, .9, 2.4));
    const total = widths.reduce((a, b) => a + b, 0) + .25 * (toks.length - 1);
    f.B(0, 0, -2.2, Math.min(11, total + 1), .9, .5, "n", { t: toks.map(k => k.text).join("").replace(/\n/g, "↵"), fs: .4, al: 1 - .5 * ease(t, 1, 2) });
    let x = -total / 2;
    toks.forEach((k, i) => { const w = widths[i], e = ease(t, .9 + i * .18, 1.7 + i * .18); f.B(x + w / 2, mix(0, .28, e), mix(-2.2, 1, e), w, .9, .9, "a", { t: vis(k.text), fs: .38, al: e }); f.text(k.id, x + w / 2, -.15, 1.7, { sz: .3, al: ease(t, 1.6 + i * .18, 2.2 + i * .18) }); x += w + .25; });
    f.text("text", 0, 1.5, -2.2, { k: "m" }); f.text("token ids", 0, -.8, 2.4, { k: "a", al: ease(t, 2.5, 3) });
    return [-6, -1, -3, 6, 2.4, 2.6];
  },
  embed(f, t, d) {
    const token = d.tokens.at(-1), u = (t % 2.4) / 2.4, row = Math.floor(rnd(token.id) * 12);
    f.pegs(-3, 0, -1, 12, 12, .34, (j, c, r) => [r === row ? .5 + .3 * rnd(j) : .12, r === row ? "a" : "n"], { top: 1 });
    f.text(`E: ${num(d.o.vocab)} rows × ${num(d.o.hidden)}`, -3, 2, -2.8, { sz: .34 });
    const values = d.embedding || sample(token.id, 24);
    const e = ease(u, .25, .7); vector(f, mix(-3, 3, e), mix(-1 + (row - 5.5) * .34, 1.2, e), values, { y: Math.sin(e * Math.PI) * 1.4, cell: .24, grow: e * .9 + .1 });
    f.B(-6.2, 0, 1.6, 1.8, .8, .8, "l", { t: vis(token.text), fs: .36 }); f.text(token.id == null ? "token ID" : `id ${token.id}`, -6.2, 1.2, 1.6, { sz: .3 });
    f.arc([-5.3, .6, 1.6], [-4.9, .5, -1 + (row - 5.5) * .34], 1, { k: "a", dot: clamp(u * 3) });
    f.text("its starting vector", 3, -.3, 2, { k: "a", al: e });
    return [-7.2, -.8, -3.2, 6.6, 2.8, 2.4];
  },
  norm(f, t, d) {
    const before = sample(d.layer.index + 3, 20).map((v, i) => v * (i % 7 === 0 ? 4 : .7)), rms = Math.sqrt(before.reduce((a, b) => a + b * b, 0) / before.length), after = before.map(v => v / rms);
    const e = ease(t, .8, 2.2);
    vector(f, -3.8, 0, before, { cell: .26, h: 2.4, label: "x: uneven sizes", al: 1 });
    f.B(.2, 0, 0, 1.6, 2.6, 1.6, "l", { t: ["Norm", "⊙ w"], fs: .42 }); flow(f, [-1.1, 1, 0], [-.6, 1, 0], t); flow(f, [1, 1, 0], [1.6, 1, 0], t);
    vector(f, 4.3, 0, before.map((v, i) => mix(v / 3.2, after[i] / 1.6, e)), { cell: .26, h: 1.5, label: "h: steady size", al: e });
    return [-6.6, -.6, -1.2, 7, 3.2, 1.4];
  },
  qkv(f, t, d) {
    const H = d.layer.heads || 8, KV = d.layer.kv || H, show = Math.min(H, 8);
    vector(f, -4.8, 0, sample(d.layer.index + 9, 14), { cell: .24, label: "h" });
    [["W_q", "q", -2.6], ["W_k", "k", 0], ["W_v", "v", 2.6]].forEach(([name, out, z], j) => {
      const e = ease(t, .6 + j * .5, 1.4 + j * .5);
      matrix(f, -.8, z, name, null, { w: 1.6, h: 1.2 }); flow(f, [-3, .6, 0], [-1.7, .6, z], t, { speed: .5 });
      const n = out === "q" ? show : Math.max(1, Math.round(show * KV / H));
      for (let i = 0; i < n; i++) f.B(1.4 + i * .62, .1, z, .48, .5 + .6 * rnd(j * 13 + i), .5, "a", { al: e });
      f.text(`${out}: ${out === "q" ? H : KV} heads × ${d.layer.hd}`, 6.8, .5, z, { a: "left", sz: .3, al: e });
    });
    return [-6.6, -.4, -3.4, 9.6, 2.2, 3.4];
  },
  rope(f, t, d) {
    const base = d.layer.ropeBase || 10000, n = d.layer.nrot || d.layer.hd || 64;
    const pos = d.position, turn = pos * ease(t, .5, 2.5);
    [0, 1, 2, 3].forEach((q, j) => {
      const i = Math.round(q * (n / 2 - 1) / 3), th = Math.pow(base, -2 * i / n), x = -4.8 + j * 3.2, a = turn * th * (j === 0 ? 1 : j === 1 ? 4 : j === 2 ? 14 : 40);
      const circle = []; for (let k = 0; k <= 36; k++) circle.push([x + Math.cos(k / 36 * TAU) * 1.2, 1.6 + Math.sin(k / 36 * TAU) * 1.2, 0]);
      f.line(circle, { k: "m", w: .7 }); f.line([[x, 1.6, 0], [x + Math.cos(a) * 1.15, 1.6 + Math.sin(a) * 1.15, 0]], { k: "a", w: 2.4 });
      f.text(`pair ${i + 1}`, x, -.1, .4, { sz: .3 }); f.text(`θ = ${th.toPrecision(2)}`, x, -.55, .4, { sz: .28, k: "m" });
    });
    f.text(`position ${pos}`, 0, 3.4, 0, { k: "a", big: 1, sz: .46 }); f.text("slow pairs are drawn faster than life so the turn is visible", 0, -1.2, .4, { sz: .24, k: "m" });
    return [-6.4, -1.4, -.8, 6.4, 3.8, .8];
  },
  attend(f, t, d) {
    const toks = d.tokens.slice(-9), first = d.tokens.length - toks.length, n = toks.length, gap = Math.min(1.5, 11 / n), X = i => -((n - 1) * gap) / 2 + i * gap;
    const real = d.real && d.real.attention;
    const weights = toks.map((_, i) => real ? (real.find(a => a[0] === first + i) || [0, 0])[1] : .1 + rnd(d.layer.index * 17 + i));
    const top = Math.max(...weights) || 1, window = d.layer.window;
    toks.forEach((k, i) => {
      const hidden = window && (n - 1 - i) >= window;
      f.B(X(i), 0, 0, gap * .86, .8, .8, i === n - 1 ? "l" : hidden ? "n" : "m", { t: vis(k.text), fs: .34, al: hidden ? .35 : 1 });
      if (i < n - 1 && !hidden) { const w = weights[i] / top, e = ease(t, .6 + i * .15, 1.3 + i * .15); f.arc([X(n - 1), .85, 0], [X(i), .85, 0], .6 + (n - 1 - i) * .28, { k: "a", w: .4 + 4.5 * w, al: e * (.25 + .75 * w), dot: (t * .7 + i * .13) % 1 }); f.text(`${(100 * weights[i] / (real ? 1 : weights.reduce((a, b) => a + b, 0))).toFixed(0)}%`, X(i), -.45, .6, { sz: .3, al: e }); }
    });
    f.B(X(n - 1) + gap, 0, 0, gap * .86, .8, .8, "n", { ghost: 1 }); f.text("later: hidden", X(n - 1) + gap, 1.2, 0, { sz: .26, k: "m" });
    f.text(real ? "weights from this run, averaged over heads" : "weights shown for illustration", 0, -1, 2.6, { sz: .3, k: real ? "a" : "m" });
    return [-6.6, -1.2, -1, 7, 4.4, 2.8];
  },
  attnout(f, t, d) {
    const H = d.layer.heads || 8, show = Math.min(H, 10), e = ease(t, 1, 2.4);
    for (let i = 0; i < show; i++) f.B(mix(-6 + i * .9, -3.4 + i * .42, e), 0, 0, mix(.6, .38, e), .5 + .8 * rnd(d.layer.index + i), .6, "a");
    f.text(`${H} heads, side by side`, -2.4, 2, 0, { sz: .32 });
    matrix(f, 2.4, 0, "W_o", null, { w: 1.6, h: 1.8 }); flow(f, [.4, .6, 0], [1.5, .6, 0], t);
    vector(f, 5.6, 0, sample(d.layer.index + 41, 12), { cell: .26, label: "a: what attention adds", grow: ease(t, 2, 3) });
    return [-7, -.6, -1, 7.6, 2.8, 1.2];
  },
  attention(f, t, d) {          // latent (compressed) attention
    const e = ease(t, .8, 1.8), e2 = ease(t, 2, 3), H = Math.min(d.layer.heads || 8, 6);
    vector(f, -5, 0, sample(d.layer.index + 2, 14), { cell: .24, label: "h" }); matrix(f, -2.4, 0, "W_kv", null, { w: 1.3, h: 1.4 });
    vector(f, 0, 0, sample(d.layer.index + 5, 5), { cell: .34, label: "c: short, shared", grow: e, al: e });
    for (let i = 0; i < H; i++) { const z = (i - (H - 1) / 2) * 1.05; f.B(2.8, 0, z, .5, 1, .8, "n", { al: e2 }); flow(f, [.9, .5, 0], [2.5, .5, z], t, { al: e2 }); vector(f, 4.8, z, sample(i + 7, 6), { cell: .24, grow: e2, al: e2, h: .7 }); }
    f.text("one key and value per head", 4.8, 2, -3, { sz: .3, al: e2 }); flow(f, [-4, .6, 0], [-3.1, .6, 0], t);
    return [-6.6, -.6, -3.4, 6.4, 2.6, 3.4];
  },
  linear(f, t, d) {
    const K = d.layer.kernel || 4, p = t * 1.2;
    for (let i = 0; i < 7; i++) f.B(-6 + i * .9, 0, 1.6, .7, .7, .7, i >= 7 - K ? "a" : "n", { t: vis((d.tokens[d.tokens.length - 7 + i] || {}).text || ""), fs: .24 });
    f.B(-6 + (7 - K / 2 - .5) * .9, 1, 1.6, K * .9, .3, .9, "l", { t: `filter of ${K}`, fs: .24 });
    matrix(f, .8, 0, ["W_qkv", "+ filter"], null, { w: 2, h: 1.8 }); flow(f, [-.2, .6, 1.4], [-.2, .6, .4], t);
    ["q", "k", "v"].forEach((s, i) => { vector(f, 4.4, -1.6 + i * 1.6, sample(Math.floor(p) + i * 9, 10), { cell: .24, h: .9, label: s }); flow(f, [1.9, .6, 0], [3.1, .5, -1.6 + i * 1.6], t); });
    return [-6.8, -.6, -2.4, 6.4, 2.6, 2.6];
  },
  delta(f, t, d) {
    const p = t * .8, n = Math.floor(p), k = ease(p - n, .15, .8), toks = d.tokens;
    f.B(1.4, 0, 0, 4.4, .6, 4.4, "n", { t: "memory M", fs: .4 });
    f.pegs(1.4, .6, 0, 7, 7, .6, i => { const a = rnd(i + n * 37), b = rnd(i + n * 37 + 37), h = .1 + 1.4 * mix(a, b, k); return [h, Math.abs(a - b) > .45 && k < .95 ? "a" : h > 1 ? "l" : "n"]; }, { top: 1.6 });
    const tk = toks[n % toks.length] || { text: "" }, x = mix(-6, -1.4, ease(p - n, 0, .6)); f.B(x, .3, 0, 1.3, .8, .8, "a", { t: vis(tk.text), fs: .34, al: 1 - ease(p - n, .7, .9) });
    f.B(-3.4, 0, 2.6, 2.6, .9, .8, "l", { t: "forget: M ← g·M", fs: .3 }); f.B(2.2, 0, 3, 3.4, .9, .8, "l", { t: "write: M ← M + k ⊗ δ", fs: .3 });
    vector(f, 6.2, 0, sample(n + 3, 8), { cell: .26, label: "read: q · M", grow: k });
    flow(f, [3.7, 1, 0], [5, .8, 0], t);
    f.text(`${num(toks.length + n)} tokens seen, same size memory`, 1.4, 3.1, -2.2, { k: "a", sz: .34 });
    return [-6.6, -.6, -2.6, 7.6, 3.4, 3.6];
  },
  ssm(f, t, d) { const v = SCENES.delta(f, t, d); f.text("each channel keeps its own small state", 1.4, -1.1, 3.6, { sz: .28, k: "m" }); return v; },
  rwkv(f, t, d) { return SCENES.delta(f, t, d); },
  conv(f, t, d) {
    const K = d.layer.kernel || 3, at = K - 1 + Math.floor(t / 1.2) % (8 - K + 1);
    for (let i = 0; i < 8; i++) { f.B(-4.4 + i * 1.2, 0, 1, 1, .8, .8, i <= at && i > at - K ? "a" : "n", { t: vis((d.tokens[i] || {}).text || "·"), fs: .26 }); if (i <= at && i > at - K) f.arc([-4.4 + i * 1.2, .9, 1], [-4.4 + at * 1.2, 2, -1], .5, { k: "a", dot: (t * .8 + i * .2) % 1 }); }
    f.B(-4.4 + at * 1.2, 1.5, -1, 1.2, .8, .8, "l", { t: "mix", fs: .3 }); f.text(`only the last ${K} tokens`, 0, -.6, 2, { k: "a" });
    return [-5.6, -.8, -1.8, 5.6, 3.2, 2.2];
  },
  ngram(f, t, d) {
    const nx = 10, ny = 6, W = .82, H = .62, cyc = 4.5, u = t % cyc, g = d.ngram, k = g ? Math.floor(t / cyc) % g.length : 0, item = g && g[k];
    f.B(1.8, 0, -2.2, nx * W + .2, ny * H + .2, .8, "n");
    const picks = item ? item.rows.slice(0, 16) : sample(k + 4, 16).map((v, i) => Math.floor(rnd(k * 71 + i) * 1e8));
    picks.forEach((row, j) => { const cell = Math.floor(rnd(row) * nx * ny), x = 1.8 - nx * W / 2 + (cell % nx + .5) * W, y = .1 + Math.floor(cell / nx) * H, e = ease(u, 1 + j * .06, 1.6 + j * .06) * (1 - ease(u, 3.8, 4.4)); f.B(x, y + .03, -1.75 + e * .5, W * .84, H * .8, .15 + e * .8, e > .1 ? "a" : "n", { al: 1 }); if (j % 5 === 0) { f.arc([-4.6, 1.2, 1.4], [x, y + .3, -.8], .9, { k: "a", al: e, dot: (t * .7 + j * .1) % 1 }); f.text(`row ${num(row)}`, x, y + .9, -.4, { sz: .24, al: e }); } });
    const words = item ? item.words : d.tokens.slice(-3).map(x => x.text);
    words.forEach((s, i) => f.B(-6 + i * 1.4, 0, 1.8, 1.2, .8, .7, "l", { t: vis(s), fs: .32 }));
    f.text("hash of the last tokens", -4.6, 1.5, 1.8, { sz: .3 }); f.text(`table of ${num(d.layer.tableRows || 0)} rows${item ? "" : " (row numbers for illustration)"}`, 1.8, 4.3, -2.2, { sz: .32 });
    return [-7, -.4, -3, 6.4, 4.6, 2.4];
  },
  router(f, t, d) {
    const E = d.layer.experts || 128, k = d.layer.used || 2, cols = E <= 64 ? 8 : E <= 128 ? 16 : E <= 256 ? 16 : 24, rows = Math.ceil(E / cols), cell = Math.min(.42, 7.2 / cols, 6 / rows);
    const real = d.real && d.real.experts, chosen = real ? real.ids : [...Array(k)].map((_, i) => Math.floor(rnd(d.layer.index * 13 + i * 7) * E));
    const e = ease(t, 1, 2);
    vector(f, -5.8, 0, sample(d.layer.index + 1, 10), { cell: .22, label: "h" }); matrix(f, -3.4, 0, "router", null, { w: 1.4, h: 1.4, k: "l" }); flow(f, [-4.6, .6, 0], [-4.1, .6, 0], t);
    f.pegs(1.8, 0, 0, cols, rows, cell, i => i >= E ? null : chosen.includes(i) ? [.2 + 1.5 * e * (real ? .35 + .65 * real.weights[chosen.indexOf(i)] / Math.max(...real.weights) : .5 + .5 * rnd(i)), "a"] : [.12 + .1 * rnd(i) * e, "n"], { top: 1.9 });
    chosen.slice(0, 8).forEach((id, j) => f.arc([-2.7, 1, 0], [1.8 - cols * cell / 2 + (id % cols + .5) * cell, 1.6 * e, -rows * cell / 2 + (Math.floor(id / cols) + .5) * cell], 1.1, { k: "a", al: e * .8, dot: (t * .7 + j * .13) % 1 }));
    f.text(`${E} experts, ${k} chosen: ${chosen.slice(0, 10).join(", ")}${chosen.length > 10 ? "…" : ""}`, 1.4, 3.1, -rows * cell / 2, { sz: .34, k: "a", al: e });
    f.text(real ? "chosen in this run" : "choice shown for illustration", 1.8, -.6, rows * cell / 2 + .4, { sz: .28, k: "m" });
    return [-7.2, -.8, -rows * cell / 2 - .6, 6.2, 3.4, rows * cell / 2 + .8];
  },
  experts(f, t, d) {
    const k = d.layer.used || 2, show = Math.min(k, 8), real = d.real && d.real.experts, e = ease(t, 2, 3.2);
    const ids = real ? real.ids : [...Array(k)].map((_, i) => Math.floor(rnd(d.layer.index * 13 + i * 7) * (d.layer.experts || 128)));
    for (let i = 0; i < show; i++) {
      const z = (i - (show - 1) / 2) * 1.05, wgt = real ? real.weights[i] : (show - i) / (show * (show + 1) / 2);
      f.B(-1.6, 0, z, 1.1, .8, .8, "n", { t: `#${ids[i]}`, fs: .32 }); f.B(.1, 0, z, 1.1, 1.3, .8, "a", { t: "gate·up", fs: .26 }); f.B(1.8, 0, z, 1.1, .8, .8, "n", { t: "down", fs: .26 });
      flow(f, [-4.3, .6, 0], [-2.2, .5, z], t); flow(f, [2.4, .5, z], [4.6, .6, 0], t, { al: ease(t, 1, 1.6) });
      f.text(`× ${wgt.toFixed(3)}`, 3, 1.1, z, { sz: .26, al: ease(t, 1.2, 1.8) });
    }
    vector(f, -5.8, 0, sample(d.layer.index + 1, 10), { cell: .22, label: "h" }); vector(f, 6, 0, sample(d.layer.index + 77, 10), { cell: .24, label: "weighted sum", grow: e, al: e });
    f.text(`${d.layer.experts - k} other experts are not read at all`, .1, 2.4, -show * .55, { sz: .3, k: "m" });
    return [-7.2, -.6, -show * .55 - .4, 7.6, 2.8, show * .55 + .4];
  },
  mlp(f, t, d) {
    const cols = 24, rows = 10, real = d.real && d.real.neurons, peak = real ? Math.max(...real.map(n => Math.abs(n[1]))) || 1 : 1;
    const lit = new Map((real || [...Array(14)].map((_, i) => [Math.floor(rnd(d.layer.index * 5 + i) * 240), rnd(i + 2)])).map((n, i) => [Math.floor(rnd(n[0] + 3) * 240), [Math.abs(n[1]) / peak, n[0]]]));
    const e = ease(t, .8, 2);
    vector(f, -5.8, 0, sample(d.layer.index + 4, 12), { cell: .22, label: "h" }); flow(f, [-4.4, .7, 0], [-3.4, .7, 0], t);
    f.pegs(.6, 0, 0, cols, rows, .3, i => lit.has(i) ? [.1 + 1.6 * lit.get(i)[0] * e, "a"] : [.1 + .1 * rnd(i), "n"], { top: 1.8 });
    vector(f, 6.4, 0, sample(d.layer.index + 55, 12), { cell: .22, label: "m", grow: ease(t, 1.8, 3) }); flow(f, [4.3, .7, 0], [5, .7, 0], t);
    f.text(`${num(d.layer.width)} neurons; the strongest fire${real ? " — " + real.slice(0, 4).map(n => "#" + n[0]).join(", ") : ""}`, .6, 2.6, -1.6, { sz: .32, k: "a" });
    return [-7.2, -.6, -1.8, 7.8, 2.9, 1.8];
  },
  add(f, t, d) {
    const x = sample(d.layer.index + 20, 14), a = sample(d.layer.index + 33 + d.step, 14, .5), e = ease(t, 1, 2.4);
    vector(f, -4, -1.2, x, { cell: .28, label: "x (what came in)" }); vector(f, -4, 1.8, a, { cell: .28, label: "what this block adds" });
    f.B(.6, 0, 0, 1, 1, 1, "l", { t: "+", fs: .8 }); flow(f, [-1.8, .6, -1.2], [0, .6, 0], t); flow(f, [-1.8, .6, 1.8], [0, .6, 0], t); flow(f, [1.2, .6, 0], [2.2, .6, 0], t);
    vector(f, 4.4, 0, x.map((v, i) => v + a[i] * e), { cell: .28, label: "new x: nothing was overwritten", grow: .4 + .6 * e });
    return [-6.4, -.6, -2, 6.8, 2.4, 2.6];
  },
  loop(f, t, d) {
    const u = (t * .7) % Math.max(1, d.loopPasses), pass = Math.floor(u) + 1;
    [0, 1, 2].forEach(i => f.B(0, i * 1.1, 0, 4, .9, 2.4, "a", { t: ["first block of the loop", "…", "last block of the loop"][i], fs: .34 }));
    const p = []; for (let j = 0; j <= 20; j++) { const a = j / 20; p.push([2 + Math.sin(a * Math.PI) * 2, mix(2.6, .5, a), 0]); }
    f.line(p, { k: "a", w: 2.4, dot: u % 1 }); f.text(`pass ${pass}`, 4.6, 1.6, 0, { a: "left", k: "a", big: 1, sz: .5 }); f.text("same weights, used again", 0, -.7, 1.6, { sz: .32 });
    return [-3, -1, -1.6, 7, 3.6, 2];
  },
  hc(f, t, d) {
    const K = d.layer.streams || 4, p = (t * .5) % 1;
    for (let c = 0; c < K; c++) { const z = (c - (K - 1) / 2) * 1.2; f.B(-3.4, 0, z, 4.8, .25, .7, "n"); for (let j = 0; j < 3; j++) f.B(-5.4 + (j + p) * 1.4, .25, z, .5, .5, .5, c % 2 ? "m" : "n", { al: 1 }); f.line([[-1, .3, z], [.2, .5, z]], { k: "a", dot: (t * .6 + c * .2) % 1 }); f.text(`stream ${c + 1}`, -6.4, .5, z, { sz: .28 }); }
    f.B(.7, 0, 0, .8, 1.5, K * 1.2 + .2, "l"); f.text("gate and mean", .7, 2.4, -K * .6, { sz: .32 }); flow(f, [1.2, .7, 0], [2.6, .7, 0], t);
    vector(f, 4.4, 0, sample(d.layer.index + d.step, 12), { cell: .26, label: "h: what the block reads", grow: ease(t, 1, 2.2) });
    return [-7, -.6, -K * .6 - .4, 6.4, 3, K * .6 + .4];
  },
  hcback(f, t, d) {
    const K = d.layer.streams || 4, e = ease(t, .8, 2);
    vector(f, -4.6, 0, sample(d.layer.index + d.step + 5, 12), { cell: .26, label: "y: the block's result" });
    for (let c = 0; c < K; c++) { const z = (c - (K - 1) / 2) * 1.2, w = .2 + 1.8 * rnd(d.layer.index * 9 + c); f.B(2.4, 0, z, 4.8, .25, .7, "n"); f.line([[-2.8, .6, 0], [.4, .5, z]], { k: "a", w: .5 + 2 * w, dot: (t * .6 + c * .2) % 1 }); f.B(mix(.6, 4.2, e), .25, z, .5, .3 + .5 * w, .5, "a"); f.text(`× ${w.toFixed(2)}`, 5.6, .6, z, { sz: .28, al: e }); }
    f.text("weights shown for illustration", 1, -.7, K * .6 + .4, { sz: .28, k: "m" });
    return [-6.4, -.8, -K * .6 - .4, 6.4, 2.6, K * .6 + .6];
  },
  sweep(f, t, d) {
    const n = d.o.layers.length, active = d.visits[Math.min(d.visits.length - 1, Math.floor(t * Math.max(5, d.visits.length / 6)))];
    d.o.layers.forEach((l, i) => {
      const on = l.index === active?.layer;
      const x = -5.4 + (i % 16) * .72, z = -2 + Math.floor(i / 16) * 1.1;
      f.B(x, 0, z, .56, on ? 1.1 : .35, .8, on ? "a" : "n", { col: d.color(l), layer: l.index });
    });
    if (active) f.text(`Layer ${active.layer} · pass ${active.pass}`, 0, 2.6, -2, { sz: .38, k: "a" });
    return [-6.2, -.8, -2.8, 6.2, 3, -1.4 + Math.ceil(n / 16) * 1.1];
  },
  stored(f, t, d) {
    const refs = d.op.tensors.slice(0, 5);
    refs.forEach((ref, i) => matrix(f, (i - (refs.length - 1) / 2) * 2.3, 0, ref.part, stDims(ref.shape),
      { w: 1.9, h: 1.1 + .2 * i, k: i === Math.floor(t) % refs.length ? "a" : "n" }));
    return [-6, -.6, -1, 6, 3, 1];
  },
  final(f, t, d) {
    const top = (d.realTop || [["?", .42], ["…", .18], ["…", .11], ["…", .07], ["…", .05]]).slice(0, 5), e = ease(t, 1.4, 2.6);
    vector(f, -5.4, 0, sample(91, 12), { cell: .24, label: "last x, normed" });
    f.pegs(-1.4, 0, 0, 8, 10, .34, i => [.12 + .06 * rnd(i), "n"], { top: .5 }); f.text(`U: ${num(d.o.vocab)} × ${num(d.o.hidden)}`, -1.4, 1.2, -1.8, { sz: .32 }); flow(f, [-3.8, .5, 0], [-2.9, .5, 0], t);
    top.forEach(([s, p], i) => { const x = 1.6 + i * 1.25; f.B(x, 0, 0, .9, .1 + 3 * p / Math.max(top[0][1], .01) * e, .9, i === 0 ? "a" : "n"); f.text(vis(s), x, -.4, .9, { sz: .3 }); f.text(`${(100 * p).toFixed(0)}%`, x, .5 + 3 * p / Math.max(top[0][1], .01) * e, 0, { sz: .28, al: e }); });
    f.text(d.realTop ? "likeliest next tokens in this run" : "probabilities for illustration", 4.1, 4.2, 0, { sz: .3, k: d.realTop ? "a" : "m" });
    return [-7, -.8, -2.2, 8, 4.6, 1.4];
  },
  sample(f, t, d) {
    const toks = d.tokens.slice(-6), next = d.realTop ? d.realTop[0][0] : "next", e = ease(t, .8, 2);
    toks.forEach((k, i) => f.B(-5 + i * 1.3, 0, 1, 1.1, .8, .8, "n", { t: vis(k.text), fs: .34 }));
    f.B(mix(3.8, -5 + toks.length * 1.3, e), Math.sin(e * Math.PI) * 1.6, mix(-2, 1, e), 1.1, .8, .8, "a", { t: vis(next), fs: .34 });
    f.arc([-5 + toks.length * 1.3, 1, 1], [-5, 1, 1], 2.2, { k: "a", al: ease(t, 2, 2.6), dot: (t * .5) % 1 });
    f.text("the whole walk starts again, one token longer", -1, 3.8, 1, { sz: .34 });
    return [-6, -.6, -2.6, 5, 4.2, 2];
  },
};

// ---------------------------------------------------------------- the player
const KIND_COLOR = { norm: null, qkv: "attn", rope: "attn", attend: "attn", attnout: "attn", attention: "attn", linear: "linear", delta: "linear", ssm: "ssm", conv: "other", rwkv: "other", router: "moe", experts: "moe", mlp: "mlp", ngram: "ngram", loop: "other", hc: "other", hcback: "other", add: null };
const cssColor = name => getComputedStyle(document.documentElement).getPropertyValue("--t-" + name).trim() || "#338ced";
const layerColor = l => cssColor(l.kinds.includes("linear attention") ? "linear" : l.kinds.includes("state-space") ? "ssm" : l.kinds.includes("attention") ? "attn" : l.kinds.includes("MoE MLP") ? "moe" : l.kinds.includes("MLP") ? "mlp" : "other");

const F = { i: 0, t: 0, playing: true, speed: 1, pick: {}, text: null, values: null,
  tokens: [], ngram: null, position: null, order: "tour" };

function layerFacts(o, p, li) {
  const l = o.layers.find(x => x.index === li), get = k => { const s = o.settings.find(x => x.key.endsWith("." + k)); return s ? s.value : null; };
  const per = (k, i) => { const v = get(k); if (v == null) return null; const m = String(v).match(/\(per layer/); if (!m) return parseFloat(v); return null; };
  const shape = part => l?.tensors.find(t => t.part === part)?.shape;
  const up = shape("ffn_up.weight"), ex = shape("ffn_up_exps.weight") || shape("ffn_gate_up_exps.weight"), gi = shape("ffn_gate_inp.weight");
  const q = shape("attn_q.weight"), kv = shape("attn_k.weight"), qkv = shape("attn_qkv.weight");
  const hd = per("attention.key_length") || (per("attention.head_count") ? Math.round(o.hidden / per("attention.head_count")) : 64);
  const heads = q ? Math.round(q[0] / hd) : per("attention.head_count") || 8;
  return { index: li, streams: per("hyper_connection.count"), heads, kv: kv ? Math.max(1, Math.round(kv[0] / hd)) : per("attention.head_count_kv") || heads, hd,
    experts: gi ? gi[0] : ex ? ex[0] : null, used: per("expert_used_count") || 2, width: up ? up[0] : 0,
    nrot: per("rope.dimension_count") || hd, ropeBase: per("rope.freq_base"), window: l?.notes.includes("sliding window") ? per("attention.sliding_window") : null,
    kernel: per("ssm.conv_kernel") || per("ple.conv_kernel") || (shape("shortconv.conv.weight") || [])[1], tableRows: (o.storage.globals.find(t => t.name === "per_layer_token_embd.weight") || { shape: [0] }).shape[0], qkv };
}

function buildSteps(o, p) {
  const start = p.pre.map(op => ({ op, layer: null }));
  const steps = [...start];
  const visits = p.visits ?? [];
  if (visits.length) steps.push({ op: { kind: "sweep", title: "The token’s route",
    say: `${visits.length} layer visits in order. Select a layer to inspect its operations.`,
    math: [], tensors: [], status: "metadata" }, layer: null });
  const layerSteps = (ty, li, pass) => {
    const l = o.layers.find(x => x.index === li);
    ty.ops.forEach((op, n) => {
      const tensors = op.tensors.flatMap(ref => {
        const m = ref.name.match(/^blk\.(\d+)\.(.+)$/);
        if (!m) return [ref];
        const tensor = l.tensors.find(x => x.part === m[2]);
        return tensor ? [{ ...tensor, part: ref.part }] : [];
      });
      steps.push({ op: { ...op, tensors }, layer: li, type: ty, n, pass });
    });
  };
  if (F.order === "execution") {
    const layers = new Map(p.types.flatMap(ty => ty.layers.map(i => [i, ty])));
    visits.forEach(({ layer, pass }) => { if (layers.has(layer)) layerSteps(layers.get(layer), layer, pass); });
  } else {
    p.types.forEach(ty => {
      const { layer, pass } = F.pick[ty.key] ?? { layer: ty.layers[0], pass: 1 };
      layerSteps(ty, layer, pass);
    });
  }
  p.post.forEach(op => steps.push({ op, layer: null }));
  return steps;
}

window.STUDY_FILM = F;
STUDY_TABS.splice(1, 0, { id: "film", label: "Film", show(box) {
  const o = ST.o, p = ST.p;
  if (F.path !== o.path) Object.assign(F, { path: o.path, i: 0, t: 0, pick: {}, values: null,
    tokens: [], ngram: null, text: ST.tokText, position: null, order: "tour" });
  box.innerHTML = `<div class="card film-setup">
      <div class="row"><input id="fmText" class="grow" maxlength="300" aria-label="Text the film follows" value="${esc(F.text ?? ST.tokText)}"><button id="fmUse">Tokenize</button>
      ${o.engine.supported ? `<button class="primary" id="fmReal">Measure token flow</button>` : ""}</div>
      <div id="fmTokens" class="row film-tokens" aria-label="Choose an input token"></div>
      <div class="row"><label class="row">Walkthrough <select id="fmOrder"><option value="tour">One layer of each type</option><option value="execution">Every layer in order</option></select></label>
        <label class="row">Jump to <select id="fmLayer" aria-label="Jump to a layer and pass"><option value="">Layer visit…</option></select></label></div>
      <p class="small muted" id="fmNote" aria-live="polite"></p>
    </div>
    <div class="film-stage" tabindex="0" aria-label="Architecture film. Left and right arrows change the step, space plays or pauses."><canvas role="img"></canvas>
      <div class="film-head"><span id="fmWhere"></span><h2 id="fmTitle"></h2></div>
      <div class="film-cap" aria-live="polite"><p id="fmSay"></p></div>
      <div class="film-ctl"><button id="fmPrev" aria-label="Previous step">‹</button><button id="fmPlay" aria-label="Pause">❚❚</button><button id="fmNext" aria-label="Next step">›</button>
        <input id="fmSeek" type="range" min="0" value="0" aria-label="Walkthrough step"><select id="fmSpeed" aria-label="Speed"><option value="0.5">0.5×</option><option value="1">1×</option><option value="2">2×</option></select></div></div>
    <div class="card" id="fmMath"></div>`;
  const $f = id => box.querySelector("#" + id), stage = box.querySelector(".film-stage"), canvas = box.querySelector("canvas"), film = new Film(canvas);
  const dark = () => matchMedia("(prefers-color-scheme: dark)").matches;
  if (matchMedia("(prefers-reduced-motion: reduce)").matches) { F.playing = false; }
  let steps = buildSteps(o, p), last = performance.now(), dirty = true, view = null, drag = null, facts = {}, request = 0;
  const visits = p.visits ?? [];
  const loopPasses = Math.max(1, ...visits.map(v => v.pass));
  $f("fmOrder").value = F.order;
  $f("fmSpeed").value = String(F.speed);
  $f("fmLayer").insertAdjacentHTML("beforeend", visits.map((v, i) =>
    `<option value="${i}">Layer ${v.layer}${loopPasses > 1 ? ` · pass ${v.pass}` : ""}</option>`).join(""));
  $f("fmLayer").disabled = !visits.length;
  F.i = Math.min(F.i, steps.length - 1);
  const position = () => clamp(F.position ?? F.tokens.length - 1, 0, Math.max(F.tokens.length - 1, 0));
  const note = () => {
    const real = F.values;
    $f("fmNote").textContent = real
      ? `Measured ${real.tokens.length} input tokens locally in ${real.seconds}s. Select a token to see the state after it enters each layer. Scene layouts and unlabeled vector bars illustrate the operations.`
      : "The storyboard uses the GGUF’s layer metadata and tensors. Measures are illustrative until a local model pass is available.";
  };
  const dur = s => (4.6 + s.op.say.split(" ").length * .14) / 1;
  const factsFor = li => facts[li] ||= layerFacts(o, p, li);
  function data(s) {
    const li = s.layer ?? p.types[0]?.layers[0] ?? 0;
    const pos = position(), measured = F.values?.positions?.[pos];
    return { o, op: s.op, step: s.n || 0, layer: factsFor(li), position: pos, visits, loopPasses,
      real: measured?.layers[`${li}:${s.pass ?? 1}`], realTop: measured?.top, embedding: F.values?.embedding[pos],
      tokens: F.tokens.length ? F.tokens.slice(0, pos + 1) : [{ text: "…", id: null }],
      ngram: F.ngram?.[pos] ? [F.ngram[pos]] : null, color: layerColor };
  }
  function tower(s) {
    const n = o.layers.length, H = 6, h = H / n;
    film.still = true;
    o.layers.forEach((l, i) => { const on = l.index === s.layer; film.B(on ? -9.2 : -9.6, i * h - 1, on ? .7 : 0, 1.4, h * .92, 1.4, on ? "a" : "m", { col: layerColor(l), layer: l.index }); });
    film.text(`layer ${s.layer}`, -9.4, H - .4, 0, { sz: .36, k: "a" }); film.text(`${n} layers`, -9.4, -1.6, 1, { sz: .3, k: "m" });
  }
  function frame(dt) {
    const s = steps[F.i], wide = film.W >= 620, kind = KIND_COLOR[s.op.kind];
    film.theme(dark(), kind ? cssColor(kind) : cssColor("attn"));
    film.begin(F.t);
    const scene = SCENES[s.op.kind] || SCENES.stored;
    let v = scene(film, F.t, data(s)).slice();
    if (s.layer != null && wide) { tower(s); v[0] = Math.min(v[0], -10.6); v[1] = Math.min(v[1], -1.8); v[4] = Math.max(v[4], 5.8); }
    view = view ? view.map((a, i) => a + (v[i] - a) * Math.min(1, dt * 5)) : v;
    film.camera(view, [12, 66, film.W - 24, film.H - 66 - 128], Math.sin(performance.now() / 2900) * .04 * (F.playing ? 1 : 0));
    film.render();
  }
  function show(i, keepTime) {
    F.i = clamp(i, 0, steps.length - 1); if (!keepTime) F.t = 0; view = null; dirty = true;
    const s = steps[F.i], d = data(s);
    const layer = s.layer != null ? ` · layer ${s.layer} · pass ${s.pass}` : "";
    const token = F.tokens[d.position];
    $f("fmWhere").textContent = `Step ${F.i + 1} of ${steps.length}${layer}` + (token ? ` · token ${d.position + 1} (ID ${token.id})` : "");
    $f("fmTitle").textContent = s.op.title; $f("fmSay").textContent = s.op.say;
    canvas.setAttribute("aria-label", s.op.title + ": " + s.op.say);
    $f("fmSeek").max = steps.length - 1;
    $f("fmSeek").value = F.i;
    $f("fmSeek").setAttribute("aria-valuetext", s.op.title);
    const badge = { source: "Published architecture", names: "Inferred from GGUF", metadata: "GGUF metadata" }[s.op.status];
    $f("fmMath").innerHTML = `<h2>Operation and stored weights${badge ? ` <span class="badge">${badge}</span>` : ""}</h2>
      ${s.op.math.length ? `<div class="st-math">${s.op.math.map(esc).join("\n")}</div>` : ""}
      ${readings(s.op.kind, d)}
      ${s.op.tensors.length ? `<div class="st-scroll"><table class="t"><thead><tr><th>In the formula</th><th>Tensor in the file</th><th>Shape</th><th>Stored as</th><th>File location</th></tr></thead><tbody>${s.op.tensors.map((t, j) => `<tr><td class="mono">${esc(t.part)}</td><td><button class="sm mono" data-fm-tensor="${j}">${esc(t.name)}</button></td><td class="mono">${stDims(t.shape)}</td><td class="mono">${esc(t.type)}</td><td class="small muted">${esc(t.shard)}<br>Byte ${num(t.offset)} · ${fmtBytes(t.bytes)}</td></tr>`).join("")}</tbody></table></div><div class="fm-tensor-values"></div>` : ""}`;
    const details = $f("fmMath"), values = details.querySelector(".fm-tensor-values");
    details.querySelectorAll("[data-fm-tensor]").forEach(button => {
      button.onclick = async () => {
        const ref = s.op.tensors[Number(button.dataset.fmTensor)];
        const from = ref.name === "token_embd.weight" && token ? token.id : 0;
        try {
          values.textContent = "Reading tensor values…";
          const r = await stPost("/api/study/tensor", { path: o.path, name: ref.name, row: from });
          values.innerHTML = `<p class="small muted">${esc(r.name)} · decoded values starting at row ${num(r.row)}</p>
            <div class="st-scroll"><table class="st-values">${r.values.map((row, j) => `<tr><th>${num(r.row + j)}</th>${row.map(v => `<td>${esc(v)}</td>`).join("")}</tr>`).join("")}</table></div>`;
        } catch (e) { values.textContent = e.message; }
      };
    });
  }
  function readings(kind, d) {
    const real = d.real;
    if ((kind === "final" || kind === "sample") && d.realTop) {
      return `<p class="small">Next-token candidates after this prefix</p><div class="row film-tokens">
        ${d.realTop.map(([word, prob, id]) => `<span class="badge"><code>${esc(vis(word))}</code> · ID ${id} · ${(100 * prob).toFixed(2)}%</span>`).join("")}</div>`;
    }
    if (kind === "ngram" && d.ngram) {
      return `<p class="small">GGUF n-gram rows for this token</p><p class="mono small">${d.ngram[0].rows.map(num).join(" · ")}</p>`;
    }
    if (!real) return "";
    const readings = Object.entries(real.norms ?? {}).map(([k, v]) => `${k} ${num(v)}`);
    if ((kind === "router" || kind === "experts") && real.experts) {
      readings.push(...real.experts.ids.map((id, j) => `Expert ${id} × ${real.experts.weights[j]}`));
    }
    if (kind === "attend" && real.attention) {
      readings.push(...real.attention.filter(([, a]) => a > 0).sort((a, b) => b[1] - a[1]).slice(0, 5)
        .map(([i, a]) => `Token ${i + 1} ${vis(d.tokens[i].text)} · ${(100 * a).toFixed(2)}%`));
    }
    if (kind === "mlp" && real.neurons) readings.push(...real.neurons.slice(0, 6).map(([id, v]) => `Neuron ${id} · ${v}`));
    return readings.length ? `<div class="row film-tokens">${readings.map(v => `<span class="badge">${esc(v)}</span>`).join("")}</div>` : "";
  }
  function rebuild(i) {
    steps = buildSteps(o, p); facts = {};
    show(i, false);
  }
  const setPlay = v => { F.playing = v; $f("fmPlay").textContent = v ? "❚❚" : "▶"; $f("fmPlay").setAttribute("aria-label", v ? "Pause" : "Play"); if (!v && F.t < 3) F.t = 3.2; dirty = true; };
  const pickLayer = (li, pass = 1) => {
    const ty = p.types.find(t => t.layers.includes(li));
    if (!ty) return;
    F.pick[ty.key] = { layer: li, pass };
    const at = buildSteps(o, p).findIndex(s => s.layer === li && s.pass === pass);
    rebuild(at < 0 ? 0 : at);
  };

  function tokenButtons() {
    const el = $f("fmTokens");
    el.innerHTML = F.tokens.map((v, i) => `<button class="sm mono" data-pos="${i}" aria-pressed="${i === position()}" title="Token ${i + 1} · ID ${v.id}">${esc(vis(v.text) || "∅")} <small>${v.id}</small></button>`).join("");
    el.querySelectorAll("button").forEach(b => b.onclick = () => {
      F.position = Number(b.dataset.pos);
      el.querySelectorAll("button").forEach(button => button.setAttribute("aria-pressed", button === b));
      show(F.i, true);
    });
  }

  async function tokens() {
    const pending = ++request;
    const text = F.text ?? ST.tokText;
    try {
      const r = await stPost("/api/study/film/input", { path: o.path, text });
      if (!box.isConnected || pending !== request) return;
      F.tokens = r.tokens;
      F.ngram = r.ngram;
      tokenButtons();
      show(F.i, true);
    } catch (e) { if (box.isConnected && pending === request) $f("fmNote").textContent = e.message; }
    dirty = true;
  }
  $f("fmPrev").onclick = () => show(F.i - 1); $f("fmNext").onclick = () => show(F.i + 1);
  $f("fmPlay").onclick = () => { if (!F.playing && F.i === steps.length - 1) show(0); setPlay(!F.playing); };
  $f("fmSpeed").onchange = e => F.speed = +e.target.value;
  $f("fmSeek").oninput = e => show(Number(e.target.value));
  $f("fmOrder").onchange = e => { F.order = e.target.value; rebuild(0); };
  $f("fmLayer").onchange = e => {
    if (e.target.value === "") return;
    const v = visits[Number(e.target.value)];
    pickLayer(v.layer, v.pass);
    e.target.value = "";
  };
  $f("fmUse").onclick = () => {
    Object.assign(F, { text: $f("fmText").value, values: null, ngram: null, tokens: [], position: null });
    note(); tokenButtons(); tokens(); show(0);
  };
  if ($f("fmReal")) $f("fmReal").onclick = async () => {
    const text = $f("fmText").value, pending = ++request;
    const path = o.path;
    try {
      const r = await runTask("Running the model on your text…", "/api/study/film", { path, text });
      if (ST.path !== path || !box.isConnected || pending !== request) return;
      Object.assign(F, { values: r, tokens: r.tokens, text, ngram: r.ngram, position: null });
      note(); tokenButtons(); show(F.i);
    } catch (e) { toast(e.message, true); }
  };
  stage.onkeydown = e => { if (/^(INPUT|SELECT)$/.test(e.target.tagName)) return; if (e.key === "ArrowRight") show(F.i + 1); else if (e.key === "ArrowLeft") show(F.i - 1); else if (e.key === " " && e.target.tagName !== "BUTTON") { e.preventDefault(); $f("fmPlay").click(); } };
  canvas.onpointerdown = e => { drag = [e.clientX, e.clientY, film.dy, film.dp, false]; canvas.setPointerCapture(e.pointerId); };
  canvas.onpointermove = e => { if (!drag) return; if (Math.abs(e.clientX - drag[0]) + Math.abs(e.clientY - drag[1]) > 4) drag[4] = true; film.dy = clamp(drag[2] - (e.clientX - drag[0]) * .006, -1.7, .8); film.dp = clamp(drag[3] + (e.clientY - drag[1]) * .004, -.35, .7); dirty = true; };
  canvas.onpointerup = e => { if (drag && !drag[4]) { const r = canvas.getBoundingClientRect(), x = e.clientX - r.left, y = e.clientY - r.top; const hit = [...film.hits].reverse().find(h => x >= h[0] && x <= h[1] && y >= h[2] && y <= h[3]); if (hit) pickLayer(hit[4]); } drag = null; };
  canvas.onpointercancel = () => drag = null;
  const fit = () => { const r = stage.getBoundingClientRect(); if (!r.width) return; film.size(r.width, r.height, Math.min(2, devicePixelRatio || 1)); view = null; dirty = true; };
  const observer = new ResizeObserver(fit);
  observer.observe(stage);
  function tick(now) {
    if (!canvas.isConnected) { observer.disconnect(); return; }
    requestAnimationFrame(tick);
    const dt = Math.min(.05, (now - last) / 1000 || 0); last = now;
    if (!film.W || (!F.playing && !dirty && !drag)) return;
    if (F.playing) F.t += dt * F.speed;
    dirty = false; frame(dt);
    if (F.playing && F.t >= dur(steps[F.i])) { if (F.i < steps.length - 1) show(F.i + 1); else setPlay(false); }
  }
  note(); fit(); rebuild(F.i); setPlay(F.playing); tokenButtons();
  if (!F.values) tokens();
  requestAnimationFrame(tick);
  F.seek = (i, t) => { setPlay(false); show(i); F.t = t; view = null; fit(); frame(0); return steps.map(s => s.op.kind); };
} });
})();
