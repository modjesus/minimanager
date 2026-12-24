/* MiniManager, your own miniature: finds all its parts before you touch it.
   The finder is asked about many places, on the whole model and then close up on each half of it.
   Its overlapping answers are fitted together into one clean jigsaw, and the joins are pulled on to
   the real edges in the photo. Pure sums: it also runs outside the app, for testing. */
const PN = 256;   /* the finder's own small size */

/* ----- jigsaw tools. Every map is W by H ----- */
function patches(m, W, H, on){
  const L = new Int32Array(W * H), B = [null], Q = new Int32Array(W * H); for (let s = 0; s < L.length; s++){ if (L[s] || !on(s)) continue; const v = m[s], id = B.length; let a = 0, z = 0; Q[z++] = s; L[s] = id;
    while (a < z){ const p = Q[a++], x = p % W; if (x && !L[p - 1] && m[p - 1] === v && on(p - 1)){ L[p - 1] = id; Q[z++] = p - 1; } if (x < W - 1 && !L[p + 1] && m[p + 1] === v && on(p + 1)){ L[p + 1] = id; Q[z++] = p + 1; } if (p >= W && !L[p - W] && m[p - W] === v && on(p - W)){ L[p - W] = id; Q[z++] = p - W; } if (p < L.length - W && !L[p + W] && m[p + W] === v && on(p + W)){ L[p + W] = id; Q[z++] = p + W; } }
    B.push({ n:z, v }); } return { L, B };
}
/* a shape is kept as small as it is: { x, y, w, h, m, n }, where it sits on the map and its own dots */
function trim(x, y, w, h, m){ let x0 = w, y0 = h, x1 = -1, y1 = -1, n = 0; for (let v = 0, i = 0; v < h; v++) for (let u = 0; u < w; u++, i++) if (m[i]){ n++; if (u < x0) x0 = u; if (u > x1) x1 = u; if (v < y0) y0 = v; if (v > y1) y1 = v; } if (!n) return null; const W = x1 - x0 + 1, H = y1 - y0 + 1; if (W === w && H === h) return { x, y, w, h, m, n }; const o = new Uint8Array(W * H); for (let v = 0; v < H; v++) o.set(m.subarray((v + y0) * w + x0, (v + y0) * w + x0 + W), v * W); return { x:x + x0, y:y + y0, w:W, h:H, m:o, n }; }
const meet = (a, b) => { const x0 = Math.max(a.x, b.x), y0 = Math.max(a.y, b.y), x1 = Math.min(a.x + a.w, b.x + b.w), y1 = Math.min(a.y + a.h, b.y + b.h); let n = 0; for (let y = y0; y < y1; y++){ let i = (y - a.y) * a.w + x0 - a.x, j = (y - b.y) * b.w + x0 - b.x; for (let x = x0; x < x1; x++, i++, j++) if (a.m[i] && b.m[j]) n++; } return n; };
const eachDot = (s, W, f) => { for (let y = 0, i = 0; y < s.h; y++){ let j = (y + s.y) * W + s.x; for (let x = 0; x < s.w; x++, i++, j++) if (s.m[i]) f(j); } };
/* one answer made solid: its main piece, no specks, no pinholes. null when it is not a thing */
function solid(a, S, W, o){
  if (!a || a.n < o.min) return null; const w = a.w + 2, h = a.h + 2, m = new Uint8Array(w * h), on = new Uint8Array(w * h); let n = 0; for (let y = 0; y < a.h; y++) for (let x = 0; x < a.w; x++){ const i = (y + 1) * w + x + 1, s = S[(y + a.y) * W + x + a.x]; on[i] = s; if (s && a.m[y * a.w + x]){ m[i] = 1; n++; } } if (n < o.min) return null;
  const A = patches(m, w, h, i => m[i]); let big = 0; for (let i = 1; i < A.B.length; i++) big = Math.max(big, A.B[i].n); if (big < n * o.main) return null; for (let i = 0; i < m.length; i++) if (m[i] && A.B[A.L[i]].n < big * .25) m[i] = 0;
  const G = patches(m, w, h, i => !m[i]), hole = Math.max(o.min * .5, big * .03), out = G.L[0]; for (let i = 0; i < m.length; i++) if (!m[i] && on[i] && G.L[i] !== out && G.B[G.L[i]].n < hole) m[i] = 1;
  n = 0; let rim = 0; for (let i = w; i < m.length - w; i++) if (m[i]){ n++; if (!m[i - 1] || !m[i + 1] || !m[i - w] || !m[i + w]) rim++; } return n < o.min || (rim > n * .4 && rim * rim / n > o.sponge) ? null : trim(a.x - 1, a.y - 1, w, h, m);   /* all edge and no middle: a sponge is not a thing */
}
const PART_RULES = { q:.76, st:.7, min:.0014, big:.5, main:.7, sponge:80, dup:.78, vote:.04, least:0 };
/* A: shapes with { q, st, near }, all on one map. S: where the model is. Gives the jigsaw, and the groups the finder saw as one thing */
function jigsaw(A, S, W, H, rules){
  const o = Object.assign({}, PART_RULES, rules); let all = 0; for (const v of S) all += v ? 1 : 0; o.min = Math.max(12, all * o.min); const G = [];
  for (const k of A){ if (k.q < o.q || k.st < o.st) continue; const s = k.s === undefined ? (k.s = solid(k.a, S, W, o)) : k.s; if (!s || s.n > all * o.big) continue; G.push(Object.assign({ v:k.q + .5 * k.st + (k.near ? .05 : 0), votes:1 }, s)); }
  G.sort((a, b) => b.v - a.v); const U = [];
  for (const g of G){ let d = null; for (const u of U){ if (u.n * o.dup > g.n || g.n * o.dup > u.n || g.x > u.x + u.w || u.x > g.x + g.w || g.y > u.y + u.h || u.y > g.y + g.h) continue; const c = meet(g, u); if (c / (g.n + u.n - c) > o.dup){ d = u; break; } } if (d) d.votes++; else U.push(g); }
  for (const u of U) u.w8 = u.v + o.vote * Math.min(5, u.votes);
  /* small on top of large. One that would only bite a lump out of a better one is left out */
  U.sort((a, b) => b.n - a.n); let id = new Int16Array(W * H); const used = [null];
  for (const u of U){ if (u.w8 < o.least) continue; const over = new Map(); eachDot(u, W, i => over.set(id[i], (over.get(id[i]) || 0) + 1)); let no = false; for (const [k, c] of over){ if (!k) continue; const p = used[k]; if (c > p.left * .1 && c < p.left * .9 && c < u.n * .85 && c > u.n * .2 && u.w8 < p.w8){ no = true; break; } } if (no) continue;
    const k = used.length; used.push(u); u.left = 0; eachDot(u, W, i => { if (id[i]) used[id[i]].left--; id[i] = k; u.left++; }); }
  id = joinUp(id, S, W, H, o.min); return { id, groups:groupsOf(id, U, W, H, all), U };
}
/* every loose bit is a piece of its own; the tiny ones join the neighbour they touch most */
function joinUp(id, S, W, H, min){
  for (let t = 0; t < 14; t++){ const B = patches(id, W, H, i => S[i]), near = B.B.map(() => null); let small = 0; for (let i = 0; i < id.length; i++){ const l = B.L[i]; if (!l || B.B[l].n >= min) continue; const m = near[l] || (near[l] = new Map()), x = i % W; for (const j of [x ? i - 1 : -1, x < W - 1 ? i + 1 : -1, i - W, i + W]) if (j >= 0 && j < id.length && B.L[j] && B.L[j] !== l) m.set(B.L[j], (m.get(B.L[j]) || 0) + 1); }
    const to = new Int32Array(B.B.length); near.forEach((m, l) => { if (!m) return; let b = 0, k = 0; for (const [j, c] of m){ const s = c + (B.B[j].n >= min ? 1e5 : 0); if (s > b){ b = s; k = j; } } if (k){ to[l] = k; small++; } }); const out = new Int32Array(id.length); for (let i = 0; i < id.length; i++){ let l = B.L[i]; if (!l) continue; if (to[l] && !(to[to[l]] === l && to[l] < l)) l = to[l]; out[i] = l; } id = out; if (!small) break; }
  const B = patches(id, W, H, i => S[i]), rank = B.B.map((b, i) => i).slice(1).sort((a, b) => B.B[b].n - B.B[a].n), no = new Int16Array(B.B.length); rank.forEach((l, k) => { no[l] = k < 250 ? k + 1 : 0; }); const o = new Int16Array(id.length); for (let i = 0; i < o.length; i++) o[i] = no[B.L[i]]; return o;
}
/* which pieces make up each bigger thing the finder saw: what "Bigger" and "Smaller" step through */
function groupsOf(id, U, W, H, all){
  let n = 0; for (const v of id) if (v > n) n = v; const size = new Float32Array(n + 1); for (const v of id) size[v]++; const seen = new Set(), out = [];
  for (const u of U){ const c = new Float32Array(n + 1); eachDot(u, W, i => c[id[i]]++); const P = []; let sum = 0, inn = 0; for (let p = 1; p <= n; p++) if (c[p] > size[p] * .6){ P.push(p); sum += size[p]; inn += c[p]; } if (P.length < 2 || inn / (u.n + sum - inn) < .8 || sum > all * .8) continue; const key = P.join(); if (seen.has(key)) continue; seen.add(key); out.push({ P, n:sum }); }
  return out.sort((a, b) => a.n - b.n).map(g => g.P);
}

/* ----- the jigsaw at the Studio's size, with its joins on the real edges ----- */
function soften(a, w, h, r){
  const t = new Float32Array(a.length), o = new Float32Array(a.length), k = 1 / (2 * r + 1);
  for (let y = 0; y < h; y++){ const b = y * w; let s = a[b] * r; for (let x = 0; x <= r; x++) s += a[b + Math.min(w - 1, x)]; for (let x = 0; x < w; x++){ t[b + x] = s * k; s += a[b + Math.min(w - 1, x + r + 1)] - a[b + Math.max(0, x - r)]; } }
  const s = new Float32Array(w); for (let y = -r; y <= r; y++){ const b = Math.min(h - 1, Math.max(0, y)) * w; for (let x = 0; x < w; x++) s[x] += t[b + x]; } for (let y = 0; y < h; y++){ const b = y * w, i = Math.min(h - 1, y + r + 1) * w, j = Math.max(0, y - r) * w; for (let x = 0; x < w; x++){ o[b + x] = s[x] * k; s[x] += t[i + x] - t[j + x]; } } return o;
}
function boxesOf(id, w, h){ let n = 0; for (const v of id) if (v > n) n = v; const B = []; for (let i = 0; i <= n; i++) B.push([w, h, -1, -1]); for (let y = 0, i = 0; y < h; y++) for (let x = 0; x < w; x++, i++){ const b = B[id[i]]; if (x < b[0]) b[0] = x; if (y < b[1]) b[1] = y; if (x > b[2]) b[2] = x; if (y > b[3]) b[3] = y; } return B; }
/* every piece, blown up softly; the strongest one wins each dot */
function enlarge(id, W, H, w, h){
  const sx = w / W, sy = h / H, best = new Float32Array(w * h), out = new Uint8Array(w * h);
  boxesOf(id, W, H).forEach((b, p) => { if (!p || b[2] < 0) return; const x0 = Math.max(0, b[0] - 3), y0 = Math.max(0, b[1] - 3), x1 = Math.min(W - 1, b[2] + 3), y1 = Math.min(H - 1, b[3] + 3), bw = x1 - x0 + 1, bh = y1 - y0 + 1; let a = new Float32Array(bw * bh); for (let y = 0; y < bh; y++) for (let x = 0; x < bw; x++) a[y * bw + x] = id[(y + y0) * W + x + x0] === p ? 1 : 0; a = soften(soften(a, bw, bh, 1), bw, bh, 1);
    const X1 = Math.min(w, Math.ceil((x1 + 1) * sx)), Y1 = Math.min(h, Math.ceil((y1 + 1) * sy)); for (let y = Math.floor(y0 * sy); y < Y1; y++){ const v = Math.max(0, Math.min(bh - 1.001, (y + .5) / sy - .5 - y0)), j = v | 0, g = v - j; for (let x = Math.floor(x0 * sx); x < X1; x++){ const u = Math.max(0, Math.min(bw - 1.001, (x + .5) / sx - .5 - x0)), i = u | 0, f = u - i, k = j * bw + i, c = (a[k] * (1 - f) + a[k + 1] * f) * (1 - g) + (a[k + bw] * (1 - f) + a[k + bw + 1] * f) * g, q = y * w + x; if (c > best[q]){ best[q] = c; out[q] = p; } } } });
  return out;
}
/* how sharply the picture changes at each dot, evened out so that an edge in shadow counts as much as one in the light */
function edgeMap(g, w, h){
  const s = soften(soften(g, w, h, 1), w, h, 1), o = new Float32Array(w * h); for (let y = 1; y < h - 1; y++) for (let x = 1; x < w - 1; x++){ const i = y * w + x, a = s[i + 1] - s[i - 1] + .5 * (s[i + 1 + w] - s[i - 1 + w] + s[i + 1 - w] - s[i - 1 - w]), b = s[i + w] - s[i - w] + .5 * (s[i + w + 1] - s[i - w + 1] + s[i + w - 1] - s[i - w - 1]); o[i] = Math.sqrt(a * a + b * b); }
  const m = soften(o, w, h, 24); for (let i = 0; i < o.length; i++) o[i] = Math.min(200, o[i] / (m[i] + .016) * 60); return o;
}
/* the joins let go, and the pieces grow back towards each other from their middles: they meet where the picture changes most */
function snap(L, G, w, h, R, pull){
  const n = w * h, d = new Uint8Array(n).fill(255), deep = new Uint8Array(256); let q = [];
  for (let y = 0, i = 0; y < h; y++) for (let x = 0; x < w; x++, i++){ const p = L[i]; if (p && ((x < w - 1 && L[i + 1] && L[i + 1] !== p) || (x && L[i - 1] && L[i - 1] !== p) || (y < h - 1 && L[i + w] && L[i + w] !== p) || (y && L[i - w] && L[i - w] !== p))){ d[i] = 0; q.push(i); } }
  for (let r = 1; r <= R; r++){ const nx = []; for (const i of q){ const x = i % w; if (x && d[i - 1] === 255 && L[i - 1]){ d[i - 1] = r; nx.push(i - 1); } if (x < w - 1 && d[i + 1] === 255 && L[i + 1]){ d[i + 1] = r; nx.push(i + 1); } if (i >= w && d[i - w] === 255 && L[i - w]){ d[i - w] = r; nx.push(i - w); } if (i < n - w && d[i + w] === 255 && L[i + w]){ d[i + w] = r; nx.push(i + w); } } q = nx; }
  for (let i = 0; i < n; i++) if (L[i] && d[i] > deep[L[i]]) deep[L[i]] = d[i];
  const out = new Uint8Array(n), free = new Uint8Array(n), B = Array.from({ length:300 }, () => []); for (let i = 0; i < n; i++) if (L[i]){ const m = deep[L[i]]; /* a thin piece keeps its spine */ if (d[i] < R && !(m <= R && d[i] >= Math.max(1, m * .6))) free[i] = 1; else out[i] = L[i]; }
  const go = (j, p, c) => { if (free[j] && !out[j]) B[Math.min(299, Math.max(c, G[j] + (L[j] !== p ? pull * (d[j] + 1) : 0)) | 0)].push(j, p); }, spread = (i, p, c) => { const x = i % w; if (x) go(i - 1, p, c); if (x < w - 1) go(i + 1, p, c); if (i >= w) go(i - w, p, c); if (i < n - w) go(i + w, p, c); };
  for (let i = 0; i < n; i++) if (out[i] && d[i] < 255) spread(i, out[i], 0); for (let c = 0; c < 300; c++){ const b = B[c]; for (let k = 0; k < b.length; k += 2){ const i = b[k]; if (out[i]) continue; out[i] = b[k + 1]; spread(i, b[k + 1], c); } }
  for (let i = 0; i < n; i++) if (L[i] && !out[i]) out[i] = L[i]; return out;
}
/* the wobble taken out of the joins */
function smooth(L, w, h, r){
  const best = new Float32Array(w * h), out = new Uint8Array(w * h);
  boxesOf(L, w, h).forEach((b, p) => { if (!p || b[2] < 0) return; const m = 2 * r + 1, x0 = Math.max(0, b[0] - m), y0 = Math.max(0, b[1] - m), x1 = Math.min(w - 1, b[2] + m), y1 = Math.min(h - 1, b[3] + m), W = x1 - x0 + 1, H = y1 - y0 + 1; let a = new Float32Array(W * H); for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) a[y * W + x] = L[(y + y0) * w + x + x0] === p ? 1 : 0; a = soften(soften(a, W, H, r), W, H, r); for (let y = 0; y < H; y++) for (let x = 0; x < W; x++){ const q = (y + y0) * w + x + x0; if (L[q] && a[y * W + x] > best[q]){ best[q] = a[y * W + x]; out[q] = p; } } }); return out;
}
/* dots of the model that no piece reached: the nearest piece takes them */
function fillIn(M, on, w, h){ let q = []; for (let i = 0; i < M.length; i++) if (M[i]) q.push(i); while (q.length){ const nx = []; for (const i of q){ const x = i % w, p = M[i]; if (x && !M[i - 1] && on(i - 1)){ M[i - 1] = p; nx.push(i - 1); } if (x < w - 1 && !M[i + 1] && on(i + 1)){ M[i + 1] = p; nx.push(i + 1); } if (i >= w && !M[i - w] && on(i - w)){ M[i - w] = p; nx.push(i - w); } if (i < M.length - w && !M[i + w] && on(i + w)){ M[i + w] = p; nx.push(i + w); } } q = nx; } return M; }

/* ----- asking. Runs by itself in the background, and stops when its copy is closed ----- */
/* first an even spread over the model, then again and again into the middle of whatever is not settled yet.
   n: how many of each. win: how wide a piece of the picture each one looks at, in steps of 16 dots. wide: and when a part does not fit in that */
const PLAN = { whole:{ n:44, more:16, win:40 }, close:{ n:150, more:60, win:26, wide:48 } };
/* how deep inside its own region each place is */
function depth(L, W, H){ const d = new Float32Array(W * H); for (let y = 1; y < H - 1; y++) for (let x = 1; x < W - 1; x++){ const i = y * W + x, l = L[i]; if (l) d[i] = Math.min(L[i - 1] === l ? d[i - 1] + 1 : .5, L[i - W] === l ? d[i - W] + 1 : .5, L[i - W - 1] === l ? d[i - W - 1] + 1.41 : .7, L[i - W + 1] === l ? d[i - W + 1] + 1.41 : .7); } for (let y = H - 2; y > 0; y--) for (let x = W - 2; x > 0; x--){ const i = y * W + x, l = L[i]; if (l) d[i] = Math.min(d[i], L[i + 1] === l ? d[i + 1] + 1 : .5, L[i + W] === l ? d[i + W] + 1 : .5, L[i + W + 1] === l ? d[i + W + 1] + 1.41 : .7, L[i + W - 1] === l ? d[i + W - 1] + 1.41 : .7); } return d; }
/* go(x, y) asks there and gives back the answers worth keeping. S: the model. */
async function askAll(S, all, plan, go){
  const lab = new Int32Array(PN * PN), size = new Float32Array(PN * PN).fill(1e6), near = new Float32Array(PN * PN).fill(1e4); let id = 0, n = 0;
  const at = async (x, y) => { const K = (await go(x, y)).filter(k => k.q > .8 && k.st > .75).sort((a, b) => b.n - a.n); n++; for (let v = Math.max(0, y - 40); v < Math.min(PN, y + 40); v++) for (let u = Math.max(0, x - 40); u < Math.min(PN, x + 40); u++){ const q = Math.sqrt((u - x) ** 2 + (v - y) ** 2); if (q < near[v * PN + u]) near[v * PN + u] = q; }
    for (const k of K){ id++; for (let v = 0, i = 0; v < k.k; v++){ let j = (v + k.y) * PN + k.x; for (let u = 0; u < k.k; u++, i++, j++) if (k.z[i] > 0 && k.n < size[j] * .95){ size[j] = k.n; lab[j] = id; } } } };
  const st = Math.max(3, Math.sqrt(all / plan.n)); for (let y = st / 2, r = 0; y < PN; y += st, r++) for (let x = r & 1 ? st : st / 2; x < PN; x += st) if (S[(y | 0) * PN + (x | 0)]) await at(x | 0, y | 0);
  for (let c = 0; c < plan.more; c += 4){ const d = depth(patches(lab, PN, PN, i => S[i]).L, PN, PN), Q = []; for (let k = 0; k < 4; k++){ let b = 1.5, i = -1; for (let j = 0; j < d.length; j++){ const v = Math.min(d[j], near[j] * .6); if (v > b && !Q.some(q => (q[0] - j % PN) ** 2 + (q[1] - (j / PN | 0)) ** 2 < 49)){ b = v; i = j; } } if (i < 0) break; Q.push([i % PN, i / PN | 0]); } if (!Q.length) break; for (const q of Q) await at(q[0], q[1]); }
  return n;
}
/* which close looks to take: squares over the model, top first */
function tilesOf(b){ const [x, y, w, h] = b, L = Math.max(w, h), s = Math.max(L * .56, Math.min(w, h) > L * .74 ? 0 : Math.min(w, h)), nx = w > s * 1.06 ? 2 : 1, ny = h > s * 1.06 ? 2 : 1, T = []; for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) T.push({ x:nx > 1 ? x + i * (w - s) : x, y:ny > 1 ? y + j * (h - s) : y, w:Math.min(w, s), h:Math.min(h, s) }); return T; }
/* one answer, kept small, if it is worth keeping. t: where that picture sits. S: the model at the finder's size there.
   part: it runs off the side of what was being looked at, so there is more of it */
function keepAnswer(x, S, t, all){
  const K = x.k, W = Math.min(PN, Math.ceil(t.pw / 4)), H = Math.min(PN, Math.ceil(t.ph / 4)), L = x.x > 0, T = x.y > 0, R = x.x + K < W, B = x.y + K < H; let n = 0, out = 0, a = 0, b = 0, off = 0, gone = 0; if (x.q < .7) return null;
  for (let y = 0; y < K; y++) for (let u = 0; u < K; u++){ const v = x.z[y * K + u]; if (v <= -1) continue; const X = u + x.x, Y = y + x.y; if (X >= W || Y >= H) continue; if (!S[Y * PN + X]){ if (v > 0) out++; continue; } b++; if (v > 1) a++; if (v > 0){ n++; if ((u < 1 && L) || (y < 1 && T) || (u > K - 2 && R) || (y > K - 2 && B)) off++; if ((X < 2 && t.cut[0]) || (Y < 2 && t.cut[1]) || (X > W - 3 && t.cut[2]) || (Y > H - 3 && t.cut[3])) gone++; } }
  const st = b ? a / b : 0; if (n < 14 || st < .66 || out > n * .5 || gone > 3 || n > all * .86) return null; const z = new Int8Array(K * K); for (let i = 0; i < z.length; i++) z[i] = Math.max(-127, Math.min(127, x.z[i] * 12)); return { z, k:K, x:x.x, y:x.y, n, q:x.q, st, t, part:off > 3 };
}
/* is this part of something already known? Compared only where p could see */
function known(p, A){ for (const a of A){ let i = 0, u = 0; for (let y = 1; y < p.k; y += 3){ const Y = y + p.y - a.y; for (let x = 1; x < p.k; x += 3){ const X = x + p.x - a.x, v = p.z[y * p.k + x] > 0, w = X >= 0 && Y >= 0 && X < a.k && Y < a.k && a.z[Y * a.k + X] > 0; if (v && w) i++; if (v || w) u++; } } if (u && i / u > .78) return true; } return false; }
/* an answer moved on to the jigsaw's own map. g: where the model sits in the working picture, W by H */
function onto(k, g, W, H){
  const t = k.t, K = k.k, X = v => (v * 4 / t.f + t.x - g.x) / g.w * W, Y = v => (v * 4 / t.f + t.y - g.y) / g.h * H, x0 = Math.max(0, Math.floor(X(k.x))), y0 = Math.max(0, Math.floor(Y(k.y))), x1 = Math.min(W, Math.ceil(X(k.x + K))), y1 = Math.min(H, Math.ceil(Y(k.y + K))), w = x1 - x0, h = y1 - y0; if (w < 1 || h < 1) return null; const m = new Uint8Array(w * h);
  for (let y = 0; y < h; y++){ const v = Math.max(0, Math.min(K - 1.01, ((y + y0 + .5) * g.h / H + g.y - t.y) * t.f / 4 - .5 - k.y)), b = v | 0, q = v - b; for (let x = 0; x < w; x++){ const u = Math.max(0, Math.min(K - 1.01, ((x + x0 + .5) * g.w / W + g.x - t.x) * t.f / 4 - .5 - k.x)), a = u | 0, f = u - a, i = b * K + a; if ((k.z[i] * (1 - f) + k.z[i + 1] * f) * (1 - q) + (k.z[i + K] * (1 - f) + k.z[i + K + 1] * f) * q > 0) m[y * w + x] = 1; } } return trim(x0, y0, w, h, m);
}
/* everything known so far, as pieces at the Studio's size.
   A: answers. g: the model's box. S: the model on the jigsaw's map. E: edges at w by h. on: is this dot model? */
/* a crumb: a little piece shut inside one other, with nothing much at its edge. It is noise, and belongs to what is round it */
function crumbs(M, E, W, H, groups){
  let K = 0, all = 0; for (const v of M) if (v){ all++; if (v > K) K = v; } if (K < 4) return groups; const size = new Uint32Array(K + 1), B = Array.from({ length:K + 1 }, () => [W, H, 0, 0]); for (let y = 0, i = 0; y < H; y++) for (let x = 0; x < W; x++, i++){ const p = M[i]; if (!p) continue; size[p]++; const b = B[p]; if (x < b[0]) b[0] = x; if (y < b[1]) b[1] = y; if (x > b[2]) b[2] = x; if (y > b[3]) b[3] = y; }
  const to = Array.from({ length:K + 1 }, (_, i) => i); let gone = 0;
  for (let p = 1; p <= K; p++){ if (!size[p] || size[p] > all * .012) continue; const [x0, y0, x1, y1] = B[p], n = new Map(); let t = 0, e = 0; if (x0 < 14 || y0 < 14 || x1 > W - 15 || y1 > H - 15) continue;
    for (let y = y0; y <= y1; y++) for (let x = x0; x <= x1; x++){ const i = y * W + x; if (M[i] !== p) continue; let hit = 0; for (const d of [-1, 1, -W, W]) if (M[i + d] !== p){ n.set(M[i + d], (n.get(M[i + d]) || 0) + 1); t++; hit = 1; } if (hit) { let m = 0; for (let v = -2; v <= 2; v++) for (let u = -2; u <= 2; u++) m = Math.max(m, E[i + v * W + u]); e += m; n.edge = (n.edge || 0) + 1; } }
    let q = 0, c = 0; for (const [k, v] of n) if (v > c){ c = v; q = k; } if (!q || c < t * .93) continue; e /= n.edge;
    /* the same measure in what is round it, 8 to 14 steps away */
    let r = 0, m = 0; for (let y = y0 - 14; y <= y1 + 14; y += 2) for (let x = x0 - 14; x <= x1 + 14; x += 2){ const i = y * W + x; if (M[i] !== q) continue; const dx = Math.max(x0 - x, x - x1, 0), dy = Math.max(y0 - y, y - y1, 0); if (Math.max(dx, dy) < 7) continue; let k = 0; if (x > 2 && y > 2 && x < W - 3 && y < H - 3) for (let v = -2; v <= 2; v++) for (let u = -2; u <= 2; u++) k = Math.max(k, E[i + v * W + u]); r += k; m++; }
    if (m < 8) continue; r /= m;
    if (e < Math.max(r * 1.25, 76) || size[p] < all * .0004){ to[p] = q; gone++; } }
  if (!gone) return groups; const nu = new Uint8Array(K + 1); let k = 0; for (let p = 1; p <= K; p++) if (to[p] === p && size[p]) nu[p] = ++k; for (let p = 1; p <= K; p++) if (to[p] !== p){ let q = to[p], g = 0; while (to[q] !== q && g++ < 9) q = to[q]; nu[p] = nu[q]; } const live = new Set(); for (let p = 1; p <= K; p++) if (to[p] === p) live.add(p);
  for (let i = 0; i < M.length; i++) M[i] = nu[M[i]]; crumbs.n = k; return groups.map(g => g.filter(p => live.has(p)).map(p => nu[p]).filter(Boolean)).filter(g => g.length);
}
function piecesOf(A, g, S, W, H, E, w, h, on, rules){
  for (const k of A){ if (k.a === undefined) k.a = onto(k, g, W, H); k.near = k.t.near; } const J = (rules && rules.fit || jigsaw)(A, S, W, H, rules);
  let M = enlarge(J.id, W, H, w, h); for (let i = 0; i < M.length; i++) if (!on(i)) M[i] = 0; fillIn(M, on, w, h); M = smooth(snap(M, E, w, h, 10, 4), w, h, 2); const groups = crumbs(M, E, w, h, J.groups); return { map:M, groups, n:M.reduce((a, v) => v > a ? v : a, 0), id:J.id };
}
const mapSize = (w, h) => { const k = 384 / Math.max(w, h); return [Math.max(8, Math.round(w * k)), Math.max(8, Math.round(h * k))]; };
/* ----- one piece, split along its own creases. The finder is not needed for this: gaps show as thin dark lines -----
   g: the light, w by h. m: the piece. Gives a map of 1, 2, 3 ... , or null when there is nothing to split */
function creases(g, m, w, h, most = 14, least = .085){
  let total = 0; for (const v of m) total += v ? 1 : 0; if (total < 120) return null; const n = w * h, a = soften(g, w, h, 1), l = new Float32Array(n), S = new Float32Array(n); for (let i = 0; i < n; i++) l[i] = Math.log(a[i] + .04);
  for (let y = 1; y < h - 1; y++) for (let x = 1; x < w - 1; x++){ const i = y * w + x; if (!m[i]) continue; let v = 0; for (const r of [2, 3, 5]) for (const [dx, dy] of [[r, 0], [0, r], [Math.round(r * .71), Math.round(r * .71)], [Math.round(r * .71), -Math.round(r * .71)]]){ if (x < dx || x + dx >= w || y < Math.abs(dy) || y + Math.abs(dy) >= h) continue; const j = dy * w + dx, d = Math.min(l[i + j], l[i - j]) - l[i]; if (d > v) v = d; }
    const gx = (l[i + 1] - l[i - 1]) * .5, gy = (l[i + w] - l[i - w]) * .5; S[i] = Math.min(.5, v) * 1.6 + Math.min(.15, Math.sqrt(gx * gx + gy * gy)) * 1.2; }
  const T = soften(soften(S, w, h, 1), w, h, 1), L = new Int32Array(n), B = Array.from({ length:256 }, () => []); let c = 0; const lev = i => Math.min(255, T[i] * 420 | 0);
  for (let y = 2; y < h - 2; y++) for (let x = 2; x < w - 2; x++){ const i = y * w + x; if (!m[i]) continue; const t = T[i]; let low = 1; for (let v = -2; v <= 2 && low; v++) for (let u = -2; u <= 2; u++){ const j = i + v * w + u; if (m[j] && (T[j] < t || (T[j] === t && j < i))){ low = 0; break; } } if (low) L[i] = ++c; }
  if (c < 2) return null; const spread = (i, k, z) => { const x = i % w; for (const j of [x ? i - 1 : -1, x < w - 1 ? i + 1 : -1, i - w, i + w]) if (j >= 0 && j < n && m[j] && !L[j]) B[Math.max(z, lev(j))].push(j, k); };
  for (let i = 0; i < n; i++) if (L[i]) spread(i, L[i], 0); for (let z = 0; z < 256; z++){ const b = B[z]; for (let k = 0; k < b.length; k += 2) if (!L[b[k]]){ L[b[k]] = b[k + 1]; spread(b[k], b[k + 1], z); } }
  /* the weakest joins go first, and scraps go to whoever they touch */
  const size = new Float64Array(c + 1), near = Array.from({ length:c + 1 }, () => new Map()), up = Int32Array.from({ length:c + 1 }, (_, i) => i); for (let i = 0; i < n; i++) size[L[i]]++; const add = (p, q, s, k) => { const o = near[p].get(q); if (o){ o[0] += s; o[1] += k; } else near[p].set(q, [s, k]); };
  for (let i = 0; i < n; i++){ const p = L[i]; if (!p) continue; const x = i % w; for (const j of [x < w - 1 ? i + 1 : -1, i + w < n ? i + w : -1]){ if (j < 0) continue; const q = L[j]; if (q && q !== p){ const s = Math.max(S[i], S[j]); add(p, q, s, 1); add(q, p, s, 1); } } }
  let left = 0; for (let p = 1; p <= c; p++) if (size[p]) left++; const scrap = Math.max(16, total * .02), cost = (p, q, o) => { const s = Math.min(size[p], size[q]); return o[0] / o[1] * Math.min(1, (s / (total * .06)) ** .35) * (s < scrap ? s / scrap : 1); };
  for (;;){ let b = 1e9, bp = 0, bq = 0; for (let p = 1; p <= c; p++) for (const [q, o] of near[p]) if (p < q){ const v = cost(p, q, o); if (v < b){ b = v; bp = p; bq = q; } } if (!bp || (left <= most && b > least)) break; up[bq] = bp; size[bp] += size[bq]; for (const [q, o] of near[bq]){ near[q].delete(bq); if (q !== bp){ add(bp, q, o[0], o[1]); add(q, bp, o[0], o[1]); } } near[bq].clear(); left--; }
  if (left < 2) return null; const root = p => { while (up[p] !== p) p = up[p]; return p; }, no = new Map(), o = new Uint8Array(n); for (let i = 0; i < n; i++) if (L[i]){ const p = root(L[i]); if (!no.has(p)) no.set(p, no.size + 1); o[i] = Math.min(255, no.get(p)); } return { map:o, n:no.size };
}
/* the same at full size. a: { g, m, w, h }, a box of the picture: its light and which dots are the piece */
function splitPiece(a){
  const W = a.w >> 1, H = a.h >> 1, g = new Float32Array(W * H), m = new Uint8Array(W * H); let n = 0; for (let y = 0; y < H; y++) for (let x = 0; x < W; x++){ const i = y * 2 * a.w + x * 2, j = y * W + x; g[j] = (a.g[i] + a.g[i + 1] + a.g[i + a.w] + a.g[i + a.w + 1]) / 1020; m[j] = a.m[i]; n += m[j]; }
  const r = creases(g, m, W, H, Math.max(4, Math.min(14, Math.round(n / 2100)))); if (!r) return null; let o = new Uint8Array(a.w * a.h); for (let y = 0; y < H * 2; y++) for (let x = 0; x < W * 2; x++){ const i = y * a.w + x; if (a.m[i]) o[i] = r.map[(y >> 1) * W + (x >> 1)]; } const on = i => a.m[i]; fillIn(o, on, a.w, a.h); return { map:smooth(o, a.w, a.h, 2), n:r.n };
}
if (typeof module !== 'undefined') module.exports = { PN, patches, trim, meet, eachDot, solid, jigsaw, joinUp, groupsOf, enlarge, edgeMap, snap, smooth, soften, fillIn, askAll, depth, PART_RULES, PLAN, tilesOf, creases, splitPiece, keepAnswer, known, onto, piecesOf, mapSize };
