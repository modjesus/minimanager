/* MiniManager, your own miniature: lifts a model off its background and finds its parts.
   Runs in the background on the device itself. Nothing is sent anywhere.
   It runs twice over, to stay small: one copy takes the long heavy look at the picture and is
   then closed for good; a second, light one is handed the result and does everything after. */
importScripts('ort.wasm.min.js', 'parts.js', 'base.js?96');   /* the number changes when that file does, so a phone never keeps the old one */
const FILES = { ort:['ort.wasm.gz', 3799585], see:[['see-1.bin', 'see-2.bin'], 30738254], enc:['enc.bin.gz', 8774928], dec:['dec.bin.gz', 3712961] };
const say = (id, m, t) => postMessage(Object.assign({ id }, m), t || []);
const raw = {}, ses = {};

/* ----- getting ready ----- */
async function fetchGz(name, onBytes){
  const [u, size] = FILES[name], L = []; let got = 0; for (const x of [].concat(u)){ const r = await fetch(x); if (!r.ok || !r.body) throw new Error('offline'); const count = new TransformStream({ transform(c, k){ got += c.length; onBytes(Math.min(got, size)); k.enqueue(c); } }); L.push(await new Response(r.body.pipeThrough(count)).arrayBuffer()); }
  let b = new Uint8Array(L.length > 1 ? await new Blob(L).arrayBuffer() : L[0]);
  if (b[0] === 0x1f && b[1] === 0x8b) b = new Uint8Array(await new Response(new Blob([b]).stream().pipeThrough(new DecompressionStream('gzip'))).arrayBuffer());
  onBytes(size); return b;
}
const half = v => { const e = v >> 10 & 31, m = v & 1023, x = e ? e === 31 ? (m ? NaN : Infinity) : (1 + m / 1024) * 2 ** (e - 15) : m / 1024 * 2 ** -14; return v & 32768 ? -x : x; };
function unpack(b){
  const n = new DataView(b.buffer, b.byteOffset).getUint32(4, true), h = JSON.parse(new TextDecoder().decode(b.subarray(8, 8 + n))); let p = 8 + n;
  const skel = b.subarray(p, p + h.skel), out = new Uint8Array(h.full), S = []; p += h.skel + (4 - h.skel % 4) % 4;
  for (const t of h.t){ S.push(new Float32Array(b.slice(p, p + 4 * t[2]).buffer)); p += 4 * t[2]; }
  let a = 0, k = 0;
  h.t.forEach(([off, size, ch, inner], n) => { out.set(skel.subarray(k, k + off - a), a); k += off - a; const f = new Float32Array(size);
    if (!ch){ const q = new Uint16Array(b.slice(p, p + 2 * size).buffer); p += 2 * size; for (let i = 0; i < size; i++) f[i] = half(q[i]); out.set(new Uint8Array(f.buffer), off); a = off + 4 * size; return; }
    const s = S[n], q = new Int8Array(b.buffer, b.byteOffset + p, size); p += size;
    for (let i = 0, c = 0; i < size;){ const v = s[c]; for (let j = 0; j < inner; j++, i++) f[i] = q[i] * v; if (++c === ch) c = 0; }
    out.set(new Uint8Array(f.buffer), off); a = off + 4 * size; });
  out.set(skel.subarray(k), a); return out;
}
const coming = {};
/* fetch what is needed, once each, with the bytes counted */
function ready(id, ks){ return Promise.all(ks.map(k => raw[k] || (k === 'ort' && ortUp) || (coming[k] = coming[k] || fetchGz(k, n => say(id, { stage:'download', k, got:n })).then(b => { if (k === 'ort') ortOn(b); else raw[k] = b; }).catch(e => { delete coming[k]; throw new Error('offline'); })))); }
let ortUp = null;
function ortOn(b){ ortUp = b; ort.env.wasm.numThreads = 1; ort.env.wasm.wasmPaths = { mjs:new URL('ort-wasm.js', self.location.href).href }; ort.env.wasm.wasmBinary = b.buffer; }
const open = async k => ses[k] || (ses[k] = await ort.InferenceSession.create((b => { delete raw[k]; delete coming[k]; return b; })(k === 'see' ? raw[k] : unpack(raw[k])), { executionProviders:['wasm'], graphOptimizationLevel:'all', enableCpuMemArena:k === 'dec', enableMemPattern:k === 'dec' }));
const shut = async k => { if (ses[k]){ const s = ses[k]; delete ses[k]; await s.release(); } };
const T = (d, dims) => new ort.Tensor('float32', d, dims);

/* ----- small picture tools ----- */
/* resize a picture (n values a pixel). Shrinking averages, growing blends. */
function resize(src, w, h, n, W, H, x0 = 0, y0 = 0, cw = w, ch = h){
  const tmp = new Float32Array(W * ch * n), out = new Float32Array(W * H * n);
  const plan = (from, len, to, max) => { const s = len / to, P = []; for (let i = 0; i < to; i++){ const L = [];
      if (s > 1){ const a = from + i * s, b = a + s; for (let j = Math.floor(a); j < Math.min(Math.ceil(b), from + len); j++) L.push([Math.min(max - 1, Math.max(0, j)), Math.min(b, j + 1) - Math.max(a, j)]); }
      else { const c = from + (i + .5) * s - .5, j = Math.floor(c), f = c - j; L.push([Math.min(max - 1, Math.max(0, j)), 1 - f], [Math.min(max - 1, Math.max(0, j + 1)), f]); }
      const t = L.reduce((a, q) => a + q[1], 0) || 1; P.push(L.map(([j, q]) => [j, q / t])); } return P; };
  const px = plan(x0, cw, W, w), py = plan(y0, ch, H, h), ys = Math.floor(y0);
  const row = new Float32Array(W * n), cache = new Map();
  const line = y => { let r = cache.get(y); if (r) return r; r = new Float32Array(W * n); const o = y * w * n; for (let x = 0; x < W; x++) for (const [j, q] of px[x]) for (let c = 0; c < n; c++) r[x * n + c] += src[o + j * n + c] * q; cache.set(y, r); if (cache.size > 64) cache.delete(cache.keys().next().value); return r; };
  for (let y = 0; y < H; y++){ const o = y * W * n; for (const [j, q] of py[y]){ const r = line(j); for (let i = 0; i < W * n; i++) out[o + i] += r[i] * q; } }
  return out;
}
function boxBlur(a, w, h, r){
  const t = new Float32Array(a.length), o = new Float32Array(a.length);
  for (let y = 0; y < h; y++){ let s = 0, n = 0; const b = y * w; for (let x = 0; x < Math.min(r, w); x++){ s += a[b + x]; n++; } for (let x = 0; x < w; x++){ if (x + r < w){ s += a[b + x + r]; n++; } if (x - r - 1 >= 0){ s -= a[b + x - r - 1]; n--; } t[b + x] = s / n; } }
  for (let x = 0; x < w; x++){ let s = 0, n = 0; for (let y = 0; y < Math.min(r, h); y++){ s += t[y * w + x]; n++; } for (let y = 0; y < h; y++){ if (y + r < h){ s += t[(y + r) * w + x]; n++; } if (y - r - 1 >= 0){ s -= t[(y - r - 1) * w + x]; n--; } o[y * w + x] = s / n; } }
  return o;
}
/* smooths p but keeps the edges that the picture I has */
function guided(I, p, w, h, r, eps){
  const n = I.length, Ip = new Float32Array(n), II = new Float32Array(n); for (let i = 0; i < n; i++){ Ip[i] = I[i] * p[i]; II[i] = I[i] * I[i]; }
  const mI = boxBlur(I, w, h, r), mp = boxBlur(p, w, h, r), mIp = boxBlur(Ip, w, h, r), mII = boxBlur(II, w, h, r), a = Ip, b = II;
  for (let i = 0; i < n; i++){ const v = mII[i] - mI[i] * mI[i]; a[i] = (mIp[i] - mI[i] * mp[i]) / (v + eps); b[i] = mp[i] - a[i] * mI[i]; }
  const ma = boxBlur(a, w, h, r), mb = boxBlur(b, w, h, r), o = mI; for (let i = 0; i < n; i++) o[i] = ma[i] * I[i] + mb[i]; return o;
}
/* separate blobs of a mask: labels, and the size and box of each */
function blobs(m, w, h, on = v => v){
  const L = new Int32Array(w * h), Q = new Int32Array(w * h), B = [null]; let c = 0;
  for (let i = 0; i < L.length; i++){ if (L[i] || !on(m[i])) continue; c++; let a = 0, z = 0, x0 = w, x1 = 0, y0 = h, y1 = 0; Q[z++] = i; L[i] = c;
    while (a < z){ const p = Q[a++], x = p % w, y = (p - x) / w; if (x < x0) x0 = x; if (x > x1) x1 = x; if (y < y0) y0 = y; if (y > y1) y1 = y;
      if (x && !L[p - 1] && on(m[p - 1])){ L[p - 1] = c; Q[z++] = p - 1; } if (x < w - 1 && !L[p + 1] && on(m[p + 1])){ L[p + 1] = c; Q[z++] = p + 1; } if (y && !L[p - w] && on(m[p - w])){ L[p - w] = c; Q[z++] = p - w; } if (y < h - 1 && !L[p + w] && on(m[p + w])){ L[p + w] = c; Q[z++] = p + w; } }
    B.push({ n:z, x0, x1, y0, y1 }); }
  return { L, B };
}
/* distance to the nearest edge, roughly: used to find the middle of things */
function inside(m, w, h){ const d = new Float32Array(w * h); for (let y = 0; y < h; y++) for (let x = 0; x < w; x++){ const i = y * w + x; d[i] = !m[i] ? 0 : Math.min(x ? d[i - 1] : 0, y ? d[i - w] : 0, x && y ? d[i - w - 1] + .41 : 0) + 1; }
  for (let y = h - 1; y >= 0; y--) for (let x = w - 1; x >= 0; x--){ const i = y * w + x; if (m[i]) d[i] = Math.min(d[i], (x < w - 1 ? d[i + 1] : 0) + 1, (y < h - 1 ? d[i + w] : 0) + 1, x < w - 1 && y < h - 1 ? d[i + w + 1] + 1.41 : 1); } return d; }
const lin = new Float32Array(256).map((_, i) => { const c = i / 255; return c <= .04045 ? c / 12.92 : ((c + .055) / 1.055) ** 2.4; });
const sig = v => 1 / (1 + Math.exp(-v));

/* ----- the photo being worked on ----- */
let J = null, clock = 0; const times = []; const T0 = k => { const n = performance.now(); times.push(k + ' ' + Math.round(n - clock)); clock = n; };   /* { rgba,w,h, crop:{x,y,s}, k, cw,ch, emb, near, cut, parts } */
/* one look for the model in part of the photo, S dots on its longest side: how sure it is of each dot, 0 to 1. flip: look at it mirrored, which now and then sees what the plain look missed */
async function seek(rgb, w, h, x0, y0, cw, ch, S, flip){
  const s = await open('see'), k = S / Math.max(cw, ch), W = Math.max(256, Math.round(cw * k / 32) * 32), H = Math.max(256, Math.round(ch * k / 32) * 32), n = W * H, a = resize(rgb, w, h, 3, W, H, x0, y0, cw, ch), t = new Float32Array(3 * n);
  for (let i = 0; i < n; i++){ const k = flip ? i - i % W + W - 1 - i % W : i; for (let c = 0; c < 3; c++) t[c * n + k] = a[i * 3 + c] / 255 - .5; }
  const o = (await s.run({ img:T(t, [1, 3, H, W]) })).mask.data; return { m:Float32Array.from(o, flip ? (_, i) => o[i - i % W + W - 1 - i % W] : v => v), w:W, h:H, x:x0, y:y0, cw, ch };
}
/* the whole photo: where the model is */
async function rough(rgb, w, h, x0, y0, cw, ch){ const o = await seek(rgb, w, h, x0, y0, cw, ch, 640), p = resize(o.m, o.w, o.h, 1, 320, 320); let hi = 0; for (const v of p) if (v > hi) hi = v; return Object.assign(o, { p, hi, a:resize(rgb, w, h, 3, 320, 320, x0, y0, cw, ch) }); }
/* a look laid into the working picture (part X, Y, CW, CH of the photo). Where it did not look, take what is given */
function lay(o, X, Y, CW, CH, cw, ch, rest){
  const f = new Float32Array(cw * ch), kx = CW / cw, ky = CH / ch, sx = o.w / o.cw, sy = o.h / o.ch; for (let y = 0; y < ch; y++){ const v = (Y + (y + .5) * ky - o.y) * sy - .5; for (let x = 0; x < cw; x++){ const u = (X + (x + .5) * kx - o.x) * sx - .5, i = y * cw + x; if (u < -.5 || v < -.5 || u > o.w - .5 || v > o.h - .5){ f[i] = rest ? rest[i] : 0; continue; }
    const a = Math.max(0, Math.min(o.w - 2, u | 0)), b = Math.max(0, Math.min(o.h - 2, v | 0)), p = Math.max(0, Math.min(1, u - a)), q = Math.max(0, Math.min(1, v - b)), j = b * o.w + a; f[i] = (o.m[j] * (1 - p) + o.m[j + 1] * p) * (1 - q) + (o.m[j + o.w] * (1 - p) + o.m[j + o.w + 1] * p) * q; } } return f;
}
const N = 256;   /* the finder's own small size */
/* ask the finder: points [[x,y,1 or 0]] on the 1024 picture, and a rough shape if there is one.
   win: look only at this many steps (of 16 dots) around the first point. The answer is the same for anything that fits, and comes ten times sooner */
async function ask(pts, prev, win){
  const s = await open('dec'), n = pts.length + 1, p = new Float32Array(n * 2), l = new Float32Array(n).fill(-1); pts.forEach(([x, y, on], i) => { p[2 * i] = x; p[2 * i + 1] = y; l[i] = on; });
  let e = J.emb, k = 64, ox = 0, oy = 0; if (win){ k = win; const at = v => Math.max(0, Math.min(64 - k, Math.round(v / 16 - k / 2))); ox = at(pts[0][0]); oy = at(pts[0][1]); const a = J.emb.data, c = new Float32Array(256 * k * k); for (let q = 0, i = 0; q < 256; q++) for (let y = 0; y < k; y++, i += k){ const b = q * 4096 + (y + oy) * 64 + ox; c.set(a.subarray(b, b + k), i); } e = T(c, [1, 256, k, k]); }
  const K = k * 4, r = await s.run({ e, p:T(p, [1, n, 2]), l:T(l, [1, n]), m:T(prev || new Float32Array(K * K), [1, 1, K, K]), has:T(new Float32Array([prev ? 1 : 0]), [1]), o:T(new Float32Array([ox, oy]), [2]) });
  return [0, 1, 2, 3].map(i => ({ z:r.masks.data.slice(i * K * K, (i + 1) * K * K), q:r.iou.data[i], k:K, x:ox * 4, y:oy * 4 }));
}
const area = z => { let a = 0; for (const v of z) if (v > 0) a++; return a; };
const same = (a, b) => { let i = 0, u = 0; for (let k = 0; k < a.length; k++){ const p = a[k] > 0, q = b[k] > 0; if (p && q) i++; if (p || q) u++; } return u ? i / u : 1; };

/* the finder's one long look at the picture. Everything after it is quick */
async function embed(pic, cw, ch, n = 3){
  const e = await open('enc'), t = new Float32Array(3 * 1048576), M = [123.675, 116.28, 103.53], S = [58.395, 57.12, 57.375];
  for (let y = 0; y < ch; y++) for (let x = 0; x < cw; x++) for (let c = 0; c < 3; c++) t[c * 1048576 + y * 1024 + x] = (pic[(y * cw + x) * n + c] - M[c]) / S[c];
  return (await e.run({ x:T(t, [1, 3, 1024, 1024]) })).e;
}
async function study(){ J.emb = await embed(J.pic, J.cw, J.ch); await shut('enc'); }
/* a screenshot: find the photo inside it. The app around it is flat black or white down both sides,
   and the photo starts and stops along a hard straight line right across */
function photoInside(px, w, h){
  const s = Math.max(3, Math.round(w * .015)), side = (y, a) => { let lo = [255, 255, 255], hi = [0, 0, 0]; for (let x = a; x < a + s; x++) for (let c = 0; c < 3; c++){ const v = px[(y * w + x) * 4 + c]; if (v < lo[c]) lo[c] = v; if (v > hi[c]) hi[c] = v; } return Math.max(hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]) > 12 ? null : [0, 1, 2].map(c => (lo[c] + hi[c]) / 2); };
  const far = (a, b) => Math.max(...a.map((v, i) => Math.abs(v - b[i]))), flat = y => { const a = side(y, 0), b = side(y, w - s); return a && b && far(a, b) < 14 && Math.max(...a) - Math.min(...a) < 26 ? a : null; };
  const at = f => { for (let y = Math.round(h * f), k = 0; k < h * .03 && y >= 0 && y < h; k++, y += f < .5 ? 1 : -1){ const c = flat(y); if (c) return c; } return null; }, U = [at(.002), at(.998)].filter(Boolean); if (!U.length) return null;
  const ui = new Uint8Array(h); let n = 0; for (let y = 0; y < h; y++){ const c = flat(y); if (c && U.some(u => far(u, c) < 16)){ ui[y] = 1; n++; } } if (n < h * .12 || n > h * .9) return null;
  const edge = y => { if (y < 3 || y > h - 4) return 1; let c = 0; for (let x = 0; x < w; x += 3){ let d = 0; for (let k = 0; k < 3; k++) d = Math.max(d, Math.abs(px[((y - 3) * w + x) * 4 + k] - px[((y + 2) * w + x) * 4 + k])); if (d > 12) c++; } return c / (w / 3); }, line = y => { let b = 0, q = y; for (let k = -4; k <= 4; k++){ const e = edge(Math.max(0, Math.min(h, y + k))); if (e > b){ b = e; q = y + k; } } return [b, Math.max(0, Math.min(h, q))]; };
  let best = null; for (let y = 0; y < h; y++) if (!ui[y]){ let e = y, gap = 0; while (e < h && gap < h * .012){ if (ui[e]) gap++; else gap = 0; e++; } e -= gap; const a = line(y), b = line(e); if (e - y > h * .2 && a[0] > .5 && b[0] > .5 && (!best || e - y > best[1] - best[0])) best = [a[1], b[1]]; y = e + 1; }
  return best && { x:0, y:best[0] + 2, w, h:best[1] - best[0] - 4 };
}
const part4 = (px, w, q) => { const o = new Uint8ClampedArray(q.w * q.h * 4); for (let y = 0; y < q.h; y++) o.set(px.subarray(((y + q.y) * w + q.x) * 4, ((y + q.y) * w + q.x + q.w) * 4), y * q.w * 4); return o; };
/* box: look here instead, when the first look cut the model too close */
async function look(id, rgba, w, h, box, mine, keep){
  await ready(id, ['ort', 'see', 'enc']); say(id, { stage:'lift' }); clock = performance.now(); times.length = 0;
  const inn = photoInside(rgba, w, h), off = inn ? [inn.x, inn.y] : [0, 0]; if (inn){ rgba = part4(rgba, w, inn); w = inn.w; h = inn.h; }
  const rgb = new Float32Array(w * h * 3); for (let i = 0, j = 0; i < rgba.length; i += 4){ rgb[j++] = rgba[i]; rgb[j++] = rgba[i + 1]; rgb[j++] = rgba[i + 2]; }
  /* once over the whole photo to find the model, then again close up */
  let A = await rough(rgb, w, h, 0, 0, w, h), B = blobs(A.p, 320, 320, v => v > .5), big = Math.max(0, ...B.B.slice(1).map(b => b.n));
  if (!mine && (A.hi < .35 || big < 260)) throw new Error('nothing');
  /* the hand holding it is not part of where to look: skin that runs off the photo */
  { const S = new Uint8Array(102400); for (let i = 0; i < S.length; i++) if (A.p[i] > .5){ const R = A.a[i * 3], G = A.a[i * 3 + 1], C = A.a[i * 3 + 2], m = R + G + C + 1, a = (R - G) / m, b = (G - C) / m; S[i] = R > 62 && a > .028 && a < .24 && b > -.03 && b < .17 && a > b * .32 ? 1 : 0; }
    const K = blobs(S, 320, 320, v => v), hand = K.B.map(q => q && q.n > big * .03 && (q.x0 < 3 || q.y0 < 3 || q.x1 > 316 || q.y1 > 316)); if (hand.some(Boolean)){ const q = A.p.slice(); let left = 0; for (let i = 0; i < q.length; i++){ if (hand[K.L[i]]) q[i] = 0; } const soft = boxBlur(Float32Array.from(q, v => v > .5 ? 1 : 0), 320, 320, 2), M = blobs(soft, 320, 320, v => v > .7), most = Math.max(0, ...M.B.slice(1).map(b => b.n)); left = most; if (left > Math.max(160, big * .05)){ B = { L:M.L, B:M.B }; big = most; } } }
  let x0 = 320, y0 = 320, x1 = 0, y1 = 0; B.B.slice(1).forEach(b => { if (b.n > big * .06){ x0 = Math.min(x0, b.x0); y0 = Math.min(y0, b.y0); x1 = Math.max(x1, b.x1 + 1); y1 = Math.max(y1, b.y1 + 1); } });
  x0 *= w / 320; x1 *= w / 320; y0 *= h / 320; y1 *= h / 320; const pad = .27 * Math.max(x1 - x0, y1 - y0);
  let X = Math.max(0, Math.floor(x0 - pad)), Y = Math.max(0, Math.floor(y0 - pad)), CW = Math.min(w, Math.ceil(x1 + pad)) - X, CH = Math.min(h, Math.ceil(y1 + pad)) - Y;
  if (box){ X = Math.max(0, box.x - off[0]); Y = Math.max(0, box.y - off[1]); CW = Math.min(w, Math.ceil(box.x - off[0] + box.w)) - X; CH = Math.min(h, Math.ceil(box.y - off[1] + box.h)) - Y; }
  /* the closer looks are framed tight round the model, with room under it for a base. The third only when the first two leave a good part of it in doubt */
  let Q = [X, Y, CW, CH]; if (!box){ const R = blobs(A.p, 320, 320, v => v > .5).B.slice(1), top = R.reduce((a, b) => b.n > a.n ? b : a, { n:0 }); if (top.n){ const l = top.x0 * w / 320, r = (top.x1 + 1) * w / 320, t = top.y0 * h / 320, b = (top.y1 + 1) * h / 320, d = .14 * Math.max(r - l, b - t), x = Math.max(X, l - d | 0), y = Math.max(Y, t - d | 0); Q = [x, y, Math.min(X + CW, Math.ceil(r + d)) - x, Math.min(Y + CH, Math.ceil(b + d * 2.6)) - y]; } }
  say(id, { stage:'closer' }); const B1 = await seek(rgb, w, h, ...Q, 768); let sure = 0, half = 0; for (const v of B1.m) if (v > .85) sure++; else if (v > .15) half++;
  if (half > sure * .19) say(id, { stage:'again' }); const C1 = half > sure * .19 ? await seek(rgb, w, h, ...Q, 768, 1) : null; await shut('see');
  /* the picture the finder works from: the crop, longest side 1024 */
  const k = 1024 / Math.max(CW, CH), cw = Math.round(CW * k), ch = Math.round(CH * k), pic = resize(rgb, w, h, 3, cw, ch, X, Y, CW, CH);
  J = { off, shot:!!inn, size:[w, h], crop:{ x:X, y:Y, w:CW, h:CH }, edge:[X < 2, Y < 2, X + CW > w - 2, Y + CH > h - 2], k, cw, ch, pic, far:lay(A, X, Y, CW, CH, cw, ch) }; J.src = { rgba, w, h, x:X, y:Y }; J.near = lay(B1, X, Y, CW, CH, cw, ch, J.far); J.third = C1 ? lay(C1, X, Y, CW, CH, cw, ch, J.far) : null;
  /* one of several was chosen: everything outside its outline is somebody else */
  const over = (o, soft) => { const c = o.crop, out = new Float32Array(cw * ch).fill(-1); for (let y = 0; y < ch; y++) for (let x = 0; x < cw; x++){ const u = ((X + off[0] - c.x) + (x + .5) / k) * o.w / c.w - .5, v = ((Y + off[1] - c.y) + (y + .5) / k) * o.h / c.h - .5; if (u < 0 || v < 0 || u > o.w - 1.001 || v > o.h - 1.001) continue; const a = u | 0, b = v | 0, f = u - a, g = v - b, i = b * o.w + a; out[y * cw + x] = ((o.m[i] * (1 - f) + o.m[i + 1] * f) * (1 - g) + (o.m[i + o.w] * (1 - f) + o.m[i + o.w + 1] * f) * g) / 255; } return out; };
  if (mine){ const o = over(mine).map(v => Math.max(0, v)), m = boxBlur(o, cw, ch, 7); if (mine.group){ J.raw = o; J.tap = [(mine.at[0] - off[0] - X) * k, (mine.at[1] - off[1] - Y) * k]; } J.mine = m.map(v => v > .06 ? 1 : 0); J.near = J.near.map((v, i) => J.mine[i] ? Math.max(v, m[i] * .9) : 0); J.far = J.far.map((v, i) => J.mine[i] ? Math.max(v, m[i] * .9) : 0); if (J.third) J.third = J.third.map((v, i) => J.mine[i] ? Math.max(v, m[i] * .9) : 0); }
  if (keep) J.keep = over(keep);
  T0('rough'); say(id, { stage:'study' });
  await study();
  return give();
}
/* everything the second copy needs, and nothing else */
function give(){ const o = Object.assign({}, J, { pic:Uint8ClampedArray.from(J.pic), emb:Float32Array.from(J.emb.data), ort:ortUp }); if (o.near === o.far) o.near = null; return o; }
async function take(id, o, up){
  R = null; if (o.ort && !ortUp) ortOn(o.ort); delete o.ort; J = o; J.near = J.near || J.far; J.emb = T(o.emb, [1, 256, 64, 64]); J.g = null; await ready(id, ses.dec ? [] : ['dec']); if (!up) return { ok:1 };
  say(id, { stage:'edges' }); clock = performance.now(); times.length = 0; await lift(); return result();
}
/* small finder-size view of a full-size map, and back */
const down = m => { const o = new Float32Array(N * N), a = resize(m, J.cw, J.ch, 1, Math.ceil(J.cw / 4), Math.ceil(J.ch / 4)), W = Math.ceil(J.cw / 4), H = Math.ceil(J.ch / 4); for (let y = 0; y < H; y++) o.set(a.subarray(y * W, y * W + W), y * N); return o; };
const up = z => resize(z, N, N, 1, J.cw, J.ch, 0, 0, J.cw / 4, J.ch / 4);
const grey = () => { if (J.g) return J.g; const g = new Float32Array(J.cw * J.ch); for (let i = 0; i < g.length; i++) g[i] = (.299 * J.pic[i * 3] + .587 * J.pic[i * 3 + 1] + .114 * J.pic[i * 3 + 2]) / 255; return J.g = g; };
/* a crisp edge from a rough shape, following the edges in the photo */
function crisp(z, gain = 1){ const a = up(z), n = a.length; for (let i = 0; i < n; i++) a[i] = sig(a[i] * gain); const g = guided(grey(), a, J.cw, J.ch, 6, 4e-4), o = new Float32Array(n); for (let i = 0; i < n; i++){ const v = (.5 * g[i] + .5 * a[i] - .5) * 3.2 + .5; o[i] = v < 0 ? 0 : v > 1 ? 1 : v; } return o; }
/* ----- the looks, put together -----
   Two looks at the photo, or three. The wide one keeps the base, the close one keeps the fine points. Thin things need
   the looks to agree, which is what keeps the lines of a cutting mat out. Solid ones low down, which is
   where a base is, need only one that is sure */
function thick(m, w, h, r){ const run = (a, f) => { const t = new Float32Array(a.length), o = new Float32Array(a.length); for (let y = 0; y < h; y++) for (let x = 0; x < w; x++){ let v = a[y * w + x]; for (let q = Math.max(0, x - r); q <= Math.min(w - 1, x + r); q++) v = f(v, a[y * w + q]); t[y * w + x] = v; } for (let y = 0; y < h; y++) for (let x = 0; x < w; x++){ let v = t[y * w + x]; for (let q = Math.max(0, y - r); q <= Math.min(h - 1, y + r); q++) v = f(v, t[q * w + x]); o[y * w + x] = v; } return o; }; return run(run(m, (a, b) => a < b ? a : b), (a, b) => a > b ? a : b); }
function agree(){
  const w = J.cw, h = J.ch, n = w * h, A = J.far, B = J.near, F = J.third, mean = new Float32Array(n), top = new Float32Array(n); for (let i = 0; i < n; i++){ mean[i] = F ? (A[i] + 2 * B[i] + 2 * F[i]) / 5 : (A[i] + 2 * B[i]) / 3; top[i] = Math.max(A[i], B[i], F ? F[i] : 0); }
  let y0 = 0, c = 0; for (let i = 0; i < n; i++) if (mean[i] > .85){ y0 += i / w | 0; c++; } y0 = c ? y0 / c : 0;
  const solid = thick(top, w, h, 5), more = blobs(solid.map((v, i) => mean[i] <= .5 && v + mean[i] > 1 ? 1 : 0), w, h), low = new Float32Array(more.B.length); for (let i = 0; i < n; i++) if (more.L[i]) low[more.L[i]] += (i / w | 0) - y0; for (let i = 0; i < n; i++) if (more.L[i] ? low[more.L[i]] > 0 : mean[i] > .5 || i > y0 * w) mean[i] = Math.max(mean[i], (solid[i] + mean[i]) / 2); return mean;
}
/* the model, and what floats free of it: small loose things are the table's, unless they are sure and right beside it */
function loose(){
  const w = J.cw, h = J.ch, B = blobs(J.cut, w, h, v => v > .5), big = B.B.reduce((a, b, i) => b && (!a || b.n > B.B[a].n) ? i : a, 0); if (!big) return; const main = Float32Array.from(B.L, v => v === big ? 1 : 0), near = boxBlur(main, w, h, 14), sum = new Float32Array(B.B.length), by = new Uint8Array(B.B.length); for (let i = 0; i < main.length; i++) if (B.L[i]){ sum[B.L[i]] += J.p[i]; if (near[i] > .004) by[B.L[i]] = 1; }
  const go = B.B.map((b, i) => b && i !== big && b.n < B.B[big].n * .3 && !(by[i] && sum[i] / b.n > .7)); for (let i = 0; i < main.length; i++) if (go[B.L[i]]) J.cut[i] = 0; else if (!B.L[i] && J.cut[i] > 0 && J.cut[i] <= .5){ const x = i % w; let ok = 0; for (const j of [x ? i - 1 : i, x < w - 1 ? i + 1 : i, i - w, i + w, i - 2 * w, i + 2 * w, i - 2, i + 2]) if (j >= 0 && j < main.length && B.L[j] && !go[B.L[j]]){ ok = 1; break; } if (!ok) J.cut[i] = 0; }
}
/* gaps wholly inside the outline: the colours of the model in one mean it is part of the model, the colours of the table mean you can see through */
function gaps(){
  const w = J.cw, h = J.ch, n = w * h, Q = 14, key = i => (J.pic[i * 3] * Q / 256 | 0) * Q * Q + (J.pic[i * 3 + 1] * Q / 256 | 0) * Q + (J.pic[i * 3 + 2] * Q / 256 | 0), In = new Float32Array(Q * Q * Q), Out = new Float32Array(Q * Q * Q), B = blobs(J.cut, w, h, v => v <= .5), edge = B.B.map(b => b && (b.x0 < 1 || b.y0 < 1 || b.x1 > w - 2 || b.y1 > h - 2)), sk = J.skin || (J.skin = skinMap()); let a = 1, b = 1;
  for (let i = 0; i < n; i++) if (B.L[i]){ if (edge[B.L[i]] && J.p[i] < .1){ Out[key(i)]++; b++; } } else if (J.p[i] > .9){ In[key(i)]++; a++; }
  const T = B.B.map(() => [0, 0, 0, 0]); for (let i = 0; i < n; i++){ const k = B.L[i]; if (!k || edge[k]) continue; const p = In[key(i)] / a, q = Out[key(i)] / b; r = p / (p + q + 1e-6); T[k][0] += r; if (sk[i] > .5) T[k][1]++; if (r > .8) T[k][2]++; T[k][3] += J.p[i]; }
  const fill = B.B.map((q, k) => q && !edge[k] && q.n > 13 && (T[k][0] / q.n > .62 || (T[k][2] > q.n * .3 && T[k][3] > q.n * .15)) && T[k][1] < q.n * .5); for (let i = 0; i < n; i++) if (fill[B.L[i]]) J.cut[i] = 1;
}
/* the dark gap between two fingers, taken for a piece of the base: a thin dark sliver with skin on both sides */
function slivers(){
  const w = J.cw, h = J.ch, n = w * h, S = Float32Array.from(J.cut, v => v > .5 ? 1 : 0), fat = thick(S, w, h, 8), R = blobs(S.map((v, i) => v && !fat[i] ? 1 : 0), w, h), sk = J.skin || (J.skin = skinMap()), g = grey(), T = R.B.map(() => [0, 0, 0]), on = S.reduce((a, v) => a + v, 0);
  for (let i = 0; i < n; i++){ const k = R.L[i]; if (!k) continue; const t = T[k], x = i % w; t[2] += g[i]; for (const j of [x > 9 ? i - 10 : -1, x < w - 10 ? i + 10 : -1, i - 10 * w, i + 10 * w]) if (j >= 0 && j < n && !S[j]){ t[1]++; if (sk[j] > .5) t[0]++; } }
  const go = R.B.map((b, k) => b && b.n > 30 && b.n < on * .03 && T[k][1] > b.n * .8 && T[k][0] > T[k][1] * .72 && T[k][2] / b.n < .22); let any = 0; for (let i = 0; i < n; i++) if (go[R.L[i]]){ J.cut[i] = 0; any = 1; } return any;
}
/* next to nothing found: grey plastic on a grey desk. Then the best whole thing in the middle of the picture is it */
async function guess(){
  let on = 0, sure = 0; for (let i = 0; i < J.cut.length; i++) if (J.cut[i] > .5){ on++; sure += J.p[i]; } if (on > J.cut.length * (sure < on * .8 ? .08 : .02)) return; const W = Math.ceil(J.cw / 4), H = Math.ceil(J.ch / 4), sk = down(J.skin || (J.skin = skinMap())); let win = null;
  for (const [u, v] of [[.5, .5], [.5, .4], [.5, .6], [.4, .5], [.6, .5]]) for (const x of await ask([[u * J.cw, v * J.ch, 1]])){ let n = 0, a = 0, b = 0, s = 0; for (let i = 0; i < x.z.length; i++){ const z = x.z[i]; if (z > 1) a++; if (z > -1) b++; if (z > 0){ n++; if (sk[i] > .55) s++; } } n /= W * H; if (n < .03 || n > .6 || s > n * W * H * .5 || x.q < .8 || rimOf(i => x.z[i] > 0, W, H) > 24) continue; const g = x.q + .35 * a / b + Math.min(n, .25) * 1.6; if (!win || g > win.g) win = { g, z:x.z }; }
  if (win){ J.cut = tidy(crisp(win.z)); J.p = Float32Array.from(J.cut); J.dbg.guess = 1; }
}
/* the lines of a cutting mat, and hairs left along a finger: thin, grey, and doubted by at least one look. A flame or a coloured wisp stays, and so does any point the looks agree on */
function threads(){
  const w = J.cw, h = J.ch, n = w * h, C = J.cut, P = J.pic, on = Float32Array.from(C, v => v > .5 ? 1 : 0), fat = boxBlur(thick(on, w, h, 3), w, h, 2), t = new Float32Array(n), lo = new Float32Array(n), looks = [J.near, J.far, J.third].filter(Boolean); for (let i = 0; i < n; i++){ if (on[i] && fat[i] < .02) t[i] = 1; lo[i] = Math.min(...looks.map(p => p[i])); }
  const B = blobs(t, w, h, v => v > .5), S = B.B.map(() => [0, 0, 0, w, 0, h, 0]); for (let i = 0; i < n; i++) if (B.L[i]){ const s = S[B.L[i]], x = i % w, y = i / w | 0; s[0]++; s[1] += lo[i]; s[2] += Math.max(P[3 * i], P[3 * i + 1], P[3 * i + 2]) - Math.min(P[3 * i], P[3 * i + 1], P[3 * i + 2]); s[3] = Math.min(s[3], x); s[4] = Math.max(s[4], x); s[5] = Math.min(s[5], y); s[6] = Math.max(s[6], y); }
  const bad = S.map(s => s[0] >= 50 && Math.hypot(s[4] - s[3], s[6] - s[5]) >= 24 && (s[1] < s[0] * .12 || (s[1] < s[0] * .6 && s[2] < s[0] * 42))), bl = boxBlur(lo, w, h, 3), go = new Float32Array(n), stay = new Uint8Array(n); let k = 0; for (let i = 0; i < n; i++) if (B.L[i] && bad[B.L[i]] && bl[i] < .7){ go[i] = 1; k++; }
  /* but a spike narrows to a point, and a printed line keeps one width: walk out from the miniature along each one, and what narrows stays */
  if (k){ const lev = new Int32Array(n).fill(-1), Q = []; for (let i = w; i < n - w; i++) if (B.L[i] && bad[B.L[i]] && [1, -1, w, -w].some(o => on[i + o] && !B.L[i + o])){ lev[i] = 0; Q.push(i); } const W2 = bad.map(() => null); for (let q = 0; q < Q.length; q++){ const i = Q[q], b = B.L[i], c = W2[b] || (W2[b] = []); c[lev[i]] = (c[lev[i]] || 0) + 1; for (const o of [1, -1, w, -w]){ const j = i + o; if (B.L[j] === b && lev[j] < 0){ lev[j] = lev[i] + 1; Q.push(j); } } }
    const end = W2.map(c => { if (!c || c.length < 8) return -1; const S = c.map((_, d) => { let a = 0, m = 0; for (let j = Math.max(0, d - 2); j <= Math.min(c.length - 1, d + 2); j++){ a += c[j]; m++; } return a / m; }), top = Math.max(...S.slice(0, 8)); if (top < 4) return -1; for (let d = 4; d < S.length; d++){ if (S[d] > top * 1.35) return -1; if (S[d] <= Math.max(1.6, top * .42)) return d + 3; } return -1; });
    J.dbg.tips = end.filter(v => v > 0); for (let i = 0; i < n; i++) if (go[i] && lev[i] >= 0 && lev[i] <= end[B.L[i]]){ go[i] = 0; k--; stay[i] = 1; } }
  if (!k) return 0; const e = boxBlur(go, w, h, 2); for (let i = 0; i < n; i++) if (e[i] > .02 && fat[i] < .3 && !stay[i]) C[i] = 0; J.cut = tidy(C); loose(); return k;
}
/* a pot, a tube of glue or the model behind, caught up in the cut-out: out of focus next to the miniature, and never sure in every look. Whole things only, that stick out past the edge, and never down by the base, where a plain rim looks soft too */
function inFocus(){
  const w = J.cw, h = J.ch, P = J.pic, g = new Float32Array(w * h); for (let i = 0; i < g.length; i++) g[i] = .299 * P[3 * i] + .587 * P[3 * i + 1] + .114 * P[3 * i + 2];
  const soft = s => { const n = Math.ceil(s * 3), K = []; let t = 0; for (let i = -n; i <= n; i++){ const v = Math.exp(-i * i / (2 * s * s)); K.push(v); t += v; } const a = new Float32Array(g.length), b = new Float32Array(g.length); for (let y = 0; y < h; y++) for (let x = 0; x < w; x++){ let v = 0; for (let i = -n; i <= n; i++) v += K[i + n] * g[y * w + Math.min(w - 1, Math.max(0, x + i))]; a[y * w + x] = v / t; } for (let y = 0; y < h; y++) for (let x = 0; x < w; x++){ let v = 0; for (let i = -n; i <= n; i++) v += K[i + n] * a[Math.min(h - 1, Math.max(0, y + i)) * w + x]; b[y * w + x] = v / t; } return b; };
  const slope = a => { const o = new Float32Array(a.length); for (let y = 1; y < h - 1; y++) for (let x = 1; x < w - 1; x++){ const i = y * w + x, u = a[i - w + 1] + 2 * a[i + 1] + a[i + w + 1] - a[i - w - 1] - 2 * a[i - 1] - a[i + w - 1], v = a[i + w - 1] + 2 * a[i + w] + a[i + w + 1] - a[i - w - 1] - 2 * a[i - w] - a[i - w + 1]; o[i] = Math.hypot(u, v); } return o; };
  const s = slope(soft(.8)), r = slope(soft(2.4)); for (let i = 0; i < r.length; i++) r[i] = s[i] / (r[i] + 1e-3); return { s, r };
}
/* what hung on only by the clutter or the lines: a loose piece, softer than the miniature, that not every look agreed on */
function strays(){
  const w = J.cw, h = J.ch, n = w * h, C = J.cut, { s, r } = inFocus(), looks = [J.near, J.far, J.third].filter(Boolean), B = blobs(C, w, h, v => v > .3), all = B.B.slice(1).reduce((a, b) => a + (b ? b.n : 0), 0), top = Math.max(1, ...B.B.slice(1).map(b => b ? b.n : 0));
  const M = B.B.map(() => []), lo = new Float32Array(B.B.length); for (let i = 0; i < n; i++) if (B.L[i] && C[i] > .5){ M[B.L[i]].push(i); lo[B.L[i]] += Math.min(...looks.map(p => p[i])); }
  const sharp = L => { if (L.length < 50) return 9; const v = Float32Array.from(L, i => s[i]).sort(), t = Math.max(12, v[Math.floor(v.length * .85)]), q = Float32Array.from(L.filter(i => s[i] >= t), i => r[i]).sort(); return q.length > 20 ? q[q.length >> 1] : 9; }, big = B.B.findIndex((b, k) => k && b && b.n === top), cs = sharp(M[big]); let k = 0;
  const bad = B.B.map((b, j) => j && b && j !== big && b.n < all * .12 && lo[j] < M[j].length * .85 && sharp(M[j]) < cs * .86); for (let i = 0; i < n; i++) if (B.L[i] && bad[B.L[i]]){ C[i] = 0; k++; } return k;
}
async function clutter(){
  const w = J.cw, h = J.ch, n = w * h, C = J.cut, { s, r } = inFocus(), at = (L, q) => L.length ? L.sort((a, b) => a - b)[Math.min(L.length - 1, Math.floor(L.length * q))] : 0;
  const sharp = (f, q) => { const L = []; for (let i = 0; i < n; i++) if (f(i)) L.push(s[i]); if (L.length < 50) return 9; const t = Math.max(12, at(Float32Array.from(L), q)), M = []; for (let i = 0; i < n; i++) if (s[i] >= t && f(i)) M.push(r[i]); return M.length > 20 ? at(Float32Array.from(M), .5) : 9; };
  let y0 = h, y1 = 0, all = 0; for (let i = 0; i < n; i++) if (C[i] > .5){ all++; const y = i / w | 0; if (y < y0) y0 = y; if (y > y1) y1 = y; } if (all < 900) return 0; const cs = sharp(i => C[i] > .5, .85), H = y1 - y0;
  const looks = [J.near, J.far, J.third].filter(Boolean), W = new Float32Array(n), V = new Float32Array(n), lo = new Float32Array(n); for (let i = 0; i < n; i++){ if (C[i] > .5 && s[i] >= 12){ W[i] = 1; V[i] = r[i]; } lo[i] = Math.min(...looks.map(p => p[i])); }
  const bw = boxBlur(W, w, h, 10), bv = boxBlur(V, w, h, 10), bl = boxBlur(lo, w, h, 8), core = boxBlur(Float32Array.from(C, v => v > .5 ? 1 : 0), w, h, 4), P = [];
  for (let y = Math.max(4, y0); y < y0 + H * .84; y += 4) for (let x = 4; x < w - 4; x += 4){ const i = y * w + x; if (core[i] > .98 && bw[i] > .04 && bl[i] < .92){ const v = bv[i] / bw[i] / cs; if (v < .76) P.push([v, x, y]); } }
  P.sort((a, b) => a[0] - b[0]); const pts = []; for (const p of P) if (pts.length < 14 && pts.every(q => Math.hypot(q[1] - p[1], q[2] - p[2]) > 26)) pts.push(p);
  const go = new Float32Array(n), said = []; let gone = 0; for (const p of pts){ if (go[p[2] * w + p[1]] > .5) continue; let best = null; for (const q of await ask([[p[1], p[2], 1]])){ if (q.q < .88) continue; const m = up(q.z).map(v => sig(v)); let k = 0, on = 0, sy = 0, rim = 0, out = 0; const T = looks.map(() => 0), E = new Uint8Array(n);
      for (let i = 0; i < n; i++) if (m[i] > .5){ k++; sy += i / w | 0; if (C[i] > .5){ on++; looks.forEach((L, j) => { T[j] += L[i]; }); } const x = i % w; if (x > 1 && x < w - 2 && i > 2 * w && i < n - 2 * w && (m[i - 2] < .5 || m[i + 2] < .5 || m[i - 2 * w] < .5 || m[i + 2 * w] < .5)){ rim++; for (const j of [i, i - 2, i + 2, i - 2 * w, i + 2 * w]) E[j] = 1; if (C[i - 4] < .5 || C[i + 4] < .5 || C[Math.max(0, i - 4 * w)] < .5 || C[Math.min(n - 1, i + 4 * w)] < .5) out++; } }
      if (!k || on < k * .55 || k > all * .2 || k < all * .003) continue; const low = Math.min(...T) / on, f = (sy / k - y0) / H; if (low > .85 || f > .8) continue; const a = sharp(i => m[i] > .5, .85) / cs, b = sharp(i => E[i], .7) / cs; said.push([p[1], p[2], a, b, low, f, k / all, out / rim].map(v => +v.toFixed(2)));
      if (((a < .68 && b < .78 && a + b < 1.45) || (a < .72 && b < .7 && low < .3)) && out > rim * .3 && (!best || k > best.k)) best = { k, m }; }
    if (best){ gone++; for (let i = 0; i < n; i++) go[i] = Math.max(go[i], best.m[i]); } }
  J.dbg.soft = said; if (!gone) return 0; const full = boxBlur(go, w, h, 4), e = boxBlur(Float32Array.from(go, (v, i) => Math.max(v, full[i] > .42 ? 1 : 0)), w, h, 1); for (let i = 0; i < n; i++) if (e[i] > .02) C[i] = Math.min(C[i], Math.max(0, 1 - e[i] * 1.6));
  /* and the crumbs of it: loose bits, and bits of the same strong colour */ const by = boxBlur(go, w, h, 9), P3 = J.pic, G = [0, 0, 0]; let gn = 0; for (let i = 0; i < n; i++) if (go[i] > .5){ gn++; for (let q = 0; q < 3; q++) G[q] += P3[3 * i + q]; } for (let q = 0; q < 3; q++) G[q] /= Math.max(1, gn);
  /* bits of a brightly coloured thing keep its exact hue and its strength, which painted gold next to it does not: follow them out from where it was */
  const hue = (r, g, b) => { const a = Math.max(r, g, b), c = Math.min(r, g, b), d = a - c; return [d ? (a === r ? ((g - b) / d + 6) % 6 : a === g ? (b - r) / d + 2 : (r - g) / d + 4) * 60 : 0, a ? d / a : 0]; }, [H0, S0] = hue(...G); if (Math.max(...G) - Math.min(...G) > 70){ const like = i => { if (C[i] < .02) return false; const [a, b] = hue(P3[3 * i], P3[3 * i + 1], P3[3 * i + 2]), d = Math.abs(a - H0); return Math.min(d, 360 - d) < 5 && b > S0 * .62; }, Q = []; for (let i = 0; i < n; i++) if (by[i] > .03 && like(i)){ C[i] = 0; Q.push(i); } for (let q = 0; q < Q.length; q++) for (const o of [1, -1, w, -w]){ const i = Q[q] + o; if (i > 0 && i < n && like(i)){ C[i] = 0; Q.push(i); } } }
  const B = blobs(C, w, h, v => v > .3), at2 = new Map(); for (let i = 0; i < n; i++) if (B.L[i] && by[i] > .02) at2.set(B.L[i], 0); for (const k of at2.keys()){ const c = B.B[k].n; at2.set(k, c < all * .012); } for (let i = 0; i < n; i++) if (at2.get(B.L[i])) C[i] = 0; J.cut = tidy(C); loose(); return gone;
}
/* feet with nothing under them: look just below for a base. It has to be a clear round one that the feet stand inside, so a handle, a desk or a finger is never taken for it */
async function stand(){
  const w = J.cw, h = J.ch, C = J.cut; let y1 = 0, y0 = h; for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) if (C[y * w + x] > .5){ y1 = y; if (y < y0) y0 = y; } const H = y1 - y0; if (H < 60 || y1 > h * .96) return 0;
  let a = w, b = 0; for (let y = Math.round(y1 - H * .07); y <= y1; y++) for (let x = 0; x < w; x++) if (C[y * w + x] > .5){ if (x < a) a = x; if (x > b) b = x; }
  let best = null; const said = []; for (const [u, v] of [[.5, .02], [.5, .06], [.2, .05], [.8, .05]]){ const X = a + (b - a) * u, Y = y1 + H * v; if (Y >= h - 3 || C[Math.round(Y) * w + Math.round(X)] > .5) continue; const R = await ringFrom([X, Y]); if (!R) continue;
    const at = ringAt(R), m = up(R.z).map(v => sig(v)); let n = 0, over = 0, foot = 0, feet = 0, skin = 0, away = 0; const sk = J.skin || skinMap();
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++){ const i = y * w + x; if (m[i] > .1 && at(x, y)[0] > R.a * .12){ away++; m[i] = 0; } if (m[i] > .5){ n++; if (C[i] > .5) over++; if (sk[i] > .5) skin++; } if (C[i] > .5 && y > y1 - H * .07){ feet++; if (at(x, y)[0] < 1) foot++; } }
    said.push([R.same, R.hit, foot / Math.max(1, feet), over / n, skin / n, R.a / H, R.b / R.a, away / n].map(v => +v.toFixed(2)));
    if (((R.same > .9 && R.hit > .45 && foot > feet * .7 && skin < n * .3) || (R.same > .78 && R.hit > .55 && foot > feet * .95 && skin < n * .45 && R.b < R.a * .5)) && away < n * .35 && over < n * .5 && b - a < R.a * 2 && R.a < H * .9 && (!best || R.v > best.v)) best = Object.assign(R, { m }); }
  J.dbg.under = said; if (!best) return 0; for (let i = 0; i < C.length; i++) C[i] = Math.max(C[i], Math.min(1, Math.max(0, (best.m[i] - .5) * 2.6 + .5))); J.cut = tidy(C); return 1;
}
async function lift(){
  const w = J.cw, h = J.ch, n = w * h; J.dbg = {}; const p = J.p = agree(), g = guided(grey(), p, w, h, 4, 3e-4), cut = new Float32Array(n);
  for (let i = 0; i < n; i++){ const v = ((g[i] + p[i]) / 2 - .5) * 2.6 + .5; cut[i] = v < 0 ? 0 : v > 1 ? 1 : v; }
  J.cut = tidy(cut); if (!J.mine && !J.keep) await guess(); T0('shape'); await patchUp(); gaps(); T0('patched'); await hands(); T0('hands'); if (!J.mine && !J.keep && (J.third || J.dbg.guess)) await grow(); T0('whole');
  if (J.mine){ for (let i = 0; i < n; i++) if (!J.mine[i]) J.cut[i] = 0; if (J.tap) await alone(); const B = blobs(J.cut, w, h, v => v > .5), top = Math.max(1, ...B.B.slice(1).map(b => b.n)); for (let i = 0; i < n; i++) if (B.L[i] && B.B[B.L[i]].n < top * .15) J.cut[i] = 0; }
  leftovers(); if (!J.keep) J.dbg.slivers = slivers(); loose(); if (!J.keep && !J.third) J.dbg.spikes = spikes98(J.pic, w, h, J.cut); T0('points');   /* the third look sees the points for itself */
  if (J.keep) for (let i = 0; i < n; i++) if (J.keep[i] >= 0) J.cut[i] = J.keep[i];
  const kept = J.keep; J.cut = tidy(J.cut); J.keep = null;
  if (!J.mine && !kept) J.dbg.stand = await stand(); T0('stand');
  if (!J.mine && !kept) { J.dbg.clutter = await clutter(); J.dbg.threads = threads(); if (J.dbg.clutter || J.dbg.threads) J.dbg.strays = strays(); } T0('clutter');
  /* how sure of it the looks were: 1 is certain */
  let on = 0, sure = 0; for (let i = 0; i < n; i++) if (J.cut[i] > .5){ on++; sure += Math.max(J.near[i], J.far[i], J.third ? J.third[i] : 0); } J.dbg.f = on ? sure / on : 0;
  J.check = check(); J.near = J.far = J.third = J.p = null; grey();
}
/* pieces it was unsure of (a blurred gun, a plain plate): look at each one and decide */
async function patchUp(){
  const sk = down(J.skin || (J.skin = skinMap())), skinny = z => { let a = 0, b = 0; for (let i = 0; i < z.length; i++) if (z[i] > 0){ a++; if (sk[i] > .55) b++; } return b > a * .6; }, w = J.cw, h = J.ch, tried = new Uint8Array(N * N); let fig = 0; const n0 = down(J.cut); for (const v of n0) fig += v > .5 ? 1 : 0; const s = down(J.p);
  for (let t = 0; t < 12; t++){
    const c = down(J.cut), miss = Uint8Array.from(s, (v, i) => v > .27 && c[i] < .4 && !tried[i] ? 1 : 0), d = inside(miss, N, N); let b = 0, at = -1; for (let i = 0; i < d.length; i++) if (d[i] > b){ b = d[i]; at = i; }
    if (b < 3.2) break; const x = at % N, y = (at - x) / N; for (let q = Math.max(0, y - 4); q < Math.min(N, y + 5); q++) for (let z = Math.max(0, x - 4); z < Math.min(N, x + 5); z++) tried[q * N + z] = 1;
    const m = await ask([[x * 4 + 2, y * 4 + 2, 1]]); let win = null;
    for (const q of m){ let n = 0, sum = 0, out = 0, touch = 0; for (let i = 0; i < q.z.length; i++) if (q.z[i] > 0){ n++; sum += s[i]; if (s[i] < .05) out++; if (c[i] > .5 || (i % N && c[i - 1] > .5) || c[i + 1] > .5 || c[i - N] > .5 || c[i + N] > .5) touch++; }
      if (n < 20 || n > fig * .8) continue; const mean = sum / n; if (mean > .36 && out / n < .1 && touch && q.q > .7 && !skinny(q.z)){ const v = n * mean * mean; if (!win || v > win.v) win = { v, z:q.z }; } }
    if (win){ const e = crisp(win.z); if (!(reaches(e) && alien(e))) for (let i = 0; i < e.length; i++) if (e[i] > J.cut[i]) J.cut[i] = e[i]; for (let i = 0; i < N * N; i++) if (win.z[i] > 0) tried[i] = 1; }
  }
}
/* colour, without how light or dark it is */
const tint = i => { const r = J.pic[i * 3], g = J.pic[i * 3 + 1], b = J.pic[i * 3 + 2], m = r + g + b + 30; return [(r - g) / m, (g - b) / m]; };
function tintOf(f){ let a = 0, b = 0, n = 0; for (let i = 0; i < f.length; i += 3) if (f[i] > .8){ const t = tint(i); a += t[0]; b += t[1]; n++; } return n ? [a / n, b / n, n * 3] : [0, 0, 0]; }
/* a primed model is one colour. Something of quite another colour is a finger or a stand */
const alien = f => { const a = tintOf(J.cut), b = tintOf(f); return b[2] > 60 && Math.hypot(a[0] - b[0], a[1] - b[1]) > .055; };
/* fingers and stands always come in from the edge of the photo */
const reaches = f => { const w = J.cw, h = J.ch; for (let y = 0; y < h; y += 3) if ((J.edge[0] && f[y * w + 2] > .5) || (J.edge[2] && f[y * w + w - 3] > .5)) return true; for (let x = 0; x < w; x += 3) if ((J.edge[1] && f[2 * w + x] > .5) || (J.edge[3] && f[(h - 3) * w + x] > .5)) return true; return false; };
/* ----- hands -----
   Most people hold the model up. A hand is skin-coloured, smooth, and always comes in from the edge of
   the picture, which a model hardly ever does. So: find skin, ask the finder for the whole outline of
   what is there, and take it away only if that outline runs off the edge. */
function skinMap(){
  const n = J.cw * J.ch, f = new Float32Array(n); for (let i = 0; i < n; i++){ const R = J.pic[i * 3], G = J.pic[i * 3 + 1], B = J.pic[i * 3 + 2], m = R + G + B + 1, a = (R - G) / m, b = (G - B) / m; f[i] = R > 62 && a > .028 && a < .24 && b > -.03 && b < .17 && a > b * .32 ? 1 : 0; }
  return boxBlur(f, J.cw, J.ch, 4);
}
/* the middles of a shape: the first few places furthest from its edge */
function middles(m, w, h, n, least){ const o = [], k = m.slice(); for (let t = 0; t < n; t++){ const d = inside(k, w, h); let f = 0, at = 0; for (let i = 0; i < d.length; i++) if (d[i] > f){ f = d[i]; at = i; } if (f < least) break; const px = at % w, py = (at - px) / w, R = f * 1.3; o.push([px, py, f]); for (let y = Math.max(0, py - R | 0); y < Math.min(h, py + R); y++) for (let x = Math.max(0, px - R | 0); x < Math.min(w, px + R); x++) k[y * w + x] = 0; } return o; }
/* how much of the picture's edge a finder-size shape runs along */
function rimOf(on, W, H){ let c = 0; for (let y = 0; y < H; y++){ if (on(y * N + 1)) c++; if (on(y * N + W - 2)) c++; } for (let x = 0; x < W; x++){ if (on(N + x)) c++; if (on((H - 2) * N + x)) c++; } return c; }
/* every hand (or finger) that touches what is given, as finder-size shapes with a place to point at */
async function findHands(of, p){
  const W = Math.ceil(J.cw / 4), H = Math.ceil(J.ch / 4), sk = down(J.skin || (J.skin = skinMap())), f = down(of), out = [], got = new Uint8Array(N * N); let all = 0; for (const v of f) all += v > .5 ? 1 : 0;
  /* skin inside the shape, or right beside it */
  const near = boxBlur(Float32Array.from(f, v => v > .5 ? 1 : 0), N, N, 3), un = p && down(p.map((v, i) => of[i] > .5 && v < .8 ? 1 : 0)), at = new Float32Array(1e4), S = Uint8Array.from(sk, (v, i) => v > .55 ? 1 : 0), B = blobs(S, N, N, v => v), hits = new Float32Array(B.B.length); for (let i = 0; i < S.length; i++) if (S[i] && near[i] > .02){ hits[B.L[i]]++; if (un && un[i] > .3) at[B.L[i]]++; }
  const L = B.B.map((q, i) => q && { i, n:q.n, hit:hits[i], x0:q.x0, y0:q.y0, x1:q.x1, y1:q.y1 }).filter(q => q && q.n > Math.max(60, all * .01) && q.hit > 20 && (!un || at[q.i] > 20 || (q.hit > 60 && (q.x0 < 2 || q.y0 < 2 || q.x1 > W - 3 || q.y1 > H - 3)))).sort((a, b) => b.hit - a.hit).slice(0, 5); J.dbg.skin = L.length;
  for (const q of L){ const m = new Uint8Array(N * N); for (let i = 0; i < m.length; i++) m[i] = B.L[i] === q.i && !got[i] ? 1 : 0; const P = middles(m, N, N, 4, 3.2); if (!P.length) continue; let win = null;
    for (const pts of [P, P.slice(0, 1), P.slice(1, 2), P.slice(2, 3)]) if (pts.length && !(win && win.ok)) for (const x of await ask(pts.map(p => [p[0] * 4 + 2, p[1] * 4 + 2, 1]))){
      let n = 0, skin = 0, a = 0, b = 0, plain = 0; for (let i = 0; i < x.z.length; i++){ const z = x.z[i]; if (z > 1) a++; if (z > -1) b++; if (z > 0){ n++; if (sk[i] > .4) skin++; else if (f[i] > .5) plain++; } } if (n < 40) continue; const pure = skin / n, st = a / b, rim = rimOf(i => x.z[i] > 0, W, H);
      if (pure < .62 || rim < 7 || x.q < .7) continue; /* most of the model would go with it: that is not a hand */ if (plain > all * .3) continue; const v = x.q + .35 * st + .35 * pure + Math.min(.25, n / (W * H)); if (!win || v > win.v) win = { v, z:x.z, n, pure, ok:x.q > .88 && pure > .74 }; if (win.ok) break; }
    if (win){ out.push({ z:win.z, at:P[0] }); for (let i = 0; i < got.length; i++) if (win.z[i] > 0) got[i] = 1; } }
  J.dbg.hands = out.length; return out;
}
/* take hands away from the cut-out, along their own outline. Fingertips in front of the base leave a clean bite */
async function hands(){ let busy = null;
  for (let round = 0; round < 2; round++){ const L = await findHands(J.cut, J.p); if (!L.length) return; const cur = Uint8Array.from(down(J.cut), v => v > .5 ? 1 : 0); let n = 0; for (const v of cur) n += v; const gone = new Uint8Array(N * N); let g = 0; for (const h of L) for (let i = 0; i < gone.length; i++) if (cur[i] && h.z[i] > 0 && !gone[i]){ gone[i] = 1; g++; }
    if (!g || g > n * .97) return; for (const h of L){ let a = 0, b = 0; for (let i = 0; i < cur.length; i++) if (h.z[i] > 0){ a++; b += cur[i]; } const e = crisp(h.z); if (b > a * .3){ const F = busy || (busy = inFocus().s); let c = 0, cs = 0, m = 0, ms = 0, sk = 0, k = 0; for (let i = 0; i < e.length; i++){ if (e[i] > .5){ k++; if (J.skin[i] > .55) sk++; } if (J.cut[i] > .5){ c++; cs += F[i]; if (e[i] > .5){ m++; ms += F[i]; } } } if (m && sk < k * .7 && ms / m > cs / c * .9) continue; } const whole = b > a * .7; for (let i = 0; i < e.length; i++) if (e[i] > .02 && (whole || !(J.p && J.p[i] > .8))) J.cut[i] = Math.min(J.cut[i], 1 - e[i]);  if (whole){ const by = boxBlur(e, J.cw, J.ch, 6), fat = thick(J.cut, J.cw, J.ch, 3); for (let i = 0; i < e.length; i++) if (by[i] > .1 && fat[i] < .5) J.cut[i] = 0; /* no thread left round where it was */ } } J.held = (J.held || []).concat(L); if (g < n * .02) return; }
}
/* slivers left where a finger was: loose, small, and right beside it */
/* thin points the outline ran straight past: the spikes on a halo, a horn, a blade's tip. A point is let back in only when it is the paint of
   what it grows from, with no edge where it was cut, stands out from what is behind it, gets thinner, and ends. rgb and cut (0 to 1) are w by h; cut is changed. Gives how many came back */
function spikes98(rgb, w, h, cut, log){
  const n = w * h, S = new Uint8Array(n); let y0 = h, y1 = 0, on = 0; for (let i = 0; i < n; i++) if (cut[i] > .5){ S[i] = 1; on++; const y = i / w | 0; if (y < y0) y0 = y; if (y > y1) y1 = y; } if (on < 4000) return 0; const D = Math.max(16, Math.min(150, Math.round((y1 - y0) * .13)));
  /* how far outside, or inside, each dot is */
  const go = (inside, far) => { const d = new Uint8Array(n).fill(255), q = new Int32Array(n); let a = 0, z = 0; for (let y = 1; y < h - 1; y++) for (let x = 1; x < w - 1; x++){ const i = y * w + x; if (S[i] !== inside && (S[i - 1] === inside || S[i + 1] === inside || S[i - w] === inside || S[i + w] === inside)){ d[i] = 0; q[z++] = i; } } while (a < z){ const i = q[a++], v = d[i] + 1, x = i % w; if (v > far) continue; for (const j of [x ? i - 1 : -1, x < w - 1 ? i + 1 : -1, i - w, i + w]) if (j >= 0 && j < n && S[j] === inside && d[j] === 255){ d[j] = v; q[z++] = j; } } return d; }, out = go(0, D + 1), inn = go(1, 12);
  /* colour as seen: L, a, b, a little smoothed */
  const LN = new Float32Array(256).map((_, i) => { i /= 255; return i > .04045 ? ((i + .055) / 1.055) ** 2.4 : i / 12.92; }), LAB = new Float32Array(n * 3), f = t => t > .008856 ? Math.cbrt(t) : 7.787 * t + 16 / 116;
  for (let y = 1; y < h - 1; y++) for (let x = 1; x < w - 1; x++){ const i = y * w + x; if (out[i] > D && S[i] === 0 && out[i] !== 255) continue; let r = 0, g = 0, b = 0; for (const [j, k] of [[i, 4], [i - 1, 2], [i + 1, 2], [i - w, 2], [i + w, 2]]){ r += LN[rgb[j * 3]] * k; g += LN[rgb[j * 3 + 1]] * k; b += LN[rgb[j * 3 + 2]] * k; } r /= 12; g /= 12; b /= 12; const X = f((.4124 * r + .3576 * g + .1805 * b) / .9505), Y = f(.2126 * r + .7152 * g + .0722 * b), Z = f((.0193 * r + .1192 * g + .9505 * b) / 1.089); LAB[i * 3] = 116 * Y - 16; LAB[i * 3 + 1] = 500 * (X - Y); LAB[i * 3 + 2] = 200 * (Y - Z); }
  /* which paints are near here on the model, and which colours are near here behind it */
  const P = new Float32Array(n), T = 28, NL = 12, NC = 18, CELLS = NL * NC * NC, cell = i => { const L = Math.max(1, Math.min(NL - 2, LAB[i * 3] / 9 | 0)), a = Math.max(1, Math.min(NC - 2, (LAB[i * 3 + 1] + 63) / 7 | 0)), b = Math.max(1, Math.min(NC - 2, (LAB[i * 3 + 2] + 63) / 7 | 0)); return (L * NC + a) * NC + b; }, A = new Float32Array(CELLS), B = new Float32Array(CELLS), at = new Int32Array(n).fill(-1); for (let i = 0; i < n; i++) if (S[i] || out[i] <= D) at[i] = cell(i);
  const near = (H, c) => { let s = H[c] * 2; for (const d of [1, -1, NC, -NC, NC * NC, -NC * NC]) s += H[c + d]; return s; };
  for (let ty = 0; ty < h; ty += T) for (let tx = 0; tx < w; tx += T){ let any = 0; for (let y = ty; y < Math.min(h, ty + T) && !any; y += 2) for (let x = tx; x < Math.min(w, tx + T); x += 2) if (out[y * w + x] <= D && !S[y * w + x]){ any = 1; break; } if (!any) continue; A.fill(0); B.fill(0); let na = 0, nb = 0; const cx = tx + T / 2, cy = ty + T / 2, R = Math.max(40, D * .8); for (let y = Math.max(1, cy - R | 0); y < Math.min(h - 1, cy + R); y += 2) for (let x = Math.max(1, cx - R | 0); x < Math.min(w - 1, cx + R); x += 2){ const i = y * w + x, c = at[i]; if (c < 0) continue; if (S[i]){ if (inn[i] > 1){ A[c]++; na++; } } else if (out[i] > 3){ B[c]++; nb++; } } if (na < 40 || nb < 40) continue;
    for (let y = ty; y < Math.min(h, ty + T); y++) for (let x = tx; x < Math.min(w, tx + T); x++){ const i = y * w + x; if (S[i] || out[i] > D || at[i] < 0) continue; const a = near(A, at[i]) / na, b = near(B, at[i]) / nb; P[i] = a / (a + b + .004); } }
  /* clumps of dots that look like the model, and touch it */
  const M = new Uint8Array(n); for (let y = 1; y < h - 1; y++) for (let x = 1; x < w - 1; x++){ const i = y * w + x; if (S[i] || out[i] > D) continue; const v = (P[i] * 4 + P[i - 1] + P[i + 1] + P[i - w] + P[i + w] + (S[i - 1] + S[i + 1] + S[i - w] + S[i + w]) * .7) / 8; if (v > .5) M[i] = 1; }
  const id = new Int32Array(n), q = new Int32Array(n); let count = 0, k = 0; const gap = (i, j) => Math.hypot((LAB[i * 3] - LAB[j * 3]) * .7, LAB[i * 3 + 1] - LAB[j * 3 + 1], LAB[i * 3 + 2] - LAB[j * 3 + 2]);
  for (let s = 0; s < n; s++){ if (!M[s] || id[s]) continue; k++; let a = 0, z = 0, deep = 0, neck = 0, sx = 0; q[z++] = s; id[s] = k; let sure = 0; const len = new Uint32Array(D + 2); while (a < z){ const i = q[a++], x = i % w; len[out[i]]++; sure += P[i]; if (out[i] > deep) deep = out[i]; if (out[i] === 1) neck++; for (const j of [i - 1, i + 1, i - w, i + w]) if (j >= 0 && j < n && M[j] && !id[j]){ id[j] = k; q[z++] = j; } }
    if (!neck || deep < 5 || z < 12) continue; const say = why => { if (log) log.push([why, q[0] % w, q[0] / w | 0, z, deep, neck]); };
    if (deep >= D - 1){ say('goes on'); continue; } /* gets thinner: less of it further out */ let lo = 0, hi = 0; for (let d = 0; d <= deep; d++) if (d < (deep + 1) / 2) lo += len[d]; else hi += len[d]; const blunt = hi > lo * .8; if (z / (deep + 1) > (deep + 1) * 1.5){ say('too wide'); continue; }
    /* its own edge against what is behind it, and the place where it was cut off */
    let e = 0, ne = 0, sharp = 0, c = 0, nc = 0; for (let t = 0; t < z; t++){ const i = q[t], x = i % w, y = i / w | 0; if (x < 6 || y < 6 || x > w - 7 || y > h - 7) continue; for (const [dx, dy] of [[1, 0], [-1, 0], [0, 1], [0, -1]]){ const j = i + dx + dy * w; if (id[j] === k) continue; if (S[j]){ if (out[i] === 1){ const u = i + (dx + dy * w) * 4, v = i - (dx + dy * w) * 2; if (S[u] && (id[v] === k)){ c += gap(u, v); nc++; } } continue; } const u = j + (dx + dy * w) * 2, v = i - (dx + dy * w); if (S[u] || id[u] === k) continue; const g = gap(u, id[v] === k ? v : i); e += g; ne++; if (g > 9) sharp++; } }
    e /= ne || 1; c /= nc || 1; if (blunt && (deep > 14 || e < 20 || sharp < ne * .85 || sure / z < .74)){ say('no point'); continue; } if (ne < 8 || e < 13 || sharp < ne * .6){ say('faint ' + e.toFixed(0) + ' ' + (sharp / ne).toFixed(2)); continue; } if (nc < 2 || c > e * 1.15 || sure / z < .66){ say('cut ' + c.toFixed(0) + ' of ' + e.toFixed(0) + ' sure ' + (sure / z).toFixed(2)); continue; }
    say('YES ' + e.toFixed(0) + ' ' + c.toFixed(0) + ' sure ' + (sure / z).toFixed(2) + ' sharp ' + (sharp / ne).toFixed(2)); count++; for (let t = 0; t < z; t++) cut[q[t]] = 1; }
  if (!count) return 0; /* the shaded side of a point that came back: the same thing, only less sure on its own */
  { let a = 0, z = 0; const st = new Uint8Array(n); for (let i = 0; i < n; i++) if (cut[i] === 1 && !S[i] && id[i]){ q[z++] = i; } while (a < z){ const i = q[a++], x = i % w; if (st[i] >= 7) continue; for (const j of [i - 1, i + 1, i - w, i + w]) if (j >= 0 && j < n && !S[j] && cut[j] < 1 && out[j] <= D && P[j] > .17 && gap(i, j) < 9){ cut[j] = 1; st[j] = st[i] + 1; q[z++] = j; } } }
  /* no pinholes in it */
  for (let t = 0; t < 2; t++) for (let y = 2; y < h - 2; y++) for (let x = 2; x < w - 2; x++){ const i = y * w + x; if (S[i] || cut[i] === 1 || out[i] > D) continue; const u = j => cut[j] > .5 ? 1 : 0; if ((u(i - 1) || u(i - 2)) + (u(i + 1) || u(i + 2)) + (u(i - w) || u(i - 2 * w)) + (u(i + w) || u(i + 2 * w)) >= 3 && P[i] > .06 && (id[i - 1] || id[i + 1] || id[i - w] || id[i + w])) cut[i] = 1; }
  /* a soft edge on what came back */ for (let y = 1; y < h - 1; y++) for (let x = 1; x < w - 1; x++){ const i = y * w + x; if (S[i] || cut[i] > .5 || cut[i] >= .45) continue; let v = 0; for (const j of [i - 1, i + 1, i - w, i + w]) if (cut[j] === 1 && !S[j]) v++; if (v) cut[i] = Math.max(cut[i], Math.min(.45, P[i] * .7)); } return count;
}
function leftovers(){ if (!J.held || !J.held.length) return; const w = J.cw, h = J.ch, B = blobs(J.cut, w, h, v => v > .3), big = Math.max(1, ...B.B.slice(1).map(b => b.n)), m = new Float32Array(N * N); for (const k of J.held) for (let i = 0; i < m.length; i++) if (k.z[i] > 0) m[i] = 1; const near = up(boxBlur(m, N, N, 3)), touch = new Set(); for (let i = 0; i < near.length; i++) if (B.L[i] && near[i] > .04) touch.add(B.L[i]); for (let i = 0; i < near.length; i++) if (touch.has(B.L[i]) && B.B[B.L[i]].n < big * .08) J.cut[i] = 0; }
/* throw away specks, fill pinholes */
function tidy(c, keep = .004){
  const w = J.cw, h = J.ch, a = blobs(c, w, h, v => v > .5), big = Math.max(1, ...a.B.slice(1).map(b => b.n)); for (let i = 0; i < c.length; i++) if (a.L[i] && a.B[a.L[i]].n < big * keep) c[i] = 0; else if (!a.L[i] && c[i] > .02 && c[i] <= .5){ /* soft edge: keep only beside something solid */ const x = i % w; let by = 0; for (let q = -2; q <= 2 && !by; q++) for (let v = -2; v <= 2; v++) if (c[i + q * w + v] > .5){ by = 1; break; } if (!by) c[i] = 0; } else if (!a.L[i] && c[i] <= .02) c[i] = 0;
  /* pinholes, and small gaps wholly inside the model that nothing says are really gaps */
  const b = blobs(c, w, h, v => v <= .5), sum = new Float32Array(b.B.length); for (let i = 0; i < c.length; i++) if (b.L[i]) sum[b.L[i]] += J.p ? J.p[i] : 0;
  const fill = b.B.map((q, i) => q && ((q.n < 60 && sum[i] / q.n > .3) || q.n < 14 || (q.n < big * .012 && q.x0 > 0 && q.y0 > 0 && q.x1 < w - 1 && q.y1 < h - 1 && sum[i] / q.n > .42) || (q.n < big * .05 && q.x0 > 0 && q.y0 > 0 && q.x1 < w - 1 && q.y1 < h - 1 && sum[i] / q.n > .55))); for (let i = 0; i < c.length; i++) if (fill[b.L[i]] && !(J.gap && J.gap[i])) c[i] = 1;
  /* well inside the outline the model is solid, however blurred the photo is there */
  const d = inside(Uint8Array.from(c, v => v > .5 ? 1 : 0), w, h); for (let i = 0; i < c.length; i++) if (d[i] > 7) c[i] = 1;
  return c;
}
const bytes = f => { const o = new Uint8Array(f.length); for (let i = 0; i < f.length; i++) o[i] = f[i] <= 0 ? 0 : f[i] >= 1 ? 255 : f[i] * 255 + .5; return o; };
/* Is there more of it? Ask for the whole thing again, from what has been found. A complete model comes back
   the same; one with a missing sword or leg comes back with it. Repeat until nothing is added */
async function grow(){
  const W = Math.ceil(J.cw / 4), H = Math.ceil(J.ch / 4), sk = down(J.skin || (J.skin = skinMap())), held = new Uint8Array(N * N); for (const h of J.held || []) for (let i = 0; i < held.length; i++) if (h.z[i] > 0) held[i] = 1; const neg = (J.held || []).map(h => [h.at[0] * 4 + 2, h.at[1] * 4 + 2, 0]); J.dbg.grown = 0;
  for (let t = 0; t < 4; t++){ const S = Uint8Array.from(down(J.cut), v => v > .5 ? 1 : 0); let all = 0; for (const v of S) all += v; const P = middles(S, N, N, 6 + t, 2.6).map(p => [p[0] * 4 + 2, p[1] * 4 + 2, 1]); if (P.length < 2 || all < 60) return; let win = null;
    for (const pts of [P, P.slice(0, 3)]) for (const x of await ask(pts.concat(neg))){ let has = 0, more = 0, a = 0, b = 0, skin = 0; for (let i = 0; i < S.length; i++){ const z = x.z[i]; if (z > 1) a++; if (z > -1) b++; if (z > 0){ if (S[i]) has++; else if (!held[i]){ more++; if (sk[i] > .55) skin++; } } }
      has /= all; const st = a / b, m = more / all, rim = rimOf(i => x.z[i] > 0 && !S[i], W, H); if (has < .9 || m < .025 || m > .62 || x.q < .935 || st < .8 || skin > more * .6 || rim > 5) continue; const v = x.q + st + Math.min(m, .45) * .7; if (!win || v > win.v) win = { v, z:x.z, m }; }
    if (!win) return; const e = crisp(win.z), H1 = up(Float32Array.from(held, v => v ? 1 : -1)); let add = 0; for (let i = 0; i < e.length; i++) if (e[i] > J.cut[i] && !(H1[i] > 0)){ if (e[i] > .5 && J.cut[i] <= .5) add++; J.cut[i] = e[i]; } J.dbg.grown += win.m; if (add < all * 16 * .015) return; }
}
/* ----- is this photo good enough? -----
   Plain measurements of what was found, so the page can say what to change and not just "try again" */
function check(){
  const w = J.cw, h = J.ch, n = w * h, c = J.cut, S = Uint8Array.from(c, v => v > .5 ? 1 : 0), d = inside(S, w, h), g = grey(), o = {}; let on = 0, x0 = w, x1 = 0, y0 = h, y1 = 0; for (let i = 0; i < n; i++) if (S[i]){ on++; const x = i % w, y = (i - x) / w; if (x < x0) x0 = x; if (x > x1) x1 = x; if (y < y0) y0 = y; if (y > y1) y1 = y; }
  if (on < 400) return { none:1 };
  /* how big it is in the photo as taken, longest side */
  o.big = Math.round(Math.max(x1 - x0, y1 - y0) / J.k);
  /* how much of it is cut off by the edge of the photo (a hand there does not count) */
  const sk = J.skin || skinMap(); const run = [0, 0, 0, 0], at = (i, k) => { if (J.edge[k] && c[i] > .5 && sk[i] < .5) run[k]++; }; for (let y = 0; y < h; y++){ at(y * w + 1, 0); at(y * w + w - 2, 2); } for (let x = 0; x < w; x++){ at(w + x, 1); at((h - 2) * w + x, 3); } o.off = +((run[0] + run[1] + run[2]) / Math.sqrt(on)).toFixed(3); o.foot = +(run[3] / Math.sqrt(on)).toFixed(3); /* left, top, right; and the bottom, where a handle would be */
  /* light: dark, middle and bright, and how sharp the detail is for the contrast there is */
  const L = []; let lap = 0, m = 0; for (let y = 3; y < h - 3; y += 2) for (let x = 3; x < w - 3; x += 2){ const i = y * w + x; if (d[i] > 6){ L.push(g[i]); lap += Math.abs(4 * g[i] - g[i - 2] - g[i + 2] - g[i - 2 * w] - g[i + 2 * w]); m++; } } L.sort((a, b) => a - b); const q = f => L[Math.min(L.length - 1, L.length * f | 0)] || 0; o.lo = +q(.05).toFixed(3); o.mid = +q(.5).toFixed(3); o.hi = +q(.95).toFixed(3); o.sharp = +(lap / Math.max(1, m) / Math.max(.03, o.hi - o.lo)).toFixed(3);
  /* sharpest tenth of it: something is in focus, or nothing is */
  const T = []; for (let y = 8; y < h - 40; y += 24) for (let x = 8; x < w - 40; x += 24){ let a = 0, k = 0; for (let v = 0; v < 24; v += 2) for (let u = 0; u < 24; u += 2){ const i = (y + v) * w + x + u; if (d[i] > 3){ a += Math.abs(4 * g[i] - g[i - 1] - g[i + 1] - g[i - w] - g[i + w]); k++; } } if (k > 90) T.push(a / k); } T.sort((a, b) => a - b); o.crisp = +((T[T.length * .85 | 0] || 0) / Math.max(.05, o.hi - o.lo)).toFixed(4);
  /* colours on it: a primed model has one */
  const tr = [], tg = []; for (let i = 0; i < n; i += 5) if (d[i] > 5 && g[i] > .12){ const t = tint(i); tr.push(t[0]); tg.push(t[1]); } const med = a => a.slice().sort((p, r) => p - r)[a.length >> 1] || 0, a0 = med(tr), b0 = med(tg); let far = 0, wide = 0; tr.forEach((v, i) => { const e = Math.hypot(v - a0, tg[i] - b0); if (e > .07) far++; wide += Math.min(e, .3); }); o.paint = +(far / Math.max(1, tr.length)).toFixed(3); o.tint = +(wide / Math.max(1, tr.length)).toFixed(4);
  /* how much it looks like what is right behind it */
  const Q = 10, key = i => (Math.min(Q - 1, J.pic[i * 3] * Q / 256 | 0) * Q + Math.min(Q - 1, J.pic[i * 3 + 1] * Q / 256 | 0)) * Q + Math.min(Q - 1, J.pic[i * 3 + 2] * Q / 256 | 0), A = new Float32Array(Q ** 3), B = new Float32Array(Q ** 3), near = boxBlur(Float32Array.from(S), w, h, 30), hand = J.held && J.held.length ? up(J.held.reduce((a, q) => a.map((v, i) => Math.max(v, q.z[i])), new Float32Array(N * N).fill(-9))) : null; let na = 0, nb = 0, busy = 0;
  for (let y = 2; y < h - 2; y++) for (let x = 2; x < w - 2; x++){ const i = y * w + x; if (c[i] > .9 && near[i] < .92){ A[key(i)]++; na++; } else if (c[i] < .05 && near[i] > .02 && !(hand && hand[i] > 0)){ B[key(i)]++; nb++; if (Math.abs(g[i] - g[i - 2]) + Math.abs(g[i] - g[i - 2 * w]) > .09) busy++; } }
  let lap2 = 0; if (na && nb) for (let k = 0; k < A.length; k++) lap2 += Math.sqrt(A[k] / na * B[k] / nb); o.alike = +lap2.toFixed(3); o.busy = +(busy / Math.max(1, nb)).toFixed(3);
  /* what the rough look thought was model and the cut-out left out, and the other way round */
  let miss = 0, extra = 0; for (let i = 0; i < n; i++){ const p = J.p ? J.p[i] : 0; if (p > .5 && c[i] < .3) miss++; if (p < .12 && c[i] > .7) extra++; } o.miss = +(miss / on).toFixed(3); o.extra = +(extra / on).toFixed(3); o.f = +(J.dbg.f || 0).toFixed(3); o.q = +(J.dbg.q || 0).toFixed(3);
  /* separate models */
  const K = blobs(c, w, h, v => v > .5), top = Math.max(1, ...K.B.slice(1).map(b => b.n)); o.many = K.B.slice(1).filter(b => b.n > top * .22 && b.n > 900 && !((J.edge[0] && b.x0 < 4) || (J.edge[1] && b.y0 < 4) || (J.edge[2] && b.x1 > w - 5) || (J.edge[3] && b.y1 > h - 5))).length; return o;
}
/* several models, one tapped: that one only. Standing apart it is simply the piece tapped; touching others,
   the finder says where it stops. big: its longest side as taken. box: where to look closer */
async function one(at){
  const w = J.cw, h = J.ch, B = blobs(J.cut, w, h, v => v > .5), top = Math.max(1, ...B.B.slice(1).map(b => b.n)); let i0 = Math.round(at[1]) * w + Math.round(at[0]), id = B.L[i0]; if (!id || B.B[id].n < top * .05){ let far = 1e9, to = null; for (let y = 0; y < h; y += 2) for (let x = 0; x < w; x += 2){ const l = B.L[y * w + x], d = (x - at[0]) ** 2 + (y - at[1]) ** 2; if (l && d < far && B.B[l].n > top * .05){ far = d; id = l; to = [x, y]; } } if (!to || far > (Math.max(w, h) * .12) ** 2) throw new Error('nothing'); at = to; }
  const m = new Float32Array(w * h), me = B.B[id]; for (let i = 0; i < m.length; i++) if (B.L[i] === id) m[i] = J.cut[i];
  /* does it touch others? Point into the thick of it and ask for the whole of whatever is there. If that is a
     good deal smaller than the piece it is part of, there is more than one in the piece */
  let group = false; { const S = Uint8Array.from(down(m), v => v > .5 ? 1 : 0), d = inside(S, N, N), r = Math.max(4, Math.max(w, h) * .012 / 4); let all = 0, f = -1; for (const v of S) all += v; const tx = at[0] / 4, ty = at[1] / 4; for (let y = Math.max(0, ty - r | 0); y <= ty + r && y < N; y++) for (let x = Math.max(0, tx - r | 0); x <= tx + r && x < N; x++) if (d[y * N + x] > f){ f = d[y * N + x]; at = [x * 4 + 2, y * 4 + 2]; }
    const x = (await ask([[at[0], at[1], 1]]))[3]; let n = 0, inn = 0, a0 = N, a1 = 0, b0 = N, b1 = 0; for (let i = 0; i < S.length; i++) if (x.z[i] > 0){ n++; if (S[i]){ inn++; const u = i % N, v = (i - u) / N; if (u < a0) a0 = u; if (u > a1) a1 = u; if (v < b0) b0 = v; if (v > b1) b1 = v; } } group = (a1 - a0) * 4 < (me.x1 - me.x0) * .74 || (b1 - b0) * 4 < (me.y1 - me.y0) * .74; J.dbg.one = [(inn / all).toFixed(2), (inn / Math.max(1, n)).toFixed(2), x.q.toFixed(2)].join(' ');
    if (group && inn / Math.max(1, n) > .8 && inn / all > .04 && inn / all < .92){ const e = crisp(x.z); for (let i = 0; i < m.length; i++) m[i] = Math.min(m[i], e[i]); } else group = false; }
  /* its own loose bits come along: nearer to it than to anyone else, and small */
  const near = boxBlur(m, w, h, 9), extra = new Set(); for (let i = 0; i < m.length; i++) if (near[i] > .05 && B.L[i] && B.L[i] !== id && B.B[B.L[i]].n < me.n * .08) extra.add(B.L[i]); for (let i = 0; i < m.length; i++) if (extra.has(B.L[i])) m[i] = J.cut[i];
  J.cut = tidy(m); let x0 = w, x1 = 0, y0 = h, y1 = 0; for (let i = 0; i < m.length; i++) if (J.cut[i] > .5){ const x = i % w, y = (i - x) / w; if (x < x0) x0 = x; if (x > x1) x1 = x; if (y < y0) y0 = y; if (y > y1) y1 = y; } R = null; J.check = check(); J.check.many = 1; const p = .16 * Math.max(x1 - x0, y1 - y0) / J.k, c = J.crop, X = Math.max(0, c.x + x0 / J.k - p | 0), Y = Math.max(0, c.y + y0 / J.k - p | 0);
  return Object.assign(result(), { group, at:[c.x + at[0] / J.k + J.off[0], c.y + at[1] / J.k + J.off[1]], full:Math.max(x1 - x0, y1 - y0) / 1024, box:{ x:X + J.off[0], y:Y + J.off[1], w:Math.min(J.size[0], c.x + x1 / J.k + p | 0) - X, h:Math.min(J.size[1], c.y + y1 / J.k + p | 0) - Y } });
}
/* and again up close, where the finder sees better where it stops and the next one starts */
async function alone(){
  const x = (await ask([[J.tap[0], J.tap[1], 1]]))[3], a = down(J.raw), z = Float32Array.from(a, v => v > .5 ? 3 : -8); let both = 0, any = 0; for (let i = 0; i < a.length; i++){ const p = x.z[i] > 0, q = a[i] > .5; if (p && q) both++; if (p || q) any++; } J.dbg.alone = +(both / Math.max(1, any)).toFixed(2);
  if (both / Math.max(1, any) > .45) for (let i = 0; i < z.length; i++) z[i] = Math.max(x.z[i], Math.min(z[i], x.z[i] + 3)); const e = crisp(z); for (let i = 0; i < e.length; i++) J.cut[i] = Math.min(J.cut[i], e[i]); J.raw = J.tap = null;
}
/* which sides it runs off, where there was more photo to see */
function tight(){ const w = J.cw, h = J.ch, c = [0, 0, 0, 0], on = i => J.cut[i] > .5 ? 1 : 0; for (let y = 0; y < h; y++){ c[0] += on(y * w + 1); c[2] += on(y * w + w - 2); } for (let x = 0; x < w; x++){ c[1] += on(w + x); c[3] += on((h - 2) * w + x); } return c.map((v, k) => v > 5 && !J.edge[k]); }
function wider(){ const t = tight(); if (!t.some(Boolean)) return null; const c = J.crop, d = Math.round(Math.max(c.w, c.h) * .38), W = J.size[0], H = J.size[1], x = t[0] ? Math.max(0, c.x - d) : c.x, y = t[1] ? Math.max(0, c.y - d) : c.y, X = t[2] ? Math.min(W, c.x + c.w + d) : c.x + c.w, Y = t[3] ? Math.min(H, c.y + c.h + d) : c.y + c.h; return { x:x + J.off[0], y:y + J.off[1], w:X - x, h:Y - y }; }
/* the photo stops part way down the base: where the rest of it would be. Looked for once for each cut-out, at half size to be quick */
function ringSelf(){
  if (!J.edge[3]) return null; const w = J.cw >> 1, h = J.ch >> 1, m = resize(J.cut, J.cw, J.ch, 1, w, h), g = resize(grey(), J.cw, J.ch, 1, w, h), F = cutOffBase(m, w, h, g, 1), G = cutOffBase(m, w, h, g, 1, 1), R = G && G.s > 20 && Math.abs(G.t) < .4 && ringSure(G) && (!F || G.s > F.s + 4) ? G : F; J.dbg.self = R && [R.s, R.hit, R.seen, R.sides[0], R.sides[1], R.a / h].map(v => +v.toFixed(2)); if (!R || !ringSure(R)) return null;
  return { cx:R.cx * 2, cy:R.cy * 2, a:R.a * 2, b:R.b * 2, h:R.h * 2, t:R.t, cut:1 };
}
const result = () => ({ ring:ringSelf(), w:J.cw, h:J.ch, crop:{ x:J.crop.x + J.off[0], y:J.crop.y + J.off[1], w:J.crop.w, h:J.crop.h }, cut:bytes(J.cut), edge:J.edge.map(v => v ? 1 : 0), wider:wider(), check:J.check, dbg:Object.assign({ times:times.join(', '), shot:J.shot }, J.dbg) });

/* ----- rubbing and tapping ----- */
/* R is what is being shaped now: a part, or the cut-out itself.
   small = yes or no at the finder's size, full = crisp at full size, said = every place touched so far */
let R = null;
const limit = () => R.what === 'part' ? R.cutS || (R.cutS = down(J.cut)) : null;
async function offers(pts, prev){
  const m = await ask(pts, prev), c = limit(); if (!R.fig){ const f = down(J.cut); R.fig = Math.max(1, f.reduce((a, v) => a + (v > .5 ? 1 : 0), 0)); }
  for (const x of m){ if (c) for (let i = 0; i < c.length; i++) if (c[i] < .3 && x.z[i] > -4) x.z[i] = -4; let a = 0, b = 0, n = 0; for (const v of x.z){ if (v > 1) a++; if (v > -1) b++; if (v > 0) n++; } x.st = b ? a / b : 0; x.n = n; x.share = n / R.fig; }
  return m;
}
const worth = (x, lim, big) => x.q + .35 * x.st - Math.max(0, x.share - lim) * big - (x.share < .003 ? .3 : 0) - (x.n < 6 ? 9 : 0);
const clip = z => z.map(v => v < -10 ? -10 : v > 10 ? 10 : v);
/* where the finger itself has been */
function trail(pts, r, w, h, k){
  const o = new Uint8Array(w * h), dot = (x, y) => { for (let q = Math.max(0, Math.floor(y - r)); q <= Math.min(h - 1, Math.ceil(y + r)); q++) for (let v = Math.max(0, Math.floor(x - r)); v <= Math.min(w - 1, Math.ceil(x + r)); v++) if ((v - x) ** 2 + (q - y) ** 2 <= r * r) o[q * w + v] = 1; };
  pts.forEach(([x, y], i) => { x *= k; y *= k; if (!i) return dot(x, y); const [a, b] = pts[i - 1], n = Math.max(1, Math.ceil(Math.hypot(x - a * k, y - b * k) / Math.max(1, r * .6))); for (let t = 1; t <= n; t++) dot(a * k + (x - a * k) * t / n, b * k + (y - b * k) * t / n); }); return o;
}
/* a handful of places along the rub, evenly spread */
function pick(pts, n){ if (pts.length <= n) return pts; const L = [0]; for (let i = 1; i < pts.length; i++) L.push(L[i - 1] + Math.hypot(pts[i][0] - pts[i - 1][0], pts[i][1] - pts[i - 1][1])); const T = L[L.length - 1]; if (T < 14) return [pts[pts.length >> 1]]; const o = [], m = Math.min(n, 2 + Math.floor(T / 34)); for (let k = 0; k < m; k++){ const t = T * (k + .15) / (m - .7); let i = L.findIndex(v => v >= t); if (i < 0) i = pts.length - 1; o.push(pts[i]); } return o; }
/* a new part: best shape for where the finger has been */
async function fresh(pts, live){
  const P = pick(pts, 6).map(([x, y]) => [x, y, 1]); let m = await offers(P), cand = m, best = m.reduce((a, b) => worth(b, .2, 4) > worth(a, .2, 4) ? b : a);
  if (!live && P.length > 1){ const w = x => worth(x, .2, 4) + .4 * same(x.z, best.z), n = await offers(P, clip(best.z)); best = n.reduce((a, b) => w(b) > w(a) ? b : a); cand = n; }
  if (!live){ /* keep the other sensible answers ready: "Another shape" */
    const L = [], see = x => { if (x.n > 20 && worth(x, .5, 4) > .55 && !L.some(y => same(y.z, x.z) > .82)) L.push(x); }; see(best); const w = x => worth(x, .35, 3); for (const x of m.concat(cand).sort((a, b) => w(b) - w(a))) see(x); R.alts = L.slice(0, 4).map(x => x.z); R.alt = 0; if (R.alts[0] !== best.z) R.alts.unshift(best.z); }
  return { z:best.z, said:P };
}
/* does this shape take in the miniature itself? Its base, or the middle of it straight above the base */
function core99(cur, z){
  let y1 = 0, y0 = N; for (let i = 0; i < cur.length; i++) if (cur[i]){ const y = i / N | 0; if (y > y1) y1 = y; if (y < y0) y0 = y; } const H = y1 - y0 + 1; let f = 0, g = 0, sx = 0, hit = 0, all = 0;
  for (let y = Math.ceil(y1 - H * .1); y <= y1; y++) for (let x = 0; x < N; x++){ const i = y * N + x; if (cur[i]){ f++; sx += x; if (z[i] > 0) g++; } } const c = Math.round(sx / Math.max(1, f));
  for (const k of [.16, .24, .32, .4]) for (let q = -2; q <= 2; q++){ const i = Math.round(y1 - H * k) * N + c + q; if (cur[i]){ all++; if (z[i] > 0) hit++; } } return g > f * .12 || hit > all * .3;
}
/* change what is there: only where the finger went, and what belongs with it */
async function change(pts, add, tap){
  const P = pick(pts, 5).map(([x, y]) => [x, y, add ? 1 : 0]), said = R.said.concat(P).slice(-28), cur = R.small, b = trail(pts, 1.3, N, N, .25), c = limit(); let bn = 0; for (let i = 0; i < b.length; i++){ if (c && c[i] < .3) b[i] = 0; bn += b[i]; }
  const mark = z => { const d = new Uint8Array(N * N); let hit = 0, n = 0; for (let i = 0; i < d.length; i++){ const on = z[i] > 0; d[i] = add ? (on && !cur[i] ? 1 : 0) : (cur[i] && !on ? 1 : 0); if (d[i]){ n++; if (b[i]) hit++; } } return { d, hit:bn ? hit / bn : 0, n }; };
  const size = cur.reduce((a, v) => a + v, 0); let z = tap ? null : (await offers(said, Float32Array.from(cur, v => v ? 6 : -6)))[0].z, D = tap ? { hit:0, n:0 } : mark(z), piece = false;
  const most = add ? Math.max(400, size * 1.6) : size * .42; if (D.hit < .4 || D.n > most){ /* it did not follow, or went too far: use just the piece under the finger */
    const m = await offers(P.map(p => [p[0], p[1], 1])); let top = -99; piece = true; D = { d:new Uint8Array(N * N), n:0 };
    for (const x of m){ const d = new Uint8Array(N * N); let n = 0; for (let i = 0; i < d.length; i++){ d[i] = x.z[i] > 0 && (add ? !cur[i] : cur[i]) ? 1 : 0; n += d[i]; } if (!add && n > size * (tap ? (core99(cur, x.z) ? .3 : .7) : .5)) continue; const v = tap && !add && n > size * .3 ? (x.q >= .9 && x.st > .75 ? 1 + n / size : -9) : tap ? (x.q < .8 || n < 12 || n > size * .6 || n < x.n * .6 || x.share > .3 ? -9 + x.q : Math.round(x.q * 12) / 12 + n / size) : worth(x, .08, 8) - (n > .5 * size ? .8 : 0); if (v > top){ top = v; z = x.z; D = { d, n }; } } }
  if (!z) return null;   /* nothing there that can go without the miniature going too */
  /* taking off: the thing under the finger, whole, and nothing else. If what would go is a good deal more than
     that thing, the thing alone goes */
  if (!add && !piece && bn){ let win = null; for (const x of await offers(P.map(p => [p[0], p[1], 1]))){ let n = 0, hit = 0, all = 0; const d = new Uint8Array(N * N); for (let i = 0; i < d.length; i++) if (x.z[i] > 0){ all++; if (cur[i]){ d[i] = 1; n++; if (b[i]) hit++; } } let on = 0; for (let i = 0; i < b.length; i++) if (b[i] && cur[i]) on++; if (!on || hit / on < .7 || x.q < .82 || x.st < .75 || n > size * .42) continue; const v = x.q + .4 * x.st + .25 * Math.min(1, n / Math.max(1, D.n)); if (!win || v > win.v) win = { v, z:x.z, d, n }; }
    if (win && D.n > win.n * 1.8){ z = win.z; D = win; piece = true; } }
  /* nothing changes away from the finger */
  const j = new Uint8Array(N * N); for (let i = 0; i < j.length; i++) j[i] = D.d[i] || b[i] ? 1 : 0; const B = blobs(j, N, N, v => v), ok = new Set(); for (let i = 0; i < b.length; i++) if (b[i]) ok.add(B.L[i]); for (let i = 0; i < j.length; i++) if (!ok.has(B.L[i]) || !B.L[i]) j[i] = 0;
  return { z, where:j, piece, said, add, small:cur.map((v, i) => j[i] ? (add ? 1 : 0) : v) };
}
function settle(o, pts){
  const w = J.cw, h = J.ch, n = w * h, e = crisp(o.z), f = R.full ? Float32Array.from(R.full) : new Float32Array(n);
  if (!o.where){ for (let i = 0; i < n; i++) f[i] = e[i]; }
  else { const a = resize(Float32Array.from(o.where), N, N, 1, w, h, 0, 0, w / 4, h / 4), near = boxBlur(a, w, h, 5), t = trail(pts, o.brush || 4, w, h, 1); for (let i = 0; i < n; i++){ if (near[i] > .02){ const v = o.piece ? e[i] : o.add ? e[i] : 1 - e[i]; f[i] = o.add ? Math.max(f[i], v) : Math.min(f[i], 1 - v); if (!o.add && near[i] > .97) f[i] = 0; /* well inside what goes, it goes completely */ } if (t[i]) f[i] = o.add ? 1 : 0; } }
  if (R.what === 'part') for (let i = 0; i < n; i++) f[i] = Math.min(f[i], J.cut[i]);
  const B = blobs(f, w, h, v => v > .5), big = Math.max(1, ...B.B.slice(1).map(b => b.n)), t = pts && o.where && o.add ? trail(pts, 4, w, h, 1) : null, keep = new Set(); if (t) for (let i = 0; i < n; i++) if (t[i]) keep.add(B.L[i]);
  for (let i = 0; i < n; i++) if (B.L[i] && B.B[B.L[i]].n < Math.max(24, big * .012) && !keep.has(B.L[i])) f[i] = 0;
  const H = blobs(f, w, h, v => v <= .5); for (let i = 0; i < n; i++) if (H.L[i] && H.B[H.L[i]].n < Math.min(big * .02, 420) && J.cut[i] > .5) f[i] = 1;
  R.full = f; const s = down(f); R.small = Uint8Array.from(s, v => v > .5 ? 1 : 0); R.said = o.said || R.said; return f;
}
const shape = () => ({ more:R.alts ? R.alts.length : 0, mask:R.what === 'part' ? onMap(R.full) : bytes(R.full), said:R.said, n:R.small.reduce((a, v) => a + v, 0) / (R.fig || 1) });
/* step to the next answer */
function other(){ if (!R || !R.alts || R.alts.length < 2) return null; R.alt = (R.alt + 1) % R.alts.length; R.full = null; settle({ z:R.alts[R.alt], said:R.said }, null); return Object.assign(shape(), { alt:R.alt, of:R.alts.length }); }
/* a line no wider than three dots, right along the edge of what was just taken off, is that thing's own outline */
function hairs99(f, near, w, h){
  const on = Float32Array.from(f, (v, i) => v > .3 && near[i] > .004 ? 1 : 0), wide = boxBlur(thick(Float32Array.from(f, v => v > .3 ? 1 : 0), w, h, 2), w, h, 1), L = blobs(on.map((v, i) => v && wide[i] < .12 ? 1 : 0), w, h, v => v), edge = new Float64Array(L.B.length);
  for (let i = 0; i < on.length; i++) if (L.L[i] && near[i] > .06) edge[L.L[i]]++;
  for (let i = 0; i < on.length; i++){ const b = L.L[i]; if (b && edge[b] > L.B[b].n * .6) f[i] = 0; }
}
async function rub(a){
  const G = J.geo; if (a.what === 'part' || (R && R.what === 'part' && !a.what)){ a.pts = a.pts.map(([x, y]) => [(x - G.ox) * G.bw / G.W + G.x0, (y - G.oy) * G.bh / G.H + G.y0]); if (a.map) a.mask = offMap(a.map).map(v => v * 255); if (a.brush) a.brush *= G.bw / G.W; }
  if (a.what !== undefined && (!R || a.start)) { R = { what:a.what, full:a.mask ? Float32Array.from(a.mask, v => v / 255) : null, said:a.said || [] }; if (R.full){ const s = down(R.full); R.small = Uint8Array.from(s, v => v > .5 ? 1 : 0); } }
  if (a.near && R.what === 'cut' && R.full){ const s = boxBlur(Float32Array.from(trail(a.pts, a.near, J.cw, J.ch, 1)), J.cw, J.ch, 1); for (let i = 0; i < s.length; i++) R.full[i] = a.mode === 'off' ? Math.min(R.full[i], 1 - s[i]) : Math.max(R.full[i], s[i]); R.small = Uint8Array.from(down(R.full), v => v > .5 ? 1 : 0); J.cut = Float32Array.from(R.full); return shape(); }
  const o = a.mode === 'new' || !R.full ? await fresh(a.pts, a.live) : await change(a.pts, a.mode === 'add', a.tap); if (!o) return Object.assign(shape(), { same:1 }); o.brush = a.brush;
  if (a.live){ const v = new Uint8Array(N * N); if (o.where) for (let i = 0; i < v.length; i++) v[i] = o.small[i] ? 255 : 0; else for (let i = 0; i < v.length; i++) v[i] = 255 * sig(o.z[i] * 1.5); return { live:v, geo:R.what === 'part' ? G : null, cw:J.cw, ch:J.ch }; }
  settle(o, a.pts);
  if (R.what === 'cut'){ if (o.where && !o.add){ /* crumbs of what was taken off go with it: loose, small, and right where it was */ const w = J.cw, h = J.ch, f = R.full, near = boxBlur(resize(Float32Array.from(o.where), N, N, 1, w, h, 0, 0, w / 4, h / 4), w, h, 12), B = blobs(f, w, h, v => v > .08), big = Math.max(1, ...B.B.slice(1).map(b => b.n)), at = new Set(); for (let i = 0; i < f.length; i++) if (B.L[i] && near[i] > .02) at.add(B.L[i]); for (let i = 0; i < f.length; i++) if (at.has(B.L[i]) && B.B[B.L[i]].n < big * .05) f[i] = 0; hairs99(f, near, w, h); tidy(f); const t = down(f); R.small = Uint8Array.from(t, v => v > .5 ? 1 : 0); }
    J.cut = Float32Array.from(R.full); } return shape();
}

/* ----- turning the photo into a Studio miniature ----- */
const OW = 1024, OH = 1536;   /* the size of every miniature in the Studio */
const placed = () => { const G = J.geo; return m => { const u = resize(m, J.cw, J.ch, 1, G.W, G.H, G.x0, G.y0, G.bw, G.bh), s = guided(J.gm, u, G.W, G.H, Math.max(3, Math.round(G.k * 3)), 3e-4); for (let i = 0; i < u.length; i++){ const v = ((u[i] + s[i]) / 2 - .5) * 2.6 + .5; u[i] = v < 0 ? 0 : v > 1 ? 1 : v; } return u; }; };
/* a shape, at the Studio's size */
function onMap(m){ const G = J.geo, e = placed()(m), o = new Uint8Array(OW * OH); for (let y = 0; y < G.H; y++) for (let x = 0; x < G.W; x++) if (e[y * G.W + x] > .5) o[(y + G.oy) * OW + x + G.ox] = 1; return o; }
/* and back to working size */
function offMap(m){ const G = J.geo, f = Float32Array.from(m); const a = resize(f, OW, OH, 1, Math.round(G.bw), Math.round(G.bh), G.ox, G.oy, G.W, G.H), o = new Float32Array(J.cw * J.ch), X = Math.round(G.x0), Y = Math.round(G.y0), W = Math.round(G.bw), H = Math.round(G.bh); for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) if (y + Y < J.ch && x + X < J.cw) o[(y + Y) * J.cw + x + X] = a[y * W + x]; return o; }
/* ----- the ring: where the whole base is -----
   at: a place on the base. The finder says which shape is there, and the ring is laid on it */
/* half: at half the size, for when nobody has asked and it should not hold anything up. seen: answers already tried */
async function ringFrom(at, half, seen){
  const f = half ? 2 : 1, w = Math.ceil(J.cw / f), h = Math.ceil(J.ch / f), fit = a => f === 1 ? a : resize(a, J.cw, J.ch, 1, w, h), g = half ? half.g || (half.g = fit(grey())) : grey(), cut = half ? half.cut || (half.cut = fit(J.cut)) : J.cut, end = J.edge[3] ? h - 1 : h; let best = null; J.dbg.ring = []; for (const q of await ask([[at[0], at[1], 1]])){ let n = 0; for (const v of q.z) if (v > 0) n++; if (n < 90 || n > J.cw * J.ch / 16 * .7) continue; if (seen){ const b = Uint8Array.from(q.z, v => v > 0 ? 1 : 0); if (seen.some(s => { let i = 0, u = 0; for (let k = 0; k < b.length; k++){ i += s[k] & b[k]; u += s[k] | b[k]; } return i / u > .93; })) continue; seen.push(b); }
    const m = fit(up(q.z).map(v => sig(v))), R = ringOn(m, w, h, g, end, cut); if (!R) continue; for (const k of ['cx', 'cy', 'a', 'b', 'h']) R[k] *= f; J.dbg.ring.push([n, +q.q.toFixed(2), +R.same.toFixed(2), +R.hit.toFixed(2)]); const v = R.same + .25 * R.hit + .15 * q.q; if (!best || v > best.v) best = Object.assign(R, { v, z:q.z }); }
  return best && best.same > .55 ? best : null;
}
/* a rim painted the colour of skin, or of the desk, is left out of the shape with the fingers. If a plain band of one colour runs along
   under the flat of the base, and stops sharply at the same depth all the way round, it is the rim: it goes back in */
function rimUnder97(R, m){
  if (!R || R.h > R.a * .1) return 0; const w = J.cw, h = J.ch, P = J.pic, c = Math.cos(R.t), s = Math.sin(R.t), n = 57, far = Math.round(R.a * .62);
  const lab = (x, y) => { let r = 0, g = 0, b = 0, m = 0; for (let j = -1; j < 2; j++) for (let i = -1; i < 2; i++){ const X = Math.round(x) + i, Y = Math.round(y) + j; if (X < 0 || Y < 0 || X >= w || Y >= h) continue; const q = (Y * w + X) * 3; r += lin[P[q] | 0]; g += lin[P[q + 1] | 0]; b += lin[P[q + 2] | 0]; m++; } if (!m) return null; r /= m; g /= m; b /= m; const f = v => Math.cbrt(Math.max(0, v)), X = f((.4124 * r + .3576 * g + .1805 * b) / .9505), Y = f(.2126 * r + .7152 * g + .0722 * b), Z = f((.0193 * r + .1192 * g + .9505 * b) / 1.089); return [116 * Y - 16, 500 * (X - Y), 200 * (Y - Z)]; };
  const gap = (p, q) => Math.hypot((p[0] - q[0]) * .55, p[1] - q[1], p[2] - q[2]), at = (k, d) => { const f = Math.PI * (.07 + .86 * k / (n - 1)), u = R.a * 1.01 * Math.cos(f), v = R.b * 1.01 * Math.sin(f), g = 1 + .05 * d / far; return [R.cx + (u * c - v * s) * g, R.cy + u * s + v * c + d]; };
  const C = []; for (let k = 0; k < n; k++){ const L = [6, 8, 10, 12].map(d => lab(...at(k, d))).filter(Boolean); C.push(L.length === 4 ? [0, 1, 2].map(j => L.reduce((a, v) => a + v[j], 0) / 4) : null); }
  let mid = null, most = 0; for (const p of C){ if (!p) continue; const z = C.filter(q => q && gap(p, q) < 9).length; if (z > most){ most = z; mid = p; } } if (!mid || most < n * .42) return 0;
  /* it is the same all along, but not the same as the flat above it */
  let up = 0, all = 0; for (let k = 0; k < n; k++){ if (!C[k] || gap(C[k], mid) > 9) continue; const q = lab(...at(k, -9)); if (q){ all++; if (gap(q, mid) > 8) up++; } } if (up < all * .7) return 0;
  const D = []; for (let k = 0; k < n; k++){ if (!C[k] || gap(C[k], mid) > 9) continue; let run = C[k].slice(), out = 0; for (let d = 12; d < far; d++){ const q = lab(...at(k, d)); if (!q) break; if (gap(q, run) > 11){ if (++out > 2){ const e = lab(...at(k, d + 1)), i = lab(...at(k, d - 6)); if (e && i && gap(e, i) > 13) D.push(d - 2); break; } } else { out = 0; run = run.map((v, j) => v * .9 + q[j] * .1); } } }
  if (D.length < 7) return 0; D.sort((a, b) => a - b); let best = 0, dep = 0; for (const d of D){ const z = D.filter(q => Math.abs(q - d) < Math.max(4, d * .16)).length; if (z > best){ best = z; dep = d; } } const near = D.filter(q => Math.abs(q - dep) < Math.max(4, dep * .16)); if (best < D.length * .5 || best < 7 || dep < R.a * .06) return 0; dep = near[near.length >> 1];
  /* the ring now stands on the bottom of the rim, and what can be seen of the rim is part of the shape */
  const old = Object.assign({}, R); R.cy += dep; R.h += dep; R.a *= 1.03; R.b *= 1.03; const inn = ringAt(R), good = C.map(q => q && gap(q, mid) < 9 ? q : null), like = new Uint8Array(w * h), y0 = Math.max(0, Math.floor(old.cy - old.h - 4)); let put = 0;
  for (let y = y0; y < h; y++) for (let x = 0; x < w; x++){ const i = y * w + x; if (J.cut[i] > .5 || inn(x, y)[0] >= 0 || y < old.cy - old.h + (Math.abs(x - old.cx) < old.a * .9 ? old.b * .2 : 0)) continue; const f = Math.atan2((-(x - old.cx) * s + (y - old.cy) * c) / old.b, ((x - old.cx) * c + (y - old.cy) * s) / old.a) / Math.PI, k = Math.max(0, Math.min(n - 1, Math.round((f - .07) / .86 * (n - 1)))); let e = null; for (let z = 0; z < n && !e; z++) e = good[k - z] || good[k + z]; const q = lab(x, y); if (q && Math.hypot(q[0] - e[0], q[1] - e[1], q[2] - e[2]) < 13) like[i] = 1; }
  /* not right beside a finger: its edge is a little of both */
  for (let y = y0; y < h; y++) for (let x = 0; x < w; x++){ const i = y * w + x; if (!like[i]) continue; let ok = 1; for (const [a, b] of [[-5, 0], [5, 0], [0, -5], [0, 5], [-4, -4], [4, 4], [-4, 4], [4, -4]]){ const X = x + a, Y = y + b; if (X < 0 || X >= w || Y >= h || Y < y0) continue; const z = Y * w + X; if (!like[z] && J.cut[z] <= .5 && inn(X, Y)[0] < 0){ ok = 0; break; } } if (ok) like[i] = 2; }
  for (let i = 0; i < like.length; i++) if (like[i] === 2){ J.cut[i] = 1; m[i] = 255; put++; }
  if (!put) return 0;
  /* close the thin line between the flat and the rim */
  for (let x = 0; x < w; x++) for (let y = y0; y < h - 1; y++){ if (J.cut[y * w + x] <= .5 || J.cut[(y + 1) * w + x] > .5) continue; for (let d = 2; d < 9 && y + d < h; d++) if (like[(y + d) * w + x] === 2){ for (let e = 1; e < d; e++){ J.cut[(y + e) * w + x] = 1; m[(y + e) * w + x] = 255; } break; } }
  J.cut = tidy(J.cut); return dep;
}
/* the base without being asked: a few places along the foot of the cut-out, and the surest answer. mask: which dots the finder calls base */
async function baseSelf(){
  const w = J.cw, h = J.ch, on = (x, y) => J.cut[y * w + x] > .5; let x0 = w, x1 = 0, y0 = h, y1 = 0; for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) if (on(x, y)){ if (x < x0) x0 = x; if (x > x1) x1 = x; if (y < y0) y0 = y; if (y > y1) y1 = y; } if (y1 - y0 < 40) return null;
  const P = [], H = y1 - y0; for (const f of [.035, .09]){ const y = Math.round(y1 - H * f), L = []; let s = -1; for (let x = x0; x <= x1 + 1; x++){ const q = x <= x1 && on(x, y); if (q && s < 0) s = x; if (!q && s >= 0){ L.push([x - s, s]); s = -1; } } L.sort((a, b) => b[0] - a[0]); if (!L.length) continue; const [n, q] = L[0]; P.push([q + n / 2, y]); if (f > .05 && n > H * .2) P.push([q + n * .2, y], [q + n * .8, y]); }
  let best = null; const said = [], half = {}, seen = []; for (const p of P){ const R = await ringFrom(p, half, seen); if (!R) continue; said.push([p.map(Math.round), +R.same.toFixed(2), +R.hit.toFixed(2)]); if (!best || R.v > best.v) best = R; if (best.same > .955) break; }
  if (!best) return null; const m = bytes(up(best.z).map(v => sig(v))), keep = J.cut.slice(), rim = rimUnder97(best, m), at = ringAt(best), sk = J.skin || skinMap(); let both = 0, any = 0, gone = 0, skin = 0, ring = 0;
  /* the same again, but only where something can be seen: a finger over the edge is not held against it. gone: how much of the ring is hidden, and how much of that is skin */
  for (let y = 0; y < h; y += 2) for (let x = 0; x < w; x += 2){ const i = y * w + x, q = at(x, y), r = q[0] < 0; if (r) ring++; if (J.cut[i] > .5){ const p = m[i] > 127; if (r && !p && q[1] < 0) continue; if (p && r) both++; if (p || r) any++; } else if (r){ gone++; if (sk[i] > .5) skin++; } }
  const cut = rim ? bytes(J.cut) : null; J.cut = keep; return { like:both / Math.max(1, any), gone:gone / Math.max(1, ring), skin:skin / Math.max(1, gone), ring:{ cx:best.cx, cy:best.cy, a:best.a, b:best.b, h:best.h, t:best.t }, same:best.same, hit:best.hit, sides:best.sides, s:best.s, mask:m, said, rim, cut };
}
/* what is outside the ring and belongs to a handle or a stand goes. Below the widest line that is everything; above it the finder says what is miniature */
async function offHandle(R){
  const w = J.cw, h = J.ch, at = ringAt(R), c = Math.cos(R.t), s = Math.sin(R.t), put = (u, v) => [R.cx + u * c - v * s, R.cy + u * s + v * c], cut = J.cut, S = Float32Array.from(cut), low = new Uint8Array(w * h); let n = 0, all = 0;
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++){ const i = y * w + x; if (cut[i] < .02) continue; all++; const d = at(x, y)[0]; if (d < 1) continue; const v = -(x - R.cx) * s + (y - R.cy) * c; if (v > -R.h * .5){ low[i] = 1; if (cut[i] > .5) n++; } }
  if (n < all * .004) return { cut:S, off:0 };
  /* places on the handle, places on the base and places on the miniature */
  const D = outlineMap(low, w, h), P = [], far = []; for (let y = 4; y < h; y += 8) for (let x = 4; x < w; x += 8){ const d = D[y * w + x]; if (d > 5) far.push([Math.min(d, 26), x, y]); } far.sort((p, q) => q[0] - p[0]); for (const [d, x, y] of far){ if (P.length > 5) break; if (P.every(p => Math.hypot(p[0] - x, p[1] - y) > R.a * .55)) P.push([x, y, 0]); }
  const top = []; for (const u of [-.55, 0, .55]){ const [x, y] = put(u * R.a, -R.h * .5 + R.b * .6); if (y < h && y > 0) top.push([x, y, 1]); }
  const I = new Float32Array(w * h); for (let i = 0; i < I.length; i++){ const y = i / w | 0; if (cut[i] > .5 && !low[i] && y < R.cy - R.h - R.b * 1.15) I[i] = 1; } const U = outlineMap(I, w, h), body = []; { const L = []; for (let y = 4; y < h; y += 8) for (let x = 4; x < w; x += 8){ const d = U[y * w + x]; if (d > 4) L.push([d, x, y]); } L.sort((p, q) => q[0] - p[0]); for (const [d, x, y] of L){ if (body.length > 3) break; if (body.every(p => Math.hypot(p[0] - x, p[1] - y) > R.a * .5)) body.push([x, y, 1]); } }
  const M = (await ask(body.concat(top, P)))[0], fig = crisp(M.z); J.dbg.off = [body.length, top.length, P.length, +M.q.toFixed(2)];
  /* only the bits that hang on to what has gone, beside the ring: a sword or a cloak further out is left alone */
  const beside = new Uint8Array(w * h); for (let i = 0; i < beside.length; i++) if (cut[i] > .3 && !low[i]){ const x = i % w, y = (i - x) / w, d = at(x, y)[0]; if (d > 0 && fig[i] < .5 && y > R.cy - R.h - R.b * 2 - R.a * .5) beside[i] = 1; }
  const j = new Uint8Array(w * h); for (let i = 0; i < j.length; i++) j[i] = beside[i] || low[i]; const B = blobs(j, w, h), ok = new Set(); for (let i = 0; i < j.length; i++) if (low[i]) ok.add(B.L[i]); for (let i = 0; i < j.length; i++) if (j[i] && ok.has(B.L[i])) S[i] = 0;
  /* and the crumbs left between the ring and what has gone */
  { const o = new Uint8Array(w * h); for (let i = 0; i < o.length; i++) if (S[i] > .1){ const x = i % w; if (at(x, (i - x) / w)[0] > .5) o[i] = 1; } const C = blobs(o, w, h), by = new Set(); for (let i = w + 1; i < o.length - w - 1; i++) if (C.L[i] && (low[i - 2] || low[i + 2] || low[i + w] || low[i - w])) by.add(C.L[i]); for (let i = 0; i < o.length; i++) if (by.has(C.L[i]) && C.B[C.L[i]].n < all * .025) S[i] = 0; }
  return { cut:tidy(S), off:+(n / all).toFixed(3) };
}
/* one picture: green = light, blue = outline. (red = part, filled in later) */
function bake(ring){
  const w = J.cw, h = J.ch, cut = J.cut; let x0 = w, x1 = 0, y0 = h, y1 = 0; for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) if (cut[y * w + x] > .3){ if (x < x0) x0 = x; if (x > x1) x1 = x; if (y < y0) y0 = y; if (y > y1) y1 = y; } if (x1 - x0 < 12 || y1 - y0 < 12) throw new Error('nothing');
  x0 = Math.max(0, x0 - 2); y0 = Math.max(0, y0 - 2); x1 = Math.min(w, x1 + 3); y1 = Math.min(h, y1 + 3); /* the base may carry on below the photo */ if (ring){ y1 = Math.max(y1, Math.ceil(ring.cy + Math.hypot(ring.a * Math.sin(ring.t || 0), ring.b * Math.cos(ring.t || 0))) + 3); x0 = Math.max(0, Math.min(x0, Math.floor(ring.cx - ring.a) - 2)); x1 = Math.min(w, Math.max(x1, Math.ceil(ring.cx + ring.a) + 3)); } const bw = x1 - x0, bh = y1 - y0, k = Math.min(992 / bw, 1504 / bh), W = Math.round(bw * k), H = Math.round(bh * k), n = W * H, ox = OW - W >> 1, oy = OH - H >> 1;
  /* the photo itself, as sharp as it was taken */
  const q = J.src, pic = resize(q.rgba, q.w, q.h, 4, W, H, q.x + x0 / J.k, q.y + y0 / J.k, bw / J.k, bh / J.k), g = new Float32Array(n); for (let i = 0; i < n; i++) g[i] = (.299 * pic[i * 4] + .587 * pic[i * 4 + 1] + .114 * pic[i * 4 + 2]) / 255;
  J.gm = g; J.geo = { x0, y0, bw, bh, k, W, H, ox, oy }; const al = placed()(cut); if (y1 > h) al.fill(0, Math.max(0, Math.floor((h - y0) * H / bh - 1.5)) * W);   /* nothing is known below the photo */
  /* the light: how bright the primer is there, whatever colour the primer is */
  const L = new Float32Array(n), sure = new Float32Array(n), c = [0, 0, 0], at8 = v => lin[Math.min(255, Math.max(0, Math.round(v)))]; for (let i = 0; i < n; i++) if (al[i] > .97) for (let j = 0; j < 3; j++) c[j] += at8(pic[i * 4 + j]); const len = Math.hypot(...c) || 1;
  for (let i = 0; i < n; i++) L[i] = Math.max(0, (at8(pic[i * 4]) * c[0] + at8(pic[i * 4 + 1]) * c[1] + at8(pic[i * 4 + 2]) * c[2]) / len);
  /* the rim of the cut-out has background mixed in: carry the light out from just inside */
  { const solid = boxBlur(Float32Array.from(al, v => v > .97 ? 1 : 0), W, H, 2); for (let i = 0; i < n; i++) sure[i] = solid[i] > .985 ? 1 : 0; const S = new Float32Array(n), V = sure.slice(); for (let i = 0; i < n; i++) S[i] = L[i] * sure[i];
    for (const r of [2, 4, 8, 16]){ const a1 = boxBlur(S, W, H, r), b1 = boxBlur(V, W, H, r); for (let i = 0; i < n; i++) if (!V[i] && b1[i] > .02){ S[i] = a1[i] / b1[i]; V[i] = 1; } } for (let i = 0; i < n; i++) if (!sure[i] && V[i]) L[i] = S[i]; }
  /* sprayed primer is speckled: calm it, keep the shapes */
  const t = L.map(Math.sqrt), rough = []; for (let y = 3; y < H - 3; y += 5) for (let x = 3; x < W - 3; x += 5){ const i = y * W + x; if (sure[i]) rough.push(Math.abs(4 * t[i] - t[i - 2] - t[i + 2] - t[i - 2 * W] - t[i + 2 * W]) / 4); } rough.sort((p, r) => p - r);
  const all = []; for (let i = 0; i < n; i += 7) if (sure[i]) all.push(t[i]); all.sort((p, r) => p - r); const at = f => all.length ? all[Math.min(all.length - 1, all.length * f | 0)] : 1, /* pure black is a real answer, not a missing one */ noise = (rough[rough.length * .5 | 0] || 0) / Math.max(.05, at(.9)), calm = Math.min(1, Math.max(0, (noise - .012) / .03));
  let u = t; if (calm > .02){ const s1 = guided(t, t, W, H, 3, (noise * at(.9) * 1.6) ** 2 + 1e-6), s2 = guided(s1, s1, W, H, 5, (noise * at(.9) * .9) ** 2 + 1e-6); u = t.map((v, i) => v + (s2[i] - v) * calm); }
  /* even it out so paint looks like paint: middle tones sit where the Studio's own miniatures have them */
  const lo = at(.01) ** 2 * .55, hi = Math.max(lo + .004, at(.93) ** 2), mid = Math.max(.02, (at(.5) ** 2 - lo) / (hi - lo || 1)), gam = Math.min(1.25, Math.max(.42, Math.log(.52) / Math.log(Math.min(.95, mid))));
  const res = new Uint8ClampedArray(OW * OH * 4), enc = v => 255 * (v <= .0031308 ? 12.92 * v : 1.055 * Math.pow(v, 1 / 2.4) - .055); for (let i = 3; i < res.length; i += 4) res[i] = 255;
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++){ const i = y * W + x, o = ((y + oy) * OW + x + ox) * 4; if (al[i] < .02) continue; res[o] = 8; res[o + 1] = enc(Math.min(1, Math.pow(Math.max(0, (u[i] * u[i] - lo) / (hi - lo || 1)), gam) / 1.55)); res[o + 2] = al[i] * 255; }
  let mended = 0; try { if (ring){ const k = W / bw; mended = fillRing(res, OW, OH, { cx:(ring.cx - x0) * k + ox, cy:(ring.cy - y0) * k + oy, a:ring.a * k, b:ring.b * k, h:ring.h * k, t:ring.t || 0 }) ? 1 : 0; } else mended = mendBases(res, OW, OH); } catch (x){}   /* the base, whole: from its ring, or a finger over its edge */
  J.src = J.pic = null; R = null; return { pic:res, geo:J.geo, mended, dbg:{ noise, calm, gam, mid, qs:[.01, .1, .25, .5, .75, .93, .99].map(f => +(at(f) ** 2).toFixed(4)) } };
}
/* a miniature made earlier, opened again to change its parts. pic: the picture above */
async function reopen(id, pic){
  await ready(id, ['ort', 'enc']); let x0 = OW, x1 = 0, y0 = OH, y1 = 0; for (let y = 0; y < OH; y++) for (let x = 0; x < OW; x++) if (pic[(y * OW + x) * 4 + 2] > 60){ if (x < x0) x0 = x; if (x > x1) x1 = x; if (y < y0) y0 = y; if (y > y1) y1 = y; } if (x1 <= x0) throw new Error('nothing');
  x0 = Math.max(0, x0 - 12); y0 = Math.max(0, y0 - 12); x1 = Math.min(OW, x1 + 13); y1 = Math.min(OH, y1 + 13); const W = x1 - x0, H = y1 - y0, k = 1024 / Math.max(W, H), cw = Math.round(W * k), ch = Math.round(H * k), rgb = new Float32Array(W * H * 3), al = new Float32Array(W * H), gm = new Float32Array(W * H);
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++){ const o = ((y + y0) * OW + x + x0) * 4, i = y * W + x, a = pic[o + 2] / 255, v = Math.min(255, pic[o + 1] * 1.12) * a + 52 * (1 - a); al[i] = a; gm[i] = v / 255; rgb[i * 3] = rgb[i * 3 + 1] = rgb[i * 3 + 2] = v; }
  J = { cw, ch, k, pic:resize(rgb, W, H, 3, cw, ch), edge:[0, 0, 0, 0], cut:resize(al, W, H, 1, cw, ch), gm, geo:{ x0:0, y0:0, bw:cw, bh:ch, k:1 / k, W, H, ox:x0, oy:y0 } };
  say(id, { stage:'study' }); await study(); return give();
}

/* ----- all its parts, found in the background -----
   A third copy does this. It is handed the picture, works through it by itself, and tells the page each time it knows more */
let Z = null;
function share(){ const c = J.crop, q = J.src, o = new Uint8ClampedArray(c.w * c.h * 4); for (let y = 0; y < c.h; y++) o.set(q.rgba.subarray(((y + q.y) * q.w + q.x) * 4, ((y + q.y) * q.w + q.x + c.w) * 4), y * c.w * 4); return { rgba:o, w:c.w, h:c.h, k:J.k, cw:J.cw, ch:J.ch, emb:Float32Array.from(J.emb.data), cut:bytes(J.cut) }; }
/* one made earlier: all there is of it is its grey picture */
function fromPic(pic){
  let x0 = OW, x1 = 0, y0 = OH, y1 = 0; for (let y = 0; y < OH; y++) for (let x = 0; x < OW; x++) if (pic[(y * OW + x) * 4 + 2] > 60){ if (x < x0) x0 = x; if (x > x1) x1 = x; if (y < y0) y0 = y; if (y > y1) y1 = y; } if (x1 <= x0) throw new Error('nothing');
  x0 = Math.max(0, x0 - 12); y0 = Math.max(0, y0 - 12); x1 = Math.min(OW, x1 + 13); y1 = Math.min(OH, y1 + 13); const w = x1 - x0, h = y1 - y0, k = 1024 / Math.max(w, h), cw = Math.round(w * k), ch = Math.round(h * k), rgba = new Uint8ClampedArray(w * h * 4), al = new Float32Array(w * h);
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++){ const o = ((y + y0) * OW + x + x0) * 4, i = y * w + x, a = pic[o + 2] / 255; al[i] = a; rgba[i * 4] = rgba[i * 4 + 1] = rgba[i * 4 + 2] = Math.min(255, pic[o + 1] * 1.12) * a + 52 * (1 - a); rgba[i * 4 + 3] = 255; }
  return { rgba, w, h, k, cw, ch, emb:null, cut:bytes(resize(al, w, h, 1, cw, ch)), al:Uint8Array.from({ length:OW * OH }, (_, i) => pic[i * 4 + 2]), geo:{ x0:0, y0:0, bw:cw, bh:ch, W:w, H:h, ox:x0, oy:y0 } };
}
const breathe = () => new Promise(r => setTimeout(r, 0));   /* lets the page's messages in */
async function split(id, a){
  Z = a.pic ? fromPic(a.pic) : a; Z.A = []; Z.n = 0; const z = Z, t0 = performance.now(); await ready(id, ['ort', 'dec', 'enc']); if (a.pic) place({ geo:z.geo, cut:z.cut, grey:1 }, 1);
  const view = t => { const c = resize(Float32Array.from(z.cut), z.cw, z.ch, 1, Math.min(PN, Math.ceil(t.pw / 4)), Math.min(PN, Math.ceil(t.ph / 4)), t.x, t.y, t.w, t.h), W = Math.min(PN, Math.ceil(t.pw / 4)), H = Math.min(PN, Math.ceil(t.ph / 4)), S = new Uint8Array(PN * PN); for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) if (c[y * W + x] > 127) S[y * PN + x] = 1; return S; };
  let x0 = z.cw, y0 = z.ch, x1 = 0, y1 = 0; for (let y = 0; y < z.ch; y++) for (let x = 0; x < z.cw; x++) if (z.cut[y * z.cw + x] > 127){ if (x < x0) x0 = x; if (x > x1) x1 = x; if (y < y0) y0 = y; if (y > y1) y1 = y; } if (x1 <= x0) throw new Error('nothing');
  const box = [x0, y0, x1 - x0 + 1, y1 - y0 + 1], whole = { x:0, y:0, w:z.cw, h:z.ch, f:1, pw:z.cw, ph:z.ch, cut:[0, 0, 0, 0], near:0 }, T4 = (a.plan && a.plan.near === 0 ? [] : tilesOf(box)).map(t => { const p = Math.max(t.w, t.h) * .05, x = Math.max(0, t.x - p), y = Math.max(0, t.y - p), w = Math.min(z.cw, t.x + t.w + p) - x, h = Math.min(z.ch, t.y + t.h + p) - y, f = 1024 / Math.max(w, h); return { x, y, w, h, f, pw:Math.round(w * f), ph:Math.round(h * f), cut:[x > x0, y > y0, x + w < x1, y + h < y1], near:1 }; });
  const plan = Object.assign({}, PLAN, a.plan), cost = p => (p.n + p.more) * (p.win / 28) ** 2.4, looks = 190, total = cost(plan.whole) + T4.length * (cost(plan.close) + looks); let did = 0; z.part = () => Math.min(1, did / total); z.log = [];
  const look = async t => { const e = await embed(resize(z.rgba, z.w, z.h, 4, t.pw, t.ph, t.x / z.k, t.y / z.k, t.w / z.k, t.h / z.k), t.pw, t.ph, 4); await shut('enc'); return e; };
  const roam = async (t, p) => { const S = view(t); let all = 0, n = 0; for (const v of S) all += v; if (all < 60) return 0; const had = did; t.P = [];
    const mine = [], seen = []; let wide = 0; await askAll(S, all, p, async (x, y) => { const K = [], look = async win => { let more = 0; for (const q of await ask([[x * 4 + 2, y * 4 + 2, 1]], null, win)){ const k = keepAnswer(q, S, t, all); if (!k) continue; if (!k.part){ k.p = n; K.push(k); mine.push(k); z.A.push(k); } else if (k.q > .8 && k.st > .75 && !known(k, mine) && !known(k, seen)){ more = 1; if (win !== p.win) seen.push(k); } } return more; }; t.P.push([x, y]); if (await look(p.win) && p.wide){ wide++; did += 2; await look(p.wide); } n++; did += (p.win / 28) ** 2.4; if (n % 4 === 0) await breathe(); return K; }); did = had + cost(p); return n + '+' + wide; };
  const note = (w, n) => z.log.push(w + ' ' + (n || '') + ' at ' + Math.round(performance.now() - t0));
  J = { emb:z.emb ? T(z.emb, [1, 256, 64, 64]) : await look(whole) }; z.emb = null; note('start'); note('whole', await roam(whole, plan.whole)); z.set = 1; if (!T4.length) z.done = 1; tell();
  for (let i = 0; i < T4.length; i++){ await breathe(); await ready(id, ['enc']); J = { emb:await look(T4[i]), near:1 }; did += looks; note('looked'); note('close', await roam(T4[i], plan.close)); z.set++; if (i === T4.length - 1) z.done = 1; tell(); }
  return { log:z.log, answers:z.A.length };
}
/* is it painted already? Then colour jumps from one part to the next. Primer changes with the light, but hardly in colour.
   0: primed, 1: painted. M: its parts, in the Studio's picture */
function paintedAlready(col, w, h, M){
  let K = 0; for (const v of M) if (v > K) K = v; if (K < 4) return 0; const J = new Map(), R = 6;
  /* either side of every join, a few steps in */
  const add = (p, q, i, j) => { const k = p < q ? p * 256 + q : q * 256 + p; let e = J.get(k); if (!e) J.set(k, e = { n:0, a:[[], [], []], b:[[], [], []] }); e.n++; if (e.a[0].length > 160) return; const A = p < q ? i : j, B = p < q ? j : i; for (let c = 0; c < 3; c++){ e.a[c].push(col[A * 3 + c]); e.b[c].push(col[B * 3 + c]); } };
  for (let y = R; y < h - R; y++) for (let x = R; x < w - R; x++){ const i = y * w + x, p = M[i]; if (!p) continue;
    if (M[i + 1] && M[i + 1] !== p && M[i - R + 1] === p && M[i + R] === M[i + 1]) add(p, M[i + 1], i - 3, i + 4); if (M[i + w] && M[i + w] !== p && M[i - (R - 1) * w] === p && M[i + R * w] === M[i + w]) add(p, M[i + w], i - 3 * w, i + 4 * w); }
  const mid = v => { v.sort((a, b) => a - b); return v[v.length >> 1]; }, L = [];
  for (const e of J.values()){ if (e.n < 10) continue; const a = e.a.map(mid), b = e.b.map(mid), sa = a[0] + a[1] + a[2] + .03, sb = b[0] + b[1] + b[2] + .03; let d = 0; for (let c = 0; c < 3; c++) d += Math.abs((a[c] + .01) / sa - (b[c] + .01) / sb); L.push(d); }
  if (L.length < 6) return 0; L.sort((a, b) => a - b); const v = L[Math.min(L.length - 1, Math.floor(L.length * .9))]; paintedAlready.v = v; return Math.max(0, Math.min(1, (v - .2) / .1));
}
/* where it ended up in the Studio's picture, and its last outline */
function place(a, quiet){ const z = Z; if (!z) return; z.geo = a.geo; z.cut = a.cut; for (const k of z.A){ delete k.a; delete k.s; } const G = z.geo, [w, h] = mapSize(G.bw, G.bh), c = Float32Array.from(z.cut); z.Q = [w, h]; z.S = Uint8Array.from(resize(c, z.cw, z.ch, 1, w, h, G.x0, G.y0, G.bw, G.bh), v => v > 127 ? 1 : 0); z.al = a.al || z.al;
  const p = resize(z.rgba, z.w, z.h, 4, G.W, G.H, G.x0 / z.k, G.y0 / z.k, G.bw / z.k, G.bh / z.k), g = new Float32Array(G.W * G.H); z.E = null; for (let c = 0; c < 3; c++){ for (let i = 0; i < g.length; i++) g[i] = p[i * 4 + c] / 255; const e = edgeMap(g, G.W, G.H); if (!z.E) z.E = e; else for (let i = 0; i < e.length; i++) if (e[i] > z.E[i]) z.E[i] = e[i]; if (a.grey) break; } z.col = z.full = null; if (!a.grey){ z.full = Uint8ClampedArray.from(p); const w = G.W >> 1, h = G.H >> 1, q = resize(p, G.W, G.H, 4, w, h); z.col = new Float32Array(w * h * 3); for (let i = 0; i < w * h; i++) for (let c = 0; c < 3; c++) z.col[i * 3 + c] = lin[Math.max(0, Math.min(255, Math.round(q[i * 4 + c])))]; } if (!quiet && z.set) tell(); }
/* a painted one: a piece is cut wherever the paint changes inside it, so straps, cuffs and grips come away from what they are wrapped round.
   First the few paints the whole model is made of, then which of them each dot is. Light and shade do not count: hue does, and whether there is any colour at all.
   M: the pieces, C: the colours (rgba), both W by H. Gives a new map, or null when nothing changes */
function paint97(M, C, W, H, o){
  o = Object.assign({ far:13, min:.0002, thin:3.6, r:2, most:250, soft:10.5 }, o); const N = W * H, LN = new Float32Array(256).map((_, i) => { i /= 255; return i > .04045 ? ((i + .055) / 1.055) ** 2.4 : i / 12.92; }), CB = new Float32Array(4097).map((_, i) => { i /= 4096; return i > .008856 ? Math.cbrt(i) : 7.787 * i + 16 / 116; });
  let x0 = W, y0 = H, x1 = 0, y1 = 0, all = 0; for (let y = 3; y < H - 3; y++) for (let x = 3, i = y * W + 3; x < W - 3; x++, i++) if (M[i]){ all++; if (x < x0) x0 = x; if (x > x1) x1 = x; if (y < y0) y0 = y; if (y > y1) y1 = y; } if (all < 4000) return null; const w = x1 - x0 + 1, h = y1 - y0 + 1, n = w * h, m = new Uint8Array(n); for (let y = 0; y < h; y++) m.set(M.subarray((y + y0) * W + x0, (y + y0) * W + x0 + w), y * w);
  /* each dot as paint: which way its hue points, how much colour there is, and, where there is none, how light it is. S: how sure */
  const E = [0, 1, 2].map(() => new Float32Array(n)), S = new Float32Array(n);
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++){ const q = y * w + x, v = m[q]; if (!v) continue; const i = (y + y0) * W + x + x0; let r = 0, g = 0, b = 0, k = 0; for (let e = -1; e <= 1; e++) for (let u = -1; u <= 1; u++){ const j = i + e * W + u; if (M[j] !== v) continue; const f = e && u ? 1 : e || u ? 2 : 4; r += LN[C[j * 4]] * f; g += LN[C[j * 4 + 1]] * f; b += LN[C[j * 4 + 2]] * f; k += f; } r /= k; g /= k; b /= k;
    const X = CB[Math.min(4096, (.4124 * r + .3576 * g + .1805 * b) / .9505 * 4096 | 0)], Y = CB[Math.min(4096, (.2126 * r + .7152 * g + .0722 * b) * 4096 | 0)], Z = CB[Math.min(4096, (.0193 * r + .1192 * g + .9505 * b) / 1.089 * 4096 | 0)], L = 116 * Y - 16, a = 500 * (X - Y), d = 200 * (Y - Z), c = Math.hypot(a, d) + 1e-6, s = Math.max(0, Math.min(1, (c * 46 / (L + 14) - 5) / 11)), t = s * s * (3 - 2 * s);
    E[0][q] = t * 28 * a / c; E[1][q] = t * 28 * d / c; E[2][q] = L * .26 * (1 - .75 * t); S[q] = Math.max(.03, Math.min(1, (L - 4) / 16)); }
  /* the paints: a spread of dots, gathered into clumps, and clumps that are the same paint put together */
  const pts = [], skip = Math.max(1, Math.round(all / 7000)); let z = 0; for (let y = 3; y < h - 3; y++) for (let x = 3; x < w - 3; x++){ const q = y * w + x, v = m[q]; if (v && S[q] > .3 && m[q - 3] === v && m[q + 3] === v && m[q - 3 * w] === v && m[q + 3 * w] === v && ++z % skip === 0) pts.push(q); } if (pts.length < 200) return null;
  const gap = (p, q) => (p[0] - q[0]) ** 2 + (p[1] - q[1]) ** 2 + (p[2] - q[2]) ** 2, at = q => [E[0][q], E[1][q], E[2][q]], K = [at(pts[pts.length >> 1])], D = pts.map(q => gap(at(q), K[0])); while (K.length < 20){ /* the next one is far from the rest, but not a stray: the middle of the far ones nearest to it */ let b = 0, i = 0; D.forEach((d, j) => { if (d > b){ b = d; i = j; } }); if (b < 40) break; const c = at(pts[i]); K.push(c); pts.forEach((q, j) => { const d = gap(at(q), c); if (d < D[j]) D[j] = d; }); }
  let G = []; for (let t = 0; t < 12; t++){ const s = K.map(() => [0, 0, 0, 0]); for (const q of pts){ const p = at(q); let b = 1e9, i = 0; K.forEach((c, j) => { const d = gap(p, c); if (d < b){ b = d; i = j; } }); const f = S[q]; for (let c = 0; c < 3; c++) s[i][c] += p[c] * f; s[i][3] += f; } s.forEach((v, i) => { if (v[3]) K[i] = [v[0] / v[3], v[1] / v[3], v[2] / v[3]]; }); G = s; }
  let P = K.map((c, i) => ({ c, n:G[i][3] })).filter(p => p.n > pts.length * .0012); for (;;){ let b = o.far * o.far, i = -1, j = 0; for (let p = 0; p < P.length; p++) for (let q = p + 1; q < P.length; q++){ const d = gap(P[p].c, P[q].c); if (d < b){ b = d; i = p; j = q; } } if (i < 0) break; const p = P[i], q = P[j], s = p.n + q.n; p.c = p.c.map((v, k) => (v * p.n + q.c[k] * q.n) / s); p.n = s; P.splice(j, 1); } if (P.length < 2) return null;
  /* each dot takes the paint that suits it and its neighbours in the same piece. A dot in deep shade says little, so its neighbours decide */
  const lab = new Uint8Array(n), low = new Float32Array(n).fill(1e9), cap = (o.far * 1.6) ** 2, V = new Float32Array(n), T = new Float32Array(n), Q = new Float32Array(n), R = o.r;
  P.forEach((p, k) => { for (let q = 0; q < n; q++) if (m[q]) V[q] = Math.min(cap, (E[0][q] - p.c[0]) ** 2 + (E[1][q] - p.c[1]) ** 2 + (E[2][q] - p.c[2]) ** 2) * S[q];
    for (let t = 0; t < 2; t++){ const a = t ? Q : V, d = t ? V : Q, st = t ? w : 1; for (let y = 0; y < h; y++) for (let x = 0; x < w; x++){ const q = y * w + x, v = m[q]; if (!v) continue; let s = a[q], c = 1; for (let e = 1; e <= R; e++){ const i = q - e * st; if ((t ? y : x) < e || m[i] !== v) break; s += a[i]; c++; } for (let e = 1; e <= R; e++){ const i = q + e * st; if ((t ? h - y : w - x) <= e || m[i] !== v) break; s += a[i]; c++; } d[q] = s / c; } }
    for (let q = 0; q < n; q++) if (m[q] && V[q] < low[q]){ low[q] = V[q]; lab[q] = k + 1; } });
  /* one paint in one piece, all joined up: a new piece. Crumbs, and slivers that are all side and no middle, go back to what they run along */
  let L; for (let t = 0; t < 6; t++){ L = clumps(); let gone = 0; const to = new Map(); L.B.forEach((b, k) => { if (!b) return; const thick = 2 * b.n / Math.max(1, b.rim); if ((b.n >= all * o.min * (t ? 1 : .35) && thick >= o.thin * (t ? 1 : .6)) || !b.e.size) return; let c = 0, q = 0; for (const [j, v] of b.e){ const s = v * (L.B[j].n > b.n ? 4 : 1); if (s > c){ c = s; q = j; } } if (q){ to.set(k, L.B[q].l); gone++; } }); if (!gone) break; for (let q = 0; q < n; q++){ const l = to.get(L.id[q]); if (l) lab[q] = l; } }
  function clumps(){ const id = new Int32Array(n), B = [null], q = new Int32Array(n); for (let s = 0; s < n; s++){ if (id[s] || !m[s]) continue; const k = B.length, v = m[s], l = lab[s]; let a = 0, z = 0; q[z++] = s; id[s] = k; while (a < z){ const p = q[a++], x = p % w; for (const i of [x ? p - 1 : -1, x < w - 1 ? p + 1 : -1, p - w, p + w]) if (i >= 0 && i < n && !id[i] && m[i] === v && lab[i] === l){ id[i] = k; q[z++] = i; } } B.push({ n:z, l, m:v, rim:0, e:new Map() }); }
    const touch = (p, i) => { const a = id[p], b = id[i]; if (a === b) return; if (a) B[a].rim++; if (b) B[b].rim++; if (a && b && B[a].m === B[b].m){ B[a].e.set(b, (B[a].e.get(b) || 0) + 1); B[b].e.set(a, (B[b].e.get(a) || 0) + 1); } }; for (let y = 0; y < h; y++) for (let x = 0; x < w; x++){ const p = y * w + x; if (x < w - 1) touch(p, p + 1); if (y < h - 1) touch(p, p + w); } return { id, B }; }
  /* paint stops at an edge, shade fades. Two clumps with no real edge between them are one paint after all */
  L = clumps(); const up = L.B.map((_, i) => i), top = k => { while (up[k] !== k) k = up[k] = up[up[k]]; return k; }; { const J = new Map(), id = L.id, B = L.B, d = 3; const see = (p, i, e) => { const a = id[p], b = id[i]; if (a === b || !a || !b || B[a].m !== B[b].m) return; let u = p, v = i; for (let k = 0; k < d && id[u - e] === a; k++) u -= e; for (let k = 0; k < d && id[v + e] === b; k++) v += e; const key = a < b ? a * 65536 + b : b * 65536 + a, f = Math.min(S[u], S[v]); let j = J.get(key); if (!j) J.set(key, j = [0, 0, 0, a < b ? a : b, a < b ? b : a]); const g = Math.hypot(E[0][u] - E[0][v], E[1][u] - E[1][v], E[2][u] - E[2][v]); j[0] += g * f; j[1] += f; j[2]++; };
    for (let y = 1; y < h - 1; y++) for (let x = 1; x < w - 1; x++){ const p = y * w + x; if (id[p]){ see(p, p + 1, 1); see(p, p + w, w); } } for (const [g, f, c, a, b] of J.values()) if (f / c < .12 || g / f < o.soft) up[top(b)] = top(a); for (let q = 0; q < n; q++) if (L.id[q]) L.id[q] = top(L.id[q]); const m2 = L.B.map(() => 0); for (let q = 0; q < n; q++) m2[L.id[q]]++; L.B.forEach((b, i) => { if (b) b.n = m2[i]; }); }
const live = L.B.map((b, k) => k).slice(1).filter(k => up[k] === k).sort((a, b) => L.B[b].n - L.B[a].n); if (live.length > o.most) return paint97(M, C, W, H, Object.assign({}, o, { far:o.far * 1.15, min:o.min * 1.5 })); const no = new Uint8Array(L.B.length); live.forEach((k, i) => { no[k] = i + 1; }); const out = new Uint8Array(N); for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) out[(y + y0) * W + x + x0] = no[L.id[y * w + x]]; for (let i = 0; i < N; i++) if (M[i] && !out[i]) out[i] = out[Math.max(y0, Math.min(y1, i / W | 0)) * W + Math.max(x0, Math.min(x1, i % W))]; return { map:out, n:live.length, paints:P };
}

/* painted already? Then its own paints say where one part stops and the next starts. Each old piece that was cut stays known as a bigger thing */
const jump97 = (z, r, G) => { const w = G.W >> 1, h = G.H >> 1, m = new Uint8Array(w * h); for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) m[y * w + x] = r.map[y * 2 * G.W + x * 2]; return paintedAlready(z.col, w, h, m); };
/* v097: after one look over the whole of it, is it painted? Only an answer: nothing is changed */
function soon97(z, r, G){ if (jump97(z, r, G) > .55) return 1; const p = z.full && paint97(r.map, z.full, G.W, G.H); return p && many97(p.paints) ? 1 : 0; }
function oldOf(z, r, G){
  let old = jump97(z, r, G); z.log.push('colour jump ' + (paintedAlready.v || 0).toFixed(3));
  const p = z.full && paint97(r.map, z.full, G.W, G.H); z.full = null; if (!p) return old; if (old < .6 && many97(p.paints)) old = .6; z.log.push('paints ' + p.paints.length + ', pieces ' + r.n + ' to ' + p.n); if (old < .3) return old;
  const kids = Array.from({ length:r.n + 1 }, () => new Set()); for (let i = 0; i < p.map.length; i++) if (p.map[i]) kids[r.map[i]].add(p.map[i]); const size = new Uint32Array(p.n + 1); for (const v of p.map) size[v]++; const seen = new Set(), all = r.groups.map(g => g.flatMap(k => [...kids[k]])).concat(kids.map(k => [...k])).filter(g => g.length > 1 && !seen.has(g.sort((a, b) => a - b).join()) && seen.add(g.join()));
  r.groups = all.map(g => [g, g.reduce((t, k) => t + size[k], 0)]).sort((a, b) => a[1] - b[1]).map(g => g[0]); r.map = p.map; r.n = p.n; return old;
}
/* two real colours or more, each a fair bit of the model: that is paint, not the light in the room */
function many97(P){ const all = P.reduce((t, p) => t + p.n, 0), C = P.filter(p => Math.hypot(p.c[0], p.c[1]) > 14 && p.n > all * .007); return C.some((p, i) => C.some((q, j) => j > i && (Math.hypot(p.c[0] - q.c[0], p.c[1] - q.c[1]) > 16 || p.c[0] * q.c[0] + p.c[1] * q.c[1] < .87 * Math.hypot(p.c[0], p.c[1]) * Math.hypot(q.c[0], q.c[1])))); }
function tell(){ const z = Z; if (!z.geo || !z.A.length) return; const t = performance.now(), G = z.geo, r = piecesOf(z.A, { x:G.x0, y:G.y0, w:G.bw, h:G.bh }, z.S, z.Q[0], z.Q[1], z.E, G.W, G.H, i => z.al[(((i / G.W | 0) + G.oy) * OW + i % G.W + G.ox)] > 0), o = new Uint8Array(OW * OH); let soon = 0; if (!z.done && z.col && !z.peek){ z.peek = 1; soon = soon97(z, r, G); } const old = z.done && z.col ? oldOf(z, r, G) : 0; for (let y = 0; y < G.H; y++) o.set(r.map.subarray(y * G.W, y * G.W + G.W), (y + G.oy) * OW + G.ox);
  /* what was drawn in below the photo belongs with the base it carries on from */
  { const end = Math.floor((z.ch - G.y0) * G.H / G.bh) + G.oy - 4; if (G.y0 + G.bh > z.ch + 2 && end > 12){ const n = new Map(); for (let y = end - 10; y < end; y++) for (let x = 0; x < OW; x++){ const v = o[y * OW + x]; if (v) n.set(v, (n.get(v) || 0) + 1); } const top = [...n].sort((p, q) => q[1] - p[1])[0]; if (top) for (let i = end * OW; i < o.length; i++) o[i] = z.al[i] > 0 ? top[0] : 0; } }
  postMessage({ stage:'pieces', soon, old, map:o, n:r.n, groups:r.groups, part:z.part(), done:z.done ? 1 : 0, ms:Math.round(performance.now() - t) }, [o.buffer]); }

const bufs = o => [...new Set(Object.values(o).concat(Object.values(o.src || {})).filter(v => v && v.buffer).map(v => v.buffer))];
/* one thing at a time, in the order asked. (To stop, the page closes this copy.) */
let line = Promise.resolve();
onmessage = e => { const m = e.data; if (m.do === 'place'){ try { place(m.a); } catch (x){ say(m.id, { err:'failed', why:String(x && x.stack || x).slice(0, 400) }); return; } return say(m.id, { ok:1 }); } line = line.then(() => work(m)); };
async function work({ id, do:what, a }){
  try {
    if (what === 'ready'){ await ready(id, a.ks); return say(id, { ok:1 }); }
    if (what === 'look' || what === 'reopen'){ const r = what === 'look' ? await look(id, a.rgba, a.w, a.h, a.box, a.mine, a.keep) : await reopen(id, a.pic); return say(id, { ok:1, r }, bufs(r)); }
    if (what === 'split'){ const r = await split(id, a); return say(id, { ok:1, r }); }
    if (what === 'take'){ const r = await take(id, a.o, a.up); return say(id, { ok:1, r }, r.cut ? [r.cut.buffer] : []); }
    if (what === 'rub'){ const r = await rub(a); return say(id, { ok:1, r }, [(r.live || r.mask).buffer]); }
    if (what === 'other'){ const r = other(); return say(id, { ok:1, r }, r ? [r.mask.buffer] : []); }
    if (what === 'one'){ const r = await one(a.at); return say(id, { ok:1, r }, [r.cut.buffer]); }
    if (what === 'share'){ const r = share(); return say(id, { ok:1, r }, bufs(r)); }
    if (what === 'crease'){ const r = splitPiece(a); return say(id, { ok:1, r }, r ? [r.map.buffer] : []); }
    /* the ring: laid where the base was tapped (at), or where it has been dragged to (ring). cut: the cut-out as it was before any ring */
    if (what === 'ring'){ if (a.cut) J.cut = Float32Array.from(a.cut, v => v / 255); const R = a.ring || await ringFrom(a.at); if (!R) return say(id, { ok:1, r:null }); const o = a.keep ? { cut:J.cut, off:0 } : await offHandle(R); J.cut = o.cut; return say(id, { ok:1, r:{ ring:{ cx:R.cx, cy:R.cy, a:R.a, b:R.b, h:R.h, t:R.t }, cut:bytes(o.cut), off:o.off, dbg:J.dbg } }); }
    if (what === 'base'){ const r = await baseSelf(); return say(id, { ok:1, r }, r ? [r.mask.buffer] : []); }
    if (what === 'drop'){ R = null; return say(id, { ok:1 }); }
    if (what === 'cut'){ J.cut = Float32Array.from(a.mask, v => v / 255); return say(id, { ok:1 }); }
    if (what === 'bake'){ const r = bake(a && a.ring); return say(id, { ok:1, r }, [r.pic.buffer]); }
  } catch (x){ say(id, { err:/nothing|offline/.test(x.message) ? x.message : 'failed', why:String(x && x.stack || x).slice(0, 400) }); }
}
