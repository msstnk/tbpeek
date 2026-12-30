
// Client-side trend forecast with the trend-pred ONNX model
// (onnxruntime-web, WASM). Preprocessing and restoration port
// trend-pred's render_check.py protocol: the model prefix drops
// the oldest points so its length is a whole number of patches;
// the value channel carries the per-patch causal frame (patch j
// normalized by the mean and p90-p10 scale -- fallbacks:
// population std, then 1.0 -- of the points up to its own end)
// and the diff channel is the raw point difference over the
// current point's patch scale. The tail reference and the
// restore use the origin frame: full-prefix mean with the local
// scale (p90 - p10 of the last min(n, 512) points; fallbacks:
// that window's std, then the global full-prefix scale);
// log(local / global) is fed as log_scale_ratio. The output q
// [4, 9] holds per-chunk quantiles (TAUS 0.02 .. 0.98) of the
// chunk mean level relative to tailRef: the centre is q[.][4],
// Sigma = (q[.][6] - q[.][2]) / 2, and the band is centre +/-
// Sigma, drawn stepped per chunk like render_check. The session
// loads lazily, once.
const TREND_PATCH = 32;
const TREND_MAX_PATCHES = 256;
const TREND_CHUNKS = 4;
const TREND_MAX_POINTS = TREND_MAX_PATCHES * TREND_PATCH; // 8192
const TREND_MIN_POINTS = 32;

// Percentile with linear interpolation (numpy's default).
function trendPercentile(sorted, q) {
  if (sorted.length === 1) return sorted[0];
  const rank = (q / 100) * (sorted.length - 1);
  const lo = Math.floor(rank);
  const hi = Math.ceil(rank);
  if (lo === hi) return sorted[lo];
  return sorted[lo] + (sorted[hi] - sorted[lo]) * (rank - lo);
}

// Frame scale of a value prefix: p90 - p10, falling back to the
// population std, then 1.0 (trend-pred's instance_norm_scale).
export function trendFrameScale(values) {
  const sorted = Array.from(values).sort((a, b) => a - b);
  let scale = trendPercentile(sorted, 90) - trendPercentile(sorted, 10);
  if (scale === 0) {
    let m = 0;
    for (const v of values) m += v;
    m /= values.length;
    let sq = 0;
    for (const v of values) sq += (v - m) * (v - m);
    scale = Math.sqrt(sq / values.length);
  }
  if (scale === 0) scale = 1;
  return scale;
}

// Origin frame scales (train.py origin_scale): global is the
// full-prefix frame scale; local is the p90 - p10 of the last
// min(n, 512) points, falling back to that window's std, then to
// global.
function trendOriginScale(values) {
  const scaleGlobal = trendFrameScale(values);
  const w = values.slice(-512);
  const sorted = Array.from(w).sort((a, b) => a - b);
  let scaleLocal = trendPercentile(sorted, 90) - trendPercentile(sorted, 10);
  if (scaleLocal === 0) {
    let m = 0;
    for (const v of w) m += v;
    m /= w.length;
    let sq = 0;
    for (const v of w) sq += (v - m) * (v - m);
    scaleLocal = Math.sqrt(sq / w.length);
  }
  if (scaleLocal === 0) scaleLocal = scaleGlobal;
  return { scaleLocal, scaleGlobal };
}

function trendNorm(values, mean, scale) {
  const norm = new Float64Array(values.length);
  for (let i = 0; i < values.length; i++) {
    norm[i] = Math.min(10, Math.max(-10, (values[i] - mean) / scale));
  }
  return norm;
}

export function trendBuildInput(values, horizon) {
  const n = values.length;
  let sum = 0;
  for (const v of values) sum += v;
  const mean = sum / n;
  const { scaleLocal, scaleGlobal } = trendOriginScale(values);
  // Value channel: per-patch causal frames (frame j covers the
  // points up to the end of patch j). The diff channel is the raw
  // point difference over the current point's patch scale.
  const base = new Float64Array(n);
  const numPatches = Math.ceil(n / TREND_PATCH);
  const patchScales = new Float64Array(numPatches);
  let frameSum = 0;
  for (let j = 0; j < numPatches; j++) {
    const start = j * TREND_PATCH;
    const end = Math.min(n, start + TREND_PATCH);
    for (let i = start; i < end; i++) frameSum += values[i];
    const frameMean = frameSum / end;
    const frameScale = trendFrameScale(values.slice(0, end));
    patchScales[j] = frameScale;
    for (let i = start; i < end; i++) {
      base[i] = Math.min(10, Math.max(-10, (values[i] - frameMean) / frameScale));
    }
  }
  const x = new Float32Array(TREND_MAX_PATCHES * TREND_PATCH * 2);
  for (let i = 0; i < n; i++) {
    x[i * 2] = base[i];
    const d = i === 0 ? 0 : (values[i] - values[i - 1]) / patchScales[Math.floor(i / TREND_PATCH)];
    x[i * 2 + 1] = Math.min(10, Math.max(-10, d));
  }
  const mask = new Uint8Array(TREND_MAX_PATCHES);
  for (let p = 0; p < numPatches; p++) mask[p] = 1;
  return { x, mask, numPatches, mean, scaleLocal, scaleGlobal };
}

// Mean of the last tailK origin-frame normalized values;
// tailK follows render_check: horizon / (chunks * 2), at least 1.
export function trendTailRef(norm, horizon) {
  const n = norm.length;
  const tailK = Math.max(1, Math.min(n, Math.max(1, Math.floor(horizon / (TREND_CHUNKS * 2)))));
  let acc = 0;
  for (let i = n - tailK; i < n; i++) acc += norm[i];
  return acc / tailK;
}

// Drawable position at a fraction of the horizon (0 = the first
// forecast point index, 1 = the horizon end), on the ctx mapping.
function trendXAt(ctx, frac) {
  const ahead = 1 + frac * ctx.horizon;
  return {
    step: ctx.lastStep + ahead * ctx.stepInt,
    rel: ctx.lastRel + ahead * ctx.relInt
  };
}

export function trendComputeChunks(points, q, norm, mean, scale) {
  const pts = points.slice(-TREND_MAX_POINTS);
  const n = pts.length;
  const horizon = Math.max(1, Math.floor(n * 0.25));
  const tailRef = trendTailRef(norm, horizon);
  const tailStart = Math.max(0, n - 257);
  let stepInt = 1, relInt = 0, cnt = 0, sSum = 0, rSum = 0;
  for (let i = tailStart + 1; i < n; i++) {
    sSum += pts[i][0] - pts[i - 1][0];
    rSum += pts[i][3] - pts[i - 1][3];
    cnt++;
  }
  if (cnt > 0) { stepInt = sSum / cnt; relInt = rSum / cnt; }
  const ctx = {
    n, horizon, stepInt, relInt,
    lastStep: pts[n - 1][0], lastRel: pts[n - 1][3],
    mean, scale
  };
  // Centre line and band, stepped per chunk like render_check:
  // chunk c spans horizon share [c / 4, (c + 1) / 4] at a constant
  // centre, with the band at centre +/- Sigma.
  const chunks = [], line = [], bandLoPts = [], bandHiPts = [];
  for (let c = 0; c < TREND_CHUNKS; c++) {
    const centre = mean + scale * (tailRef + q[c][4]);
    const sigma = scale * (q[c][6] - q[c][2]) / 2;
    const mid = trendXAt(ctx, (c + 0.5) / TREND_CHUNKS);
    chunks.push({ step: mid.step, rel: mid.rel, value: centre });
    for (const frac of [c / TREND_CHUNKS, (c + 1) / TREND_CHUNKS]) {
      const x = trendXAt(ctx, frac);
      line.push({ step: x.step, rel: x.rel, value: centre });
      bandLoPts.push({ step: x.step, rel: x.rel, value: centre - sigma });
      bandHiPts.push({ step: x.step, rel: x.rel, value: centre + sigma });
    }
  }
  return { chunks, line, bandLoPts, bandHiPts };
}

// Power-law forecast of a plotted series: fit y = a + b * u^-c with
// u = x / lastX over the latter half of the points (c by grid search,
// a and b by linear least squares for each c), then anchor the curve at
// the actual last point so it connects regardless of fit bias. Points
// run from the last point to +25% of the span. Null when it cannot fit.
export function computeForecastPoints(data) {
  if (!data || data.length < 20) return null;
  const firstX = data[0][0];
  const lastPt = data[data.length - 1];
  const lastX = lastPt[0];
  if (!(lastX > firstX) || !(lastX > 0)) return null;
  const midX = firstX + (lastX - firstX) / 2;
  const fit = data.filter(d => d[0] >= midX && Number.isFinite(d[1]));
  if (fit.length < 10) return null;
  let bestFit = null;
  for (let ci = 0; ci <= 60; ci++) {
    const c = 0.05 * Math.pow(60, ci / 60); // 0.05 .. 3.0, geometric
    let n = 0, st = 0, sy = 0, stt = 0, sty = 0;
    for (const d of fit) {
      const t = Math.pow(d[0] / lastX, -c);
      n++; st += t; sy += d[1]; stt += t * t; sty += t * d[1];
    }
    const denom = n * stt - st * st;
    if (Math.abs(denom) < 1e-12) continue;
    const b = (n * sty - st * sy) / denom;
    const a = (sy - b * st) / n;
    let sse = 0;
    for (const d of fit) {
      const e = a + b * Math.pow(d[0] / lastX, -c) - d[1];
      sse += e * e;
    }
    if (!bestFit || sse < bestFit.sse) bestFit = { a, b, c, sse };
  }
  if (!bestFit) return null;
  const offset = lastPt[1] - (bestFit.a + bestFit.b); // u = 1 at lastX
  const xEnd = lastX + 0.25 * (lastX - firstX);
  const points = [[lastX, lastPt[1]]];
  const N = 24;
  for (let i = 1; i <= N; i++) {
    const x = lastX + (xEnd - lastX) * (i / N);
    const y = bestFit.a + bestFit.b * Math.pow(x / lastX, -bestFit.c) + offset;
    if (!Number.isFinite(y)) return null;
    points.push([x, y]);
  }
  return { points };
}

// ONNX forecast: fetch the raw series, infer in the browser. Cached
// per (run, tag); the caller refetches when the base series' last
// step moves on. Failures are cached as an error entry so the
// power-law fallback shows without refetch spam.
// Wrapped for the same reason as DataLoader's; ort is a CDN global that may
// be missing, so it is looked up when first needed
const browserEnv = {
  fetch: (...args) => globalThis.fetch(...args),
  ort: () => globalThis.ort
};

export class Forecaster {
  // modelTs is the ONNX asset mtime, so a model swap busts the browser
  // cache (the model routes serve max-age=86400).
  constructor(app, modelTs = "0", env = {}) {
    this.app = app;
    this.env = { ...browserEnv, ...env };
    this.modelTs = modelTs;
    this.cache = new Map(); // cacheKey -> {status, lastStep, chunks, line}
    this.inFlight = new Set();
    this.sessionPromise = null;
  }

  session() {
    if (!this.sessionPromise) {
      this.sessionPromise = (async () => {
        const ort = this.env.ort();
        if (!ort) throw new Error("onnxruntime-web not loaded");
        ort.env.wasm.wasmPaths = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.22.0/dist/";
        return await ort.InferenceSession.create("/trend_predictor.onnx?ts=" + this.modelTs, { executionProviders: ["wasm"] });
      })();
      this.sessionPromise.catch(() => {}); // failure stays cached; power law covers it
    }
    return this.sessionPromise;
  }

  fetch(run, tag, lastStep) {
    const branch = this.app.store.selectedBranch(run);
    const key = this.app.store.cacheKey(run, tag);
    if (this.inFlight.has(key)) return;
    this.inFlight.add(key);
    (async () => {
      try {
        const res = await this.env.fetch("/api/raw-series", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ run, tag, branch })
        });
        if (!res.ok) throw new Error(`raw-series ${res.status}`);
        const body = await res.json();
        console.debug("[forecast] series", { run, tag, points: body.points.length, total: body.total_points, lastStep });
        const started = performance.now();
        const result = await this.infer(body.points);
        console.debug("[forecast] result", { run, tag, ms: Math.round(performance.now() - started), chunks: result.chunks });
        const entry = {
          status: "ok", lastStep, chunks: result.chunks, line: result.line,
          bandLoPts: result.bandLoPts, bandHiPts: result.bandHiPts
        };
        this.cache.set(key, entry);
        this.app.cards.renderForTag(tag);
      } catch (e) {
        console.debug("[forecast] failed, using the power-law fallback", { run, tag }, e);
        this.cache.set(key, { status: "error", lastStep, chunks: null });
      } finally {
        this.inFlight.delete(key);
        this.app.cards.renderForTag(tag);
      }
    })();
  }

  async infer(points) {
    const all = points.slice(-TREND_MAX_POINTS);
    if (all.length < TREND_MIN_POINTS) throw new Error("not enough points for a forecast");
    const horizon = Math.max(1, Math.floor(all.length * 0.25));
    // Training only sees whole-patch inputs: drop the oldest
    // points so the model prefix is a whole number of patches
    // (render_check's model_prefix). The horizon stays 25% of the
    // full input length, as in render_check's split.
    const trim = all.length >= TREND_PATCH ? all.length % TREND_PATCH : 0;
    const values = (trim > 0 ? all.slice(trim) : all).map(p => p[1]);
    const built = trendBuildInput(values, horizon);
    const session = await this.session();
    const ort = this.env.ort();
    const norm = trendNorm(values, built.mean, built.scaleLocal);
    const feeds = {
      x: new ort.Tensor("float32", built.x, [1, TREND_MAX_PATCHES, TREND_PATCH, 2]),
      mask: new ort.Tensor("bool", built.mask, [1, TREND_MAX_PATCHES]),
      last_idx: new ort.Tensor("int64", BigInt64Array.from([BigInt(built.numPatches - 1)]), [1]),
      in_steps: new ort.Tensor("float32", Float32Array.from([values.length]), [1]),
      horizon_steps: new ort.Tensor("float32", Float32Array.from([horizon]), [1]),
      log_scale_ratio: new ort.Tensor("float32",
        Float32Array.from([Math.log(built.scaleLocal / built.scaleGlobal)]), [1])
    };
    const out = await session.run(feeds);
    if (!out.q) throw new Error("encoder has no q output");
    const qd = out.q.data;
    const q = [];
    for (let c = 0; c < TREND_CHUNKS; c++) q.push(Array.from(qd.slice(c * 9, c * 9 + 9)));
    console.debug("[forecast] model", {
      received: all.length, used: values.length, trimmed: trim, horizon,
      mean: built.mean, scaleLocal: built.scaleLocal, scaleGlobal: built.scaleGlobal, q
    });
    return trendComputeChunks(all, q, norm, built.mean, built.scaleLocal);
  }
}
