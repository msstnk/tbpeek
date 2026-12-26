// Series math: smoothing, search, axis and Y-range computation (pure).

// Base Range window = reference span * (1 + BASE_RANGE_EXTRA_RATIO),
// anchored at the base start; the reference is max(base_max, other runs'
// max), so at ratio 1.0 the longest run's latest sits at the midpoint
const BASE_RANGE_EXTRA_RATIO = 1.0;
const OUTLIER_RECENT_FRACTION = 0.3; // protected band: latest 30% of the X window
const OUTLIER_BAND_RATIO = 0.1;      // ... expanded outward by 10%

// Log-scaled slider (0..100) <-> TensorBoard EMA weight (0.000..0.999)
// w = 1 - 10^(-3 * pos/100): pos=33 -> 0.900, pos=50 -> 0.968, pos=67 -> 0.990, pos=100 -> 0.999
export function sliderPosToEma(pos) {
  const p = Number(pos);
  if (!Number.isFinite(p) || p <= 0) return 0;
  if (p >= 100) return 0.999;
  return Math.round((1 - Math.pow(10, -3 * (p / 100))) * 1000) / 1000;
}

export function emaToSliderPos(w) {
  if (!Number.isFinite(w) || w <= 0) return 0;
  const clamped = Math.min(0.999, Math.max(0, w));
  return Math.round((-Math.log10(1 - clamped) / 3) * 100);
}

// Axis scale for rel mode. The interval comes from a clock-nice
// ladder (1m to 7d), at most ~8 ticks, so tick labels land on round
// times. The max is the data end plus a 1% pad, NOT rounded up to
// the next tick: the old power-of-two interval plus ceil pushed a
// 159k s span's axis end to 192k s, leaving a long empty stretch.
const REL_INTERVAL_LADDER = [60, 120, 300, 600, 900, 1200, 1800, 3600, 5400, 7200, 10800, 14400, 21600, 28800, 43200, 64800, 86400, 129600, 172800, 259200, 604800];
export function alignedAxisScale(xMin, xMax, base) {
  if (!Number.isFinite(xMin) || !Number.isFinite(xMax) || xMax <= xMin || !(base > 0)) return null;
  const span = xMax - xMin;
  let interval = REL_INTERVAL_LADDER[REL_INTERVAL_LADDER.length - 1];
  for (const cand of REL_INTERVAL_LADDER) {
    if (cand >= base && span / cand <= 8) { interval = cand; break; }
  }
  while (span / interval > 8) interval *= 2;
  return {
    min: Math.floor(xMin / interval) * interval,
    max: xMax + span * 0.01,
    interval
  };
}

// Exact TensorBoard bias-corrected EMA
export function applyEMA(points, weight) {
  if (!weight || weight <= 0 || points.length === 0) {
    return points.map(p => p[1]);
  }
  const out = new Array(points.length);
  let last = 0;
  let accum = 0;
  for (let i = 0; i < points.length; i++) {
    const val = points[i][1];
    last = last * weight + (1 - weight) * val;
    accum = accum * weight + (1 - weight);
    out[i] = accum > 0 ? last / accum : val;
  }
  return out;
}

// Index of the point whose pts[i][axisIdx] is closest to target; the
// arrays are sorted by that axis, so this is a binary search. Ties go to
// the earlier point, matching the previous linear scan.
export function nearestPointIndex(pts, target, axisIdx) {
  // First index with pts[i][axisIdx] >= value
  const lowerBound = (value) => {
    let lo = 0, hi = pts.length;
    while (lo < hi) {
      const mid = (lo + hi) >> 1;
      if (pts[mid][axisIdx] < value) lo = mid + 1;
      else hi = mid;
    }
    return lo;
  };
  const i = lowerBound(target);
  let winner;
  if (i === 0) winner = pts[0][axisIdx];
  else if (i >= pts.length) winner = pts[pts.length - 1][axisIdx];
  else {
    const below = pts[i - 1][axisIdx];
    const above = pts[i][axisIdx];
    winner = (target - below <= above - target) ? below : above;
  }
  // Among duplicate x values the linear scan returned the first one
  return lowerBound(winner);
}

// Nearest point value: returns pts[nearest][1] where pts[i][axisIdx] is closest to target (#6/#12)
export function nearestPointValue(pts, target, axisIdx) {
  if (!pts || pts.length === 0) return null;
  return pts[nearestPointIndex(pts, target, axisIdx)][1];
}

// Build protectedYs for computeYBoundsForXWindow.
// Protection comes from each protected run's own most recent
// OUTLIER_RECENT_FRACTION of its in-window X extent (mode 1: base run
// only; mode 2: every visible run): the min/max of its plotted values in
// that range, expanded outward by OUTLIER_BAND_RATIO, are returned as
// protected values so the Y bounds always include them. The extent is
// per-series, not the whole window's: with Base Range on, the window is
// wider than the base run itself and a window-relative cutoff would fall
// past the base run's end, leaving it unprotected.
// seriesListForBounds: [{visible, run, data:[xVal,yEma,step,rel]}]
export function buildProtectedYs(mode, seriesListForBounds, baseLatestY, winXMin, winXMax, baseRun,
  recent = OUTLIER_RECENT_FRACTION, margin = OUTLIER_BAND_RATIO) {
  if (mode === 0) return [];
  const ys = [];
  const addRecentBand = (s) => {
    let wMin = Infinity, wMax = -Infinity;
    for (const pt of s.data) {
      if (!Number.isFinite(pt[0]) || !Number.isFinite(pt[1])) continue;
      if (winXMin !== null && pt[0] < winXMin) continue;
      if (winXMax !== null && pt[0] > winXMax) continue;
      if (pt[0] < wMin) wMin = pt[0];
      if (pt[0] > wMax) wMax = pt[0];
    }
    if (!Number.isFinite(wMin)) return;
    const cutoff = wMax - recent * (wMax - wMin);
    let mn = Infinity, mx = -Infinity;
    for (const pt of s.data) {
      if (!Number.isFinite(pt[0]) || !Number.isFinite(pt[1])) continue;
      if (winXMin !== null && pt[0] < winXMin) continue;
      if (winXMax !== null && pt[0] > winXMax) continue;
      if (pt[0] < cutoff) continue;
      if (pt[1] < mn) mn = pt[1];
      if (pt[1] > mx) mx = pt[1];
    }
    if (!Number.isFinite(mn)) return;
    ys.push(mn - Math.abs(mn) * margin, mx + Math.abs(mx) * margin);
  };
  if (mode === 1) {
    const base = seriesListForBounds.find(s => s.run === baseRun && s.visible);
    if (base) addRecentBand(base);
    else if (baseLatestY !== null && Number.isFinite(baseLatestY)) {
      ys.push(baseLatestY - Math.abs(baseLatestY) * margin, baseLatestY + Math.abs(baseLatestY) * margin);
    }
  } else {
    for (const s of seriesListForBounds) {
      if (!s.visible) continue;
      addRecentBand(s);
    }
  }
  return ys;
}

// refMax is max(other visible runs' max). The window is the base range
// itself (base fills the width), extended toward base +100% only when a
// longer other run exists, and capped at that longest run's end so no
// empty range past every run is shown (at ratio 1.0 the cap binds only
// when the longest run reaches at least twice the base span, where the
// base latest sits at the 50% mark).
export function computeBaseRangeBounds(rawMin, rawMax, refMax, extraRatio = BASE_RANGE_EXTRA_RATIO) {
  const span = rawMax - rawMin;
  if (!(span > 0)) {
    const buf = Math.max(Math.abs(rawMax) * 0.1, 1);
    return { min: rawMin, max: rawMax + buf };
  }
  const hasLongerOther = refMax !== undefined && refMax !== null && refMax > rawMax;
  if (!hasLongerOther) return { min: rawMin, max: rawMax };
  return { min: rawMin, max: Math.min(rawMin + span * (1 + extraRatio), refMax) };
}

// Compute Y bounds for a given X window [winXMin, winXMax], honoring outlierMode & protectedYs
// mode: 0=Off 1=Base 2=All  protectedYs: array of Y values to guarantee visible (±10% span, #11/#12)
export function computeYBoundsForXWindow(seriesList, winXMin, winXMax, mode, protectedYs) {
  const ys = [];
  for (const s of seriesList) {
    if (!s.visible) continue;
    for (const pt of s.data) {
      const x = pt[0];
      const y = pt[1];
      if (!Number.isFinite(x) || !Number.isFinite(y)) continue;
      if (winXMin !== null && x < winXMin) continue;
      if (winXMax !== null && x > winXMax) continue;
      ys.push(y);
    }
  }
  if (ys.length === 0) return null;

  if (mode === 0 || ys.length < 5) {
    let lo = ys[0];
    let hi = ys[0];
    for (let i = 1; i < ys.length; i++) {
      if (ys[i] < lo) lo = ys[i];
      if (ys[i] > hi) hi = ys[i];
    }
    const span = hi - lo;
    const pad = span > 0 ? span * 0.05 : Math.max(Math.abs(hi) * 0.05, 1e-4);
    return { min: lo - pad, max: hi + pad };
  }

  ys.sort((a, b) => a - b);
  const n = ys.length;
  const q = (p) => {
    const idx = (n - 1) * p;
    const loIdx = Math.floor(idx);
    const hiIdx = Math.ceil(idx);
    if (loIdx === hiIdx) return ys[loIdx];
    return ys[loIdx] + (ys[hiIdx] - ys[loIdx]) * (idx - loIdx);
  };

  const q05 = q(0.05);
  const q25 = q(0.25);
  const q75 = q(0.75);
  const q95 = q(0.95);
  const iqr = q75 - q25;

  let lo = iqr > 0 ? Math.max(q05, q25 - 1.5 * iqr) : q05;
  let hi = iqr > 0 ? Math.min(q95, q75 + 1.5 * iqr) : q95;
  if (hi <= lo) { lo = q05; hi = q95; }

  // Protected values (the recent-30% min/max band per protected run,
  // already expanded by 10% in buildProtectedYs) count as inliers:
  // the bounds always include them.
  if (protectedYs && protectedYs.length > 0) {
    for (const v of protectedYs) {
      if (v === null || !Number.isFinite(v)) continue;
      if (v < lo) lo = v;
      if (v > hi) hi = v;
    }
  }

  const span = hi - lo;
  const pad = span > 0 ? span * 0.05 : Math.max(Math.abs(hi) * 0.05, 1e-4);
  return { min: lo - pad, max: hi + pad };
}

// Y axes for Zoom mode. shown: the {min, max} on screen for each axis; full: the
// extent of all its data. Every axis is widened by the same proportions, so one
// percentage window shows each axis exactly as before while still reaching all
// of the data.
export function frameAxes(shown, full) {
  let below = 0;
  let above = 0;
  shown.forEach((s, i) => {
    if (!s || !full[i]) return;
    const span = s.max - s.min;
    below = Math.max(below, (s.min - full[i].min) / span);
    above = Math.max(above, (full[i].max - s.max) / span);
  });
  const total = 1 + below + above;
  return {
    extents: shown.map(s => s && { min: s.min - below * (s.max - s.min), max: s.max + above * (s.max - s.min) }),
    window: { start: below / total * 100, end: (1 + below) / total * 100 }
  };
}
