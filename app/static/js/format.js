// Display formatting and run colors (pure).

export const PALETTE = [
  "#2563eb", "#ea580c", "#16a34a", "#9333ea",
  "#e11d48", "#0891b2", "#ca8a04", "#4f46e5",
  "#059669", "#db2777", "#0284c7", "#d97706",
  "#7c3aed", "#dc2626", "#0d9488", "#65a30d"
];

// 64-color RGB grid (4 levels per channel), filtered to exclude colors close to either background
export const BIG_PALETTE = (() => {
  const levels = [0x33, 0x77, 0xBB, 0xFF];
  const BG_LIGHT = [244, 246, 249], BG_DARK = [15, 20, 28]; // --bg light / dark
  const d = (r, g, b, bg) => (r-bg[0])**2 + (g-bg[1])**2 + (b-bg[2])**2;
  const out = [];
  for (const r of levels) for (const g of levels) for (const b of levels) {
    if (d(r,g,b,BG_LIGHT) > 15000 && d(r,g,b,BG_DARK) > 15000)
      out.push(`#${r.toString(16).padStart(2,"0")}${g.toString(16).padStart(2,"0")}${b.toString(16).padStart(2,"0")}`);
  }
  return out;
})();

export function colorDist(a, b) {
  const ar = parseInt(a.slice(1,3),16), ag = parseInt(a.slice(3,5),16), ab = parseInt(a.slice(5,7),16);
  const br = parseInt(b.slice(1,3),16), bg = parseInt(b.slice(3,5),16), bb = parseInt(b.slice(5,7),16);
  return (ar-br)**2 + (ag-bg)**2 + (ab-bb)**2;
}

// 32-bit FNV-1a. Not crypto.subtle: that needs HTTPS or localhost
function fnv1a(text) {
  let h = 2166136261;
  for (let i = 0; i < text.length; i++) {
    h ^= text.charCodeAt(i);
    h = Math.imul(h, 16777619);
  }
  return h >>> 0;
}

// Group a tag belongs to: the part before the first "/"
export function tagGroupName(tag) {
  const slash = tag.indexOf("/");
  return slash > 0 ? tag.slice(0, slash) : "other";
}

export function hashColor(runName) {
  return PALETTE[fnv1a(runName) % PALETTE.length];
}

// Gives every key without a color the palette color farthest from those in use
// (the first one is random). Null when nothing was missing
export function spreadColors(keys, colors = {}, random = Math.random) {
  const missing = keys.filter(k => !colors[k]);
  if (missing.length === 0) return null;
  const out = { ...colors };
  const used = keys.map(k => colors[k]).filter(Boolean);
  for (const key of missing) {
    let best = [], bestDist = -1;
    for (const c of BIG_PALETTE) {
      const d = used.reduce((m, u) => Math.min(m, colorDist(c, u)), Infinity);
      if (d > bestDist) { best = [c]; bestDist = d; } else if (d === bestDist) best.push(c);
    }
    out[key] = best[Math.floor(random() * best.length)];
    used.push(out[key]);
  }
  return out;
}

export function escapeHtml(str) {
  return String(str)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

export function formatNumber(val) {
  if (val === null || val === undefined || !Number.isFinite(val)) return "—";
  const abs = Math.abs(val);
  if (abs === 0) return "0";
  if (abs >= 1e5 || abs < 1e-3) return val.toExponential(3);
  return Number(val.toPrecision(5)).toString();
}

// Legend "Latest" value: 3 significant digits (e.g. 0.662, 1.24)
export function formatLatestValue(val) {
  if (val === null || val === undefined || !Number.isFinite(val)) return "—";
  const abs = Math.abs(val);
  if (abs === 0) return "0";
  if (abs >= 1e5 || abs < 1e-3) return val.toExponential(2);
  return Number(val.toPrecision(3)).toString();
}

// Elapsed label next to Latest: 36h at 10h and over, 9h32m below 10h,
// 45m under an hour
export function formatElapsedHm(sec) {
  if (!Number.isFinite(sec) || sec < 0) return "—";
  const totalMin = Math.floor(sec / 60);
  const h = Math.floor(totalMin / 60);
  const m = totalMin % 60;
  if (h >= 10) return `${h}h`;
  if (h >= 1) return `${h}h${String(m).padStart(2, "0")}m`;
  return `${m}m`;
}

// Average seconds per step over a series of [step, value, wall, rel] points; rel
// skips the time a run was stopped
export function formatSpeed(pts) {
  const first = pts[0];
  const last = pts[pts.length - 1];
  const sec = (last[3] - first[3]) / (last[0] - first[0]);
  if (!Number.isFinite(sec) || sec <= 0) return "—";
  return `${sec < 10 ? Number(sec.toPrecision(2)) : Math.round(sec)}sec`;
}

export function formatStep(step) {
  if (step === null || step === undefined) return "—";
  return Number(step).toLocaleString("en-US");
}

export function formatTime(epochSec) {
  if (!epochSec || epochSec <= 0) return "—";
  const d = new Date(epochSec * 1000);
  const mm = String(d.getMonth() + 1).padStart(2, "0");
  const dd = String(d.getDate()).padStart(2, "0");
  const hh = String(d.getHours()).padStart(2, "0");
  const mi = String(d.getMinutes()).padStart(2, "0");
  return `${mm}/${dd} ${hh}:${mi}`;
}

// Rel time for tooltip "@" column: 4h33m / 33m / 45s
export function formatRelHm(sec) {
  if (!Number.isFinite(sec) || sec < 0) return "—";
  if (sec < 90) return `${Math.round(sec)}s`;
  const totalMin = Math.round(sec / 60);
  if (totalMin >= 60) return `${Math.floor(totalMin / 60)}h${String(totalMin % 60).padStart(2, "0")}m`;
  if (totalMin >= 1) return `${totalMin}m`;
  return `${Math.round(sec)}s`;
}

export function seriesKey(run, tag) {
  return run + "\0" + tag;
}

// Series caches hold one branch of a run; seriesKey stays for per-line view styles
export function cacheKey(run, branch, tag) {
  return run + "\0" + (branch ?? "") + "\0" + tag;
}

export function makeCardKey(groupId, tag) {
  return `${groupId}::${tag}`;
}
