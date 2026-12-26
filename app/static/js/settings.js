// Per-device display settings. Kept out of the URL so a shared link does not
// carry one user's preferences.
const KEY = "tbpeek_settings_v1";

export const SETTINGS = [
  { key: "widthBase", label: "Line width: Base", def: 1.5, min: 0.5, max: 6, step: 0.1 },
  { key: "widthGlobal", label: "Line width: Global", def: 1.3, min: 0.5, max: 6, step: 0.1 },
  { key: "widthCompare", label: "Line width: Compare", def: 1.1, min: 0.5, max: 6, step: 0.1 },
  { key: "halo", label: "Halo under the Base line", def: false },
  { key: "rawOpacity", label: "Raw (pre-EMA) line opacity", def: 0.3, min: 0, max: 1, step: 0.05 },
  { key: "band2", label: "Show the forecast \u00b12\u03c3 band", def: true },
  { key: "pollSec", label: "Auto reload interval (seconds)", def: 15, min: 5, max: 600, step: 1 },
  { key: "maxPoints", label: "Max points per series", def: 1500, min: 100, max: 50000, step: 100 },
  { key: "baseRangeExtra", label: "Base Range: extra span for longer runs (x base)", def: 1, min: 0, max: 10, step: 0.1 },
  { key: "outlierRecent", label: "Outliers: protected latest share of X", def: 0.3, min: 0, max: 1, step: 0.05 },
  { key: "outlierMargin", label: "Outliers: margin around protected values", def: 0.1, min: 0, max: 1, step: 0.05 },
  { key: "debug", label: "Debug log on screen", def: false }
];

// A stored or typed value forced into the spec's type and range
export function coerce(spec, value) {
  if (typeof spec.def === "boolean") return typeof value === "boolean" ? value : spec.def;
  const n = typeof value === "number" ? value : parseFloat(value);
  return Number.isFinite(n) ? Math.min(spec.max, Math.max(spec.min, n)) : spec.def;
}

export function defaultSettings() {
  return Object.fromEntries(SETTINGS.map(s => [s.key, s.def]));
}

export function loadSettings(storage) {
  let raw = null;
  try { raw = JSON.parse(storage.getItem(KEY)); } catch (_) {}
  return Object.fromEntries(SETTINGS.map(s => [s.key, coerce(s, raw?.[s.key])]));
}

export function saveSettings(storage, settings) {
  try { storage.setItem(KEY, JSON.stringify(settings)); } catch (_) {}
}
