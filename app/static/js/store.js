// Shared view state: what is persisted (URL query + localStorage), which
// runs a tag displays, and how tags are grouped.
import { hashColor, seriesKey } from "./format.js";
import { computeBaseRangeBounds } from "./series-math.js";
import { loadSettings } from "./settings.js";
import { decodeQuery, encodeQuery, isCompactQuery, packSession, unpackSession } from "./url-state.js";

const STORAGE_KEY = "tb_mobile_viewer_state_v3";
export const HEIGHT_SCALES = [1, 1.5, 2]; // chart height toggle steps

function getTagGroupName(tag) {
  const slash = tag.indexOf("/");
  return slash > 0 ? tag.slice(0, slash) : "other";
}

// Group display order: Pinned first (structural), then groups whose name
// matches GROUP_PRIORITY_PATTERNS (in list order, alphabetical within one
// pattern), then the remaining groups alphabetically, with "other"
// (tags without "/") last.
const GROUP_PRIORITY_PATTERNS = [/^val/, /^train/];

function groupOrderKey(groupName) {
  if (groupName === "__views__") return [0, 0, ""];
  if (groupName === "__pinned__") return [0, 1, ""];
  for (let i = 0; i < GROUP_PRIORITY_PATTERNS.length; i++) {
    if (GROUP_PRIORITY_PATTERNS[i].test(groupName)) return [1, i, groupName];
  }
  if (groupName === "other") return [3, 0, groupName];
  return [2, 0, groupName];
}

function compareTuples(a, b) {
  for (let i = 0; i < a.length; i++) {
    if (a[i] < b[i]) return -1;
    if (a[i] > b[i]) return 1;
  }
  return 0;
}

function decodeViewState(str) {
  try {
    const bin = atob(str.replace(/-/g, "+").replace(/_/g, "/"));
    const bytes = Uint8Array.from(bin, ch => ch.charCodeAt(0));
    const v = JSON.parse(new TextDecoder().decode(bytes));
    return v && typeof v === "object" ? v : null;
  } catch (_) {
    return null;
  }
}

// Run/tag name lists in the URL: JSON (base64url) so names containing
// commas survive; the legacy comma-joined form still loads.
function decodeNameList(v) {
  const d = decodeViewState(v);
  if (Array.isArray(d) && d.every(x => typeof x === "string")) return d;
  return String(v || "").split(",").filter(Boolean);
}

export class Store {
  // env: {location, history, storage}; defaults to the browser globals
  constructor(env = {}) {
    this.location = env.location || globalThis.location;
    this.history = env.history || globalThis.history;
    this.storage = env.storage || globalThis.localStorage;

    this.settings = loadSettings(this.storage);

    this.runs = [];                   // [{run, last_wall_time, max_step, tags}] newest first
    this.runMap = new Map();          // run -> summary
    this.tags = [];                   // [{tag, runs}]
    this.baseRun = null;              // Single primary base run (always 1 when runs exist)
    this.globalRuns = [];             // Multi-select global runs shown across all tags
    this.A = {};                      // tag -> [run, ...] per-tag comparison runs
    this.pinned = new Set();          // pinned tags (shown in Pinned group AND kept in original group)
    this.ema = 0;                     // 0..0.999
    this.outlierMode = 0;             // 0=Off 1=Base 2=All  (#11)
    this.baseRangeOnly = false;       // sticky clip to baseRun X range
    this.tagFilter = "any";           // tag list filter: "any" | "base" | "none"
    this.legendExpanded = new Set();  // tag -> legend table visible  (#2)
    this.collapsedTags = new Set();   // tag -> card body collapsed  (#9)
    this.searchQuery = "";            // not persisted
    this.autoRefresh = true;
    this.expandedGroups = new Set();  // collapsed by default
    this.cardXMode = new Map();       // tag -> "step" | "rel"
    // Zoom is kept here, not on the card: cards are rebuilt on search / group toggle
    this.cardZoomActive = new Set();  // cardKey -> active zoom sliders
    this.cardXZoom = new Map();       // cardKey -> {start: 0..100, end: 0..100}
    this.cardYZoom = new Map();       // cardKey -> {start: 0..100, end: 0..100}
    this.cardYFrame = new Map();      // cardKey -> frozen Y axes while zoomed
    this.seriesCache = new Map();     // seriesKey -> [[step, value, wall_time, rel_time], ...]
    this.legendHidden = new Map();    // tag -> Set(run)
    this.forecastTags = new Set();    // tag -> Base forecast line visible
    this.cardHeightScale = new Map(); // tag -> 1 | 1.5 | 2
    this.views = [];                  // [{id, name, tags:[], ownAxes:[]}]
    this.viewUi = new Map();          // viewId -> {xMode, heightScale, legendExpanded, collapsed}
    this.viewHidden = new Map();      // viewId -> Set of "tag\0run"
    this.colorOverrides = new Map();  // run -> hex color (set by Reroll or the picker)
    this.lineStyles = new Map();      // run -> "d" | "t" (dashed, dotted) + width, e.g. "d2"
  }

  series(run, tag) {
    return this.seriesCache.get(seriesKey(run, tag)) || [];
  }

  runColor(runName) {
    return this.colorOverrides.get(runName) || hashColor(runName);
  }

  lineType(run) {
    const code = this.lineStyles.get(run) || "";
    return code[0] === "d" ? "dashed" : (code[0] === "t" ? "dotted" : "solid");
  }

  // Width picked for this run; null follows the role widths in Settings
  ownWidth(run) {
    return parseFloat((this.lineStyles.get(run) || "").replace(/^[dt]/, "")) || null;
  }

  setLineStyle(run, type, width) {
    const code = (type === "dashed" ? "d" : (type === "dotted" ? "t" : "")) + (width || "");
    if (code) this.lineStyles.set(run, code);
    else this.lineStyles.delete(run);
  }

  getViewUi(viewId) {
    let ui = this.viewUi.get(viewId);
    if (!ui) {
      ui = { xMode: "step", heightScale: 1, legendExpanded: false, collapsed: false };
      this.viewUi.set(viewId, ui);
    }
    return ui;
  }

  // Displayed runs for tag T = {baseRun} ∪ globalRuns ∪ A(T)
  getDisplayedRuns(tag) {
    const out = [];
    const seen = new Set();
    if (this.baseRun) {
      seen.add(this.baseRun);
      out.push(this.baseRun);
    }
    for (const r of this.globalRuns) {
      if (!seen.has(r)) {
        seen.add(r);
        out.push(r);
      }
    }
    const added = this.A[tag] || [];
    for (const r of added) {
      if (!seen.has(r)) {
        seen.add(r);
        out.push(r);
      }
    }
    return out;
  }

  // dataZoom percentages framing the Base Range window of tags[0], relative to
  // the X extent of everything the card plots (every tag of a view). Null when
  // the base run has no data for tags[0].
  computeBaseRangeZoom(tags, xMode) {
    const xIdx = xMode === "rel" ? 3 : 0;
    if (!this.baseRun) return null;
    const basePts = this.series(this.baseRun, tags[0]);
    if (basePts.length === 0) return null;
    let dMin = Infinity, dMax = -Infinity, refMax = -Infinity;
    tags.forEach((tag, ti) => {
      for (const run of this.getDisplayedRuns(tag)) {
        for (const p of this.series(run, tag)) {
          const x = p[xIdx];
          if (!Number.isFinite(x)) continue;
          if (x < dMin) dMin = x;
          if (x > dMax) dMax = x;
          if (ti === 0 && x > refMax) refMax = x;
        }
      }
    });
    if (!Number.isFinite(dMin) || !(dMax > dMin)) return null;
    const b = computeBaseRangeBounds(basePts[0][xIdx], basePts[basePts.length - 1][xIdx], refMax,
      this.settings.baseRangeExtra);
    const toPct = (v) => Math.max(0, Math.min(100, (v - dMin) / (dMax - dMin) * 100));
    const start = toPct(b.min), end = toPct(b.max);
    if (!(end > start)) return null;
    return { start, end };
  }

  lineWidth(run) {
    const own = this.ownWidth(run);
    if (own) return own;
    const { widthBase, widthGlobal, widthCompare } = this.settings;
    if (run === this.baseRun) return widthBase;
    return this.globalRuns.includes(run) ? widthGlobal : widthCompare;
  }

  // Z-index priority: Base Run always strictly on top (z=20), Global runs (z=10), Compare runs (z=2)
  runZIndex(run) {
    if (run === this.baseRun) return 20;
    if (this.globalRuns.includes(run)) return 10;
    return 2;
  }

  // Build "/" prefix groups. Pinned tags appear in Pinned group AND stay in their original group!
  buildGroupedTags() {
    const q = this.searchQuery.trim().toLowerCase();
    // #3: tag list filter (this.tagFilter):
    //   "any"  -> tags with data in baseRun or any globalRun (default)
    //   "base" -> tags with data in baseRun only
    //   "none" -> no data filter, all tags
    const baseAndGlobal = new Set([this.baseRun, ...this.globalRuns].filter(Boolean));
    const filtered = this.tags
      .filter(t => {
        if (this.tagFilter === "none") return true;
        if (this.tagFilter === "base" && this.baseRun) return t.runs.includes(this.baseRun);
        return t.runs.some(r => baseAndGlobal.has(r));
      })
      .map(t => t.tag)
      .filter(tag => !q || tag.toLowerCase().includes(q));

    const groups = new Map();
    // #10: pinnedList in this.pinned insertion order (not this.tags order)
    const filteredSet = new Set(filtered);
    const pinnedList = [];
    for (const pinnedTag of this.pinned) {
      if (filteredSet.has(pinnedTag)) pinnedList.push(pinnedTag);
    }

    for (const tag of filtered) {
      const gName = getTagGroupName(tag);
      if (!groups.has(gName)) groups.set(gName, []);
      groups.get(gName).push(tag);
    }

    if (pinnedList.length > 0) {
      groups.set("__pinned__", pinnedList);
    }

    const sortedGroupNames = Array.from(groups.keys()).sort((a, b) =>
      compareTuples(groupOrderKey(a), groupOrderKey(b))
    );

    const result = sortedGroupNames.map(name => ({
      id: name,
      label: name === "__pinned__" ? "Pinned" : (name === "other" ? "Other" : `${name}/`),
      // #10: preserve custom order for Pinned group
      tags: name === "__pinned__" ? groups.get(name) : groups.get(name).sort((a, b) => a.localeCompare(b))
    }));
    if (this.views.length > 0) {
      const viewIds = this.views
        .filter(v => !q || v.name.toLowerCase().includes(q) || v.tags.some(t => t.toLowerCase().includes(q)))
        .map(v => v.id);
      if (viewIds.length > 0) result.unshift({ id: "__views__", label: "Views", tags: viewIds });
    }
    return result;
  }

  // View state (group/tag open-close, per-tag run visibility) packed into a
  // single URL param as base64url(JSON):
  // {g:[groupId], c:[collapsedTag], l:[legendExpandedTag], h:{tag:[hiddenRun]}, col:{run:color}, hs:{tag:heightScale}}
  save() {
    const cleanA = {};
    for (const [tag, list] of Object.entries(this.A)) {
      if (Array.isArray(list) && list.length > 0) cleanA[tag] = list;
    }
    const colorOverridesObj = {};
    for (const [run, color] of this.colorOverrides.entries()) {
      colorOverridesObj[run] = color;
    }
    const payload = {
      baseRun: this.baseRun,
      globalRuns: this.globalRuns,
      A: cleanA,
      pinned: Array.from(this.pinned),
      ema: this.ema,
      outlierMode: this.outlierMode,
      baseRangeOnly: this.baseRangeOnly,
      tagFilter: this.tagFilter,
      views: this.views,
      colorOverrides: colorOverridesObj,
      lineStyles: Object.fromEntries(this.lineStyles),
      forecastTags: Array.from(this.forecastTags),
      legendExpanded: Array.from(this.legendExpanded),
      collapsedTags: Array.from(this.collapsedTags),
      expandedGroups: Array.from(this.expandedGroups),
      heightScales: Object.fromEntries(
        Array.from(this.cardHeightScale.entries()).filter(([, v]) => v !== 1)
      ),
      legendHidden: Object.fromEntries(
        Array.from(this.legendHidden.entries())
          .filter(([, s]) => s && s.size > 0)
          .map(([t, s]) => [t, Array.from(s)])
      ),
      viewUi: Object.fromEntries(this.viewUi),
      viewHidden: Object.fromEntries(
        Array.from(this.viewHidden.entries())
          .filter(([, s]) => s && s.size > 0)
          .map(([vid, s]) => [vid, Array.from(s)])
      )
    };
    try {
      this.storage.setItem(STORAGE_KEY, JSON.stringify(payload));
    } catch (_) {}

    const query = encodeQuery(payload);
    const { pathname } = this.location;
    try {
      this.history.replaceState(null, "", query ? `${pathname}?session=${packSession(query)}` : pathname);
    } catch (_) {}
  }

  load() {
    const params = new URLSearchParams(this.location.search);
    const hasUrlState =
      params.has("b") || params.has("g") || params.has("a") ||
      params.has("pin") || params.has("ema") || params.has("out") || params.has("br") ||
      params.has("ui") || params.has("tf") || params.has("vw");
    let raw = null;
    // The compact query: inside ?session=, or bare as saved before it
    const compact = params.has("session") ? unpackSession(params.get("session"))
      : (isCompactQuery(this.location.search) ? this.location.search : null);

    if (compact !== null) {
      raw = decodeQuery(`&${compact}`, this.runs.map(r => r.run), this.tags.map(t => t.tag));
    } else if (hasUrlState) {
      // Links saved before the compact format
      raw = {};
      if (params.has("b")) raw.baseRun = params.get("b");
      if (params.has("g")) raw.globalRuns = decodeNameList(params.get("g"));
      if (params.has("a")) {
        try { raw.A = JSON.parse(params.get("a")); } catch (_) { raw.A = {}; }
      }
      if (params.has("pin")) raw.pinned = decodeNameList(params.get("pin"));
      if (params.has("ema")) raw.ema = parseFloat(params.get("ema"));
      if (params.has("out")) {
        const o = parseInt(params.get("out"), 10);
        raw.outlierMode = Number.isNaN(o) ? 1 : Math.min(2, Math.max(0, o));
      }
      if (params.has("br")) raw.baseRangeOnly = params.get("br") === "1";
      if (params.has("tf")) raw.tagFilter = params.get("tf");
      if (params.has("vw")) raw.views = decodeViewState(params.get("vw"));
      if (params.has("ui")) {
        const v = decodeViewState(params.get("ui"));
        if (v) {
          if (Array.isArray(v.g)) raw.expandedGroups = v.g;
          if (Array.isArray(v.c)) raw.collapsedTags = v.c;
          if (Array.isArray(v.l)) raw.legendExpanded = v.l;
          if (Array.isArray(v.f)) raw.forecastTags = v.f;
          if (v.h && typeof v.h === "object") raw.legendHidden = v.h;
          if (v.col && typeof v.col === "object") raw.colorOverrides = v.col;
          if (v.hs && typeof v.hs === "object") raw.heightScales = v.hs;
          if (v.vu && typeof v.vu === "object") raw.viewUi = v.vu;
          if (v.vh && typeof v.vh === "object") raw.viewHidden = v.vh;
        }
      }
    } else {
      try {
        const stored = this.storage.getItem(STORAGE_KEY);
        if (stored) raw = JSON.parse(stored);
      } catch (_) {}
    }

    if (hasUrlState || compact !== null || params.has("session")) console.debug("[url] decoded", { search: this.location.search, query: compact, state: raw });

    const validRuns = new Set(this.runs.map(r => r.run));
    const validTags = new Set(this.tags.map(t => t.tag));
    const latestRun = this.runs.length > 0 ? this.runs[0].run : null;

    if (raw && typeof raw.baseRun === "string" && validRuns.has(raw.baseRun)) {
      this.baseRun = raw.baseRun;
    } else {
      this.baseRun = latestRun;
    }

    if (raw && Array.isArray(raw.globalRuns)) {
      this.globalRuns = raw.globalRuns.filter(r => validRuns.has(r));
    } else {
      this.globalRuns = [];
    }

    this.A = {};
    if (raw && raw.A && typeof raw.A === "object") {
      for (const [tag, list] of Object.entries(raw.A)) {
        if (Array.isArray(list)) {
          const valid = list.filter(r => validRuns.has(r));
          if (valid.length > 0) this.A[tag] = valid;
        }
      }
    }

    this.pinned = new Set(raw && Array.isArray(raw.pinned) ? raw.pinned.filter(t => validTags.has(t)) : []);
    const ema = raw && Number.isFinite(raw.ema) ? Math.min(0.999, Math.max(0, raw.ema)) : 0;
    this.ema = Math.round(ema * 1000) / 1000;
    // #11: outlierMode (backward compat: old hideOutliers:true → mode 1)
    if (raw && raw.outlierMode !== undefined) {
      this.outlierMode = [0, 1, 2].includes(Number(raw.outlierMode)) ? Number(raw.outlierMode) : 0;
    } else {
      this.outlierMode = (raw && raw.hideOutliers) ? 1 : 0;
    }
    this.baseRangeOnly = Boolean(raw && raw.baseRangeOnly);
    this.tagFilter = raw && ["any", "base", "none"].includes(raw.tagFilter) ? raw.tagFilter : "any";
    this.views = [];
    if (raw && Array.isArray(raw.views)) {
      const validTagSet = new Set(this.tags.map(t => t.tag));
      for (const v of raw.views) {
        if (!v || typeof v.id !== "string" || typeof v.name !== "string" || !Array.isArray(v.tags)) continue;
        const vTags = v.tags.filter(t => validTagSet.has(t));
        if (vTags.length === 0) continue;
        this.views.push({
          id: v.id,
          name: v.name,
          tags: vTags,
          ownAxes: Array.isArray(v.ownAxes)
            ? v.ownAxes.filter(t => vTags.includes(t))
            : (v.axisMode === "individual" ? [...vTags] : [])
        });
      }
    }
    this.viewUi = new Map();
    if (raw && raw.viewUi && typeof raw.viewUi === "object") {
      for (const [vid, ui] of Object.entries(raw.viewUi)) {
        if (!this.views.some(v => v.id === vid) || !ui || typeof ui !== "object") continue;
        this.viewUi.set(vid, {
          xMode: ui.xMode === "rel" ? "rel" : "step",
          heightScale: HEIGHT_SCALES.includes(ui.heightScale) ? ui.heightScale : 1,
          legendExpanded: Boolean(ui.legendExpanded),
          collapsed: Boolean(ui.collapsed)
        });
      }
    }
    this.viewHidden = new Map();
    if (raw && raw.viewHidden && typeof raw.viewHidden === "object") {
      for (const [vid, list] of Object.entries(raw.viewHidden)) {
        if (!this.views.some(v => v.id === vid) || !Array.isArray(list)) continue;
        const valid = list.filter(k => typeof k === "string");
        if (valid.length > 0) this.viewHidden.set(vid, new Set(valid));
      }
    }
    this.forecastTags = new Set(raw && Array.isArray(raw.forecastTags) ? raw.forecastTags.filter(t => validTags.has(t)) : []);
    this.legendExpanded = new Set(raw && Array.isArray(raw.legendExpanded) ? raw.legendExpanded.filter(t => validTags.has(t)) : []);
    this.collapsedTags = new Set(raw && Array.isArray(raw.collapsedTags) ? raw.collapsedTags.filter(t => validTags.has(t)) : []);
    const validGroups = new Set(this.buildGroupedTags().map(g => g.id));
    this.expandedGroups = new Set(
      raw && Array.isArray(raw.expandedGroups) ? raw.expandedGroups.filter(g => validGroups.has(g)) : []
    );
    this.cardHeightScale = new Map();
    if (raw && raw.heightScales && typeof raw.heightScales === "object") {
      for (const [tag, v] of Object.entries(raw.heightScales)) {
        if (validTags.has(tag) && v !== 1 && HEIGHT_SCALES.includes(v)) this.cardHeightScale.set(tag, v);
      }
    }
    this.legendHidden = new Map();
    if (raw && raw.legendHidden && typeof raw.legendHidden === "object") {
      for (const [tag, list] of Object.entries(raw.legendHidden)) {
        if (!validTags.has(tag) || !Array.isArray(list)) continue;
        const valid = list.filter(r => validRuns.has(r));
        if (valid.length > 0) this.legendHidden.set(tag, new Set(valid));
      }
    }
    this.lineStyles = new Map();
    for (const [run, code] of Object.entries(raw?.lineStyles || {})) {
      if (validRuns.has(run) && /^[dt]?([1-6](\.5)?)?$/.test(code) && code) this.lineStyles.set(run, code);
    }
    this.colorOverrides = new Map();
    if (raw && raw.colorOverrides && typeof raw.colorOverrides === "object") {
      for (const [run, color] of Object.entries(raw.colorOverrides)) {
        if (validRuns.has(run) && typeof color === "string" && /^#[0-9a-fA-F]{6}$/.test(color)) this.colorOverrides.set(run, color);
      }
    }

  }
}
