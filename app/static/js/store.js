// Shared view state: what is persisted in localStorage, which
// runs a tag displays, and how tags are grouped.
import { cacheKey, hashColor, seriesKey, tagGroupName } from "./format.js";
import { computeBaseRangeBounds } from "./series-math.js";
import { loadSettings } from "./settings.js";

const STORAGE_KEY = "tb_mobile_viewer_state_v3";
export const HEIGHT_SCALES = [1, 1.5, 2]; // chart height toggle steps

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

export class Store {
  // env: {storage}; defaults to localStorage
  constructor(env = {}) {
    let storage = env.storage;
    // Throws when the browser blocks site data: run without saving
    try { storage ||= globalThis.localStorage; } catch (_) {}
    this.storage = storage;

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
    this.seriesCache = new Map();     // cacheKey -> [[step, value, wall_time, rel_time], ...]
    this.branchByRun = new Map();     // run -> picked branch id; absent follows the default
    this.hiddenRuns = new Set();      // runs switched off, on every chart
    this.runOrder = [];               // runs dragged in a legend, frontmost first
    this.forecastTags = new Set();    // tag -> Base forecast line visible
    this.cardHeightScale = new Map(); // tag -> 1 | 1.5 | 2
    this.views = [];                  // [{id, name, tags:[], axes:{tag: "left"|"right"}, colors, lines, hidden}]; the last three by seriesKey
    this.viewUi = new Map();          // viewId -> {xMode, heightScale, legendExpanded, collapsed}
    this.colorOverrides = new Map();  // run -> hex color (set by Reroll or the picker)
    this.lineStyles = new Map();      // run -> "d" | "t" | "h" (dashed, dotted, halo) + width, e.g. "d2"
  }

  series(run, tag) {
    return this.seriesCache.get(this.cacheKey(run, tag)) || [];
  }

  cacheKey(run, tag) {
    return cacheKey(run, this.selectedBranch(run), tag);
  }

  selectedBranch(run) {
    const info = this.runMap.get(run);
    const picked = this.branchByRun.get(run);
    return info?.branches?.some(b => b.id === picked) ? picked : info?.default_branch;
  }

  // Picking the default stores nothing, so the run keeps following the newest branch
  setBranch(run, id) {
    if (id === this.runMap.get(run)?.default_branch) this.branchByRun.delete(run);
    else this.branchByRun.set(run, id);
    this.dropSeries(run);
  }

  dropSeries(run) {
    for (const key of [...this.seriesCache.keys()]) {
      if (key.split("\0")[0] === run) this.seriesCache.delete(key);
    }
  }

  // Name in chart legends: says which branch is drawn when there is a choice
  displayName(run) {
    return this.runMap.get(run)?.branches?.length > 1 ? `${run} #${this.selectedBranch(run)}` : run;
  }

  runColor(runName) {
    return this.colorOverrides.get(runName) || hashColor(runName);
  }

  // How one (run, tag) line looks in a view; line style and visibility follow
  // the run's own until picked there
  viewStyle(view, tag, run) {
    const key = seriesKey(run, tag);
    const picked = view.lines?.[key];
    const kind = picked || this.lineKind(run);
    return {
      color: view.colors?.[key] || this.runColor(run),
      kind,
      type: kind === "halo" ? "solid" : kind,
      halo: picked ? picked === "halo" : this.hasHalo(run),
      hidden: view.hidden?.[key] ?? this.hiddenRuns.has(run)
    };
  }

  lineKind(run) {
    const code = this.lineStyles.get(run) || "";
    return { d: "dashed", t: "dotted", h: "halo" }[code[0]] || "solid";
  }

  // ECharts line type; halo is a solid line with an edge under it
  lineType(run) {
    const kind = this.lineKind(run);
    return kind === "halo" ? "solid" : kind;
  }

  hasHalo(run) {
    return this.lineKind(run) === "halo" || (run === this.baseRun && this.settings.halo);
  }

  // Width picked for this run; null follows the role widths in Settings
  ownWidth(run) {
    return parseFloat((this.lineStyles.get(run) || "").replace(/^[dth]/, "")) || null;
  }

  setLineStyle(run, type, width) {
    const code = ({ dashed: "d", dotted: "t", halo: "h" }[type] || "") + (width || "");
    if (code) this.lineStyles.set(run, code);
    else this.lineStyles.delete(run);
  }

  getViewUi(viewId) {
    let ui = this.viewUi.get(viewId);
    if (!ui) {
      ui = { xMode: "step", heightScale: 1, legendExpanded: true, collapsed: false };
      this.viewUi.set(viewId, ui);
    }
    return ui;
  }

  // Displayed runs for tag T = {baseRun} ∪ globalRuns ∪ A(T), in legend order:
  // Base first, then the moved runs, then the rest as added
  getDisplayedRuns(tag) {
    const rank = (run) => {
      if (run === this.baseRun) return -1;
      const i = this.runOrder.indexOf(run);
      return i < 0 ? this.runOrder.length : i;
    };
    const runs = new Set([this.baseRun, ...this.globalRuns, ...(this.A[tag] || [])].filter(Boolean));
    return [...runs].sort((a, b) => rank(a) - rank(b));
  }

  // Put a run where another is in a tag's legend; the Base row stays on top
  moveRun(tag, run, target) {
    const shown = this.getDisplayedRuns(tag).filter(r => r !== this.baseRun);
    if (run === target || !shown.includes(run) || !shown.includes(target)) return;
    const order = [...new Set([...this.runOrder, ...shown])];
    const to = order.indexOf(target);
    order.splice(order.indexOf(run), 1);
    order.splice(to, 0, run);
    this.runOrder = order;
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

  // Every run has its own z so highlighting never reorders lines: higher in the
  // legend is nearer the front. Steps of 3 leave room for halo and raw below.
  runZIndex(run, tag) {
    return 3000 - 3 * this.getDisplayedRuns(tag).indexOf(run);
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
      const gName = tagGroupName(tag);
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
      branchByRun: Object.fromEntries(this.branchByRun),
      forecastTags: Array.from(this.forecastTags),
      legendExpanded: Array.from(this.legendExpanded),
      collapsedTags: Array.from(this.collapsedTags),
      expandedGroups: Array.from(this.expandedGroups),
      heightScales: Object.fromEntries(
        Array.from(this.cardHeightScale.entries()).filter(([, v]) => v !== 1)
      ),
      hiddenRuns: Array.from(this.hiddenRuns),
      runOrder: this.runOrder,
      viewUi: Object.fromEntries(this.viewUi)
    };
    try {
      this.storage.setItem(STORAGE_KEY, JSON.stringify(payload));
    } catch (_) {}
  }

  load() {
    let raw = null;
    try {
      raw = JSON.parse(this.storage.getItem(STORAGE_KEY));
    } catch (_) {}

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
    const perLine = (obj, vTags, ok) => Object.fromEntries(Object.entries(obj || {}).filter(([key, value]) => {
      const [run, tag] = key.split("\0");
      return validRuns.has(run) && vTags.includes(tag) && ok(value);
    }));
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
          // ownAxes: how views were stored before Shared / Left / Right
          axes: Object.fromEntries(Object.entries(v.axes ||
            Object.fromEntries((v.ownAxes || []).slice(0, 2).map((t, i) => [t, i ? "right" : "left"])))
            .filter(([t, a]) => vTags.includes(t) && (a === "left" || a === "right"))),
          colors: perLine(v.colors, vTags, c => /^#[0-9a-fA-F]{6}$/.test(c)),
          lines: perLine(v.lines, vTags, k => ["solid", "dashed", "dotted", "halo"].includes(k)),
          hidden: perLine(v.hidden, vTags, h => typeof h === "boolean")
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
    this.hiddenRuns = new Set(Array.isArray(raw?.hiddenRuns) ? raw.hiddenRuns.filter(r => validRuns.has(r)) : []);
    this.runOrder = Array.isArray(raw?.runOrder) ? raw.runOrder.filter(r => validRuns.has(r)) : [];
    this.branchByRun = new Map(Object.entries(raw?.branchByRun || {})
      .filter(([run, id]) => validRuns.has(run) && Number.isInteger(id)));
    this.lineStyles = new Map();
    for (const [run, code] of Object.entries(raw?.lineStyles || {})) {
      if (validRuns.has(run) && /^[dth]?([1-6](\.5)?)?$/.test(code) && code) this.lineStyles.set(run, code);
    }
    this.colorOverrides = new Map();
    if (raw && raw.colorOverrides && typeof raw.colorOverrides === "object") {
      for (const [run, color] of Object.entries(raw.colorOverrides)) {
        if (validRuns.has(run) && typeof color === "string" && /^#[0-9a-fA-F]{6}$/.test(color)) this.colorOverrides.set(run, color);
      }
    }

  }
}
