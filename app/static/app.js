(() => {
  "use strict";

  const STORAGE_KEY = "tb_mobile_viewer_state_v3";
  const POLL_INTERVAL_MS = 15000;
  const MAX_POINTS = 1500;
  // Base Range window = reference span * (1 + BASE_RANGE_EXTRA_RATIO),
  // anchored at the base start; the reference is max(base_max, other runs'
  // max), so at ratio 1.0 the longest run's latest sits at the midpoint
  const BASE_RANGE_EXTRA_RATIO = 1.0;
  const OUTLIER_RECENT_FRACTION = 0.3; // protected band: latest 30% of the X window
  const OUTLIER_BAND_RATIO = 0.1;      // ... expanded outward by 10%
  const NARROW_VIEWPORT_PX = 820;      // at/below this width the touch tooltip panel is used
  const HEIGHT_SCALES = [1, 1.5, 2];   // chart height toggle steps

  const PALETTE = [
    "#2563eb", "#ea580c", "#16a34a", "#9333ea",
    "#e11d48", "#0891b2", "#ca8a04", "#4f46e5",
    "#059669", "#db2777", "#0284c7", "#d97706",
    "#7c3aed", "#dc2626", "#0d9488", "#65a30d"
  ];

  // 64-color RGB grid (4 levels per channel), filtered to exclude colors close to either background
  const BIG_PALETTE = (() => {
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

  function colorDist(a, b) {
    const ar = parseInt(a.slice(1,3),16), ag = parseInt(a.slice(3,5),16), ab = parseInt(a.slice(5,7),16);
    const br = parseInt(b.slice(1,3),16), bg = parseInt(b.slice(3,5),16), bb = parseInt(b.slice(5,7),16);
    return (ar-br)**2 + (ag-bg)**2 + (ab-bb)**2;
  }

  // Log-scaled slider (0..100) <-> TensorBoard EMA weight (0.000..0.999)
  // w = 1 - 10^(-3 * pos/100): pos=33 -> 0.900, pos=50 -> 0.968, pos=67 -> 0.990, pos=100 -> 0.999
  function sliderPosToEma(pos) {
    const p = Number(pos);
    if (!Number.isFinite(p) || p <= 0) return 0;
    if (p >= 100) return 0.999;
    return Math.round((1 - Math.pow(10, -3 * (p / 100))) * 1000) / 1000;
  }

  function emaToSliderPos(w) {
    if (!Number.isFinite(w) || w <= 0) return 0;
    const clamped = Math.min(0.999, Math.max(0, w));
    return Math.round((-Math.log10(1 - clamped) / 3) * 100);
  }

  const state = {
    runs: [],                   // [{run, last_wall_time, max_step, tags}] newest first
    runMap: new Map(),          // run -> summary
    knownRuns: new Set(),
    tags: [],                   // [{tag, runs}]
    baseRun: null,              // Single primary base run (always 1 when runs exist)
    globalRuns: [],             // Multi-select global runs shown across all tags
    A: {},                      // tag -> [run, ...] per-tag comparison runs
    pinned: new Set(),          // pinned tags (shown in Pinned group AND kept in original group)
    ema: 0,                     // 0..0.999
    outlierMode: 0,             // 0=Off 1=Base 2=All  (#11)
    baseRangeOnly: false,       // sticky clip to baseRun X range
    tagFilter: "any",           // tag list filter: "any" | "base" | "none"
    legendExpanded: new Set(),  // tag -> legend table visible  (#2)
    collapsedTags: new Set(),   // tag -> card body collapsed  (#9)
    searchQuery: "",            // not persisted
    autoRefresh: true,
    expandedGroups: new Set(),  // collapsed by default
    cardXMode: new Map(),       // tag -> "step" | "rel"
    cardZoomActive: new Set(),  // cardKey -> active zoom sliders
    cardXZoom: new Map(),       // cardKey -> {start: 0..100, end: 0..100}
    cardYZoom: new Map(),       // cardKey -> {start: 0..100, end: 0..100}
    seriesCache: new Map(),     // `${run}\0${tag}` -> [[step, value, wall_time, rel_time], ...]
    legendHidden: new Map(),    // tag -> Set(run)
    forecastTags: new Set(),    // tag -> Base forecast line visible
    forecastCache: new Map(),   // seriesKey -> {status, lastStep, chunks, line}
    forecastInFlight: new Set(),
    cardHeightScale: new Map(), // tag -> 1 | 1.5 | 2
    visibleCards: new Map(),    // cardKey -> tag
    views: [],                  // [{id, name, tags:[], ownAxes:[], dashedTags:[]}]
    visibleViewCards: new Map(), // cardKey -> viewId
    viewUi: new Map(),          // viewId -> {xMode, heightScale, legendExpanded, collapsed}
    viewHidden: new Map(),      // viewId -> Set of "tag\0run"
    viewSheetMode: null,        // "create" | "edit"
    viewSheetTargetId: null,
    viewSheetDraftTags: new Set(),
    viewNameDraftTags: null,
    charts: new Map(),          // cardKey -> echarts instance
    cardDataCache: new Map(),   // cardKey -> {xMin, xMax, seriesData, baseLatestY} for Y-rescaling
    colorOverrides: new Map(),   // run -> hex color (set by Reroll)
    pendingFetchKeys: new Set(),
    sheetMode: null,            // "base" | "global" | "compare"
    sheetTargetTag: null,
    sheetDraftSet: new Set(),
    sheetDraftBase: null,
    detailTag: null,
    detailChart: null,
    detailHiddenRuns: new Set(),
    detailXZoom: { start: 0, end: 100 },
    detailYZoom: { start: 0, end: 100 },
    detailDataCache: null,
    pollTimer: null,
    pollCycleStart: 0
  };

  const dom = {
    baseChipBtn: document.getElementById("baseChipBtn"),
    baseChipText: document.getElementById("baseChipText"),
    globalChipBtn: document.getElementById("globalChipBtn"),
    globalChipText: document.getElementById("globalChipText"),
    globalResetBtn: document.getElementById("globalResetBtn"),
    autoRefreshBtn: document.getElementById("autoRefreshBtn"),
    autoLabel: document.getElementById("autoLabel"),
    reloadBtn: document.getElementById("reloadBtn"),
    pollProgress: document.getElementById("pollProgress"),
    pollProgressFill: document.getElementById("pollProgressFill"),
    tagSearchInput: document.getElementById("tagSearchInput"),
    hideOutliersBtn: document.getElementById("hideOutliersBtn"),
    baseRangeBtn: document.getElementById("baseRangeBtn"),
    emaSlider: document.getElementById("emaSlider"),
    emaValue: document.getElementById("emaValue"),
    newRunBanner: document.getElementById("newRunBanner"),
    newRunBannerText: document.getElementById("newRunBannerText"),
    statusSummary: document.getElementById("statusSummary"),
    expandAllBtn: document.getElementById("expandAllBtn"),
    tagFilterSelect: document.getElementById("tagFilterSelect"),
    newViewBtn: document.getElementById("newViewBtn"),
    viewSheetBackdrop: document.getElementById("viewSheetBackdrop"),
    viewSheetTitle: document.getElementById("viewSheetTitle"),
    viewSheetName: document.getElementById("viewSheetName"),
    viewSheetSearch: document.getElementById("viewSheetSearch"),
    viewSheetList: document.getElementById("viewSheetList"),
    viewSheetCancel: document.getElementById("viewSheetCancel"),
    viewSheetDelete: document.getElementById("viewSheetDelete"),
    viewSheetConfirm: document.getElementById("viewSheetConfirm"),
    viewNameBackdrop: document.getElementById("viewNameBackdrop"),
    viewNameInput: document.getElementById("viewNameInput"),
    viewNameCancel: document.getElementById("viewNameCancel"),
    viewNameConfirm: document.getElementById("viewNameConfirm"),
    collapseAllBtn: document.getElementById("collapseAllBtn"),
    lastUpdated: document.getElementById("lastUpdated"),
    cardList: document.getElementById("cardList"),
    runSheetBackdrop: document.getElementById("runSheetBackdrop"),
    runSheetTitle: document.getElementById("runSheetTitle"),
    runSheetCount: document.getElementById("runSheetCount"),
    runSheetHint: document.getElementById("runSheetHint"),
    runSheetSearch: document.getElementById("runSheetSearch"),
    runSheetList: document.getElementById("runSheetList"),
    runSheetCancel: document.getElementById("runSheetCancel"),
    runSheetReroll: document.getElementById("runSheetReroll"),
    runSheetConfirm: document.getElementById("runSheetConfirm"),
    resetSheetBackdrop: document.getElementById("resetSheetBackdrop"),
    resetConfirmBody: document.getElementById("resetConfirmBody"),
    resetSheetCancel: document.getElementById("resetSheetCancel"),
    resetSheetConfirm: document.getElementById("resetSheetConfirm"),
    detailModal: document.getElementById("detailModal"),
    detailTitle: document.getElementById("detailTitle"),
    detailResetZoomBtn: document.getElementById("detailResetZoomBtn"),
    detailCloseBtn: document.getElementById("detailCloseBtn"),
    detailXAxis: document.getElementById("detailXAxis"),
    detailYScale: document.getElementById("detailYScale"),
    detailYMin: document.getElementById("detailYMin"),
    detailYMax: document.getElementById("detailYMax"),
    detailStepMin: document.getElementById("detailStepMin"),
    detailStepMax: document.getElementById("detailStepMax"),
    detailShowRaw: document.getElementById("detailShowRaw"),
    detailChart: document.getElementById("detailChart"),
    touchTip: document.getElementById("touchTip")
  };

  function hashColor(runName) {
    let h = 2166136261;
    for (let i = 0; i < runName.length; i++) {
      h ^= runName.charCodeAt(i);
      h = Math.imul(h, 16777619);
    }
    return PALETTE[(h >>> 0) % PALETTE.length];
  }

  function runColor(runName) {
    return state.colorOverrides.get(runName) || hashColor(runName);
  }

  function seriesKey(run, tag) {
    return run + "\0" + tag;
  }

  function makeCardKey(groupId, tag) {
    return `${groupId}::${tag}`;
  }

  function isDarkMode() {
    return window.matchMedia && window.matchMedia("(prefers-color-scheme: dark)").matches;
  }

  function escapeHtml(str) {
    return String(str)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function formatNumber(val) {
    if (val === null || val === undefined || !Number.isFinite(val)) return "—";
    const abs = Math.abs(val);
    if (abs === 0) return "0";
    if (abs >= 1e5 || abs < 1e-3) return val.toExponential(3);
    return Number(val.toPrecision(5)).toString();
  }

  // Legend "Latest" value: 3 significant digits (e.g. 0.662, 1.24)
  function formatLatestValue(val) {
    if (val === null || val === undefined || !Number.isFinite(val)) return "—";
    const abs = Math.abs(val);
    if (abs === 0) return "0";
    if (abs >= 1e5 || abs < 1e-3) return val.toExponential(2);
    return Number(val.toPrecision(3)).toString();
  }

  // Elapsed label next to Latest: 36h at 10h and over, 9h32m below 10h,
  // 45m under an hour
  function formatElapsedHm(sec) {
    if (!Number.isFinite(sec) || sec < 0) return "—";
    const totalMin = Math.floor(sec / 60);
    const h = Math.floor(totalMin / 60);
    const m = totalMin % 60;
    if (h >= 10) return `${h}h`;
    if (h >= 1) return `${h}h${String(m).padStart(2, "0")}m`;
    return `${m}m`;
  }

  function formatStep(step) {
    if (step === null || step === undefined) return "—";
    return Number(step).toLocaleString("en-US");
  }

  function formatTime(epochSec) {
    if (!epochSec || epochSec <= 0) return "—";
    const d = new Date(epochSec * 1000);
    const mm = String(d.getMonth() + 1).padStart(2, "0");
    const dd = String(d.getDate()).padStart(2, "0");
    const hh = String(d.getHours()).padStart(2, "0");
    const mi = String(d.getMinutes()).padStart(2, "0");
    return `${mm}/${dd} ${hh}:${mi}`;
  }

  // Rel time for tooltip "@" column: 4h33m / 33m / 45s
  function formatRelHm(sec) {
    if (!Number.isFinite(sec) || sec < 0) return "—";
    if (sec < 90) return `${Math.round(sec)}s`;
    const totalMin = Math.round(sec / 60);
    if (totalMin >= 60) return `${Math.floor(totalMin / 60)}h${String(totalMin % 60).padStart(2, "0")}m`;
    if (totalMin >= 1) return `${totalMin}m`;
    return `${Math.round(sec)}s`;
  }

  // Axis scale for rel mode. The interval comes from a clock-nice
  // ladder (1m to 7d), at most ~8 ticks, so tick labels land on round
  // times. The max is the data end plus a 1% pad, NOT rounded up to
  // the next tick: the old power-of-two interval plus ceil pushed a
  // 159k s span's axis end to 192k s, leaving a long empty stretch.
  const REL_INTERVAL_LADDER = [60, 120, 300, 600, 900, 1200, 1800, 3600, 5400, 7200, 10800, 14400, 21600, 28800, 43200, 64800, 86400, 129600, 172800, 259200, 604800];
  function alignedAxisScale(xMin, xMax, base) {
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

  // Tooltip body: header + aligned table (Run | EMA | Raw | @other-axis).
  // rows: [{name, ema, raw, atText, isBase}] pre-sorted by ema desc.
  function buildTooltipHtml(header, rows, showEmaRaw) {
    const head = showEmaRaw
      ? `<tr><td></td><td style="text-align:right;padding:0 0 2px 12px;opacity:0.65;">EMA</td><td style="text-align:right;padding:0 0 2px 12px;opacity:0.65;">Raw</td><td></td></tr>`
      : "";
    const body = rows.map(row => {
      const nameHtml = row.isBase ? `<strong>${escapeHtml(row.name)}</strong>` : escapeHtml(row.name);
      const dot = `<span style="display:inline-block;width:8px;height:8px;border-radius:50%;background:${row.color || runColor(row.name)};margin-right:6px;"></span>`;
      const vals = showEmaRaw
        ? `<td style="text-align:right;padding-left:12px;">${formatNumber(row.ema)}</td><td style="text-align:right;padding-left:12px;">${formatNumber(row.raw)}</td>`
        : `<td style="text-align:right;padding-left:12px;">${formatNumber(row.ema)}</td>`;
      const at = row.atText ? `<td style="padding-left:12px;opacity:0.85;">@${row.atText}</td>` : "<td></td>";
      return `<tr><td style="white-space:nowrap;">${dot}${nameHtml}</td>${vals}${at}</tr>`;
    }).join("");
    return `${header}<table style="border-collapse:collapse;margin-top:2px;">${head}${body}</table>`;
  }

  // Nearest-point rows shared by the ECharts tooltip and the touch panel.
  function buildTooltipRows(seriesLike, axisX, xMode, baseRun) {
    const rows = [];
    for (const s of seriesLike) {
      if (!s.data || s.data.length === 0 || s.silent || s.name.endsWith(" (raw)")) continue;
      const best = s.data[nearestPointIndex(s.data, axisX, 0)];
      rows.push({
        name: s.name, ema: best[1], raw: best[4], isBase: s.name === baseRun,
        atText: xMode === "rel" ? `${formatStep(best[2])} steps`
          : (xMode === "step" ? formatRelHm(best[3]) : `${formatStep(best[2])} steps`)
      });
    }
    rows.sort((a, b) => b.ema - a.ema);
    return rows;
  }

  function isNarrowViewport() { return window.innerWidth <= NARROW_VIEWPORT_PX; }

  // On narrow screens the tooltip content goes to a fixed panel at the top
  // or bottom of the viewport (whichever side has more room), so it does not
  // sit on the chart under the user's finger.
  function showTouchTip(anchorEl, header, rows, showEmaRaw) {
    const el = dom.touchTip;
    if (!el || !anchorEl) return;
    el.innerHTML = buildTooltipHtml(header, rows, showEmaRaw);
    const r = anchorEl.getBoundingClientRect();
    const gap = 8;
    const spaceAbove = r.top;
    const spaceBelow = window.innerHeight - r.bottom;
    el.style.left = `${Math.max(0, r.left)}px`;
    el.style.right = `${Math.max(0, window.innerWidth - r.right)}px`;
    if (spaceAbove >= spaceBelow) {
      el.style.top = "auto";
      el.style.bottom = `${window.innerHeight - r.top + gap}px`;
      el.style.maxHeight = `${Math.max(80, Math.min(window.innerHeight * 0.45, spaceAbove - gap - 4))}px`;
    } else {
      el.style.bottom = "auto";
      el.style.top = `${r.bottom + gap}px`;
      el.style.maxHeight = `${Math.max(80, Math.min(window.innerHeight * 0.45, spaceBelow - gap - 4))}px`;
    }
    el.style.display = "block";
  }

  // Clicking a chart hides its tooltip until the next click, or until the
  // pointer leaves the chart (the per-render globalout handlers restore it
  // via restoreTooltipOnLeave).
  function installTooltipClickToggle(chart) {
    chart.getZr().on("click", () => {
      if (chart.__tipSuppressed) {
        chart.__tipSuppressed = false;
        chart.setOption({ tooltip: { showContent: true } });
      } else {
        chart.__tipSuppressed = true;
        chart.dispatchAction({ type: "hideTip" });
        chart.setOption({ tooltip: { showContent: false } });
        hideTouchTip();
      }
    });
  }

  function restoreTooltipOnLeave(chart) {
    if (chart.__tipSuppressed) {
      chart.__tipSuppressed = false;
      chart.setOption({ tooltip: { showContent: true } });
    }
  }

  function hideTouchTip() {
    if (dom.touchTip) dom.touchTip.style.display = "none";
  }

  // Exact TensorBoard bias-corrected EMA
  function applyEMA(points, weight) {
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
  function nearestPointIndex(pts, target, axisIdx) {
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
  function nearestPointValue(pts, target, axisIdx) {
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
  function buildProtectedYs(mode, seriesListForBounds, baseLatestY, winXMin, winXMax) {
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
      const cutoff = wMax - OUTLIER_RECENT_FRACTION * (wMax - wMin);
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
      ys.push(mn - Math.abs(mn) * OUTLIER_BAND_RATIO, mx + Math.abs(mx) * OUTLIER_BAND_RATIO);
    };
    if (mode === 1) {
      const base = seriesListForBounds.find(s => s.run === state.baseRun && s.visible);
      if (base) addRecentBand(base);
      else if (baseLatestY !== null && Number.isFinite(baseLatestY)) {
        ys.push(baseLatestY - Math.abs(baseLatestY) * OUTLIER_BAND_RATIO, baseLatestY + Math.abs(baseLatestY) * OUTLIER_BAND_RATIO);
      }
    } else {
      for (const s of seriesListForBounds) {
        if (!s.visible) continue;
        addRecentBand(s);
      }
    }
    return ys;
  }

  // Displayed runs for tag T = {baseRun} ∪ globalRuns ∪ A(T)
  function getDisplayedRunsForTag(tag) {
    const out = [];
    const seen = new Set();
    if (state.baseRun) {
      seen.add(state.baseRun);
      out.push(state.baseRun);
    }
    for (const r of state.globalRuns) {
      if (!seen.has(r)) {
        seen.add(r);
        out.push(r);
      }
    }
    const added = state.A[tag] || [];
    for (const r of added) {
      if (!seen.has(r)) {
        seen.add(r);
        out.push(r);
      }
    }
    return out;
  }

  // refMax is max(other visible runs' max). The window is the base range
  // itself (base fills the width), extended toward base +100% only when a
  // longer other run exists, and capped at that longest run's end so no
  // empty range past every run is shown (at ratio 1.0 the cap binds only
  // when the longest run reaches at least twice the base span, where the
  // base latest sits at the 50% mark).
  function computeBaseRangeBounds(rawMin, rawMax, refMax) {
    const span = rawMax - rawMin;
    if (!(span > 0)) {
      const buf = Math.max(Math.abs(rawMax) * 0.1, 1);
      return { min: rawMin, max: rawMax + buf };
    }
    const hasLongerOther = refMax !== undefined && refMax !== null && refMax > rawMax;
    if (!hasLongerOther) return { min: rawMin, max: rawMax };
    return { min: rawMin, max: Math.min(rawMin + span * (1 + BASE_RANGE_EXTRA_RATIO), refMax) };
  }

  // dataZoom percentages that frame exactly the Base Range window, computed
  // against the full X extent of the tag's displayed runs. Null when the
  // base run has no data for the tag.
  function computeBaseRangeZoom(tag) {
    const xMode = state.cardXMode.get(tag) || "step";
    const xIdx = xMode === "rel" ? 3 : 0;
    const baseRun = state.baseRun;
    if (!baseRun) return null;
    const basePts = state.seriesCache.get(seriesKey(baseRun, tag)) || [];
    if (basePts.length === 0) return null;
    let dMin = Infinity, dMax = -Infinity;
    for (const run of getDisplayedRunsForTag(tag)) {
      const pts = state.seriesCache.get(seriesKey(run, tag)) || [];
      for (const p of pts) {
        const x = p[xIdx];
        if (!Number.isFinite(x)) continue;
        if (x < dMin) dMin = x;
        if (x > dMax) dMax = x;
      }
    }
    if (!Number.isFinite(dMin) || !(dMax > dMin)) return null;
    const b = computeBaseRangeBounds(basePts[0][xIdx], basePts[basePts.length - 1][xIdx], dMax);
    const toPct = (v) => Math.max(0, Math.min(100, (v - dMin) / (dMax - dMin) * 100));
    const start = toPct(b.min), end = toPct(b.max);
    if (!(end > start)) return null;
    return { start, end };
  }

  // Z-index priority: Base Run always strictly on top (z=20), Global runs (z=10), Compare runs (z=2)
  function runZIndex(run) {
    if (run === state.baseRun) return 20;
    if (state.globalRuns.includes(run)) return 10;
    return 2;
  }

  // Compute Y bounds for a given X window [winXMin, winXMax], honoring outlierMode & protectedYs
  // mode: 0=Off 1=Base 2=All  protectedYs: array of Y values to guarantee visible (±10% span, #11/#12)
  function computeYBoundsForXWindow(seriesList, winXMin, winXMax, mode, protectedYs) {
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

  // Build "/" prefix groups. Pinned tags appear in Pinned group AND stay in their original group!
  function buildGroupedTags() {
    const q = state.searchQuery.trim().toLowerCase();
    // #3: tag list filter (state.tagFilter):
    //   "any"  -> tags with data in baseRun or any globalRun (default)
    //   "base" -> tags with data in baseRun only
    //   "none" -> no data filter, all tags
    const baseAndGlobal = new Set([state.baseRun, ...state.globalRuns].filter(Boolean));
    const filtered = state.tags
      .filter(t => {
        if (state.tagFilter === "none") return true;
        if (state.tagFilter === "base" && state.baseRun) return t.runs.includes(state.baseRun);
        return t.runs.some(r => baseAndGlobal.has(r));
      })
      .map(t => t.tag)
      .filter(tag => !q || tag.toLowerCase().includes(q));

    const groups = new Map();
    // #10: pinnedList in state.pinned insertion order (not state.tags order)
    const filteredSet = new Set(filtered);
    const pinnedList = [];
    for (const pinnedTag of state.pinned) {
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
    if (state.views.length > 0) {
      const viewIds = state.views
        .filter(v => !q || v.name.toLowerCase().includes(q) || v.tags.some(t => t.toLowerCase().includes(q)))
        .map(v => v.id);
      if (viewIds.length > 0) result.unshift({ id: "__views__", label: "Views", tags: viewIds });
    }
    return result;
  }

  // View state (group/tag open-close, per-tag run visibility) packed into a
  // single URL param as base64url(JSON):
  // {g:[groupId], c:[collapsedTag], l:[legendExpandedTag], h:{tag:[hiddenRun]}, col:{run:color}, hs:{tag:heightScale}}
  function encodeViewState() {
    const h = {};
    for (const [tag, set] of state.legendHidden.entries()) {
      if (set && set.size > 0) h[tag] = Array.from(set);
    }
    const v = {};
    if (state.expandedGroups.size > 0) v.g = Array.from(state.expandedGroups);
    if (state.collapsedTags.size > 0) v.c = Array.from(state.collapsedTags);
    if (state.legendExpanded.size > 0) v.l = Array.from(state.legendExpanded);
    if (state.forecastTags.size > 0) v.f = Array.from(state.forecastTags);
    if (Object.keys(h).length > 0) v.h = h;
    const hs = {};
    for (const [t, val] of state.cardHeightScale.entries()) {
      if (val !== 1) hs[t] = val;
    }
    if (Object.keys(hs).length > 0) v.hs = hs;
    if (state.colorOverrides.size > 0) v.col = Object.fromEntries(state.colorOverrides);
    if (state.viewUi.size > 0) v.vu = Object.fromEntries(state.viewUi);
    const vh = {};
    for (const [vid, set] of state.viewHidden.entries()) {
      if (set && set.size > 0) vh[vid] = Array.from(set);
    }
    if (Object.keys(vh).length > 0) v.vh = vh;
    if (Object.keys(v).length === 0) return null;
    const bytes = new TextEncoder().encode(JSON.stringify(v));
    let bin = "";
    for (const b of bytes) bin += String.fromCharCode(b);
    return btoa(bin).replace(/\+/g, "-").replace(/\//g, "_").replace(/=+$/, "");
  }

  function encodeJsonParam(value) {
    const bytes = new TextEncoder().encode(JSON.stringify(value));
    let bin = "";
    for (const b of bytes) bin += String.fromCharCode(b);
    return btoa(bin).replace(/\+/g, "-").replace(/\//g, "_").replace(/=+$/, "");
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

  // Persistence: URL query + localStorage (excluding searchQuery)
  function saveState() {
    const cleanA = {};
    for (const [tag, list] of Object.entries(state.A)) {
      if (Array.isArray(list) && list.length > 0) cleanA[tag] = list;
    }
    const colorOverridesObj = {};
    for (const [run, color] of state.colorOverrides.entries()) {
      colorOverridesObj[run] = color;
    }
    const payload = {
      baseRun: state.baseRun,
      globalRuns: state.globalRuns,
      A: cleanA,
      pinned: Array.from(state.pinned),
      ema: state.ema,
      outlierMode: state.outlierMode,
      baseRangeOnly: state.baseRangeOnly,
      tagFilter: state.tagFilter,
      views: state.views,
      colorOverrides: colorOverridesObj,
      forecastTags: Array.from(state.forecastTags),
      legendExpanded: Array.from(state.legendExpanded),
      collapsedTags: Array.from(state.collapsedTags),
      expandedGroups: Array.from(state.expandedGroups),
      heightScales: Object.fromEntries(
        Array.from(state.cardHeightScale.entries()).filter(([, v]) => v !== 1)
      ),
      legendHidden: Object.fromEntries(
        Array.from(state.legendHidden.entries())
          .filter(([, s]) => s && s.size > 0)
          .map(([t, s]) => [t, Array.from(s)])
      ),
      viewUi: Object.fromEntries(state.viewUi),
      viewHidden: Object.fromEntries(
        Array.from(state.viewHidden.entries())
          .filter(([, s]) => s && s.size > 0)
          .map(([vid, s]) => [vid, Array.from(s)])
      )
    };
    try {
      localStorage.setItem(STORAGE_KEY, JSON.stringify(payload));
    } catch (_) {}

    const params = new URLSearchParams();
    if (state.baseRun) params.set("b", state.baseRun);
    if (state.globalRuns.length > 0) params.set("g", encodeJsonParam(state.globalRuns));
    if (Object.keys(cleanA).length > 0) params.set("a", JSON.stringify(cleanA));
    if (state.pinned.size > 0) params.set("pin", encodeJsonParam(Array.from(state.pinned)));
    if (state.ema > 0) params.set("ema", state.ema.toFixed(3));
    if (state.outlierMode > 0) params.set("out", String(state.outlierMode));
    if (state.baseRangeOnly) params.set("br", "1");
    if (state.tagFilter !== "any") params.set("tf", state.tagFilter);
    if (state.views.length > 0) params.set("vw", encodeJsonParam(state.views));
    const ui = encodeViewState();
    if (ui) params.set("ui", ui);
    const qs = params.toString();
    const newUrl = qs ? `${location.pathname}?${qs}` : location.pathname;
    try {
      history.replaceState(null, "", newUrl);
    } catch (_) {}
  }

  // Run/tag name lists in the URL: JSON (base64url) so names containing
  // commas survive; the legacy comma-joined form still loads.
  function decodeNameList(v) {
    const d = decodeViewState(v);
    if (Array.isArray(d) && d.every(x => typeof x === "string")) return d;
    return String(v || "").split(",").filter(Boolean);
  }

  function loadPersistedState() {
    const params = new URLSearchParams(location.search);
    const hasUrlState =
      params.has("b") || params.has("g") || params.has("a") ||
      params.has("pin") || params.has("ema") || params.has("out") || params.has("br") ||
      params.has("ui") || params.has("tf") || params.has("vw");
    let raw = null;

    if (hasUrlState) {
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
        const stored = localStorage.getItem(STORAGE_KEY);
        if (stored) raw = JSON.parse(stored);
      } catch (_) {}
    }

    const validRuns = new Set(state.runs.map(r => r.run));
    const validTags = new Set(state.tags.map(t => t.tag));
    const latestRun = state.runs.length > 0 ? state.runs[0].run : null;

    if (raw && typeof raw.baseRun === "string" && validRuns.has(raw.baseRun)) {
      state.baseRun = raw.baseRun;
    } else {
      state.baseRun = latestRun;
    }

    if (raw && Array.isArray(raw.globalRuns)) {
      state.globalRuns = raw.globalRuns.filter(r => validRuns.has(r));
    } else {
      state.globalRuns = [];
    }

    state.A = {};
    if (raw && raw.A && typeof raw.A === "object") {
      for (const [tag, list] of Object.entries(raw.A)) {
        if (Array.isArray(list)) {
          const valid = list.filter(r => validRuns.has(r));
          if (valid.length > 0) state.A[tag] = valid;
        }
      }
    }

    state.pinned = new Set(raw && Array.isArray(raw.pinned) ? raw.pinned.filter(t => validTags.has(t)) : []);
    const ema = raw && Number.isFinite(raw.ema) ? Math.min(0.999, Math.max(0, raw.ema)) : 0;
    state.ema = Math.round(ema * 1000) / 1000;
    // #11: outlierMode (backward compat: old hideOutliers:true → mode 1)
    if (raw && raw.outlierMode !== undefined) {
      state.outlierMode = [0, 1, 2].includes(Number(raw.outlierMode)) ? Number(raw.outlierMode) : 0;
    } else {
      state.outlierMode = (raw && raw.hideOutliers) ? 1 : 0;
    }
    state.baseRangeOnly = Boolean(raw && raw.baseRangeOnly);
    state.tagFilter = raw && ["any", "base", "none"].includes(raw.tagFilter) ? raw.tagFilter : "any";
    state.views = [];
    if (raw && Array.isArray(raw.views)) {
      const validTagSet = new Set(state.tags.map(t => t.tag));
      for (const v of raw.views) {
        if (!v || typeof v.id !== "string" || typeof v.name !== "string" || !Array.isArray(v.tags)) continue;
        const vTags = v.tags.filter(t => validTagSet.has(t));
        if (vTags.length === 0) continue;
        state.views.push({
          id: v.id,
          name: v.name,
          tags: vTags,
          ownAxes: Array.isArray(v.ownAxes)
            ? v.ownAxes.filter(t => vTags.includes(t))
            : (v.axisMode === "individual" ? [...vTags] : []),
          dashedTags: Array.isArray(v.dashedTags) ? v.dashedTags.filter(t => vTags.includes(t)) : []
        });
      }
    }
    state.viewUi = new Map();
    if (raw && raw.viewUi && typeof raw.viewUi === "object") {
      for (const [vid, ui] of Object.entries(raw.viewUi)) {
        if (!state.views.some(v => v.id === vid) || !ui || typeof ui !== "object") continue;
        state.viewUi.set(vid, {
          xMode: ui.xMode === "rel" ? "rel" : "step",
          heightScale: HEIGHT_SCALES.includes(ui.heightScale) ? ui.heightScale : 1,
          legendExpanded: Boolean(ui.legendExpanded),
          collapsed: Boolean(ui.collapsed)
        });
      }
    }
    state.viewHidden = new Map();
    if (raw && raw.viewHidden && typeof raw.viewHidden === "object") {
      for (const [vid, list] of Object.entries(raw.viewHidden)) {
        if (!state.views.some(v => v.id === vid) || !Array.isArray(list)) continue;
        const valid = list.filter(k => typeof k === "string");
        if (valid.length > 0) state.viewHidden.set(vid, new Set(valid));
      }
    }
    state.forecastTags = new Set(raw && Array.isArray(raw.forecastTags) ? raw.forecastTags.filter(t => validTags.has(t)) : []);
    state.legendExpanded = new Set(raw && Array.isArray(raw.legendExpanded) ? raw.legendExpanded.filter(t => validTags.has(t)) : []);
    state.collapsedTags = new Set(raw && Array.isArray(raw.collapsedTags) ? raw.collapsedTags.filter(t => validTags.has(t)) : []);
    const validGroups = new Set(buildGroupedTags().map(g => g.id));
    state.expandedGroups = new Set(
      raw && Array.isArray(raw.expandedGroups) ? raw.expandedGroups.filter(g => validGroups.has(g)) : []
    );
    state.cardHeightScale = new Map();
    if (raw && raw.heightScales && typeof raw.heightScales === "object") {
      for (const [tag, v] of Object.entries(raw.heightScales)) {
        if (validTags.has(tag) && v !== 1 && HEIGHT_SCALES.includes(v)) state.cardHeightScale.set(tag, v);
      }
    }
    state.legendHidden = new Map();
    if (raw && raw.legendHidden && typeof raw.legendHidden === "object") {
      for (const [tag, list] of Object.entries(raw.legendHidden)) {
        if (!validTags.has(tag) || !Array.isArray(list)) continue;
        const valid = list.filter(r => validRuns.has(r));
        if (valid.length > 0) state.legendHidden.set(tag, new Set(valid));
      }
    }
    state.colorOverrides = new Map();
    if (raw && raw.colorOverrides && typeof raw.colorOverrides === "object") {
      for (const [run, color] of Object.entries(raw.colorOverrides)) {
        if (validRuns.has(run) && typeof color === "string" && /^#[0-9a-fA-F]{6}$/.test(color)) state.colorOverrides.set(run, color);
      }
    }

    dom.emaSlider.value = String(emaToSliderPos(state.ema));
    dom.emaValue.textContent = state.ema.toFixed(3);
  }

  function updateGlobalBar() {
    dom.baseChipText.textContent = state.baseRun || "No runs";
    if (state.globalRuns.length === 0) {
      dom.globalChipText.textContent = "0";
    } else if (state.globalRuns.length === 1) {
      dom.globalChipText.textContent = state.globalRuns[0];
    } else {
      dom.globalChipText.textContent = `${state.globalRuns[0]} +${state.globalRuns.length - 1}`;
    }

    dom.globalResetBtn.disabled = state.runs.length === 0;
    if (dom.autoLabel) dom.autoLabel.textContent = state.autoRefresh ? "Auto: ON" : "Auto: OFF";
    dom.autoRefreshBtn.classList.toggle("btn-toggle-on", state.autoRefresh);
    dom.autoRefreshBtn.setAttribute("aria-pressed", String(state.autoRefresh));

    dom.hideOutliersBtn.textContent = ["Outliers: Off", "Outliers: Base", "Outliers: All"][state.outlierMode] || "Outliers: Off";
    dom.hideOutliersBtn.classList.toggle("btn-toggle-on", state.outlierMode !== 0);

    if (dom.tagFilterSelect) dom.tagFilterSelect.value = state.tagFilter;

    dom.baseRangeBtn.classList.toggle("btn-toggle-on", state.baseRangeOnly);
    dom.baseRangeBtn.setAttribute("aria-pressed", String(state.baseRangeOnly));
  }

  // Batched series fetch
  let fetchDebounceTimer = null;
  function scheduleVisibleBatchFetch() {
    if (fetchDebounceTimer) clearTimeout(fetchDebounceTimer);
    fetchDebounceTimer = setTimeout(flushVisibleBatchFetch, 30);
  }

  // Tags whose series must be fetched: visible tag cards, the detail modal,
  // and every tag used by a visible view card.
  function collectActiveTags() {
    const activeTags = new Set(state.visibleCards.values());
    if (state.detailTag) activeTags.add(state.detailTag);
    for (const viewId of state.visibleViewCards.values()) {
      const view = state.views.find(v => v.id === viewId);
      if (view) for (const t of view.tags) activeTags.add(t);
    }
    return activeTags;
  }

  function renderVisibleViewCards() {
    for (const [cardKey, viewId] of state.visibleViewCards.entries()) {
      renderViewCardContent(cardKey, viewId);
    }
  }

  async function flushVisibleBatchFetch() {
    fetchDebounceTimer = null;
    const reqs = [];
    const reqSet = new Set();

    const activeTags = collectActiveTags();

    for (const tag of activeTags) {
      for (const run of getDisplayedRunsForTag(tag)) {
        const key = seriesKey(run, tag);
        if (!state.seriesCache.has(key) && !state.pendingFetchKeys.has(key) && !reqSet.has(key)) {
          reqSet.add(key);
          state.pendingFetchKeys.add(key);
          reqs.push({ run, tag });
        }
      }
    }

    if (reqs.length === 0) {
      for (const [cardKey, tag] of state.visibleCards.entries()) {
        renderTagCardContent(cardKey, tag);
      }
      renderVisibleViewCards();
      if (state.detailTag) renderDetailChart();
      return;
    }

    try {
      const res = await fetch("/api/series", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ requests: reqs, max_points: MAX_POINTS })
      });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const items = await res.json();
      const affectedTags = new Set();
      for (const item of items) {
        const key = seriesKey(item.run, item.tag);
        state.seriesCache.set(key, item.points || []);
        state.pendingFetchKeys.delete(key);
        affectedTags.add(item.tag);
      }
      // Render every visible card, not only affected tags: a freshly mounted
      // card (e.g. a Pinned duplicate) whose data was already fully cached is
      // not in affectedTags and would otherwise stay blank until its tag
      // happened to change.
      for (const [cardKey, tag] of state.visibleCards.entries()) {
        renderTagCardContent(cardKey, tag);
      }
      renderVisibleViewCards();
      if (state.detailTag) renderDetailChart();
    } catch (err) {
      for (const r of reqs) state.pendingFetchKeys.delete(seriesKey(r.run, r.tag));
      console.error("Failed to fetch series batch:", err);
      for (const [cardKey, tag] of state.visibleCards.entries()) {
        renderTagCardContent(cardKey, tag);
      }
      renderVisibleViewCards();
    }
  }

  const cardObserver = new IntersectionObserver(
    (entries) => {
      let newlyVisible = false;
      for (const entry of entries) {
        const cardKey = entry.target.dataset.cardKey;
        const tag = entry.target.dataset.tag;
        const viewId = entry.target.dataset.viewId;
        if (!cardKey || (!tag && !viewId)) continue;
        if (entry.isIntersecting) {
          if (viewId) {
            if (!state.visibleViewCards.has(cardKey)) {
              state.visibleViewCards.set(cardKey, viewId);
              newlyVisible = true;
            }
          } else if (!state.visibleCards.has(cardKey)) {
            state.visibleCards.set(cardKey, tag);
            newlyVisible = true;
          }
        } else if (viewId) {
          state.visibleViewCards.delete(cardKey);
        } else {
          state.visibleCards.delete(cardKey);
        }
      }
      if (newlyVisible) scheduleVisibleBatchFetch();
    },
    { rootMargin: "240px 0px" }
  );

  function disposeCharts() {
    for (const chart of state.charts.values()) chart.dispose();
    state.charts.clear();
    state.cardDataCache.clear();
  }

  function renderAllCardsForTag(tag) {
    for (const [cardKey, t] of state.visibleCards.entries()) {
      if (t === tag) renderTagCardContent(cardKey, tag);
    }
    for (const [cardKey, viewId] of state.visibleViewCards.entries()) {
      const view = state.views.find(v => v.id === viewId);
      if (view && view.tags.includes(tag)) renderViewCardContent(cardKey, viewId);
    }
  }

  // Header controls whose state is shared per tag (X mode, collapse, legend,
  // height, pin) must look identical on every card showing that tag (a pinned
  // tag also appears in its home group). Zoom state is per card and excluded.
  function syncTagCardHeaders(tag) {
    const xMode = state.cardXMode.get(tag) || "step";
    const collapsed = state.collapsedTags.has(tag);
    const legendVisible = state.legendExpanded.has(tag);
    const forecastOn = state.forecastTags.has(tag);
    const hScale = state.cardHeightScale.get(tag) || 1;
    const pinActive = state.pinned.has(tag);
    for (const card of document.querySelectorAll(".tag-card")) {
      if (card.dataset.tag !== tag) continue;
      card.classList.toggle("card-collapsed", collapsed);
      card.classList.toggle("pinned", pinActive);
      const collapseBtn = card.querySelector(".collapse-btn");
      if (collapseBtn) collapseBtn.textContent = collapsed ? "▶" : "▼";
      const legendBtn = card.querySelector(".legend-toggle-btn");
      if (legendBtn) legendBtn.classList.toggle("active", legendVisible);
      const forecastBtn = card.querySelector(".forecast-btn");
      if (forecastBtn) forecastBtn.classList.toggle("active", forecastOn);
      const wrap = card.querySelector(".latest-table-wrap");
      if (wrap) wrap.classList.toggle("legend-wrap-hidden", !legendVisible);
      const heightBtn = card.querySelector(".height-btn");
      if (heightBtn) heightBtn.textContent = `${hScale}×`;
      const pinBtn = card.querySelector(".pin-btn");
      if (pinBtn) pinBtn.classList.toggle("active", pinActive);
      const stepBtn = card.querySelector(".x-step-btn");
      if (stepBtn) stepBtn.classList.toggle("active", xMode === "step");
      const relBtn = card.querySelector(".x-rel-btn");
      if (relBtn) relBtn.classList.toggle("active", xMode === "rel");
    }
  }

  function renderAllVisibleCards() {
    for (const [cardKey, tag] of state.visibleCards.entries()) {
      renderTagCardContent(cardKey, tag);
    }
    renderVisibleViewCards();
  }

  // Pinned reorder swaps with the adjacent VISIBLE pinned tag (filters may
  // hide entries in between); hidden entries keep their positions.
  function movePinnedTag(tag, dir) {
    const group = buildGroupedTags().find(g => g.id === "__pinned__");
    const vis = group ? group.tags : [];
    const vi = vis.indexOf(tag);
    const vj = vi + dir;
    if (vi < 0 || vj < 0 || vj >= vis.length) return;
    const arr = Array.from(state.pinned);
    const i = arr.indexOf(tag);
    const j = arr.indexOf(vis[vj]);
    if (i < 0 || j < 0) return;
    [arr[i], arr[j]] = [arr[j], arr[i]];
    state.pinned = new Set(arr);
    saveState();
    renderCardList();
  }

  function createTagCardElement(groupId, tag) {
    const cardKey = makeCardKey(groupId, tag);
    const card = document.createElement("section");
    const isCollapsed = state.collapsedTags.has(tag);
    card.className = "tag-card" +
      (state.pinned.has(tag) ? " pinned" : "") +
      (isCollapsed ? " card-collapsed" : "");
    card.dataset.cardKey = cardKey;
    card.dataset.tag = tag;

    const addedCount = (state.A[tag] || []).length;
    const pinActive = state.pinned.has(tag);
    const xMode = state.cardXMode.get(tag) || "step";
    const zoomOn = state.cardZoomActive.has(cardKey);
    const legendVisible = state.legendExpanded.has(tag);
    const forecastOn = state.forecastTags.has(tag);
    const hScale = state.cardHeightScale.get(tag) || 1;

    // #10: ↑/↓ buttons only in Pinned group
    let pinnedMoveHtml = "";
    if (groupId === "__pinned__") {
      const pinnedGroup = buildGroupedTags().find(g => g.id === "__pinned__");
      const visPinned = pinnedGroup ? pinnedGroup.tags : Array.from(state.pinned);
      const pIdx = visPinned.indexOf(tag);
      const disUp = pIdx <= 0 ? "disabled" : "";
      const disDown = pIdx < 0 || pIdx === visPinned.length - 1 ? "disabled" : "";
      pinnedMoveHtml = `
        <button type="button" class="icon-btn move-up-btn" ${disUp} aria-label="Move up" title="Move up">↑</button>
        <button type="button" class="icon-btn move-down-btn" ${disDown} aria-label="Move down" title="Move down">↓</button>`;
    }

    card.innerHTML = `
      <div class="card-header">
        <button type="button" class="icon-btn collapse-btn" aria-label="Collapse card" title="Collapse">${isCollapsed ? "▶" : "▼"}</button>
        <div class="tag-title"></div>
        <div class="card-header-actions">
          <button type="button" class="icon-btn forecast-btn${forecastOn ? " active" : ""}" aria-label="Toggle forecast" title="Forecast (Base)">🤖</button>
          <button type="button" class="icon-btn legend-toggle-btn${legendVisible ? " active" : ""}" aria-label="Toggle legend" title="Toggle legend">≡</button>
          ${pinnedMoveHtml}
          <button type="button" class="icon-btn pin-btn ${pinActive ? "active" : ""}" aria-label="Pin tag" title="Pin tag">📌</button>
          <button type="button" class="icon-btn height-btn" aria-label="Chart height" title="Chart height: 1x → 1.5x → 2x">${hScale}×</button>
          <button type="button" class="icon-btn expand-btn" aria-label="Fullscreen detail" title="Fullscreen detail">⛶</button>
        </div>
      </div>
      <div class="latest-table-wrap${legendVisible ? "" : " legend-wrap-hidden"}">
        <table class="latest-table">
          <thead>
            <tr>
              <th>Run</th>
              <th class="num">Step</th>
              <th class="num">Latest</th>
              <th class="num">Step@Base</th>
              <th class="num">Rel@Base</th>
            </tr>
          </thead>
          <tbody class="latest-tbody"></tbody>
        </table>
      </div>
      <div class="chart-toolbar">
        <div class="seg-group" role="group" aria-label="X-axis mode">
          <button type="button" class="seg-btn x-step-btn ${xMode === "step" ? "active" : ""}">Step</button>
          <button type="button" class="seg-btn x-rel-btn ${xMode === "rel" ? "active" : ""}">Rel. Time</button>
        </div>
        <div class="zoom-controls">
          <button type="button" class="zoom-btn zoom-toggle-btn ${zoomOn ? "active" : ""}" title="Toggle X/Y touch zoom sliders">Zoom</button>
          <button type="button" class="zoom-btn zoom-x-in-btn" title="Zoom X in (auto-fits Y)">X+</button>
          <button type="button" class="zoom-btn zoom-y-in-btn" title="Zoom Y in">Y+</button>
        </div>
        <div class="compare-controls">
          <button type="button" class="btn add-compare-btn">Compare${addedCount > 0 ? ` (${addedCount})` : ""}</button>
          <button type="button" class="btn reset-tag-btn" ${addedCount === 0 ? "disabled" : ""}>Reset</button>
        </div>
      </div>
      <div class="chart-container ${zoomOn ? "zoom-active" : ""}"></div>
    `;

    const titleEl = card.querySelector(".tag-title");
    titleEl.innerHTML = escapeHtml(tag).replace(/\//g, "/<wbr>");
    titleEl.title = tag;

    // #9: collapse/expand toggle
    card.querySelector(".collapse-btn").addEventListener("click", () => {
      const expanding = state.collapsedTags.has(tag);
      if (expanding) state.collapsedTags.delete(tag);
      else state.collapsedTags.add(tag);
      syncTagCardHeaders(tag);
      if (expanding) {
        renderAllCardsForTag(tag);
        for (const [ck, t] of state.visibleCards.entries()) {
          if (t !== tag) continue;
          const ch = state.charts.get(ck);
          if (ch) ch.resize();
        }
      }
      saveState();
    });

    // #2: legend table toggle
    card.querySelector(".legend-toggle-btn").addEventListener("click", () => {
      if (state.legendExpanded.has(tag)) state.legendExpanded.delete(tag);
      else state.legendExpanded.add(tag);
      syncTagCardHeaders(tag);
      saveState();
    });

    card.querySelector(".forecast-btn").addEventListener("click", () => {
      if (state.forecastTags.has(tag)) state.forecastTags.delete(tag);
      else state.forecastTags.add(tag);
      saveState();
      renderAllCardsForTag(tag);
      syncTagCardHeaders(tag);
    });

    // #1: row click to toggle run visibility (event delegation on tbody)
    card.querySelector(".latest-tbody").addEventListener("click", (e) => {
      const tr = e.target.closest("tr");
      if (!tr || !tr.dataset.run) return;
      const hidden = state.legendHidden.get(tag) || new Set();
      if (hidden.has(tr.dataset.run)) hidden.delete(tr.dataset.run);
      else hidden.add(tr.dataset.run);
      state.legendHidden.set(tag, hidden);
      saveState();
      renderAllCardsForTag(tag);
    });

    card.querySelector(".pin-btn").addEventListener("click", () => {
      if (state.pinned.has(tag)) {
        state.pinned.delete(tag);
      } else {
        state.pinned.add(tag);
        state.expandedGroups.add("__pinned__");
      }
      saveState();
      renderCardList();
    });

    card.querySelector(".height-btn").addEventListener("click", () => {
      const cur = state.cardHeightScale.get(tag) || 1;
      const next = HEIGHT_SCALES[(HEIGHT_SCALES.indexOf(cur) + 1) % HEIGHT_SCALES.length];
      if (next === 1) state.cardHeightScale.delete(tag);
      else state.cardHeightScale.set(tag, next);
      saveState();
      renderAllCardsForTag(tag);
      syncTagCardHeaders(tag);
    });

    card.querySelector(".expand-btn").addEventListener("click", () => openDetailModal(tag));

    card.querySelector(".x-step-btn").addEventListener("click", () => {
      state.cardXMode.set(tag, "step");
      state.cardXZoom.delete(cardKey);
      state.cardYZoom.delete(cardKey);
      renderAllCardsForTag(tag);
      syncTagCardHeaders(tag);
    });

    card.querySelector(".x-rel-btn").addEventListener("click", () => {
      state.cardXMode.set(tag, "rel");
      state.cardXZoom.delete(cardKey);
      state.cardYZoom.delete(cardKey);
      renderAllCardsForTag(tag);
      syncTagCardHeaders(tag);
    });

    card.querySelector(".zoom-toggle-btn").addEventListener("click", () => {
      if (state.cardZoomActive.has(cardKey)) {
        state.cardZoomActive.delete(cardKey);
      } else {
        state.cardZoomActive.add(cardKey);
        // Start the zoom framed on the Base Range window (Base Range clip
        // itself is disabled while Zoom is active)
        const bz = computeBaseRangeZoom(tag);
        if (bz) state.cardXZoom.set(cardKey, bz);
        else if (!state.cardXZoom.has(cardKey)) state.cardXZoom.set(cardKey, { start: 0, end: 100 });
        if (!state.cardYZoom.has(cardKey)) state.cardYZoom.set(cardKey, { start: 0, end: 100 });
      }
      syncCardZoomUI(card, cardKey);
      renderTagCardContent(cardKey, tag);
    });

    // Zoom X in (anchored to latest right edge) and auto-fit Y to that X window
    card.querySelector(".zoom-x-in-btn").addEventListener("click", () => {
      state.cardZoomActive.add(cardKey);
      // Without an existing zoom, start from the Base Range window (same
      // initial window as the Zoom toggle), not the full extent.
      const w = state.cardXZoom.get(cardKey) || computeBaseRangeZoom(tag) || { start: 0, end: 100 };
      const nextSpan = Math.max(4, (w.end - w.start) * 0.6);
      state.cardXZoom.set(cardKey, { start: Math.max(0, w.end - nextSpan), end: w.end });
      state.cardYZoom.set(cardKey, { start: 0, end: 100 });
      syncCardZoomUI(card, cardKey);
      renderTagCardContent(cardKey, tag);
    });

    // Zoom Y in (centered around current Y range)
    card.querySelector(".zoom-y-in-btn").addEventListener("click", () => {
      state.cardZoomActive.add(cardKey);
      if (!state.cardXZoom.has(cardKey)) state.cardXZoom.set(cardKey, { start: 0, end: 100 });
      const wy = state.cardYZoom.get(cardKey) || { start: 0, end: 100 };
      const mid = (wy.start + wy.end) / 2;
      const half = Math.max(3, ((wy.end - wy.start) * 0.6) / 2);
      state.cardYZoom.set(cardKey, {
        start: Math.max(0, mid - half),
        end: Math.min(100, mid + half)
      });
      syncCardZoomUI(card, cardKey);
      renderTagCardContent(cardKey, tag);
    });

    card.querySelector(".add-compare-btn").addEventListener("click", () => openRunSheet("compare", tag));

    card.querySelector(".reset-tag-btn").addEventListener("click", () => {
      delete state.A[tag];
      saveState();
      renderAllCardsForTag(tag);
    });

    // #10: ↑/↓ for Pinned group
    if (groupId === "__pinned__") {
      card.querySelector(".move-up-btn").addEventListener("click", () => movePinnedTag(tag, -1));
      card.querySelector(".move-down-btn").addEventListener("click", () => movePinnedTag(tag, 1));
    }

    return card;
  }

  function syncCardZoomUI(card, cardKey) {
    const active = state.cardZoomActive.has(cardKey);
    const btn = card.querySelector(".zoom-toggle-btn");
    const chartEl = card.querySelector(".chart-container");
    if (btn) btn.classList.toggle("active", active);
    if (chartEl) chartEl.classList.toggle("zoom-active", active);
    const chart = state.charts.get(cardKey);
    if (chart) chart.resize();
  }

  function renderCardList() {
    cardObserver.disconnect();
    disposeCharts();
    state.visibleCards.clear();
    state.visibleViewCards.clear();

    const groups = buildGroupedTags();
    const uniqueTagCount = new Set(groups.filter(g => g.id !== "__views__").flatMap(g => g.tags)).size;
    dom.statusSummary.textContent = `${state.runs.length} runs · ${uniqueTagCount} tags (${groups.length} groups)`;

    if (state.runs.length === 0) {
      dom.cardList.innerHTML = `<div class="empty-state">No runs with scalar events found under logdir.</div>`;
      return;
    }
    if (groups.length === 0) {
      dom.cardList.innerHTML = `<div class="empty-state">No tags match your filter.</div>`;
      return;
    }

    const isSearching = state.searchQuery.trim().length > 0;
    const frag = document.createDocumentFragment();

    for (const group of groups) {
      const isExpanded = isSearching || state.expandedGroups.has(group.id);
      const section = document.createElement("div");
      section.className = "tag-group" + (isExpanded ? " expanded" : "");
      section.dataset.groupId = group.id;

      const headerBtn = document.createElement("button");
      headerBtn.type = "button";
      headerBtn.className = "group-header";
      headerBtn.setAttribute("aria-expanded", String(isExpanded));
      headerBtn.innerHTML = `
        <div class="group-header-left">
          <span class="group-chevron">▶</span>
          <span class="group-name">${escapeHtml(group.label)}</span>
        </div>
        <span class="group-count mono">${group.tags.length}</span>
      `;

      const body = document.createElement("div");
      body.className = "group-body";

      const mountGroupCards = () => {
        if (body.childElementCount > 0) return;
        const cFrag = document.createDocumentFragment();
        if (group.id === "__views__") {
          group.tags.forEach((viewId) => {
            const view = state.views.find(v => v.id === viewId);
            if (view) cFrag.appendChild(createViewCardElement(view));
          });
        } else {
          group.tags.forEach((tag) => {
            cFrag.appendChild(createTagCardElement(group.id, tag));
          });
        }
        body.appendChild(cFrag);
        const cards = body.querySelectorAll(".tag-card");
        // #5 revised: registration is the observer's job — a card joins the
        // poll/fetch set when it enters the viewport margin and leaves when
        // it exits, so Expand All no longer fetches and initializes every
        // card at once.
        cards.forEach((card) => cardObserver.observe(card));
        scheduleVisibleBatchFetch();
      };

      headerBtn.addEventListener("click", () => {
        const nowExpanded = !section.classList.contains("expanded");
        section.classList.toggle("expanded", nowExpanded);
        headerBtn.setAttribute("aria-expanded", String(nowExpanded));
        if (nowExpanded) {
          state.expandedGroups.add(group.id);
          mountGroupCards();
        } else {
          state.expandedGroups.delete(group.id);
          for (const tag of group.tags) {
            const ck = makeCardKey(group.id, tag);
            state.visibleCards.delete(ck);
            state.visibleViewCards.delete(ck);
            state.cardDataCache.delete(ck);
            const chart = state.charts.get(ck);
            if (chart) {
              chart.dispose();
              state.charts.delete(ck);
            }
          }
          body.innerHTML = "";
        }
        saveState();
      });

      section.appendChild(headerBtn);
      section.appendChild(body);
      frag.appendChild(section);

      if (isExpanded) mountGroupCards();
    }

    dom.cardList.innerHTML = "";
    dom.cardList.appendChild(frag);
  }

  function updateCardFooter(card, tag) {
    const addedCount = (state.A[tag] || []).length;
    const addBtn = card.querySelector(".add-compare-btn");
    const resetBtn = card.querySelector(".reset-tag-btn");
    if (addBtn) addBtn.textContent = addedCount > 0 ? `Compare (${addedCount})` : "Compare";
    if (resetBtn) resetBtn.disabled = addedCount === 0;
  }

  // Client-side trend forecast with the trend-pred ONNX model
  // (onnxruntime-web, WASM). Preprocessing and chunk restoration port
  // trend-pred's TFEventsTrendDataset exactly: instance normalization
  // over the input window only, diff channel, right padding to 160
  // patches of 64, chunk-mean deltas from the tail mean restored by
  // cumulative sum. The session loads lazily, once per page.
  const TREND_PATCH = 64;
  const TREND_MAX_PATCHES = 160;
  const TREND_CHUNKS = 4;
  const TREND_MAX_POINTS = 10240;
  const TREND_MIN_POINTS = 20;
  const TREND_BAND_K = 2; // band half-width in Laplace scales (~86% coverage)
  const TREND_REFINE_STAGES = [16, 64]; // factor-4 refiner: 4 -> 16 -> 64
  const TREND_REFINE_BUDGET_MS = 1000; // stop refining when one call exceeds this
  let trendSessionPromise = null;

  function getTrendSession() {
    if (!trendSessionPromise) {
      trendSessionPromise = (async () => {
        if (typeof ort === "undefined") throw new Error("onnxruntime-web not loaded");
        ort.env.wasm.wasmPaths = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.22.0/dist/";
        return await ort.InferenceSession.create("/trend_predictor.onnx", { executionProviders: ["wasm"] });
      })();
      trendSessionPromise.catch(() => {}); // failure stays cached; power law covers it
    }
    return trendSessionPromise;
  }

  let refinerSessionPromise = null;

  function getRefinerSession() {
    if (!refinerSessionPromise) {
      refinerSessionPromise = (async () => {
        if (!window.ort) throw new Error("onnxruntime-web not loaded");
        return await ort.InferenceSession.create("/trend_refiner.onnx", { executionProviders: ["wasm"] });
      })();
      refinerSessionPromise.catch(() => {}); // failure stays cached; encoder line stands
    }
    return refinerSessionPromise;
  }

  // One factor-4 refinement step: chunk mean levels (normalized space)
  // at resolution N -> 4N. pos holds the chunk center fractions.
  async function trendRefineStep(latent, levelsNorm) {
    const session = await getRefinerSession();
    const n = levelsNorm.length;
    const pos = new Float32Array(n);
    for (let j = 0; j < n; j++) pos[j] = (j + 0.5) / n;
    const feeds = {
      latent: new ort.Tensor("float32", Float32Array.from(latent), [1, latent.length]),
      values_in: new ort.Tensor("float32", Float32Array.from(levelsNorm), [1, n]),
      pos: new ort.Tensor("float32", pos, [1, n])
    };
    const out = await session.run(feeds);
    return Array.from(out.values.data);
  }

  function trendBuildInput(values, horizon) {
    const n = values.length;
    let sum = 0;
    for (const v of values) sum += v;
    const mean = sum / n;
    let sq = 0;
    for (const v of values) sq += (v - mean) * (v - mean);
    const std = Math.max(Math.sqrt(sq / n), Math.abs(mean) * 1e-3, 1e-4);
    const norm = new Float64Array(n);
    for (let i = 0; i < n; i++) norm[i] = Math.min(10, Math.max(-10, (values[i] - mean) / std));
    const x = new Float32Array(TREND_MAX_PATCHES * TREND_PATCH * 3);
    for (let i = 0; i < n; i++) {
      x[i * 3] = norm[i];
      const d = i === 0 ? 0 : norm[i] - norm[i - 1];
      x[i * 3 + 1] = Math.min(10, Math.max(-10, d));
      x[i * 3 + 2] = 1;
    }
    const numPatches = Math.ceil(n / TREND_PATCH);
    const mask = new Uint8Array(TREND_MAX_PATCHES);
    for (let p = 0; p < numPatches; p++) mask[p] = 1;
    return { x, mask, numPatches, mean, std, norm };
  }

  function trendRestoreChunks(mu, sigma, norm, mean, std, horizon) {
    const n = norm.length;
    const tailK = Math.max(1, Math.min(n, Math.max(1, Math.floor(horizon / (TREND_CHUNKS * 2)))));
    let acc = 0;
    for (let i = n - tailK; i < n; i++) acc += norm[i];
    acc /= tailK;
    const levels = [], lows = [], highs = [], levelsNorm = [];
    for (let c = 0; c < TREND_CHUNKS; c++) {
      acc += mu[c];
      levelsNorm.push(acc);
      const level = mean + std * acc;
      const band = sigma[c] * std * TREND_BAND_K;
      levels.push(level);
      lows.push(level - band);
      highs.push(level + band);
    }
    return { levels, lows, highs, levelsNorm };
  }

  // Map chunk mean levels (normalized space) at any resolution to
  // drawable points: centers sit at fractional point indices
  // n + (j + 0.5) * horizon / R, converted to step / rel with the
  // tail's mean interval.
  function trendLevelsToLine(ctx, levelsNorm) {
    const r = levelsNorm.length;
    const line = [];
    for (let j = 0; j < r; j++) {
      const ahead = ctx.n + (j + 0.5) * ctx.horizon / r - (ctx.n - 1);
      line.push({
        step: ctx.lastStep + ahead * ctx.stepInt,
        rel: ctx.lastRel + ahead * ctx.relInt,
        value: ctx.mean + ctx.std * levelsNorm[j]
      });
    }
    return line;
  }

  function trendComputeChunks(points, mu, sigma, latent) {
    const pts = points.slice(-TREND_MAX_POINTS);
    const n = pts.length;
    const horizon = Math.max(1, Math.floor(n * 0.25));
    const built = trendBuildInput(pts.map(p => p[1]), horizon);
    const { levels, lows, highs, levelsNorm } = trendRestoreChunks(mu, sigma, built.norm, built.mean, built.std, horizon);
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
      mean: built.mean, std: built.std
    };
    const line = trendLevelsToLine(ctx, levelsNorm);
    const chunks = [];
    for (let c = 0; c < TREND_CHUNKS; c++) {
      chunks.push({
        step: line[c].step,
        rel: line[c].rel,
        value: levels[c],
        low: lows[c],
        high: highs[c]
      });
    }
    return { chunks, line, ctx, levelsNorm, latent };
  }

  async function trendRunInference(points) {
    const pts = points.slice(-TREND_MAX_POINTS);
    if (pts.length < TREND_MIN_POINTS) throw new Error("not enough points for a forecast");
    const horizon = Math.max(1, Math.floor(pts.length * 0.25));
    const built = trendBuildInput(pts.map(p => p[1]), horizon);
    const session = await getTrendSession();
    const feeds = {
      x: new ort.Tensor("float32", built.x, [1, TREND_MAX_PATCHES, TREND_PATCH, 3]),
      mask: new ort.Tensor("bool", built.mask, [1, TREND_MAX_PATCHES]),
      last_idx: new ort.Tensor("int64", BigInt64Array.from([BigInt(built.numPatches - 1)]), [1]),
      in_steps: new ort.Tensor("float32", Float32Array.from([pts.length]), [1]),
      horizon_steps: new ort.Tensor("float32", Float32Array.from([horizon]), [1])
    };
    const out = await session.run(feeds);
    const latent = out.latent ? Float32Array.from(out.latent.data) : null;
    return trendComputeChunks(points, Array.from(out.mu.data), Array.from(out.sigma.data), latent);
  }

  // ONNX forecast: fetch the raw series, infer in the browser. Cached
  // per (run, tag); the caller refetches when the base series' last
  // step moves on. Failures are cached as an error entry so the
  // power-law fallback shows without refetch spam.
  function fetchForecast(run, tag, lastStep) {
    const key = seriesKey(run, tag);
    if (state.forecastInFlight.has(key)) return;
    state.forecastInFlight.add(key);
    (async () => {
      try {
        const res = await fetch("/api/raw-series", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ run, tag })
        });
        if (!res.ok) throw new Error(`raw-series ${res.status}`);
        const body = await res.json();
        const result = await trendRunInference(body.points);
        const entry = { status: "ok", lastStep, chunks: result.chunks, line: result.line, refineMs: [] };
        state.forecastCache.set(key, entry);
        renderAllCardsForTag(tag);
        // Progressive refinement (factor 4): 4 -> 16 -> 64 line points.
        // The band stays at the encoder's 4-chunk resolution. Each call
        // is timed; stop when one call exceeds the CPU budget or the
        // entry was superseded by a newer forecast.
        if (result.latent) {
          let levels = result.levelsNorm;
          try {
            for (const target of TREND_REFINE_STAGES) {
              if (state.forecastCache.get(key) !== entry) break;
              const t0 = performance.now();
              levels = await trendRefineStep(result.latent, levels);
              const ms = performance.now() - t0;
              entry.refineMs.push(ms);
              if (levels.length !== target) break;
              if (state.forecastCache.get(key) !== entry) break;
              entry.line = trendLevelsToLine(result.ctx, levels);
              renderAllCardsForTag(tag);
              if (ms > TREND_REFINE_BUDGET_MS) break;
            }
          } catch (e) { /* keep the finest line computed so far */ }
        }
      } catch (e) {
        state.forecastCache.set(key, { status: "error", lastStep, chunks: null });
      } finally {
        state.forecastInFlight.delete(key);
        renderAllCardsForTag(tag);
      }
    })();
  }

  // Power-law forecast of a plotted series: fit y = a + b * u^-c with
  // u = x / lastX over the latter half of the points (c by grid search,
  // a and b by linear least squares for each c), then anchor the curve at
  // the actual last point so it connects regardless of fit bias. Points
  // run from the last point to +25% of the span. Null when it cannot fit.
  function computeForecastPoints(data) {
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

  function renderTagCardContent(cardKey, tag) {
    const card = dom.cardList.querySelector(`.tag-card[data-card-key="${CSS.escape(cardKey)}"]`);
    if (!card) return;
    if (state.collapsedTags.has(tag)) return;
    updateCardFooter(card, tag);

    const runs = getDisplayedRunsForTag(tag);
    const baseRun = state.baseRun;
    const basePts = baseRun ? (state.seriesCache.get(seriesKey(baseRun, tag)) || []) : [];
    const baseSmoothed = basePts.length > 0 ? applyEMA(basePts, state.ema) : [];
    const baseLatestPlottedY = baseSmoothed.length > 0 ? baseSmoothed[baseSmoothed.length - 1] : null;
    // #6/#12: base run's last raw step and rel_time
    const baseLastStep = basePts.length > 0 ? basePts[basePts.length - 1][0] : null;
    const baseLastRel = basePts.length > 0 ? basePts[basePts.length - 1][3] : null;

    // Populate latest value table (#6: columns Run / Step / Latest / Step@Base / Rel@Base)
    const tbody = card.querySelector(".latest-tbody");
    const hiddenSet = state.legendHidden.get(tag) || new Set();
    const rowsHtml = [];
    for (const run of runs) {
      const pts = state.seriesCache.get(seriesKey(run, tag));
      const color = runColor(run);
      const isBase = run === baseRun;
      const isGlobal = !isBase && state.globalRuns.includes(run);
      let stepStr = "—", valStr = "—", stepAtBaseStr = "—", relAtBaseStr = "—";

      if (pts && pts.length > 0) {
        const last = pts[pts.length - 1];
        stepStr = formatStep(last[0]);
        valStr = `${formatLatestValue(last[1])} @ ${formatElapsedHm(last[3])}`;
        if (baseLastStep !== null) {
          const v = nearestPointValue(pts, baseLastStep, 0);
          stepAtBaseStr = v !== null ? formatNumber(v) : "—";
        }
        if (baseLastRel !== null && Number.isFinite(baseLastRel)) {
          const v = nearestPointValue(pts, baseLastRel, 3);
          relAtBaseStr = v !== null ? formatNumber(v) : "—";
        }
      } else if (!state.seriesCache.has(seriesKey(run, tag))) {
        valStr = "...";
      }

      const safeRun = escapeHtml(run);
      const badge = isBase
        ? '<span class="pill">Base</span>'
        : (isGlobal ? '<span class="pill pill-global">Global</span>' : "");
      rowsHtml.push(`
        <tr class="${hiddenSet.has(run) ? "run-hidden" : ""}" data-run="${safeRun}">
          <td>
            <div class="run-cell">
              <span class="color-dot" style="background:${color}"></span>
              <span class="run-cell-name" title="${safeRun}">${safeRun}</span>
              ${badge}
            </div>
          </td>
          <td class="num mono">${stepStr}</td>
          <td class="num mono">${valStr}</td>
          <td class="num mono">${stepAtBaseStr}</td>
          <td class="num mono">${relAtBaseStr}</td>
        </tr>
      `);
    }
    tbody.innerHTML = rowsHtml.join("");

    const chartEl = card.querySelector(".chart-container");
    const hScaleNow = state.cardHeightScale.get(tag) || 1;
    chartEl.style.height = state.cardZoomActive.has(cardKey)
      ? `calc(clamp(220px, 32vh, 270px) * ${hScaleNow})`
      : `calc(clamp(170px, 25vh, 210px) * ${hScaleNow})`;
    if (!window.echarts) {
      chartEl.innerHTML = `<div style="padding:16px;font-size:12px;color:var(--text-muted)">Failed to load ECharts from CDN.</div>`;
      return;
    }

    let chart = state.charts.get(cardKey);
    if (!chart) {
      chart = echarts.init(chartEl, null, { renderer: "canvas" });
      state.charts.set(cardKey, chart);
      installTooltipClickToggle(chart);
      // #1: ECharts legend removed — visibility controlled via Latest table row clicks
      chart.on("datazoom", () => {
        if (!state.cardZoomActive.has(cardKey)) return;
        const opt = chart.getOption();
        if (!opt || !opt.dataZoom) return;
        const dzX = opt.dataZoom.find(d => d.xAxisIndex === 0 || (Array.isArray(d.xAxisIndex) && d.xAxisIndex[0] === 0));
        const dzY = opt.dataZoom.find(d => d.yAxisIndex === 0 || (Array.isArray(d.yAxisIndex) && d.yAxisIndex[0] === 0));

        const prevX = state.cardXZoom.get(cardKey) || { start: 0, end: 100 };
        const nextX = dzX ? { start: dzX.start ?? 0, end: dzX.end ?? 100 } : prevX;
        const xChanged = Math.abs(nextX.start - prevX.start) > 0.05 || Math.abs(nextX.end - prevX.end) > 0.05;
        state.cardXZoom.set(cardKey, nextX);

        if (xChanged) {
          // Auto-rescale Y-axis to min/max of the newly zoomed X window!
          state.cardYZoom.set(cardKey, { start: 0, end: 100 });
          const cached = state.cardDataCache.get(cardKey);
          if (cached && Number.isFinite(cached.xMin) && Number.isFinite(cached.xMax)) {
            const spanX = cached.xMax - cached.xMin;
            const wXMin = cached.xMin + spanX * (nextX.start / 100);
            const wXMax = cached.xMin + spanX * (nextX.end / 100);
            const pYs = buildProtectedYs(state.outlierMode, cached.seriesList, cached.baseLatestY, wXMin, wXMax);
            const yBounds = computeYBoundsForXWindow(cached.seriesList, wXMin, wXMax, state.outlierMode, pYs);
            if (yBounds) {
              chart.setOption({
                yAxis: { min: yBounds.min, max: yBounds.max },
                dataZoom: [
                  { id: "dz_x_in", start: nextX.start, end: nextX.end },
                  { id: "dz_x_sl", start: nextX.start, end: nextX.end },
                  { id: "dz_y_sl", start: 0, end: 100 }
                ]
              });
            }
          }
        } else if (dzY) {
          state.cardYZoom.set(cardKey, { start: dzY.start ?? 0, end: dzY.end ?? 100 });
        }
      });
    }

    const dark = isDarkMode();
    const axisColor = dark ? "#94a3b8" : "#64748b";
    const splitColor = dark ? "rgba(148,163,184,0.16)" : "rgba(100,116,139,0.16)";
    const xMode = state.cardXMode.get(tag) || "step";
    const zoomActive = state.cardZoomActive.has(cardKey);
    const xZoom = state.cardXZoom.get(cardKey) || { start: 0, end: 100 };
    const yZoom = state.cardYZoom.get(cardKey) || { start: 0, end: 100 };

    // Determine Base Run X range if "Base Range" toggle is ON
    let clipXMin = null;
    let clipXMax = null;
    if (state.baseRangeOnly && !zoomActive && basePts.length > 0) {
      const xIdx = xMode === "rel" ? 3 : 0;
      let refMax = basePts[basePts.length - 1][xIdx];
      for (const r of runs) {
        if (hiddenSet.has(r)) continue;
        const rp = state.seriesCache.get(seriesKey(r, tag)) || [];
        if (rp.length > 0) refMax = Math.max(refMax, rp[rp.length - 1][xIdx]);
      }
      const b = computeBaseRangeBounds(basePts[0][xIdx], basePts[basePts.length - 1][xIdx], refMax);
      clipXMin = b.min;
      clipXMax = b.max;
    }

    const series = [];
    const seriesListForBounds = [];
    let globalXMin = Infinity;
    let globalXMax = -Infinity;

    for (const run of runs) {
      const isVisible = !hiddenSet.has(run);
      const pts = state.seriesCache.get(seriesKey(run, tag)) || [];
      const smoothed = applyEMA(pts, state.ema);
      const data = [];
      for (let i = 0; i < pts.length; i++) {
        const p = pts[i];
        const xVal = xMode === "rel" ? p[3] : p[0];
        if (clipXMin !== null && xVal < clipXMin) continue;
        if (clipXMax !== null && xVal > clipXMax) continue;
        data.push([xVal, smoothed[i], p[0], p[3], p[1]]); // [x, yEma, step, rel, raw]
        if (isVisible) {
          if (xVal < globalXMin) globalXMin = xVal;
          if (xVal > globalXMax) globalXMax = xVal;
        }
      }

      seriesListForBounds.push({ visible: isVisible, run, data });
      if (!isVisible) continue; // #1: excluded from chart series if hidden

      const zVal = runZIndex(run);
      const lineWidth = run === baseRun ? 1.5 : (state.globalRuns.includes(run) ? 1.3 : 1.1);
      /*if (run === baseRun) {
        // White (dark theme) halo under the base line so it stands out
        series.push({
          name: `${run} (halo)`,
          type: "line",
          z: zVal - 1,
          showSymbol: false,
          silent: true,
          smooth: false,
          lineStyle: { width: 2.5, color: dark ? "rgba(255,255,255,0.9)" : "rgba(15,23,42,0.45)", opacity: 0.9 },
          emphasis: { focus: "none" },
          data
        });
      }*/
      series.push({
        name: run,
        type: "line",
        z: zVal,
        showSymbol: data.length === 1,
        symbolSize: 5,
        smooth: false,
        lineStyle: { width: lineWidth, color: runColor(run) },
        itemStyle: { color: runColor(run) },
        emphasis: { focus: "none" },
        data
      });
      // Raw (pre-EMA) line: thin and translucent, under the EMA line
      if (state.ema > 0) {
        series.push({
          name: `${run} (raw)`,
          type: "line",
          z: Math.max(0, zVal - 1),
          showSymbol: false,
          silent: true,
          smooth: false,
          lineStyle: { width: 1, opacity: 0.3, color: runColor(run) },
          itemStyle: { color: runColor(run) },
          emphasis: { focus: "none" },
          data: data.map(d => [d[0], d[4]])
        });
      }
    }

    // #7: one silent scatter per visible series for nearest-point highlight
    const highlightSeries = series.filter(s => !s.name.endsWith(" (raw)")).map(s => ({
      id: `hl_${s.name}`,
      type: "scatter",
      z: s.z + 1,
      silent: true,
      symbolSize: 9,
      itemStyle: { color: runColor(s.name), borderColor: dark ? "#1e293b" : "#fff", borderWidth: 2 },
      data: []
    }));

    const effXMin = clipXMin !== null ? clipXMin : (Number.isFinite(globalXMin) ? globalXMin : null);
    const effXMax = clipXMax !== null ? clipXMax : (Number.isFinite(globalXMax) ? globalXMax : null);

    // Forecast (per-tag toggle, Base only), computed before the axis scale
    // so the axis range can extend to cover it. The ONNX result is drawn
    // when available; the power-law fit is the fallback (and what shows
    // while the ONNX request is in flight).
    let forecast = null;
    let forecastBand = null;
    if (state.forecastTags.has(tag) && baseRun && !hiddenSet.has(baseRun)) {
      const baseEntry = seriesListForBounds.find(s => s.run === baseRun);
      if (baseEntry && baseEntry.data.length > 0) {
        const baseLast = baseEntry.data[baseEntry.data.length - 1];
        const fKey = seriesKey(baseRun, tag);
        const fEntry = state.forecastCache.get(fKey);
        if (!fEntry || fEntry.lastStep !== baseLast[2]) fetchForecast(baseRun, tag, baseLast[2]);
        if (fEntry && fEntry.status === "ok" && fEntry.chunks && fEntry.chunks.length > 0) {
          const xk = xMode === "rel" ? "rel" : "step";
          const lineSrc = (fEntry.line && fEntry.line.length > 0) ? fEntry.line : fEntry.chunks;
          const pts = [[baseLast[0], baseLast[1]]];
          for (const ch of lineSrc) pts.push([ch[xk], ch.value]);
          const lo = [[baseLast[0], baseLast[1]]];
          const hiAbs = [[baseLast[0], baseLast[1]]];
          for (const ch of fEntry.chunks) {
            lo.push([ch[xk], ch.low]);
            hiAbs.push([ch[xk], ch.high]);
          }
          forecast = { points: pts };
          forecastBand = { lo, hiAbs };
        } else {
          forecast = computeForecastPoints(baseEntry.data);
        }
      }
    }
    const fcEnd = forecast ? forecast.points[forecast.points.length - 1][0] : null;

    // Rel mode: align X ticks to 10m boundaries (1m when the span is under 1h)
    let relAxisScale = null;
    if (xMode === "rel") {
      const axMin = clipXMin !== null ? clipXMin : effXMin;
      let axMax = clipXMax !== null ? clipXMax : effXMax;
      if (fcEnd !== null && Number.isFinite(axMax)) axMax = Math.max(axMax, fcEnd);
      if (Number.isFinite(axMin) && Number.isFinite(axMax) && axMax > axMin) {
        relAxisScale = alignedAxisScale(axMin, axMax, (axMax - axMin) < 3600 ? 60 : 600);
      }
    }

    // #11/#12: build protectedYs and store in cache for datazoom handler
    let winXMin = effXMin;
    let winXMax = effXMax;
    if (zoomActive && effXMin !== null && effXMax !== null && effXMax > effXMin) {
      const spanX = effXMax - effXMin;
      winXMin = effXMin + spanX * (xZoom.start / 100);
      winXMax = effXMin + spanX * (xZoom.end / 100);
    }
    const protectedYs = buildProtectedYs(state.outlierMode, seriesListForBounds, hiddenSet.has(baseRun) ? null : baseLatestPlottedY, winXMin, winXMax);
    const yBounds = computeYBoundsForXWindow(seriesListForBounds, winXMin, winXMax, state.outlierMode, protectedYs);

    state.cardDataCache.set(cardKey, {
      xMin: effXMin,
      xMax: effXMax,
      seriesList: seriesListForBounds,
      baseLatestY: hiddenSet.has(baseRun) ? null : baseLatestPlottedY,
      baseLastStep,
      baseLastRel
    });

    if (forecast && forecastBand) {
      const fcColor = runColor(baseRun);
      const bandLo = forecastBand.lo;
      const bandHi = forecastBand.hiAbs;
      series.push({
        name: `${baseRun} (forecast band)`,
        type: "custom",
        z: runZIndex(baseRun) - 1,
        silent: true,
        data: bandLo,
        renderItem: (params, api) => {
          if (params.dataIndex !== 0) return null;
          const poly = [];
          for (const p of bandLo) poly.push(api.coord(p));
          for (let i = bandHi.length - 1; i >= 0; i--) poly.push(api.coord(bandHi[i]));
          const cs = params.coordSys;
          return {
            type: "group",
            clipPath: { type: "rect", shape: { x: cs.x, y: cs.y, width: cs.width, height: cs.height } },
            children: [{ type: "polygon", shape: { points: poly }, style: { fill: fcColor, opacity: 0.22 } }]
          };
        },
        emphasis: { disabled: true }
      });
      for (const edge of [bandLo, bandHi]) {
        series.push({
          name: `${baseRun} (forecast band)`,
          type: "line",
          z: runZIndex(baseRun) - 1,
          showSymbol: false, silent: true, smooth: false,
          lineStyle: { width: 1, color: fcColor, opacity: 0.55 },
          itemStyle: { color: fcColor },
          emphasis: { focus: "none" },
          data: edge
        });
      }
    }
    if (forecast) {
      series.push({
        name: `${baseRun} (forecast)`,
        type: "line",
        z: runZIndex(baseRun),
        showSymbol: false,
        silent: true,
        smooth: false,
        lineStyle: { width: 1.5, type: "dashed", color: runColor(baseRun), opacity: 0.85 },
        itemStyle: { color: runColor(baseRun) },
        emphasis: { focus: "none" },
        data: forecast.points
      });
    }

    const dataZoom = zoomActive
      ? [
          { id: "dz_x_in", type: "inside", xAxisIndex: 0, start: xZoom.start, end: xZoom.end, filterMode: "none" },
          {
            id: "dz_x_sl", type: "slider", xAxisIndex: 0, start: xZoom.start, end: xZoom.end,
            height: 22, bottom: 4, borderColor: splitColor, handleSize: "120%",
            textStyle: { color: axisColor, fontSize: 10 }
          },
          {
            id: "dz_y_sl", type: "slider", yAxisIndex: 0, start: yZoom.start, end: yZoom.end,
            width: 20, right: 4, top: 30, bottom: 50, borderColor: splitColor, handleSize: "120%",
            showDetail: false, filterMode: "none"
          }
        ]
      : [];

    chart.setOption(
      {
        animation: false,
        grid: {
          left: 50,
          right: zoomActive ? 32 : 12,
          top: 10,
          bottom: zoomActive ? 48 : 24
        },
        tooltip: {
          trigger: "axis",
          confine: true,
          appendToBody: true,
          backgroundColor: isNarrowViewport() ? "transparent" : (dark ? "#1e293b" : "#ffffff"),
          borderColor: isNarrowViewport() ? "transparent" : (dark ? "#334155" : "#cbd5e1"),
          extraCssText: isNarrowViewport() ? "box-shadow:none;padding:0;" : "",
          textStyle: { color: dark ? "#f1f5f9" : "#0f172a", fontSize: 12, fontFamily: "monospace" },
          formatter: (params) => {
            if (!Array.isArray(params) || params.length === 0) return "";
            if (isNarrowViewport()) return ""; // content goes to the fixed touch panel
            const axisX = params[0].axisValue;
            const header = xMode === "rel"
              ? `Rel. Time: ${formatRelHm(axisX)}`
              : `Step: ${formatStep(axisX)}`;
            return buildTooltipHtml(header, buildTooltipRows(series, axisX, xMode, baseRun), state.ema > 0);
          }
        },
        dataZoom,
        xAxis: {
          type: "value",
          scale: true,
          min: relAxisScale ? relAxisScale.min : (clipXMin !== null ? clipXMin : undefined),
          max: relAxisScale ? relAxisScale.max : (clipXMax !== null ? (fcEnd !== null ? Math.max(clipXMax, fcEnd) : clipXMax) : undefined),
          interval: relAxisScale ? relAxisScale.interval : undefined,
          axisLabel: {
            color: axisColor, fontSize: 10, fontFamily: "monospace",
            formatter: xMode === "rel" ? (v) => formatRelHm(v) : undefined
          },
          axisLine: { lineStyle: { color: splitColor } },
          splitLine: { show: false }
        },
        yAxis: {
          type: "value",
          scale: true,
          min: yBounds ? yBounds.min : undefined,
          max: yBounds ? yBounds.max : undefined,
          axisLabel: {
            color: axisColor, fontSize: 10, fontFamily: "monospace",
            formatter: (v) => formatNumber(v)
          },
          splitLine: { lineStyle: { color: splitColor } }
        },
        series: [...series, ...highlightSeries]
      },
      { notMerge: true }
    );
    chart.resize(); // container height may have changed via the height toggle

    // #7: update highlight scatter on hover, clear on mouse-out
    chart.off("updateAxisPointer");
    chart.on("updateAxisPointer", (params) => {
      if (!params.axesInfo || params.axesInfo.length === 0) return;
      const axisX = params.axesInfo[0].value;
      const updates = series
        .filter(s => s.data && s.data.length > 0 && !s.name.endsWith(" (raw)") && !s.name.includes(" (forecast"))
        .map(s => {
          const best = s.data[nearestPointIndex(s.data, axisX, 0)];
          return { id: `hl_${s.name}`, data: [[best[0], best[1]]] };
        });
      chart.setOption({ series: updates });
      if (isNarrowViewport() && !chart.__tipSuppressed) {
        const header = xMode === "rel"
          ? `Rel. Time: ${formatRelHm(axisX)}`
          : `Step: ${formatStep(axisX)}`;
        showTouchTip(chartEl, header, buildTooltipRows(series, axisX, xMode, baseRun), state.ema > 0);
      }
    });
    chart.off("globalout");
    chart.on("globalout", () => {
      chart.setOption({ series: series.filter(s => !s.name.endsWith(" (raw)") && !s.name.includes(" (forecast")).map(s => ({ id: `hl_${s.name}`, data: [] })) });
      restoreTooltipOnLeave(chart);
      hideTouchTip();
    });
  }


  // ---------- Views (multi-tag overlay cards) ----------
  function getViewUi(viewId) {
    let ui = state.viewUi.get(viewId);
    if (!ui) {
      ui = { xMode: "step", heightScale: 1, legendExpanded: false, collapsed: false };
      state.viewUi.set(viewId, ui);
    }
    return ui;
  }

  // Bulk toggle (chart Y-axis click): all tags on the shared axis, or every
  // tag on its own axis (only when the view has at most 3 tags).
  function toggleViewAxisMode(viewId) {
    const view = state.views.find(v => v.id === viewId);
    if (!view) return;
    const own = new Set(view.ownAxes || []);
    const allOwn = view.tags.length > 0 && view.tags.every(t => own.has(t));
    if (allOwn) {
      view.ownAxes = [];
    } else {
      if (view.tags.length > 3) return; // at most 3 axes in total
      view.ownAxes = [...view.tags];
    }
    saveState();
    renderVisibleViewCards();
  }

  // Per-tag toggle (tag-list name click): move one tag between the shared
  // axis and its own axis. The total axis count is capped at 3.
  function toggleViewTagAxis(viewId, tag) {
    const view = state.views.find(v => v.id === viewId);
    if (!view) return;
    const own = new Set(view.ownAxes || []);
    if (own.has(tag)) {
      own.delete(tag);
    } else {
      const ownAfter = new Set(own);
      ownAfter.add(tag);
      const hasShared = view.tags.some(t => !ownAfter.has(t));
      if (ownAfter.size + (hasShared ? 1 : 0) > 3) return;
      own.add(tag);
    }
    view.ownAxes = [...own];
    saveState();
    renderVisibleViewCards();
  }

  function buildViewTooltipRows(seriesLike, axisX, xMode, baseRun) {
    const rows = [];
    for (const s of seriesLike) {
      if (!s.data || s.data.length === 0 || s.silent || s._raw) continue;
      const best = s.data[nearestPointIndex(s.data, axisX, 0)];
      rows.push({
        name: `${s._tag} / ${s._run}`, color: runColor(s._run), ema: best[1], raw: best[4],
        isBase: s._run === baseRun, _ti: s._ti,
        atText: xMode === "rel" ? `${formatStep(best[2])} steps` : formatRelHm(best[3])
      });
    }
    rows.sort((a, b) => (a._ti - b._ti) || (b.ema - a.ema));
    return rows;
  }

  function createViewCardElement(view) {
    const cardKey = makeCardKey("__views__", view.id);
    const ui = getViewUi(view.id);
    const card = document.createElement("section");
    card.className = "tag-card view-card" + (ui.collapsed ? " card-collapsed" : "");
    card.dataset.cardKey = cardKey;
    card.dataset.viewId = view.id;
    const zoomOn = state.cardZoomActive.has(cardKey);

    card.innerHTML = `
      <div class="card-header">
        <button type="button" class="icon-btn collapse-btn" aria-label="Collapse card" title="Collapse">${ui.collapsed ? "▶" : "▼"}</button>
        <div class="tag-title"></div>
        <div class="card-header-actions">
          <button type="button" class="icon-btn legend-toggle-btn${ui.legendExpanded ? " active" : ""}" aria-label="Toggle legend" title="Toggle legend">≡</button>
          <button type="button" class="icon-btn view-edit-btn" aria-label="Edit view" title="Edit view">✎</button>
          <button type="button" class="icon-btn height-btn" aria-label="Chart height" title="Chart height: 1x → 1.5x → 2x">${ui.heightScale}×</button>
        </div>
      </div>
      <div class="view-tag-list"></div>
      <div class="latest-table-wrap${ui.legendExpanded ? "" : " legend-wrap-hidden"}">
        <table class="latest-table">
          <thead>
            <tr>
              <th>Run</th>
              <th class="num">Step</th>
              <th class="num">Latest</th>
              <th class="num">Step@Base</th>
              <th class="num">Rel@Base</th>
            </tr>
          </thead>
          <tbody class="latest-tbody"></tbody>
        </table>
      </div>
      <div class="chart-toolbar">
        <div class="seg-group" role="group" aria-label="X-axis mode">
          <button type="button" class="seg-btn x-step-btn ${ui.xMode === "step" ? "active" : ""}">Step</button>
          <button type="button" class="seg-btn x-rel-btn ${ui.xMode === "rel" ? "active" : ""}">Rel. Time</button>
        </div>
        <div class="zoom-controls">
          <button type="button" class="zoom-btn zoom-toggle-btn ${zoomOn ? "active" : ""}" title="Toggle X/Y touch zoom sliders">Zoom</button>
          <button type="button" class="zoom-btn zoom-x-in-btn" title="Zoom X in (auto-fits Y)">X+</button>
          <button type="button" class="zoom-btn zoom-y-in-btn" title="Zoom Y in">Y+</button>
        </div>
      </div>
      <div class="chart-container ${zoomOn ? "zoom-active" : ""}"></div>
    `;
    card.querySelector(".tag-title").textContent = view.name;

    card.querySelector(".collapse-btn").addEventListener("click", () => {
      ui.collapsed = !ui.collapsed;
      card.classList.toggle("card-collapsed", ui.collapsed);
      card.querySelector(".collapse-btn").textContent = ui.collapsed ? "▶" : "▼";
      if (!ui.collapsed) {
        renderViewCardContent(cardKey, view.id);
        const ch = state.charts.get(cardKey);
        if (ch) ch.resize();
      }
      saveState();
    });

    card.querySelector(".legend-toggle-btn").addEventListener("click", () => {
      ui.legendExpanded = !ui.legendExpanded;
      card.querySelector(".latest-table-wrap").classList.toggle("legend-wrap-hidden", !ui.legendExpanded);
      card.querySelector(".legend-toggle-btn").classList.toggle("active", ui.legendExpanded);
      saveState();
    });

    card.querySelector(".view-edit-btn").addEventListener("click", () => openViewSheet("edit", view.id));

    card.querySelector(".height-btn").addEventListener("click", () => {
      const next = HEIGHT_SCALES[(HEIGHT_SCALES.indexOf(ui.heightScale) + 1) % HEIGHT_SCALES.length];
      ui.heightScale = next;
      card.querySelector(".height-btn").textContent = `${next}×`;
      renderViewCardContent(cardKey, view.id);
      saveState();
    });

    card.querySelector(".latest-tbody").addEventListener("click", (e) => {
      const tr = e.target.closest("tr");
      if (!tr || !tr.dataset.run || !tr.dataset.tag) return;
      let set = state.viewHidden.get(view.id);
      if (!set) { set = new Set(); state.viewHidden.set(view.id, set); }
      const key = tr.dataset.tag + "\0" + tr.dataset.run;
      if (set.has(key)) set.delete(key);
      else set.add(key);
      renderViewCardContent(cardKey, view.id);
      saveState();
    });

    card.querySelector(".x-step-btn").addEventListener("click", () => {
      ui.xMode = "step";
      state.cardXZoom.delete(cardKey);
      state.cardYZoom.delete(cardKey);
      card.querySelector(".x-step-btn").classList.add("active");
      card.querySelector(".x-rel-btn").classList.remove("active");
      renderViewCardContent(cardKey, view.id);
      saveState();
    });

    card.querySelector(".x-rel-btn").addEventListener("click", () => {
      ui.xMode = "rel";
      state.cardXZoom.delete(cardKey);
      state.cardYZoom.delete(cardKey);
      card.querySelector(".x-rel-btn").classList.add("active");
      card.querySelector(".x-step-btn").classList.remove("active");
      renderViewCardContent(cardKey, view.id);
      saveState();
    });

    card.querySelector(".zoom-toggle-btn").addEventListener("click", () => {
      if (state.cardZoomActive.has(cardKey)) {
        state.cardZoomActive.delete(cardKey);
      } else {
        state.cardZoomActive.add(cardKey);
        const bz = view.tags.length > 0 ? computeBaseRangeZoom(view.tags[0]) : null;
        if (bz) state.cardXZoom.set(cardKey, bz);
        else if (!state.cardXZoom.has(cardKey)) state.cardXZoom.set(cardKey, { start: 0, end: 100 });
        if (!state.cardYZoom.has(cardKey)) state.cardYZoom.set(cardKey, { start: 0, end: 100 });
      }
      syncCardZoomUI(card, cardKey);
      renderViewCardContent(cardKey, view.id);
    });

    card.querySelector(".zoom-x-in-btn").addEventListener("click", () => {
      state.cardZoomActive.add(cardKey);
      const w = state.cardXZoom.get(cardKey) || computeBaseRangeZoom(view.tags[0]) || { start: 0, end: 100 };
      const nextSpan = Math.max(4, (w.end - w.start) * 0.6);
      state.cardXZoom.set(cardKey, { start: Math.max(0, w.end - nextSpan), end: w.end });
      state.cardYZoom.set(cardKey, { start: 0, end: 100 });
      syncCardZoomUI(card, cardKey);
      renderViewCardContent(cardKey, view.id);
    });

    card.querySelector(".zoom-y-in-btn").addEventListener("click", () => {
      state.cardZoomActive.add(cardKey);
      if (!state.cardXZoom.has(cardKey)) state.cardXZoom.set(cardKey, { start: 0, end: 100 });
      const wy = state.cardYZoom.get(cardKey) || { start: 0, end: 100 };
      const mid = (wy.start + wy.end) / 2;
      const half = Math.max(3, ((wy.end - wy.start) * 0.6) / 2);
      state.cardYZoom.set(cardKey, {
        start: Math.max(0, mid - half),
        end: Math.min(100, mid + half)
      });
      syncCardZoomUI(card, cardKey);
      renderViewCardContent(cardKey, view.id);
    });

    return card;
  }

  function renderViewCardContent(cardKey, viewId) {
    const view = state.views.find(v => v.id === viewId);
    if (!view) return;
    const card = dom.cardList.querySelector(`.tag-card[data-card-key="${CSS.escape(cardKey)}"]`);
    if (!card) return;
    const ui = getViewUi(viewId);
    if (ui.collapsed) return;
    const hidden = state.viewHidden.get(viewId) || new Set();
    const baseRun = state.baseRun;
    const dark = isDarkMode();
    const axisColor = dark ? "#94a3b8" : "#64748b";
    const splitColor = dark ? "rgba(148,163,184,0.16)" : "rgba(100,116,139,0.16)";
    const xMode = ui.xMode || "step";
    const zoomActive = state.cardZoomActive.has(cardKey);
    const xZoom = state.cardXZoom.get(cardKey) || { start: 0, end: 100 };
    const yZoom = state.cardYZoom.get(cardKey) || { start: 0, end: 100 };

    // Base Range clip uses the first tag as the basis
    let clipXMin = null, clipXMax = null;
    const firstTag = view.tags[0];
    if (state.baseRangeOnly && !zoomActive && firstTag && baseRun) {
      const basePts = state.seriesCache.get(seriesKey(baseRun, firstTag)) || [];
      if (basePts.length > 0) {
        const xIdx = xMode === "rel" ? 3 : 0;
        let refMax = basePts[basePts.length - 1][xIdx];
        for (const r of getDisplayedRunsForTag(firstTag)) {
          if (hidden.has(firstTag + "\0" + r)) continue;
          const rp = state.seriesCache.get(seriesKey(r, firstTag)) || [];
          if (rp.length > 0) refMax = Math.max(refMax, rp[rp.length - 1][xIdx]);
        }
        const b = computeBaseRangeBounds(basePts[0][xIdx], basePts[basePts.length - 1][xIdx], refMax);
        clipXMin = b.min;
        clipXMax = b.max;
      }
    }

    const series = [];
    const perTag = [];
    let globalXMin = Infinity, globalXMax = -Infinity;

    view.tags.forEach((tag, ti) => {
      const runs = getDisplayedRunsForTag(tag);
      const basePts = baseRun ? (state.seriesCache.get(seriesKey(baseRun, tag)) || []) : [];
      const baseSmoothed = basePts.length > 0 ? applyEMA(basePts, state.ema) : [];
      const baseHidden = baseRun ? hidden.has(tag + "\0" + baseRun) : false;
      const entry = {
        tag, ti, seriesList: [],
        baseLatestY: (!baseHidden && baseSmoothed.length > 0) ? baseSmoothed[baseSmoothed.length - 1] : null,
        baseLastStep: basePts.length > 0 ? basePts[basePts.length - 1][0] : null,
        baseLastRel: basePts.length > 0 ? basePts[basePts.length - 1][3] : null
      };
      for (const run of runs) {
        const isVisible = !hidden.has(tag + "\0" + run);
        const pts = state.seriesCache.get(seriesKey(run, tag)) || [];
        const smoothed = applyEMA(pts, state.ema);
        const data = [];
        for (let i = 0; i < pts.length; i++) {
          const p = pts[i];
          const xVal = xMode === "rel" ? p[3] : p[0];
          if (clipXMin !== null && xVal < clipXMin) continue;
          if (clipXMax !== null && xVal > clipXMax) continue;
          data.push([xVal, smoothed[i], p[0], p[3], p[1]]);
          if (isVisible) {
            if (xVal < globalXMin) globalXMin = xVal;
            if (xVal > globalXMax) globalXMax = xVal;
          }
        }
        entry.seriesList.push({ visible: isVisible, run, data });
        if (!isVisible) continue;
        // Strict per-(tag, run) z order: the run class stays primary (base >
        // global > other, with the raw/highlight offsets inside the band),
        // and earlier tags win ties across tags.
        const zVal = runZIndex(run) * 1000 - ti * 4;
        const lineWidth = run === baseRun ? 1.5 : (state.globalRuns.includes(run) ? 1.3 : 1.1);
        const dashed = view.dashedTags.includes(tag);
        series.push({
          name: `${tag} :: ${run}`,
          _tag: tag, _run: run, _ti: ti,
          type: "line",
          yAxisIndex: 0, // corrected below once the axis groups are known
          z: zVal,
          showSymbol: data.length === 1,
          symbolSize: 5,
          smooth: false,
          lineStyle: { width: lineWidth, color: runColor(run), type: dashed ? "dashed" : "solid" },
          itemStyle: { color: runColor(run) },
          emphasis: { focus: "none" },
          data
        });
        if (state.ema > 0) {
          series.push({
            name: `${tag} :: ${run} (raw)`,
            _tag: tag, _run: run, _ti: ti, _raw: true,
            type: "line",
            yAxisIndex: 0, // corrected below once the axis groups are known
            z: Math.max(0, zVal - 2),
            showSymbol: false,
            silent: true,
            smooth: false,
            lineStyle: { width: 1, opacity: 0.3, color: runColor(run), type: dashed ? "dashed" : "solid" },
            itemStyle: { color: runColor(run) },
            emphasis: { focus: "none" },
            data: data.map(d => [d[0], d[4]])
          });
        }
      }
      perTag.push(entry);
    });

    const effXMin = clipXMin !== null ? clipXMin : (Number.isFinite(globalXMin) ? globalXMin : null);
    const effXMax = clipXMax !== null ? clipXMax : (Number.isFinite(globalXMax) ? globalXMax : null);
    let winXMin = effXMin, winXMax = effXMax;
    if (zoomActive && effXMin !== null && effXMax !== null && effXMax > effXMin) {
      const spanX = effXMax - effXMin;
      winXMin = effXMin + spanX * (xZoom.start / 100);
      winXMax = effXMin + spanX * (xZoom.end / 100);
    }

    // Axis assignment: each tag uses the shared axis or its own axis.
    const ownSet = new Set(view.ownAxes || []);
    const axisGroups = [];
    const axisIndexByTag = new Map();
    const sharedEntries = perTag.filter(e => !ownSet.has(e.tag));
    if (sharedEntries.length > 0) {
      axisGroups.push({
        key: "shared",
        seriesList: sharedEntries.flatMap(e => e.seriesList),
        baseLatestY: sharedEntries[0].baseLatestY,
        baseLastStep: sharedEntries[0].baseLastStep,
        baseLastRel: sharedEntries[0].baseLastRel
      });
      for (const e of sharedEntries) axisIndexByTag.set(e.tag, axisGroups.length - 1);
    }
    for (const e of perTag) {
      if (!ownSet.has(e.tag)) continue;
      axisIndexByTag.set(e.tag, axisGroups.length);
      axisGroups.push({
        key: e.tag,
        seriesList: e.seriesList,
        baseLatestY: e.baseLatestY,
        baseLastStep: e.baseLastStep,
        baseLastRel: e.baseLastRel
      });
    }
    for (const s of series) s.yAxisIndex = axisIndexByTag.get(s._tag) || 0;
    const axisBounds = axisGroups.map(g => {
      const pYs = buildProtectedYs(state.outlierMode, g.seriesList, g.baseLatestY, winXMin, winXMax);
      return computeYBoundsForXWindow(g.seriesList, winXMin, winXMax, state.outlierMode, pYs);
    });
    const boundsByTag = new Map();
    for (const e of perTag) boundsByTag.set(e.tag, axisBounds[axisIndexByTag.get(e.tag)] || null);

    state.cardDataCache.set(cardKey, { xMin: effXMin, xMax: effXMax, viewAxes: axisGroups });

    // Tag list (above the legend): name toggles the axis mode, the line
    // sample toggles solid/dashed for that tag; scale text shows the
    // effective Y range (the unified range, or the tag's own axis range).
    const tagListEl = card.querySelector(".view-tag-list");
    if (tagListEl) {
      tagListEl.innerHTML = perTag.map((e, ti) => {
        const b = boundsByTag.get(e.tag);
        const scaleText = b ? `${formatNumber(b.min)} – ${formatNumber(b.max)}` : "—";
        const dashed = view.dashedTags.includes(e.tag);
        const modeText = axisGroups.length > 1
          ? `<span class="view-axis-mode mono">${ownSet.has(e.tag) ? "own axis" : "shared axis"}</span>`
          : "";
        return `
        <div class="view-tag-row">
          <button type="button" class="view-tag-name" data-tag="${escapeHtml(e.tag)}" title="Toggle this tag between the shared axis and its own axis">${escapeHtml(e.tag)}</button>
          <span class="view-tag-scale mono">${scaleText}</span>
          <button type="button" class="view-line-toggle" data-tag="${escapeHtml(e.tag)}" title="Toggle solid / dashed for this tag">
            <span class="view-line-sample ${dashed ? "dashed" : ""}"></span>
          </button>
          ${modeText}
        </div>`;
      }).join("");
      tagListEl.querySelectorAll(".view-tag-name").forEach(btn => {
        btn.addEventListener("click", () => toggleViewTagAxis(viewId, btn.dataset.tag));
      });
      tagListEl.querySelectorAll(".view-line-toggle").forEach(btn => {
        btn.addEventListener("click", () => {
          const t = btn.dataset.tag;
          const idx = view.dashedTags.indexOf(t);
          if (idx >= 0) view.dashedTags.splice(idx, 1);
          else view.dashedTags.push(t);
          saveState();
          renderViewCardContent(cardKey, viewId);
        });
      });
    }

    // Legend: run rows grouped by tag
    const tbody = card.querySelector(".latest-tbody");
    if (tbody) {
      const rowsHtml = [];
      for (const e of perTag) {
        rowsHtml.push(`<tr class="legend-group-row"><td colspan="5">${escapeHtml(e.tag)}</td></tr>`);
        for (const run of getDisplayedRunsForTag(e.tag)) {
          const pts = state.seriesCache.get(seriesKey(run, e.tag));
          const color = runColor(run);
          const isBase = run === baseRun;
          const isGlobal = !isBase && state.globalRuns.includes(run);
          let stepStr = "—", valStr = "—", stepAtBaseStr = "—", relAtBaseStr = "—";
          if (pts && pts.length > 0) {
            const last = pts[pts.length - 1];
            stepStr = formatStep(last[0]);
            valStr = `${formatLatestValue(last[1])} @ ${formatElapsedHm(last[3])}`;
            if (e.baseLastStep !== null) {
              const v = nearestPointValue(pts, e.baseLastStep, 0);
              stepAtBaseStr = v !== null ? formatNumber(v) : "—";
            }
            if (e.baseLastRel !== null && Number.isFinite(e.baseLastRel)) {
              const v = nearestPointValue(pts, e.baseLastRel, 3);
              relAtBaseStr = v !== null ? formatNumber(v) : "—";
            }
          } else if (!state.seriesCache.has(seriesKey(run, e.tag))) {
            valStr = "...";
          }
          const safeRun = escapeHtml(run);
          const badge = isBase
            ? '<span class="pill">Base</span>'
            : (isGlobal ? '<span class="pill pill-global">Global</span>' : "");
          rowsHtml.push(`
        <tr class="${hidden.has(e.tag + "\0" + run) ? "run-hidden" : ""}" data-run="${safeRun}" data-tag="${escapeHtml(e.tag)}">
          <td>
            <div class="run-cell">
              <span class="color-dot" style="background:${color}"></span>
              <span class="run-cell-name" title="${safeRun}">${safeRun}</span>
              ${badge}
            </div>
          </td>
          <td class="num mono">${stepStr}</td>
          <td class="num mono">${valStr}</td>
          <td class="num mono">${stepAtBaseStr}</td>
          <td class="num mono">${relAtBaseStr}</td>
        </tr>`);
        }
      }
      tbody.innerHTML = rowsHtml.join("");
    }

    const chartEl = card.querySelector(".chart-container");
    chartEl.style.height = zoomActive
      ? `calc(clamp(220px, 32vh, 270px) * ${ui.heightScale})`
      : `calc(clamp(170px, 25vh, 210px) * ${ui.heightScale})`;
    if (!window.echarts) {
      chartEl.innerHTML = `<div style="padding:16px;font-size:12px;color:var(--text-muted)">Failed to load ECharts from CDN.</div>`;
      return;
    }

    let chart = state.charts.get(cardKey);
    if (!chart) {
      chart = echarts.init(chartEl, null, { renderer: "canvas" });
      state.charts.set(cardKey, chart);
      chart.on("click", (params) => {
        if (params.componentType === "yAxis") toggleViewAxisMode(viewId);
      });
      installTooltipClickToggle(chart);
      chart.on("datazoom", () => {
        if (!state.cardZoomActive.has(cardKey)) return;
        const opt = chart.getOption();
        if (!opt || !opt.dataZoom) return;
        const dzX = opt.dataZoom.find(d => d.xAxisIndex === 0 || (Array.isArray(d.xAxisIndex) && d.xAxisIndex[0] === 0));
        const dzY = opt.dataZoom.find(d => d.yAxisIndex === 0 || (Array.isArray(d.yAxisIndex) && d.yAxisIndex[0] === 0));
        const prevX = state.cardXZoom.get(cardKey) || { start: 0, end: 100 };
        const nextX = dzX ? { start: dzX.start ?? 0, end: dzX.end ?? 100 } : prevX;
        const xChanged = Math.abs(nextX.start - prevX.start) > 0.05 || Math.abs(nextX.end - prevX.end) > 0.05;
        state.cardXZoom.set(cardKey, nextX);
        if (xChanged) {
          state.cardYZoom.set(cardKey, { start: 0, end: 100 });
          const cached = state.cardDataCache.get(cardKey);
          if (cached && Number.isFinite(cached.xMin) && Number.isFinite(cached.xMax) && cached.viewAxes) {
            const spanX = cached.xMax - cached.xMin;
            const wXMin = cached.xMin + spanX * (nextX.start / 100);
            const wXMax = cached.xMin + spanX * (nextX.end / 100);
            const yAxes = cached.viewAxes.map(g => {
              const pYs = buildProtectedYs(state.outlierMode, g.seriesList, g.baseLatestY, wXMin, wXMax);
              const b = computeYBoundsForXWindow(g.seriesList, wXMin, wXMax, state.outlierMode, pYs);
              return b ? { min: b.min, max: b.max } : {};
            });
            chart.setOption({
              yAxis: yAxes,
              dataZoom: [
                { id: "dz_x_in", start: nextX.start, end: nextX.end },
                { id: "dz_x_sl", start: nextX.start, end: nextX.end },
                { id: "dz_y_sl", start: 0, end: 100 }
              ]
            });
          }
        } else if (dzY) {
          state.cardYZoom.set(cardKey, { start: dzY.start ?? 0, end: dzY.end ?? 100 });
        }
      });
    }

    let relAxisScale = null;
    if (xMode === "rel") {
      const axMin = clipXMin !== null ? clipXMin : effXMin;
      const axMax = clipXMax !== null ? clipXMax : effXMax;
      if (Number.isFinite(axMin) && Number.isFinite(axMax) && axMax > axMin) {
        relAxisScale = alignedAxisScale(axMin, axMax, (axMax - axMin) < 3600 ? 60 : 600);
      }
    }

    const highlightSeries = series.filter(s => !s._raw).map(s => ({
      id: `hl_${s.name}`,
      type: "scatter",
      yAxisIndex: s.yAxisIndex,
      z: s.z + 1,
      silent: true,
      symbolSize: 9,
      itemStyle: { color: runColor(s._run), borderColor: dark ? "#1e293b" : "#fff", borderWidth: 2 },
      data: []
    }));

    const dataZoom = zoomActive
      ? [
          { id: "dz_x_in", type: "inside", xAxisIndex: 0, start: xZoom.start, end: xZoom.end, filterMode: "none" },
          {
            id: "dz_x_sl", type: "slider", xAxisIndex: 0, start: xZoom.start, end: xZoom.end,
            height: 22, bottom: 4, borderColor: splitColor, handleSize: "120%",
            textStyle: { color: axisColor, fontSize: 10 }
          },
          {
            id: "dz_y_sl", type: "slider", yAxisIndex: axisGroups.map((_, i) => i), start: yZoom.start, end: yZoom.end,
            width: 20, right: 4, top: 30, bottom: 50, borderColor: splitColor, handleSize: "120%",
            showDetail: false, filterMode: "none"
          }
        ]
      : [];

    const yAxisBase = {
      type: "value",
      scale: true,
      triggerEvent: true,
      axisLabel: {
        color: axisColor, fontSize: 10, fontFamily: "monospace",
        formatter: (v) => formatNumber(v)
      },
      splitLine: { lineStyle: { color: splitColor } }
    };
    const yAxes = axisGroups.map((g, i) => {
      const b = axisBounds[i];
      const ax = {
        ...yAxisBase,
        min: b ? b.min : undefined,
        max: b ? b.max : undefined,
        splitLine: { show: i === 0, lineStyle: { color: splitColor } }
      };
      if (axisGroups.length > 1) {
        ax.name = g.key === "shared" ? "shared" : g.key;
        ax.nameTextStyle = { color: axisColor, fontSize: 10, fontFamily: "monospace" };
      }
      if (i === 1) ax.position = "right";
      if (i === 2) { ax.position = "right"; ax.offset = 52; }
      return ax;
    });

    chart.setOption(
      {
        animation: false,
        grid: {
          left: axisGroups.length >= 2 ? 58 : 50,
          right: (axisGroups.length >= 3 ? 108 : (axisGroups.length === 2 ? 58 : (zoomActive ? 32 : 12))) + (zoomActive && axisGroups.length >= 2 ? 28 : 0),
          top: axisGroups.length > 1 ? 22 : 10,
          bottom: zoomActive ? 48 : 24
        },
        tooltip: {
          trigger: "axis",
          confine: true,
          appendToBody: true,
          backgroundColor: isNarrowViewport() ? "transparent" : (dark ? "#1e293b" : "#ffffff"),
          borderColor: isNarrowViewport() ? "transparent" : (dark ? "#334155" : "#cbd5e1"),
          extraCssText: isNarrowViewport() ? "box-shadow:none;padding:0;" : "",
          textStyle: { color: dark ? "#f1f5f9" : "#0f172a", fontSize: 12, fontFamily: "monospace" },
          formatter: (params) => {
            if (!Array.isArray(params) || params.length === 0) return "";
            if (isNarrowViewport()) return "";
            const axisX = params[0].axisValue;
            const header = xMode === "rel"
              ? `Rel. Time: ${formatRelHm(axisX)}`
              : `Step: ${formatStep(axisX)}`;
            return buildTooltipHtml(header, buildViewTooltipRows(series, axisX, xMode, baseRun), state.ema > 0);
          }
        },
        dataZoom,
        xAxis: {
          type: "value",
          scale: true,
          min: relAxisScale ? relAxisScale.min : (clipXMin !== null ? clipXMin : undefined),
          max: relAxisScale ? relAxisScale.max : (clipXMax !== null ? clipXMax : undefined),
          interval: relAxisScale ? relAxisScale.interval : undefined,
          axisLabel: {
            color: axisColor, fontSize: 10, fontFamily: "monospace",
            formatter: xMode === "rel" ? (v) => formatRelHm(v) : undefined
          },
          axisLine: { lineStyle: { color: splitColor } },
          splitLine: { show: false }
        },
        yAxis: yAxes,
        series: [...series, ...highlightSeries]
      },
      { notMerge: true }
    );
    chart.resize();

    chart.off("updateAxisPointer");
    chart.on("updateAxisPointer", (params) => {
      if (!params.axesInfo || params.axesInfo.length === 0) return;
      const axisX = params.axesInfo[0].value;
      const updates = series
        .filter(s => s.data && s.data.length > 0 && !s._raw)
        .map(s => {
          const best = s.data[nearestPointIndex(s.data, axisX, 0)];
          return { id: `hl_${s.name}`, data: [[best[0], best[1]]] };
        });
      chart.setOption({ series: updates });
      if (isNarrowViewport() && !chart.__tipSuppressed) {
        const header = xMode === "rel"
          ? `Rel. Time: ${formatRelHm(axisX)}`
          : `Step: ${formatStep(axisX)}`;
        showTouchTip(chartEl, header, buildViewTooltipRows(series, axisX, xMode, baseRun), state.ema > 0);
      }
    });
    chart.off("globalout");
    chart.on("globalout", () => {
      chart.setOption({ series: series.filter(s => !s._raw).map(s => ({ id: `hl_${s.name}`, data: [] })) });
      restoreTooltipOnLeave(chart);
      hideTouchTip();
    });
  }

  // ---------- View create / edit sheet + name dialog ----------
  function openViewSheet(mode, viewId = null) {
    state.viewSheetMode = mode;
    state.viewSheetTargetId = viewId;
    dom.viewSheetSearch.value = "";
    if (mode === "edit") {
      const view = state.views.find(v => v.id === viewId);
      if (!view) return;
      dom.viewSheetTitle.textContent = "Edit View";
      dom.viewSheetName.value = view.name;
      dom.viewSheetName.style.display = "";
      state.viewSheetDraftTags = new Set(view.tags);
      dom.viewSheetDelete.style.display = "";
      dom.viewSheetConfirm.textContent = "Save";
    } else {
      dom.viewSheetTitle.textContent = "Create View: select tags";
      dom.viewSheetName.value = "";
      dom.viewSheetName.style.display = "none";
      state.viewSheetDraftTags = new Set();
      dom.viewSheetDelete.style.display = "none";
      dom.viewSheetConfirm.textContent = "Next";
    }
    renderViewSheetList();
    dom.viewSheetBackdrop.classList.add("open");
  }

  function closeViewSheet() {
    dom.viewSheetBackdrop.classList.remove("open");
  }

  function renderViewSheetList() {
    const q = dom.viewSheetSearch.value.trim().toLowerCase();
    const frag = document.createDocumentFragment();
    for (const t of state.tags) {
      if (q && !t.tag.toLowerCase().includes(q)) continue;
      const label = document.createElement("label");
      label.className = "run-option";
      const input = document.createElement("input");
      input.type = "checkbox";
      input.checked = state.viewSheetDraftTags.has(t.tag);
      input.addEventListener("change", () => {
        if (input.checked) state.viewSheetDraftTags.add(t.tag);
        else state.viewSheetDraftTags.delete(t.tag);
        dom.viewSheetConfirm.disabled = state.viewSheetDraftTags.size === 0;
      });
      const info = document.createElement("div");
      info.className = "run-option-info";
      info.innerHTML = `
        <div class="run-option-top">
          <span class="run-option-name">${escapeHtml(t.tag)}</span>
        </div>
        <div class="run-option-meta mono">
          <span>Runs: ${t.runs.length}</span>
        </div>`;
      label.appendChild(input);
      label.appendChild(info);
      frag.appendChild(label);
    }
    dom.viewSheetList.innerHTML = "";
    dom.viewSheetList.appendChild(frag);
    dom.viewSheetConfirm.disabled = state.viewSheetDraftTags.size === 0;
  }

  function applyViewSheet() {
    const tags = state.tags.map(t => t.tag).filter(t => state.viewSheetDraftTags.has(t));
    if (tags.length === 0) return;
    if (state.viewSheetMode === "edit") {
      const view = state.views.find(v => v.id === state.viewSheetTargetId);
      if (!view) { closeViewSheet(); return; }
      view.tags = tags;
      const name = dom.viewSheetName.value.trim();
      if (name) view.name = name;
      view.ownAxes = (view.ownAxes || []).filter(t => tags.includes(t));
      // Adding a shared-axis tag can push the total axis count past 3;
      // demote own axes (latest first) until it fits.
      while (view.ownAxes.length > 0) {
        const hasShared = tags.some(t => !view.ownAxes.includes(t));
        if (view.ownAxes.length + (hasShared ? 1 : 0) <= 3) break;
        view.ownAxes.pop();
      }
      view.dashedTags = view.dashedTags.filter(t => tags.includes(t));
      saveState();
      closeViewSheet();
      renderCardList();
    } else {
      state.viewNameDraftTags = tags;
      closeViewSheet();
      dom.viewNameInput.value = tags.join(" + ");
      dom.viewNameBackdrop.classList.add("open");
      dom.viewNameInput.focus();
      dom.viewNameInput.select();
    }
  }

  function confirmViewName() {
    const tags = state.viewNameDraftTags;
    dom.viewNameBackdrop.classList.remove("open");
    if (!tags || tags.length === 0) return;
    const name = dom.viewNameInput.value.trim() || tags.join(" + ");
    const id = `v${Date.now().toString(36)}${Math.floor(Math.random() * 1e4).toString(36)}`;
    state.views.push({ id, name, tags, ownAxes: [], dashedTags: [] });
    state.viewNameDraftTags = null;
    state.expandedGroups.add("__views__");
    saveState();
    renderCardList();
  }

  function deleteViewFromSheet() {
    const id = state.viewSheetTargetId;
    state.views = state.views.filter(v => v.id !== id);
    state.viewHidden.delete(id);
    state.viewUi.delete(id);
    saveState();
    closeViewSheet();
    renderCardList();
  }

  // Shared Run Selection Bottom Sheet (Base = single radio, Global / Compare = multi checkbox)
  function openRunSheet(mode, targetTag = null) {
    state.sheetMode = mode;
    state.sheetTargetTag = targetTag;
    dom.runSheetSearch.value = "";

    if (mode === "base") {
      dom.runSheetTitle.textContent = "Select Base Run (Single)";
      dom.runSheetHint.textContent = "Always displayed on top; used for diffs, outlier protection, and Base Range";
      state.sheetDraftBase = state.baseRun;
      dom.newRunBanner.classList.remove("visible");
    } else if (mode === "global") {
      dom.runSheetTitle.textContent = "Select Global Runs (Multi)";
      dom.runSheetHint.textContent = "Displayed across all tags alongside the Base Run";
      state.sheetDraftSet = new Set(state.globalRuns);
    } else {
      dom.runSheetTitle.textContent = `Compare Runs: ${targetTag}`;
      dom.runSheetHint.textContent = "Added only to this tag";
      state.sheetDraftSet = new Set(state.A[targetTag] || []);
    }
    dom.runSheetReroll.style.display = mode === "global" ? "" : "none";

    renderRunSheetList();
    dom.runSheetBackdrop.classList.add("open");
  }

  function closeRunSheet() {
    dom.runSheetBackdrop.classList.remove("open");
    state.sheetMode = null;
    state.sheetTargetTag = null;
  }

  function renderRunSheetList() {
    const q = dom.runSheetSearch.value.trim().toLowerCase();
    const isBaseMode = state.sheetMode === "base";
    const filtered = state.runs.filter(r => !q || r.run.toLowerCase().includes(q));

    dom.runSheetCount.textContent = isBaseMode
      ? (state.sheetDraftBase ? "1 selected" : "0 selected")
      : `${state.sheetDraftSet.size} selected`;
    dom.runSheetConfirm.disabled = isBaseMode && !state.sheetDraftBase;

    if (filtered.length === 0) {
      dom.runSheetList.innerHTML = `<div class="empty-state" style="border:none;">No matching runs.</div>`;
      return;
    }

    const frag = document.createDocumentFragment();
    for (const r of filtered) {
      const label = document.createElement("label");
      label.className = "run-option";

      const input = document.createElement("input");
      if (isBaseMode) {
        input.type = "radio";
        input.name = "baseRunRadio";
        input.checked = state.sheetDraftBase === r.run;
        input.addEventListener("change", () => {
          state.sheetDraftBase = r.run;
          renderRunSheetList();
        });
      } else {
        input.type = "checkbox";
        input.checked = state.sheetDraftSet.has(r.run);
        input.addEventListener("change", () => {
          if (input.checked) state.sheetDraftSet.add(r.run);
          else state.sheetDraftSet.delete(r.run);
          renderRunSheetList();
        });
      }

      const isCurrentBase = !isBaseMode && r.run === state.baseRun;
      const isCurrentGlobal = state.sheetMode === "compare" && state.globalRuns.includes(r.run);
      const badge = isCurrentBase
        ? '<span class="pill">Base</span>'
        : (isCurrentGlobal ? '<span class="pill pill-global">Global</span>' : "");

      const info = document.createElement("div");
      info.className = "run-option-info";
      info.innerHTML = `
        <div class="run-option-top">
          <span class="color-dot" style="background:${runColor(r.run)}"></span>
          <span class="run-option-name">${escapeHtml(r.run)}</span>
          ${badge}
        </div>
        <div class="run-option-meta mono">
          <span>Updated: ${formatTime(r.last_wall_time)}</span>
          <span>Step: ${formatStep(r.max_step)}</span>
          <span>Tags: ${r.tags.length}</span>
        </div>
      `;

      label.appendChild(input);
      label.appendChild(info);
      frag.appendChild(label);
    }

    dom.runSheetList.innerHTML = "";
    dom.runSheetList.appendChild(frag);
  }

  function applyRunSheet() {
    if (state.sheetMode === "base") {
      if (!state.sheetDraftBase) return;
      state.baseRun = state.sheetDraftBase;
      saveState();
      updateGlobalBar();
      closeRunSheet();
      renderCardList(); // #3: re-filter tags by new base
    } else if (state.sheetMode === "global") {
      state.globalRuns = state.runs.map(r => r.run).filter(name => state.sheetDraftSet.has(name));
      saveState();
      updateGlobalBar();
      closeRunSheet();
      renderCardList(); // #3: re-filter tags by new global set
    } else if (state.sheetMode === "compare" && state.sheetTargetTag) {
      const tag = state.sheetTargetTag;
      const nextA = state.runs.map(r => r.run).filter(name => state.sheetDraftSet.has(name));
      if (nextA.length > 0) state.A[tag] = nextA;
      else delete state.A[tag];
      saveState();
      closeRunSheet();
      scheduleVisibleBatchFetch();
    }
  }

  // Global Reset Confirmation Sheet
  function openResetSheet() {
    const latest = state.runs.length > 0 ? state.runs[0].run : "none";
    dom.resetConfirmBody.innerHTML = `
      Reset Base Run to the latest run (<strong class="mono">${escapeHtml(latest)}</strong>), clear Global Runs, and clear all per-tag comparisons?
    `;
    dom.resetSheetBackdrop.classList.add("open");
  }

  function closeResetSheet() {
    dom.resetSheetBackdrop.classList.remove("open");
  }

  function executeGlobalReset() {
    state.baseRun = state.runs.length > 0 ? state.runs[0].run : null;
    state.globalRuns = [];
    state.A = {};
    state.legendHidden.clear();
    dom.newRunBanner.classList.remove("visible");
    saveState();
    updateGlobalBar();
    closeResetSheet();
    renderCardList(); // #3: re-filter tags by reset base
  }

  // Fullscreen Detail Modal (with X + Y zoom sliders & X-zoom auto Y-rescale)
  function openDetailModal(tag) {
    state.detailTag = tag;
    state.detailXZoom = { start: 0, end: 100 };
    state.detailYZoom = { start: 0, end: 100 };
    dom.detailTitle.textContent = tag;
    dom.detailXAxis.value = state.cardXMode.get(tag) || "step";
    dom.detailYScale.value = "auto";
    dom.detailYMin.style.display = "none";
    dom.detailYMax.style.display = "none";
    dom.detailYMin.value = "";
    dom.detailYMax.value = "";
    dom.detailStepMin.value = "";
    dom.detailStepMax.value = "";
    dom.detailShowRaw.checked = true;
    state.detailHiddenRuns = new Set();
    dom.detailModal.classList.add("open");

    if (window.echarts) {
      if (state.detailChart) state.detailChart.dispose();
      state.detailChart = echarts.init(dom.detailChart, null, { renderer: "canvas" });
      installTooltipClickToggle(state.detailChart);
      state.detailChart.on("datazoom", () => {
        if (!state.detailChart) return;
        const opt = state.detailChart.getOption();
        if (!opt || !opt.dataZoom) return;
        const dzX = opt.dataZoom.find(d => d.xAxisIndex === 0 || (Array.isArray(d.xAxisIndex) && d.xAxisIndex[0] === 0));
        const dzY = opt.dataZoom.find(d => d.yAxisIndex === 0 || (Array.isArray(d.yAxisIndex) && d.yAxisIndex[0] === 0));
        const nextX = dzX ? { start: dzX.start ?? 0, end: dzX.end ?? 100 } : state.detailXZoom;
        const xChanged =
          Math.abs(nextX.start - state.detailXZoom.start) > 0.05 ||
          Math.abs(nextX.end - state.detailXZoom.end) > 0.05;
        state.detailXZoom = nextX;

        if (xChanged && dom.detailYScale.value === "auto" && state.detailDataCache) {
          state.detailYZoom = { start: 0, end: 100 };
          const c = state.detailDataCache;
          if (Number.isFinite(c.xMin) && Number.isFinite(c.xMax)) {
            const spanX = c.xMax - c.xMin;
            const winXMin = c.xMin + spanX * (nextX.start / 100);
            const winXMax = c.xMin + spanX * (nextX.end / 100);
            const pYs = buildProtectedYs(state.outlierMode, c.seriesList, c.baseLatestY, winXMin, winXMax);
            const yBounds = computeYBoundsForXWindow(c.seriesList, winXMin, winXMax, state.outlierMode, pYs);
            if (yBounds) {
              state.detailChart.setOption({
                yAxis: { min: yBounds.min, max: yBounds.max },
                dataZoom: [
                  { id: "det_x_in", start: nextX.start, end: nextX.end },
                  { id: "det_x_sl", start: nextX.start, end: nextX.end },
                  { id: "det_y_sl", start: 0, end: 100 }
                ]
              });
            }
          }
        } else if (dzY) {
          state.detailYZoom = { start: dzY.start ?? 0, end: dzY.end ?? 100 };
        }
      });
    }
    scheduleVisibleBatchFetch();
  }

  function closeDetailModal() {
    hideTouchTip();
    dom.detailModal.classList.remove("open");
    state.detailTag = null;
    state.detailDataCache = null;
    if (state.detailChart) {
      state.detailChart.dispose();
      state.detailChart = null;
    }
  }

  function renderDetailChart() {
    if (!state.detailTag || !state.detailChart) return;
    const tag = state.detailTag;
    const runs = getDisplayedRunsForTag(tag);
    const baseRun = state.baseRun;
    const xMode = dom.detailXAxis.value;
    const yMode = dom.detailYScale.value;
    const yMin = dom.detailYMin.value !== "" ? parseFloat(dom.detailYMin.value) : null;
    const yMax = dom.detailYMax.value !== "" ? parseFloat(dom.detailYMax.value) : null;
    const stepMin = dom.detailStepMin.value !== "" ? parseFloat(dom.detailStepMin.value) : null;
    const stepMax = dom.detailStepMax.value !== "" ? parseFloat(dom.detailStepMax.value) : null;
    const showRaw = dom.detailShowRaw.checked && state.ema > 0;

    const dark = isDarkMode();
    const axisColor = dark ? "#94a3b8" : "#64748b";
    const splitColor = dark ? "rgba(148,163,184,0.16)" : "rgba(100,116,139,0.16)";

    const basePts = baseRun ? (state.seriesCache.get(seriesKey(baseRun, tag)) || []) : [];
    // #12: base run reference step/rel for protectedYs
    const baseLastStep = basePts.length > 0 ? basePts[basePts.length - 1][0] : null;
    const baseLastRel = basePts.length > 0 ? basePts[basePts.length - 1][3] : null;

    const mapX = (p) => {
      if (xMode === "wall") return p[2] * 1000;
      if (xMode === "rel") return p[3];
      return p[0];
    };

    let clipXMin = null;
    let clipXMax = null;
    if (state.baseRangeOnly && basePts.length > 0) {
      let refMax = mapX(basePts[basePts.length - 1]);
      for (const r of runs) {
        if (state.detailHiddenRuns.has(r)) continue;
        const rp = state.seriesCache.get(seriesKey(r, state.detailTag)) || [];
        if (rp.length > 0) refMax = Math.max(refMax, mapX(rp[rp.length - 1]));
      }
      const b = computeBaseRangeBounds(mapX(basePts[0]), mapX(basePts[basePts.length - 1]), refMax);
      clipXMin = b.min;
      clipXMax = b.max;
    }

    const series = [];
    const seriesListForBounds = [];
    let baseLatestY = null;
    let globalXMin = Infinity;
    let globalXMax = -Infinity;

    for (const run of runs) {
      const allPts = state.seriesCache.get(seriesKey(run, tag)) || [];
      const filtered = allPts.filter(p => {
        if (stepMin !== null && p[0] < stepMin) return false;
        if (stepMax !== null && p[0] > stepMax) return false;
        if (yMode === "log" && p[1] <= 0) return false;
        const xVal = mapX(p);
        if (clipXMin !== null && xVal < clipXMin) return false;
        if (clipXMax !== null && xVal > clipXMax) return false;
        return true;
      });
      const smoothed = applyEMA(filtered, state.ema);
      const color = runColor(run);
      const zVal = runZIndex(run);
      const isBase = run === baseRun;

      // #12: include step (p[0]) and rel (p[3]) in drawing data for protectedYs lookup
      const data = filtered.map((p, idx) => {
        const xv = mapX(p);
        if (xv < globalXMin) globalXMin = xv;
        if (xv > globalXMax) globalXMax = xv;
        return [xv, smoothed[idx], p[0], p[3], p[1]]; // [x, yEma, step, rel, raw]
      });
      if (isBase && smoothed.length > 0 && !state.detailHiddenRuns.has(run)) baseLatestY = smoothed[smoothed.length - 1];
      seriesListForBounds.push({ visible: !state.detailHiddenRuns.has(run), run, data });

      if (showRaw && !state.detailHiddenRuns.has(run)) {
        series.push({
          name: `${run} (raw)`,
          type: "line",
          z: isBase ? 5 : 1,
          showSymbol: false,
          silent: true,
          lineStyle: { width: 1, opacity: 0.28, color },
          itemStyle: { color },
          data: filtered.map(p => [mapX(p), p[1]])
        });
      }

      series.push({
        name: run,
        type: "line",
        z: zVal,
        showSymbol: filtered.length === 1,
        symbolSize: 6,
        lineStyle: { width: isBase ? 1.5 : (state.globalRuns.includes(run) ? 1.3 : 1.1), color },
        itemStyle: { color },
        data
      });
    }

    const lineSeries = series.filter(s => !s.silent);
    // #7: highlight scatter series for detail modal
    const highlightSeries = lineSeries.map(s => ({
      id: `dhl_${s.name}`,
      type: "scatter",
      z: s.z + 1,
      silent: true,
      symbolSize: 10,
      itemStyle: { color: runColor(s.name), borderColor: dark ? "#1e293b" : "#fff", borderWidth: 2 },
      data: []
    }));

    const effXMin = clipXMin !== null ? clipXMin : (Number.isFinite(globalXMin) ? globalXMin : null);
    const effXMax = clipXMax !== null ? clipXMax : (Number.isFinite(globalXMax) ? globalXMax : null);

    // While X-zoomed, Y bounds are computed over the zoom window (the same
    // narrowing the datazoom handler applies); otherwise a re-render from a
    // poll or an EMA change snaps Y back to the full-range scale.
    let winEffXMin = effXMin;
    let winEffXMax = effXMax;
    if (Number.isFinite(effXMin) && Number.isFinite(effXMax) && effXMax > effXMin) {
      const spanX = effXMax - effXMin;
      winEffXMin = effXMin + spanX * (state.detailXZoom.start / 100);
      winEffXMax = effXMin + spanX * (state.detailXZoom.end / 100);
    }

    // Rel mode: align X ticks to 10m boundaries (1m when the span is under 1h)
    let detRelAxisScale = null;
    if (xMode === "rel") {
      const axMin = clipXMin !== null ? clipXMin : effXMin;
      const axMax = clipXMax !== null ? clipXMax : effXMax;
      if (Number.isFinite(axMin) && Number.isFinite(axMax) && axMax > axMin) {
        detRelAxisScale = alignedAxisScale(axMin, axMax, (axMax - axMin) < 3600 ? 60 : 600);
      }
    }

    // #11/#12: protectedYs for detail
    const detProtectedYs = yMode === "auto"
      ? buildProtectedYs(state.outlierMode, seriesListForBounds, baseLatestY, winEffXMin, winEffXMax)
      : [];

    state.detailDataCache = {
      xMin: effXMin,
      xMax: effXMax,
      seriesList: seriesListForBounds,
      baseLatestY,
      baseLastStep,
      baseLastRel
    };

    const yBounds =
      yMode === "auto"
        ? computeYBoundsForXWindow(seriesListForBounds, winEffXMin, winEffXMax, state.outlierMode, detProtectedYs)
        : null;

    state.detailChart.setOption(
      {
        animation: false,
        grid: { left: 56, right: 38, top: 36, bottom: 60 },
        tooltip: {
          trigger: "axis",
          confine: true,
          appendToBody: true,
          backgroundColor: isNarrowViewport() ? "transparent" : (dark ? "#1e293b" : "#ffffff"),
          borderColor: isNarrowViewport() ? "transparent" : (dark ? "#334155" : "#cbd5e1"),
          extraCssText: isNarrowViewport() ? "box-shadow:none;padding:0;" : "",
          textStyle: { color: dark ? "#f1f5f9" : "#0f172a", fontSize: 12, fontFamily: "monospace" },
          formatter: (params) => {
            if (!Array.isArray(params) || params.length === 0) return "";
            if (isNarrowViewport()) return ""; // content goes to the fixed touch panel
            const axisX = params[0].axisValue;
            const header = xMode === "wall"
              ? new Date(axisX).toLocaleString()
              : (xMode === "rel" ? `Rel. Time: ${formatRelHm(axisX)}` : `Step: ${formatStep(axisX)}`);
            return buildTooltipHtml(header, buildTooltipRows(series, axisX, xMode, baseRun), state.ema > 0);
          }
        },
        legend: {
          type: "scroll",
          top: 2,
          textStyle: { color: axisColor, fontSize: 11 },
          data: runs,
          selected: Object.fromEntries(runs.map(r => [r, !state.detailHiddenRuns.has(r)]))
        },
        dataZoom: [
          {
            id: "det_x_in",
            type: "inside",
            xAxisIndex: 0,
            start: state.detailXZoom.start,
            end: state.detailXZoom.end,
            filterMode: "none"
          },
          {
            id: "det_x_sl",
            type: "slider",
            xAxisIndex: 0,
            start: state.detailXZoom.start,
            end: state.detailXZoom.end,
            height: 26,
            bottom: 8,
            handleSize: "120%"
          },
          {
            id: "det_y_sl",
            type: "slider",
            yAxisIndex: 0,
            start: state.detailYZoom.start,
            end: state.detailYZoom.end,
            width: 24,
            right: 6,
            top: 36,
            bottom: 60,
            handleSize: "120%",
            showDetail: false,
            filterMode: "none"
          }
        ],
        xAxis: {
          type: xMode === "wall" ? "time" : "value",
          scale: true,
          min: detRelAxisScale ? detRelAxisScale.min : (clipXMin !== null ? clipXMin : undefined),
          max: detRelAxisScale ? detRelAxisScale.max : (clipXMax !== null ? clipXMax : undefined),
          interval: detRelAxisScale ? detRelAxisScale.interval : undefined,
          axisLabel: {
            color: axisColor,
            fontSize: 11,
            fontFamily: "monospace",
            formatter: xMode === "rel" ? (v) => formatRelHm(v) : undefined
          },
          axisLine: { lineStyle: { color: splitColor } },
          splitLine: { lineStyle: { color: splitColor } }
        },
        yAxis: {
          type: yMode === "log" ? "log" : "value",
          scale: yMode !== "linear",
          min:
            yMode === "manual" && Number.isFinite(yMin)
              ? yMin
              : (yBounds ? yBounds.min : undefined),
          max:
            yMode === "manual" && Number.isFinite(yMax)
              ? yMax
              : (yBounds ? yBounds.max : undefined),
          axisLabel: {
            color: axisColor,
            fontSize: 11,
            fontFamily: "monospace",
            formatter: (v) => formatNumber(v)
          },
          splitLine: { lineStyle: { color: splitColor } }
        },
        series: [...series, ...highlightSeries]
      },
      { notMerge: true }
    );

    // #7: update highlight scatter on hover, clear on mouse-out
    state.detailChart.off("legendselectchanged");
    state.detailChart.on("legendselectchanged", (params) => {
      state.detailHiddenRuns = new Set(runs.filter(r => params.selected && params.selected[r] === false));
      renderDetailChart();
    });
    state.detailChart.off("updateAxisPointer");
    state.detailChart.on("updateAxisPointer", (params) => {
      if (!params.axesInfo || params.axesInfo.length === 0) return;
      const axisX = params.axesInfo[0].value;
      const updates = lineSeries
        .filter(s => s.data && s.data.length > 0)
        .map(s => {
          const best = s.data[nearestPointIndex(s.data, axisX, 0)];
          return { id: `dhl_${s.name}`, data: [[best[0], best[1]]] };
        });
      state.detailChart.setOption({ series: updates });
      if (isNarrowViewport() && !state.detailChart.__tipSuppressed) {
        const header = xMode === "wall"
          ? new Date(axisX).toLocaleString()
          : (xMode === "rel" ? `Rel. Time: ${formatRelHm(axisX)}` : `Step: ${formatStep(axisX)}`);
        showTouchTip(dom.detailChart, header, buildTooltipRows(lineSeries, axisX, xMode, baseRun), state.ema > 0);
      }
    });
    state.detailChart.off("globalout");
    state.detailChart.on("globalout", () => {
      state.detailChart.setOption({ series: lineSeries.map(s => ({ id: `dhl_${s.name}`, data: [] })) });
      restoreTooltipOnLeave(state.detailChart);
      hideTouchTip();
    });
  }

  // Initial load & 15s polling
  // Overlapping metadata loads (poll tick vs manual Reload, or a response
  // slower than the poll interval) must not interleave: a call made while
  // one is in flight collapses into a single trailing rerun.
  let metadataInFlight = false;
  let metadataPending = false;

  async function loadMetadata(isInitial = false) {
    if (metadataInFlight) { metadataPending = true; return; }
    metadataInFlight = true;
    try {
      return await loadMetadataInner(isInitial);
    } finally {
      metadataInFlight = false;
      if (metadataPending) {
        metadataPending = false;
        loadMetadata(false).catch(err => console.warn("Poll error:", err));
      }
    }
  }

  async function loadMetadataInner(isInitial = false) {
    const [runsRes, tagsRes] = await Promise.all([
      fetch("/api/runs"),
      fetch("/api/tags")
    ]);
    if (!runsRes.ok || !tagsRes.ok) throw new Error("Metadata fetch failed");

    const runs = await runsRes.json();
    const tagsPayload = await tagsRes.json();
    const tags = tagsPayload.tags || [];

    const newlyDetected = [];
    for (const r of runs) {
      if (!isInitial && !state.knownRuns.has(r.run)) {
        newlyDetected.push(r.run);
      }
      state.knownRuns.add(r.run);
    }

    const prevTagList = state.tags.map(t => t.tag).join("\0");
    state.runs = runs;
    state.runMap = new Map(runs.map(r => [r.run, r]));
    state.tags = tags;

    const now = new Date();
    dom.lastUpdated.textContent = now.toTimeString().slice(0, 8);

    if (isInitial) {
      loadPersistedState();
      saveState();
      updateGlobalBar();
      renderCardList();
      return;
    }

    if (newlyDetected.length > 0) {
      dom.newRunBannerText.textContent =
        newlyDetected.length === 1
          ? `New run detected: ${newlyDetected[0]}`
          : `${newlyDetected.length} new runs detected: ${newlyDetected[0]}, ...`;
      dom.newRunBanner.classList.add("visible");
    }

    const nextTagList = state.tags.map(t => t.tag).join("\0");
    if (prevTagList !== nextTagList) {
      // Rebuild for the new tag set, then fall through: existing tags still
      // receive their incremental series update in this same cycle.
      renderCardList();
    }

    // A run restarted under the same name rewinds its steps: the server's
    // per-run max_step then falls below the cached last step. Drop those
    // cache entries so they refetch in full — the incremental after_step
    // filter could never merge the rewound points.
    for (const [key, pts] of state.seriesCache.entries()) {
      if (!pts || pts.length === 0) continue;
      const info = state.runMap.get(key.split("\0")[0]);
      if (info && typeof info.max_step === "number" && pts[pts.length - 1][0] > info.max_step) {
        state.seriesCache.delete(key);
      }
    }

    const incReqs = [];
    const seen = new Set();
    const activeTags = collectActiveTags();

    for (const tag of activeTags) {
      for (const run of getDisplayedRunsForTag(tag)) {
        const key = seriesKey(run, tag);
        if (seen.has(key)) continue;
        seen.add(key);
        const existing = state.seriesCache.get(key);
        const afterStep = existing && existing.length > 0 ? existing[existing.length - 1][0] : null;
        incReqs.push({ run, tag, after_step: afterStep });
      }
    }

    if (incReqs.length === 0) return;

    const res = await fetch("/api/series", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ requests: incReqs, max_points: MAX_POINTS })
    });
    if (!res.ok) return;
    const items = await res.json();
    const changedTags = new Set();

    for (const item of items) {
      if (!item.points || item.points.length === 0) continue;
      const key = seriesKey(item.run, item.tag);
      const prev = state.seriesCache.get(key);
      if (prev && prev.length > 0) {
        const lastStep = prev[prev.length - 1][0];
        let appended = false;
        for (const pt of item.points) {
          if (pt[0] > lastStep) {
            prev.push(pt);
            appended = true;
          }
        }
        if (appended) {
          if (prev.length > MAX_POINTS) prev.splice(0, prev.length - MAX_POINTS);
          changedTags.add(item.tag);
        }
      } else {
        state.seriesCache.set(key, item.points);
        changedTags.add(item.tag);
      }
    }

    for (const tag of changedTags) renderAllCardsForTag(tag);
    if (state.detailTag && changedTags.has(state.detailTag)) renderDetailChart();
  }

  function startPolling() {
    resetPollCycle();
    startPollProgress();
  }

  // The bar and the schedule share pollCycleStart: the bar fills over
  // POLL_INTERVAL_MS and the tick reloads and restarts the cycle.
  function resetPollCycle() {
    state.pollCycleStart = performance.now();
    if (state.pollTimer) clearTimeout(state.pollTimer);
    state.pollTimer = setTimeout(pollTick, POLL_INTERVAL_MS);
  }

  function pollTick() {
    state.pollCycleStart = performance.now();
    state.pollTimer = setTimeout(pollTick, POLL_INTERVAL_MS);
    if (!state.autoRefresh || document.hidden) return;
    loadMetadata(false).catch(err => console.warn("Poll error:", err));
  }

  // The progress bar animates only while Auto is on; the rAF loop stops
  // when it is off instead of writing the same width every frame.
  let pollProgressRunning = false;

  function startPollProgress() {
    if (pollProgressRunning) return;
    pollProgressRunning = true;
    requestAnimationFrame(updatePollProgress);
  }

  function updatePollProgress() {
    if (!state.autoRefresh) {
      pollProgressRunning = false;
      if (dom.pollProgress && dom.pollProgressFill) {
        dom.pollProgress.classList.add("paused");
        dom.pollProgressFill.style.width = "0%";
      }
      return;
    }
    if (dom.pollProgress && dom.pollProgressFill) {
      dom.pollProgress.classList.remove("paused");
      const t = (performance.now() - state.pollCycleStart) / POLL_INTERVAL_MS;
      dom.pollProgressFill.style.width = `${Math.min(100, Math.max(0, t * 100))}%`;
    }
    requestAnimationFrame(updatePollProgress);
  }

  // Event bindings
  dom.baseChipBtn.addEventListener("click", () => openRunSheet("base"));
  dom.globalChipBtn.addEventListener("click", () => openRunSheet("global"));
  dom.newRunBanner.addEventListener("click", () => openRunSheet("base"));
  dom.globalResetBtn.addEventListener("click", openResetSheet);

  dom.autoRefreshBtn.addEventListener("click", () => {
    state.autoRefresh = !state.autoRefresh;
    updateGlobalBar();
    if (state.autoRefresh) {
      startPollProgress();
      loadMetadata(false).catch(() => {});
    }
    resetPollCycle();
  });

  dom.reloadBtn.addEventListener("click", () => {
    loadMetadata(false).catch(() => {});
    resetPollCycle();
  });

  dom.hideOutliersBtn.addEventListener("click", () => {
    state.outlierMode = (state.outlierMode + 1) % 3;
    saveState();
    updateGlobalBar();
    renderAllVisibleCards();
    if (state.detailTag) renderDetailChart();
  });

  dom.baseRangeBtn.addEventListener("click", () => {
    state.baseRangeOnly = !state.baseRangeOnly;
    saveState();
    updateGlobalBar();
    renderAllVisibleCards();
    if (state.detailTag) renderDetailChart();
  });

  dom.tagSearchInput.addEventListener("input", () => {
    state.searchQuery = dom.tagSearchInput.value;
    renderCardList();
  });

  dom.emaSlider.addEventListener("input", () => {
    state.ema = sliderPosToEma(dom.emaSlider.value);
    dom.emaValue.textContent = state.ema.toFixed(3);
    saveState();
    renderAllVisibleCards();
    if (state.detailTag) renderDetailChart();
  });

  dom.tagFilterSelect.addEventListener("change", () => {
    state.tagFilter = dom.tagFilterSelect.value;
    saveState();
    renderCardList();
  });

  dom.expandAllBtn.addEventListener("click", () => {
    for (const g of buildGroupedTags()) state.expandedGroups.add(g.id);
    saveState();
    renderCardList();
  });

  dom.collapseAllBtn.addEventListener("click", () => {
    state.expandedGroups.clear();
    saveState();
    renderCardList();
  });

  dom.runSheetSearch.addEventListener("input", renderRunSheetList);
  dom.runSheetCancel.addEventListener("click", closeRunSheet);

  dom.newViewBtn.addEventListener("click", () => openViewSheet("create"));
  dom.viewSheetSearch.addEventListener("input", renderViewSheetList);
  dom.viewSheetCancel.addEventListener("click", closeViewSheet);
  dom.viewSheetConfirm.addEventListener("click", applyViewSheet);
  dom.viewSheetDelete.addEventListener("click", deleteViewFromSheet);
  dom.viewNameCancel.addEventListener("click", () => dom.viewNameBackdrop.classList.remove("open"));
  dom.viewNameConfirm.addEventListener("click", confirmViewName);
  dom.viewNameInput.addEventListener("keydown", (e) => { if (e.key === "Enter") confirmViewName(); });
  dom.runSheetReroll.addEventListener("click", () => {
    const runs = [...state.sheetDraftSet];
    if (runs.length === 0) return;
    // Shuffle for variety on repeated clicks
    for (let i = runs.length - 1; i > 0; i--) {
      const j = Math.floor(Math.random() * (i + 1));
      [runs[i], runs[j]] = [runs[j], runs[i]];
    }
    // Start with base run's color as a fixed anchor to avoid
    const used = state.baseRun ? [hashColor(state.baseRun)] : [];
    for (const run of runs) {
      // Pick the BIG_PALETTE color that maximizes min-distance to all already-used colors
      let bestColor = BIG_PALETTE[0], bestDist = -1;
      for (const c of BIG_PALETTE) {
        const minDist = used.length === 0 ? Infinity
          : used.reduce((m, u) => Math.min(m, colorDist(c, u)), Infinity);
        if (minDist > bestDist) { bestDist = minDist; bestColor = c; }
      }
      state.colorOverrides.set(run, bestColor);
      used.push(bestColor);
    }
    saveState();
    renderRunSheetList();
    renderAllVisibleCards();
    if (state.detailTag) renderDetailChart();
  });
  dom.runSheetConfirm.addEventListener("click", applyRunSheet);
  dom.runSheetBackdrop.addEventListener("click", (e) => {
    if (e.target === dom.runSheetBackdrop) closeRunSheet();
  });

  dom.resetSheetCancel.addEventListener("click", closeResetSheet);
  dom.resetSheetConfirm.addEventListener("click", executeGlobalReset);
  dom.resetSheetBackdrop.addEventListener("click", (e) => {
    if (e.target === dom.resetSheetBackdrop) closeResetSheet();
  });
  dom.viewSheetBackdrop.addEventListener("click", (e) => {
    if (e.target === dom.viewSheetBackdrop) closeViewSheet();
  });
  dom.viewNameBackdrop.addEventListener("click", (e) => {
    if (e.target === dom.viewNameBackdrop) dom.viewNameBackdrop.classList.remove("open");
  });

  // Escape closes the topmost open sheet / modal
  document.addEventListener("keydown", (e) => {
    if (e.key !== "Escape") return;
    if (dom.viewNameBackdrop.classList.contains("open")) dom.viewNameBackdrop.classList.remove("open");
    else if (dom.viewSheetBackdrop.classList.contains("open")) closeViewSheet();
    else if (dom.runSheetBackdrop.classList.contains("open")) closeRunSheet();
    else if (dom.resetSheetBackdrop.classList.contains("open")) closeResetSheet();
    else if (dom.detailModal.classList.contains("open")) closeDetailModal();
  });

  dom.detailCloseBtn.addEventListener("click", closeDetailModal);
  dom.detailResetZoomBtn.addEventListener("click", () => {
    state.detailXZoom = { start: 0, end: 100 };
    state.detailYZoom = { start: 0, end: 100 };
    renderDetailChart();
  });
  dom.detailYScale.addEventListener("change", () => {
    const manual = dom.detailYScale.value === "manual";
    dom.detailYMin.style.display = manual ? "" : "none";
    dom.detailYMax.style.display = manual ? "" : "none";
    renderDetailChart();
  });
  for (const el of [dom.detailXAxis, dom.detailYMin, dom.detailYMax, dom.detailStepMin, dom.detailStepMax, dom.detailShowRaw]) {
    el.addEventListener("change", renderDetailChart);
  }

  let resizeRafPending = false;
  window.addEventListener("resize", () => {
    if (resizeRafPending) return;
    resizeRafPending = true;
    requestAnimationFrame(() => {
      resizeRafPending = false;
      for (const chart of state.charts.values()) chart.resize();
      if (state.detailChart) state.detailChart.resize();
    });
  });

  window.addEventListener("scroll", () => {
    if (dom.touchTip && dom.touchTip.style.display === "block") hideTouchTip();
  }, { capture: true, passive: true });

  if (window.matchMedia) {
    window.matchMedia("(prefers-color-scheme: dark)").addEventListener("change", () => {
      renderAllVisibleCards();
      if (state.detailTag) renderDetailChart();
    });
  }

  // #4: track global-bar height → CSS var --global-bar-h for sticky group headers
  const globalBarEl = document.querySelector(".global-bar");
  const setGlobalBarHeight = () => {
    document.documentElement.style.setProperty("--global-bar-h", `${globalBarEl.offsetHeight}px`);
  };
  setGlobalBarHeight();
  new ResizeObserver(setGlobalBarHeight).observe(globalBarEl);

  // Boot
  loadMetadata(true)
    .then(startPolling)
    .catch((err) => {
      dom.statusSummary.textContent = "Load error";
      dom.cardList.innerHTML = `<div class="empty-state">Failed to fetch data from server: ${escapeHtml(err.message)}</div>`;
    });
})();