// Chart cards in the main list: the shared card shell, per-tag and per-view
// cards, and the grouped list that mounts them.
import {
  escapeHtml, formatElapsedHm, formatLatestValue, formatNumber, formatRelHm, formatSpeed, formatStep, makeCardKey, seriesKey, spreadColors
} from "./format.js";
import {
  applyEMA, computeYBoundsForXWindow, frameAxes, nearestPointIndex, nearestPointValue
} from "./series-math.js";
import { computeForecastPoints } from "./forecast.js";
import { ChartPanel, FULL_ZOOM } from "./chart-panel.js";
import { HEIGHT_SCALES } from "./store.js";
import { runControls } from "./run-controls.js";

const nextHeightScale = (cur) => HEIGHT_SCALES[(HEIGHT_SCALES.indexOf(cur) + 1) % HEIGHT_SCALES.length];

export class Card extends ChartPanel {
  constructor(app, cardKey) {
    super(app);
    this.key = cardKey;
    this.el = null;
    this.visible = false; // set by the list's IntersectionObserver
  }

  zoomActive() { return this.app.store.cardZoomActive.has(this.key); }
  getXZoom() { return this.app.store.cardXZoom.get(this.key) || FULL_ZOOM(); }
  getYZoom() { return this.app.store.cardYZoom.get(this.key) || FULL_ZOOM(); }
  setXZoom(z) { this.app.store.cardXZoom.set(this.key, z); }
  setYZoom(z) { this.app.store.cardYZoom.set(this.key, z); }

  // Plotted tags (the first one's Base Range frames the initial zoom) and X mode
  zoomTags() { throw new Error("not implemented"); }
  xMode() { throw new Error("not implemented"); }
  autoRescaleY() { return !this.zoomActive(); }

  // Y limits of each axis. Entering Zoom freezes what is on screen: moving or
  // zooming never refits it, only a change of the plotted lines or of how they
  // are computed does. Returns {axes: limits for the chart, shown: on screen}.
  yAxisBounds(axes, xMin, xMax, xMode) {
    const store = this.app.store;
    const old = store.cardYFrame.get(this.key);
    const fit = (zoom) => axes.map(a => this.yBounds(a, this.zoomWindow(xMin, xMax, zoom), zoom));
    if (!this.zoomActive()) {
      if (old) {
        store.cardYFrame.delete(this.key);
        store.cardYZoom.delete(this.key);
      }
      const bounds = fit(null);
      return { axes: bounds, shown: bounds };
    }
    const sig = JSON.stringify([xMode, store.outlierMode, store.ema, store.baseRun,
      axes.map(a => a.seriesList.filter(s => s.visible).map(s => [s.run, store.selectedBranch(s.run), s.tag]))]);
    let frame = old;
    if (frame?.sig !== sig) {
      // The limits from before zooming: Base Range clipped X, else all of it
      const before = fit(store.baseRangeOnly ? this.baseRangeZoom() : null);
      const full = axes.map(a => computeYBoundsForXWindow(a.seriesList, null, null, 0, []));
      const { extents, window } = frameAxes(before, full);
      frame = { sig, extents };
      if (before.some(Boolean)) {
        // A Y zoom asked for before the frame existed (Y+) is relative to it
        const own = old ? FULL_ZOOM() : this.getYZoom();
        const at = (p) => window.start + (window.end - window.start) * p / 100;
        this.setYZoom({ start: at(own.start), end: at(own.end) });
        store.cardYFrame.set(this.key, frame);
      }
    }
    const { start, end } = this.getYZoom();
    const shown = frame.extents.map(e => e && {
      min: e.min + (e.max - e.min) * start / 100,
      max: e.min + (e.max - e.min) * end / 100
    });
    return { axes: frame.extents, shown };
  }

  baseRangeZoom() { return this.app.store.computeBaseRangeZoom(this.zoomTags(), this.xMode()); }
  render() { throw new Error("not implemented"); }

  $(selector) { return this.el.querySelector(selector); }

  createShell({ className, collapsed, actions, legendVisible, xMode, toolbarExtra = "" }) {
    const zoomOn = this.zoomActive();
    const el = document.createElement("section");
    el.className = className;
    el.dataset.cardKey = this.key;
    el.innerHTML = `
      <div class="card-header">
        <button type="button" class="icon-btn collapse-btn" aria-label="Collapse card" title="Collapse">${collapsed ? "▶" : "▼"}</button>
        <div class="tag-title"></div>
        <div class="card-header-actions">${actions}</div>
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
              <th class="num">sec/step</th>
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
          <button type="button" class="zoom-btn zoom-x-in-btn" title="Zoom X in">X+</button>
          <button type="button" class="zoom-btn zoom-y-in-btn" title="Zoom Y in">Y+</button>
        </div>
        ${toolbarExtra}
      </div>
      <div class="chart-container ${zoomOn ? "zoom-active" : ""}"></div>
    `;
    this.el = el;
    return el;
  }

  bindZoomButtons() {
    const store = this.app.store;
    const applyZoom = () => {
      this.syncZoomUI();
      this.render();
    };

    this.$(".zoom-toggle-btn").addEventListener("click", () => {
      if (store.cardZoomActive.has(this.key)) {
        store.cardZoomActive.delete(this.key);
      } else {
        store.cardZoomActive.add(this.key);
        // Start the zoom framed on the Base Range window (Base Range clip
        // itself is disabled while Zoom is active)
        const bz = this.baseRangeZoom();
        if (bz) this.setXZoom(bz);
        else if (!store.cardXZoom.has(this.key)) this.setXZoom(FULL_ZOOM());
      }
      applyZoom();
    });

    // Zoom X in (anchored to latest right edge)
    this.$(".zoom-x-in-btn").addEventListener("click", () => {
      store.cardZoomActive.add(this.key);
      // Without an existing zoom, start from the Base Range window (same
      // initial window as the Zoom toggle), not the full extent.
      const w = store.cardXZoom.get(this.key) || this.baseRangeZoom() || FULL_ZOOM();
      const nextSpan = Math.max(4, (w.end - w.start) * 0.6);
      this.setXZoom({ start: Math.max(0, w.end - nextSpan), end: w.end });
      applyZoom();
    });

    // Zoom Y in (centered around current Y range)
    this.$(".zoom-y-in-btn").addEventListener("click", () => {
      store.cardZoomActive.add(this.key);
      if (!store.cardXZoom.has(this.key)) this.setXZoom(FULL_ZOOM());
      const wy = this.getYZoom();
      const mid = (wy.start + wy.end) / 2;
      const half = ((wy.end - wy.start) * 0.6) / 2;
      this.setYZoom({ start: Math.max(0, mid - half), end: Math.min(100, mid + half) });
      applyZoom();
    });
  }

  toggleZoom() { this.$(".zoom-toggle-btn").click(); }

  // A pinch on an unzoomed card switches Zoom on, like the button does
  beginPinch() {
    if (!super.beginPinch()) return false;
    if (!this.zoomActive()) {
      this.app.store.cardZoomActive.add(this.key);
      this.setXZoom(this.baseRangeZoom() || FULL_ZOOM());
      this.syncZoomUI();
      this.render();
    }
    return true;
  }

  clearZoom() {
    this.app.store.cardXZoom.delete(this.key);
    this.app.store.cardYZoom.delete(this.key);
    this.app.store.cardYFrame.delete(this.key);
  }

  syncZoomUI() {
    const active = this.zoomActive();
    this.$(".zoom-toggle-btn").classList.toggle("active", active);
    this.$(".chart-container").classList.toggle("zoom-active", active);
    this.resize();
  }

  // Base run figures the legend and outlier protection refer to
  baseSummary(tag) {
    const store = this.app.store;
    const pts = store.baseRun ? store.series(store.baseRun, tag) : [];
    const last = pts.length > 0 ? pts[pts.length - 1] : null;
    const smoothed = applyEMA(pts, store.ema);
    return {
      latestY: last ? smoothed[smoothed.length - 1] : null,
      lastStep: last ? last[0] : null,
      lastRel: last ? last[3] : null
    };
  }

  // One row of the latest-value table
  legendRow(run, tag, base, style) {
    const store = this.app.store;
    const pts = store.seriesCache.get(store.cacheKey(run, tag));
    const isBase = run === store.baseRun;
    const isGlobal = !isBase && store.globalRuns.includes(run);
    let stepStr = "—", valStr = "—", stepAtBaseStr = "—", relAtBaseStr = "—", speedStr = "—";

    if (pts && pts.length > 0) {
      const last = pts[pts.length - 1];
      stepStr = formatStep(last[0]);
      speedStr = formatSpeed(pts);
      valStr = `${formatLatestValue(last[1])} @ ${formatElapsedHm(last[3])}`;
      if (base.lastStep !== null) {
        const v = nearestPointValue(pts, base.lastStep, 0);
        stepAtBaseStr = v !== null ? formatNumber(v) : "—";
      }
      if (base.lastRel !== null && Number.isFinite(base.lastRel)) {
        const v = nearestPointValue(pts, base.lastRel, 3);
        relAtBaseStr = v !== null ? formatNumber(v) : "—";
      }
    } else if (!store.seriesCache.has(store.cacheKey(run, tag))) {
      valStr = "...";
    }

    const safeRun = escapeHtml(run);
    const safeName = escapeHtml(store.displayName(run));
    const badge = isBase
      ? '<span class="pill">Base</span>'
      : (isGlobal ? '<span class="pill pill-global">Global</span>' : "");
    return `
      <tr class="${(style ? style.hidden : store.hiddenRuns.has(run)) ? "run-hidden" : ""}" data-run="${safeRun}" data-tag="${escapeHtml(tag)}">
        <td>
          <div class="run-cell">
            ${runControls(store, run, style)}
            <span class="run-cell-name" title="${safeName}">${safeName}</span>
            ${badge}
          </div>
        </td>
        <td class="num mono">${stepStr}</td>
        <td class="num mono">${valStr}</td>
        <td class="num mono">${stepAtBaseStr}</td>
        <td class="num mono">${relAtBaseStr}</td>
        <td class="num mono">${speedStr}</td>
      </tr>`;
  }

  // Sizes the chart box and creates the chart; null when ECharts is missing
  prepareChart(heightScale) {
    const chartEl = this.$(".chart-container");
    chartEl.style.height = this.zoomActive()
      ? `calc(clamp(220px, 32vh, 270px) * ${heightScale})`
      : `calc(clamp(170px, 25vh, 210px) * ${heightScale})`;
    if (!window.echarts) {
      chartEl.innerHTML = `<div style="padding:16px;font-size:12px;color:var(--text-muted)">Failed to load ECharts from CDN.</div>`;
      return null;
    }
    if (!this.chart) this.initChart(chartEl);
    return chartEl;
  }

  // [x, yEma, step, rel, raw] rows of one run, smoothed before clipping
  plotData(run, tag, xMode, clip) {
    const store = this.app.store;
    const pts = store.series(run, tag);
    const smoothed = applyEMA(pts, store.ema);
    const data = [];
    for (let i = 0; i < pts.length; i++) {
      const p = pts[i];
      const xVal = xMode === "rel" ? p[3] : p[0];
      if (clip.min !== null && xVal < clip.min) continue;
      if (clip.max !== null && xVal > clip.max) continue;
      data.push([xVal, smoothed[i], p[0], p[3], p[1]]);
    }
    return data;
  }

  cardClip(tag, xMode, isHidden) {
    const store = this.app.store;
    if (!store.baseRangeOnly || this.zoomActive() || !tag) return { min: null, max: null };
    const xIdx = xMode === "rel" ? 3 : 0;
    return this.baseRangeClip(tag, store.getDisplayedRuns(tag), (p) => p[xIdx], isHidden);
  }

  cardDataZoom(yAxisIndex) {
    if (!this.zoomActive()) return [];
    const { axisColor, splitColor } = this.theme();
    return this.dataZoomOption(this.getXZoom(), this.getYZoom(), yAxisIndex,
      { height: 22, bottom: 4, borderColor: splitColor, textStyle: { color: axisColor, fontSize: 10 } },
      { width: 20, right: 4, top: 30, bottom: 50, borderColor: splitColor });
  }

  apply(option, lines, xMode, chartEl) {
    this.chart.setOption(option, { notMerge: true });
    this.chart.resize(); // container height may have changed via the height toggle
    this.bindPointer(lines, xMode, chartEl);
  }
}

export class TagCard extends Card {
  constructor(app, groupId, tag) {
    super(app, makeCardKey(groupId, tag));
    this.groupId = groupId;
    this.tag = tag;
    this.build();
  }

  zoomTags() { return [this.tag]; }
  xMode() { return this.app.store.cardXMode.get(this.tag) || "step"; }

  build() {
    const { app, tag, groupId } = this;
    const store = app.store;
    const isCollapsed = store.collapsedTags.has(tag);
    const pinActive = store.pinned.has(tag);
    const legendVisible = store.legendExpanded.has(tag);
    const forecastOn = store.forecastTags.has(tag);
    const addedCount = (store.A[tag] || []).length;

    // #10: ↑/↓ buttons only in Pinned group
    let pinnedMoveHtml = "";
    if (groupId === "__pinned__") {
      const pinnedGroup = store.buildGroupedTags().find(g => g.id === "__pinned__");
      const visPinned = pinnedGroup ? pinnedGroup.tags : Array.from(store.pinned);
      const pIdx = visPinned.indexOf(tag);
      const disUp = pIdx <= 0 ? "disabled" : "";
      const disDown = pIdx < 0 || pIdx === visPinned.length - 1 ? "disabled" : "";
      pinnedMoveHtml = `
        <button type="button" class="icon-btn move-up-btn" ${disUp} aria-label="Move up" title="Move up">↑</button>
        <button type="button" class="icon-btn move-down-btn" ${disDown} aria-label="Move down" title="Move down">↓</button>`;
    }

    const card = this.createShell({
      className: "tag-card" + (pinActive ? " pinned" : "") + (isCollapsed ? " card-collapsed" : ""),
      collapsed: isCollapsed,
      legendVisible,
      xMode: this.xMode(),
      actions: `
        <button type="button" class="icon-btn forecast-btn${forecastOn ? " active" : ""}" aria-label="Toggle forecast" title="Forecast (Base)">🤖</button>
        <button type="button" class="icon-btn legend-toggle-btn${legendVisible ? " active" : ""}" aria-label="Toggle legend" title="Toggle legend">≡</button>
        ${pinnedMoveHtml}
        <button type="button" class="icon-btn pin-btn ${pinActive ? "active" : ""}" aria-label="Pin tag" title="Pin tag">📌</button>
        <button type="button" class="icon-btn height-btn" aria-label="Chart height" title="Chart height: 1x → 1.5x → 2x">${store.cardHeightScale.get(tag) || 1}×</button>
        <button type="button" class="icon-btn expand-btn" aria-label="Fullscreen detail" title="Fullscreen detail">⛶</button>`,
      toolbarExtra: `
        <div class="compare-controls">
          <button type="button" class="btn add-compare-btn">Compare${addedCount > 0 ? ` (${addedCount})` : ""}</button>
          <button type="button" class="btn reset-tag-btn" ${addedCount === 0 ? "disabled" : ""}>Reset</button>
        </div>`
    });
    card.dataset.tag = tag;

    const titleEl = this.$(".tag-title");
    titleEl.innerHTML = escapeHtml(tag).replace(/\//g, "/<wbr>");
    titleEl.title = tag;

    this.bindHeader();
    this.bindZoomButtons();
  }

  bindHeader() {
    const { app, tag } = this;
    const store = app.store;
    const on = (selector, handler) => this.$(selector).addEventListener("click", handler);
    const toggle = (set) => { if (set.has(tag)) set.delete(tag); else set.add(tag); };
    const rerender = () => {
      app.cards.renderForTag(tag);
      app.cards.syncHeaders(tag);
    };

    // #9: collapse/expand toggle
    on(".collapse-btn", () => {
      const expanding = store.collapsedTags.has(tag);
      toggle(store.collapsedTags);
      app.cards.syncHeaders(tag);
      if (expanding) {
        app.cards.renderForTag(tag);
        app.cards.resizeTag(tag);
      }
      store.save();
    });

    // #2: legend table toggle
    on(".legend-toggle-btn", () => {
      toggle(store.legendExpanded);
      app.cards.syncHeaders(tag);
      store.save();
    });

    on(".forecast-btn", () => {
      toggle(store.forecastTags);
      store.save();
      rerender();
    });

    on(".pin-btn", () => {
      if (store.pinned.has(tag)) {
        store.pinned.delete(tag);
      } else {
        store.pinned.add(tag);
        store.expandedGroups.add("__pinned__");
      }
      store.save();
      app.cards.render();
    });

    on(".height-btn", () => {
      const next = nextHeightScale(store.cardHeightScale.get(tag) || 1);
      if (next === 1) store.cardHeightScale.delete(tag);
      else store.cardHeightScale.set(tag, next);
      store.save();
      rerender();
    });

    on(".expand-btn", () => app.detail.open(tag));

    for (const [selector, mode] of [[".x-step-btn", "step"], [".x-rel-btn", "rel"]]) {
      on(selector, () => {
        store.cardXMode.set(tag, mode);
        this.clearZoom();
        rerender();
      });
    }

    on(".add-compare-btn", () => app.runSheet.open("compare", tag));

    on(".reset-tag-btn", () => {
      delete store.A[tag];
      store.save();
      app.cards.renderForTag(tag);
    });

    // #10: ↑/↓ for Pinned group
    if (this.groupId === "__pinned__") {
      on(".move-up-btn", () => app.cards.movePinned(tag, -1));
      on(".move-down-btn", () => app.cards.movePinned(tag, 1));
    }
  }

  // Header controls whose state is shared per tag (X mode, collapse, legend,
  // height, pin) must look identical on every card showing that tag (a pinned
  // tag also appears in its home group). Zoom state is per card and excluded.
  syncHeader() {
    const { tag } = this;
    const store = this.app.store;
    const xMode = this.xMode();
    const collapsed = store.collapsedTags.has(tag);
    const legendVisible = store.legendExpanded.has(tag);
    const active = (selector, on) => this.$(selector).classList.toggle("active", on);
    this.el.classList.toggle("card-collapsed", collapsed);
    this.el.classList.toggle("pinned", store.pinned.has(tag));
    this.$(".collapse-btn").textContent = collapsed ? "▶" : "▼";
    active(".legend-toggle-btn", legendVisible);
    active(".forecast-btn", store.forecastTags.has(tag));
    this.$(".latest-table-wrap").classList.toggle("legend-wrap-hidden", !legendVisible);
    this.$(".height-btn").textContent = `${store.cardHeightScale.get(tag) || 1}×`;
    active(".pin-btn", store.pinned.has(tag));
    active(".x-step-btn", xMode === "step");
    active(".x-rel-btn", xMode === "rel");
  }

  updateFooter() {
    const addedCount = (this.app.store.A[this.tag] || []).length;
    this.$(".add-compare-btn").textContent = addedCount > 0 ? `Compare (${addedCount})` : "Compare";
    this.$(".reset-tag-btn").disabled = addedCount === 0;
  }

  // Forecast (per-tag toggle, Base only). The ONNX result is drawn when
  // available; the power-law fit is the fallback (and what shows while the
  // ONNX request is in flight).
  forecastFor(baseEntry, xMode) {
    const none = { forecast: null, band: null };
    if (!baseEntry || baseEntry.data.length === 0) return none;
    const { store, forecaster } = this.app;
    const baseLast = baseEntry.data[baseEntry.data.length - 1];
    const fEntry = forecaster.cache.get(store.cacheKey(store.baseRun, this.tag));
    if (!fEntry || fEntry.lastStep !== baseLast[2]) forecaster.fetch(store.baseRun, this.tag, baseLast[2]);
    if (!(fEntry && fEntry.status === "ok" && fEntry.chunks && fEntry.chunks.length > 0)) {
      return { forecast: computeForecastPoints(baseEntry.data), band: null };
    }
    const xk = xMode === "rel" ? "rel" : "step";
    const origin = () => [[baseLast[0], baseLast[1]]];
    const lineSrc = (fEntry.line && fEntry.line.length > 0) ? fEntry.line : fEntry.chunks;
    const points = origin();
    for (const ch of lineSrc) points.push([ch[xk], ch.value]);
    let band = null;
    if (fEntry.bandLoPts && fEntry.bandHiPts) {
      // +/-Sigma band as the fill
      const lo = origin();
      const hiAbs = origin();
      for (let j = 0; j < fEntry.bandLoPts.length; j++) {
        lo.push([fEntry.bandLoPts[j][xk], fEntry.bandLoPts[j].value]);
        hiAbs.push([fEntry.bandHiPts[j][xk], fEntry.bandHiPts[j].value]);
      }
      // +/-2 Sigma: half the 1 Sigma width further out on each side
      const half = (i) => (hiAbs[i][1] - lo[i][1]) / 2;
      band = { lo, hiAbs };
      if (store.settings.band2) {
        band.lo2 = lo.map(([x, y], i) => [x, y - half(i)]);
        band.hi2 = hiAbs.map(([x, y], i) => [x, y + half(i)]);
      }
    }
    return { forecast: { points }, band };
  }

  forecastSeries(forecast, band) {
    if (!forecast) return [];
    const store = this.app.store;
    const baseRun = store.baseRun;
    const color = store.runColor(baseRun);
    const z = store.runZIndex(baseRun, this.tag);
    const out = [];
    if (band) {
      // Outer 2 Sigma first so the 1 Sigma band draws over it
      for (const [lo, hi, fill, stroke] of [[band.lo2, band.hi2, 0.1, 0.25], [band.lo, band.hiAbs, 0.22, 0.55]]) {
        if (!lo) continue; // 2 Sigma switched off
        out.push({
          name: `${baseRun} (forecast band)`,
          type: "custom",
          z: z - 1,
          silent: true,
          data: lo,
          renderItem: (params, api) => {
            if (params.dataIndex !== 0) return null;
            const poly = [];
            for (const p of lo) poly.push(api.coord(p));
            for (let i = hi.length - 1; i >= 0; i--) poly.push(api.coord(hi[i]));
            const cs = params.coordSys;
            return {
              type: "group",
              clipPath: { type: "rect", shape: { x: cs.x, y: cs.y, width: cs.width, height: cs.height } },
              children: [{ type: "polygon", shape: { points: poly }, style: { fill: color, opacity: fill } }]
            };
          },
          emphasis: { disabled: true }
        });
        for (const edge of [lo, hi]) {
          out.push({
            name: `${baseRun} (forecast band)`,
            type: "line",
            z: z - 1,
            showSymbol: false, silent: true, smooth: false,
            lineStyle: { width: 1, color, opacity: stroke },
            itemStyle: { color },
            emphasis: { focus: "none" },
            data: edge
          });
        }
      }
    }
    out.push({
      name: `${baseRun} (forecast)`,
      type: "line",
      z,
      showSymbol: false,
      silent: true,
      smooth: false,
      lineStyle: { width: 1.5, type: "dashed", color, opacity: 0.85 },
      itemStyle: { color },
      emphasis: { focus: "none" },
      data: forecast.points
    });
    return out;
  }

  render() {
    const { tag } = this;
    const store = this.app.store;
    if (store.collapsedTags.has(tag)) return;
    this.updateFooter();

    const runs = store.getDisplayedRuns(tag);
    const baseRun = store.baseRun;
    const base = this.baseSummary(tag);
    const hiddenSet = store.hiddenRuns;

    // Latest value table (#6: Run / Step / Latest / Step@Base / Rel@Base)
    this.$(".latest-tbody").innerHTML = runs
      .map(run => this.legendRow(run, tag, base))
      .join("");

    const chartEl = this.prepareChart(store.cardHeightScale.get(tag) || 1);
    if (!chartEl) return;

    const xMode = this.xMode();
    const zoomActive = this.zoomActive();
    const clip = this.cardClip(tag, xMode, (r) => hiddenSet.has(r));

    const series = [];
    const seriesList = [];
    let xMin = Infinity;
    let xMax = -Infinity;

    for (const run of runs) {
      const isVisible = !hiddenSet.has(run);
      const data = this.plotData(run, tag, xMode, clip);
      seriesList.push({ visible: isVisible, run, data });
      if (!isVisible) continue; // #1: excluded from chart series if hidden
      for (const d of data) {
        if (d[0] < xMin) xMin = d[0];
        if (d[0] > xMax) xMax = d[0];
      }

      const zVal = store.runZIndex(run, tag);
      const color = store.runColor(run);
      if (store.hasHalo(run)) series.push(this.haloSeries(run, zVal - 1, data));
      series.push({
        name: run,
        type: "line",
        z: zVal,
        showSymbol: data.length === 1,
        symbolSize: 5,
        smooth: false,
        lineStyle: { width: store.lineWidth(run), color, type: store.lineType(run) },
        itemStyle: { color },
        emphasis: { focus: "none" },
        data
      });
      // Raw (pre-EMA) line: thin and translucent, under the EMA line
      if (store.ema > 0) {
        series.push({
          name: `${run} (raw)`,
          type: "line",
          z: Math.max(0, zVal - 1),
          showSymbol: false,
          silent: true,
          smooth: false,
          lineStyle: { width: 1, opacity: store.settings.rawOpacity, color },
          itemStyle: { color },
          emphasis: { focus: "none" },
          data: data.map(d => [d[0], d[4]])
        });
      }
    }

    // #7: highlight and tooltip cover the run lines only (no raw, no forecast)
    const lines = series.filter(s => !s.silent);

    const effXMin = clip.min !== null ? clip.min : (Number.isFinite(xMin) ? xMin : null);
    const effXMax = clip.max !== null ? clip.max : (Number.isFinite(xMax) ? xMax : null);

    // Computed before the axis scale so the axis range can extend to cover it
    const { forecast, band } = store.forecastTags.has(tag) && baseRun && !hiddenSet.has(baseRun)
      ? this.forecastFor(seriesList.find(s => s.run === baseRun), xMode)
      : { forecast: null, band: null };
    const fcEnd = forecast ? forecast.points[forecast.points.length - 1][0] : null;
    const relScale = this.relAxisScale(xMode, effXMin, effXMax, fcEnd);

    const axis = { seriesList, baseLatestY: hiddenSet.has(baseRun) ? null : base.latestY };
    if (forecast) {
      axis.overlay = {
        points: [...forecast.points, ...(band ? [...(band.lo2 || band.lo), ...(band.hi2 || band.hiAbs)] : [])],
        xMin: effXMin,
        xMax: Math.max(effXMax, fcEnd)
      };
    }
    const yBounds = this.yAxisBounds([axis], effXMin, effXMax, xMode).axes[0];
    this.dataCache = { xMin: effXMin, xMax: effXMax, axes: [axis] };

    series.push(...this.forecastSeries(forecast, band));

    const { splitColor } = this.theme();
    this.styleHighlight(lines);
    this.apply({
      animation: false,
      grid: {
        left: 50,
        right: zoomActive ? 32 : 12,
        top: 10,
        bottom: zoomActive ? 48 : 24
      },
      tooltip: this.tooltipOption(lines, xMode),
      dataZoom: this.cardDataZoom(0),
      xAxis: this.xAxisOption({
        xMode,
        scale: relScale,
        clipMin: clip.min,
        clipMax: clip.max !== null && fcEnd !== null ? Math.max(clip.max, fcEnd) : clip.max,
        fontSize: 10,
        splitLine: { show: false }
      }),
      yAxis: {
        type: "value",
        scale: true,
        min: yBounds ? yBounds.min : undefined,
        max: yBounds ? yBounds.max : undefined,
        axisLabel: this.yLabel(10),
        splitLine: { lineStyle: { color: splitColor } }
      },
      series
    }, lines, xMode, chartEl);
  }
}

export class ViewCard extends Card {
  constructor(app, viewId) {
    super(app, makeCardKey("__views__", viewId));
    this.viewId = viewId;
    this.build();
  }

  get view() { return this.app.store.views.find(v => v.id === this.viewId); }
  get ui() { return this.app.store.getViewUi(this.viewId); }
  zoomTags() { return this.view.tags; }
  xMode() { return this.ui.xMode || "step"; }
  yAxisPatch(bounds) { return bounds.map(b => b ? { min: b.min, max: b.max } : {}); }

  tooltipRows(lines, axisX, xMode) {
    const store = this.app.store;
    const rows = [];
    for (const s of lines) {
      if (!s.data || s.data.length === 0) continue;
      const best = s.data[nearestPointIndex(s.data, axisX, 0)];
      rows.push({
        name: `${s._tag} / ${s._run}`, color: store.viewStyle(this.view, s._tag, s._run).color, ema: best[1], raw: best[4],
        isBase: s._run === store.baseRun, axis: s.yAxisIndex,
        atText: xMode === "rel" ? `${formatStep(best[2])} steps` : formatRelHm(best[3])
      });
    }
    // By value, within each Y axis: values on different axes do not compare
    rows.sort((a, b) => (a.axis - b.axis) || (b.ema - a.ema));
    return rows;
  }

  build() {
    const store = this.app.store;
    const ui = this.ui;
    const card = this.createShell({
      className: "tag-card view-card" + (ui.collapsed ? " card-collapsed" : ""),
      collapsed: ui.collapsed,
      legendVisible: ui.legendExpanded,
      xMode: ui.xMode,
      actions: `
        <button type="button" class="icon-btn legend-toggle-btn${ui.legendExpanded ? " active" : ""}" aria-label="Toggle legend" title="Toggle legend">≡</button>
        <button type="button" class="icon-btn view-edit-btn" aria-label="Edit view" title="Edit view">✎</button>
        <button type="button" class="icon-btn height-btn" aria-label="Chart height" title="Chart height: 1x → 1.5x → 2x">${ui.heightScale}×</button>`
    });
    card.dataset.viewId = this.viewId;
    this.$(".tag-title").textContent = this.view.name;
    this.$(".chart-toolbar").insertAdjacentHTML("beforeend",
      `<button type="button" class="line-legend${ui.lineLegendOpen ? " expanded" : ""}" aria-expanded="${!!ui.lineLegendOpen}" title="Show the whole legend"></button>`);
    this.$(".line-legend").addEventListener("click", (e) => {
      ui.lineLegendOpen = e.currentTarget.classList.toggle("expanded");
      e.currentTarget.setAttribute("aria-expanded", String(ui.lineLegendOpen));
      this.markLegendClip();
    });

    const on = (selector, handler) => this.$(selector).addEventListener("click", handler);

    on(".collapse-btn", () => {
      ui.collapsed = !ui.collapsed;
      card.classList.toggle("card-collapsed", ui.collapsed);
      this.$(".collapse-btn").textContent = ui.collapsed ? "▶" : "▼";
      if (!ui.collapsed) {
        this.render();
        this.resize();
      }
      store.save();
    });

    on(".legend-toggle-btn", () => {
      ui.legendExpanded = !ui.legendExpanded;
      this.$(".latest-table-wrap").classList.toggle("legend-wrap-hidden", !ui.legendExpanded);
      this.$(".legend-toggle-btn").classList.toggle("active", ui.legendExpanded);
      store.save();
    });

    this.$(".latest-table th").insertAdjacentHTML("beforeend",
      ' <button type="button" class="dice-btn" title="New colors for every line" aria-label="New colors for every line">🎲</button>');
    on(".dice-btn", () => {
      this.view.colors = {};
      this.render();
      store.save();
    });

    on(".view-edit-btn", () => this.app.viewSheet.open("edit", this.viewId));

    on(".height-btn", () => {
      ui.heightScale = nextHeightScale(ui.heightScale);
      this.$(".height-btn").textContent = `${ui.heightScale}×`;
      this.render();
      store.save();
    });

    on(".latest-tbody", (e) => {
      const btn = e.target.closest("[data-axis]");
      if (btn) this.setTagAxis(btn.dataset.tag, btn.dataset.axis);
    });

    for (const [mode, selector, other] of [["step", ".x-step-btn", ".x-rel-btn"], ["rel", ".x-rel-btn", ".x-step-btn"]]) {
      on(selector, () => {
        ui.xMode = mode;
        this.clearZoom();
        this.$(selector).classList.add("active");
        this.$(other).classList.remove("active");
        this.render();
        store.save();
      });
    }

    this.bindZoomButtons();
  }

  setTagAxis(tag, axis) {
    const view = this.view;
    if (!view) return;
    if (axis === "shared") delete view.axes[tag];
    else view.axes[tag] = axis;
    this.app.store.save();
    this.app.cards.renderViewCards();
  }

  resize() {
    super.resize();
    this.markLegendClip(); // the width decides how the legend wraps
  }

  // Fades the bottom of the toolbar legend while rows are cut off
  markLegendClip() {
    const legend = this.$(".line-legend");
    // A few px over is font metrics, not a hidden row (rows are 14px)
    legend.classList.toggle("clipped", legend.scrollHeight - legend.clientHeight > 7);
  }

  // Legend heading of one tag; its axis name is clicked to move to the next
  tagHeading(tag) {
    const axis = this.view.axes[tag] || "shared";
    const next = { shared: "left", left: "right", right: "shared" }[axis];
    const text = { shared: "Shared Axis", left: "Left Axis", right: "Right Axis" }[axis];
    const t = escapeHtml(tag);
    return `<tr class="legend-group-row"><td colspan="6">${t}` +
      `<button type="button" class="axis-pick" data-tag="${t}" data-axis="${next}" title="Change the Y axis of ${t}">${text}</button></td></tr>`;
  }

  render() {
    const view = this.view;
    if (!view) return;
    const store = this.app.store;
    const ui = this.ui;
    if (ui.collapsed) return;
    const filled = spreadColors(
      view.tags.flatMap(tag => store.getDisplayedRuns(tag).map(run => seriesKey(run, tag))), view.colors);
    if (filled) {
      view.colors = filled;
      store.save();
    }
    const baseRun = store.baseRun;
    const xMode = this.xMode();
    const zoomActive = this.zoomActive();
    const { axisColor, splitColor } = this.theme();

    // Base Range clip uses the first tag as the basis
    const firstTag = view.tags[0];
    const clip = this.cardClip(firstTag, xMode, (r) => store.viewStyle(view, firstTag, r).hidden);

    const series = [];
    const perTag = [];
    let xMin = Infinity, xMax = -Infinity;

    view.tags.forEach((tag, ti) => {
      const base = this.baseSummary(tag);
      const baseHidden = baseRun ? store.viewStyle(view, tag, baseRun).hidden : false;
      const entry = { tag, seriesList: [], base, baseLatestY: baseHidden ? null : base.latestY };
      for (const run of store.getDisplayedRuns(tag)) {
        const style = store.viewStyle(view, tag, run);
        const isVisible = !style.hidden;
        const data = this.plotData(run, tag, xMode, clip);
        entry.seriesList.push({ visible: isVisible, run, data });
        if (!isVisible) continue;
        for (const d of data) {
          if (d[0] < xMin) xMin = d[0];
          if (d[0] > xMax) xMax = d[0];
        }
        // Strict per-(tag, run) z order: the legend position stays primary
        // (with the raw/halo offsets inside the band), and earlier tags win
        // ties across tags.
        const zVal = store.runZIndex(run, tag) * 1000 - ti * 4;
        const { color, type: lineType, halo } = style;
        if (halo) {
          series.push({ ...this.haloSeries(`${tag} :: ${run}`, zVal - 1, data), _tag: tag, yAxisIndex: 0 });
        }
        series.push({
          name: `${tag} :: ${run}`,
          _tag: tag, _run: run,
          type: "line",
          yAxisIndex: 0, // corrected below once the axis groups are known
          z: zVal,
          showSymbol: data.length === 1,
          symbolSize: 5,
          smooth: false,
          lineStyle: { width: store.lineWidth(run), color, type: lineType },
          itemStyle: { color },
          emphasis: { focus: "none" },
          data
        });
        if (store.ema > 0) {
          series.push({
            name: `${tag} :: ${run} (raw)`,
            _tag: tag, _run: run, _raw: true,
            type: "line",
            yAxisIndex: 0,
            z: Math.max(0, zVal - 2),
            showSymbol: false,
            silent: true,
            smooth: false,
            lineStyle: { width: 1, opacity: store.settings.rawOpacity, color, type: lineType },
            itemStyle: { color },
            emphasis: { focus: "none" },
            data: data.map(d => [d[0], d[4]])
          });
        }
      }
      perTag.push(entry);
    });

    const effXMin = clip.min !== null ? clip.min : (Number.isFinite(xMin) ? xMin : null);
    const effXMax = clip.max !== null ? clip.max : (Number.isFinite(xMax) ? xMax : null);

    // Axis assignment: up to three axes, shared by the tags that picked them
    const axisGroups = [];
    const axisIndexByTag = new Map();
    for (const side of ["shared", "left", "right"]) {
      const entries = perTag.filter(e => (view.axes[e.tag] || "shared") === side);
      if (entries.length === 0) continue;
      for (const e of entries) axisIndexByTag.set(e.tag, axisGroups.length);
      axisGroups.push({
        side,
        key: entries.length === 1 ? entries[0].tag : side,
        seriesList: entries.flatMap(e => e.seriesList),
        baseLatestY: entries[0].baseLatestY
      });
    }
    for (const s of series) s.yAxisIndex = axisIndexByTag.get(s._tag) || 0;
    const { axes: axisBounds } = this.yAxisBounds(axisGroups, effXMin, effXMax, xMode);

    this.dataCache = { xMin: effXMin, xMax: effXMax, axes: axisGroups };

    // Legend: run rows under each tag's heading
    this.$(".latest-tbody").innerHTML = perTag.map(e =>
      this.tagHeading(e.tag) +
      store.getDisplayedRuns(e.tag).map(run => this.legendRow(run, e.tag, e.base, store.viewStyle(view, e.tag, run))).join("")
    ).join("");

    const lines = series.filter(s => !s.silent);
    // Grouped by run in columns; the name is only on the group's first row
    const runOrder = [...new Set(lines.map(s => s._run))];
    const byRun = [...lines].sort((a, b) => runOrder.indexOf(a._run) - runOrder.indexOf(b._run));
    this.$(".line-legend").innerHTML = byRun.map((s, i) =>
      `<b>${s._run === byRun[i - 1]?._run ? "" : escapeHtml(store.displayName(s._run))}</b>` +
      `<span>${escapeHtml(s._tag)}</span>` +
      `<i style="border-top:${s.lineStyle.width}px solid ${s.lineStyle.color}"></i>`
    ).join("");
    this.markLegendClip();

    const chartEl = this.prepareChart(ui.heightScale);
    if (!chartEl) return;

    const count = axisGroups.length;
    // Shared goes on the left unless a Left axis is there, then outside it
    const onSide = { left: 0, right: 0 };
    const placed = axisGroups.map(g => g.side === "right" ? "right" : "left");
    // Left takes the inner place
    const offsets = [];
    for (const i of [...axisGroups.keys()].sort((a, b) => (axisGroups[a].side === "shared") - (axisGroups[b].side === "shared"))) {
      offsets[i] = 52 * onSide[placed[i]]++;
    }

    const yAxes = axisGroups.map((g, i) => {
      const b = axisBounds[i];
      const ax = {
        type: "value",
        scale: true,
        axisLabel: this.yLabel(10),
        min: b ? b.min : undefined,
        max: b ? b.max : undefined,
        splitLine: { show: i === 0, lineStyle: { color: splitColor } }
      };
      if (count > 1) {
        ax.name = g.key;
        // ECharts keeps the name of an offset axis at the grid edge: stack it above
        ax.nameGap = offsets[i] ? 20 : 8;
        ax.nameTextStyle = { color: axisColor, fontSize: 10, fontFamily: "monospace" };
      }
      ax.position = placed[i];
      ax.offset = offsets[i];
      return ax;
    });

    this.styleHighlight(lines);
    this.apply({
      animation: false,
      grid: {
        left: (count > 1 ? 58 : 50) + (onSide.left > 1 ? 52 : 0),
        right: onSide.right ? 58 + (onSide.right - 1) * 52 + (zoomActive ? 28 : 0) : (zoomActive ? 32 : 12),
        top: count > 1 ? (offsets.some(Boolean) ? 34 : 22) : 10,
        bottom: zoomActive ? 48 : 24
      },
      tooltip: this.tooltipOption(lines, xMode),
      dataZoom: this.cardDataZoom(axisGroups.map((_, i) => i)),
      xAxis: this.xAxisOption({
        xMode,
        scale: this.relAxisScale(xMode, effXMin, effXMax),
        clipMin: clip.min,
        clipMax: clip.max,
        fontSize: 10,
        splitLine: { show: false }
      }),
      yAxis: yAxes,
      series
    }, lines, xMode, chartEl);
  }
}

// The grouped card list: mounts cards per expanded group and tracks which of
// them are near the viewport.
export class CardList {
  constructor(app) {
    this.app = app;
    this.cards = new Map(); // cardKey -> Card (mounted cards only)
    this.observer = new IntersectionObserver((entries) => this.onIntersect(entries), { rootMargin: "240px 0px" });
  }

  onIntersect(entries) {
    let newlyVisible = false;
    for (const entry of entries) {
      const card = this.cards.get(entry.target.dataset.cardKey);
      if (!card || card.el !== entry.target) continue; // stale notification
      if (entry.isIntersecting && !card.visible) newlyVisible = true;
      card.visible = entry.isIntersecting;
    }
    if (newlyVisible) this.app.loader.scheduleFetch();
  }

  visibleCards() {
    return [...this.cards.values()].filter(c => c.visible);
  }

  visibleTags() {
    return this.visibleCards().filter(c => c instanceof TagCard).map(c => c.tag);
  }

  visibleViewIds() {
    return this.visibleCards().filter(c => c instanceof ViewCard).map(c => c.viewId);
  }

  renderTagCards() {
    for (const c of this.visibleCards()) if (c instanceof TagCard) c.render();
  }

  renderViewCards() {
    for (const c of this.visibleCards()) if (c instanceof ViewCard) c.render();
  }

  renderVisible() {
    this.renderTagCards();
    this.renderViewCards();
  }

  // Every visible card that plots this tag
  renderForTag(tag) {
    for (const c of this.visibleCards()) if (c instanceof TagCard && c.tag === tag) c.render();
    for (const c of this.visibleCards()) if (c instanceof ViewCard && c.view?.tags.includes(tag)) c.render();
  }

  // Includes mounted cards outside the viewport
  syncHeaders(tag) {
    for (const c of this.cards.values()) if (c instanceof TagCard && c.tag === tag) c.syncHeader();
  }

  resizeTag(tag) {
    for (const c of this.visibleCards()) if (c instanceof TagCard && c.tag === tag) c.resize();
  }

  resizeAll() {
    for (const c of this.cards.values()) c.resize();
  }

  drop(cardKey) {
    const card = this.cards.get(cardKey);
    if (!card) return;
    card.destroyChart();
    this.cards.delete(cardKey);
  }

  // Pinned reorder swaps with the adjacent VISIBLE pinned tag (filters may
  // hide entries in between); hidden entries keep their positions.
  movePinned(tag, dir) {
    const store = this.app.store;
    const group = store.buildGroupedTags().find(g => g.id === "__pinned__");
    const vis = group ? group.tags : [];
    const vi = vis.indexOf(tag);
    const vj = vi + dir;
    if (vi < 0 || vj < 0 || vj >= vis.length) return;
    const arr = Array.from(store.pinned);
    const i = arr.indexOf(tag);
    const j = arr.indexOf(vis[vj]);
    if (i < 0 || j < 0) return;
    [arr[i], arr[j]] = [arr[j], arr[i]];
    store.pinned = new Set(arr);
    store.save();
    this.render();
  }

  render() {
    const { store, dom } = this.app;
    this.observer.disconnect();
    for (const key of [...this.cards.keys()]) this.drop(key);

    const groups = store.buildGroupedTags();
    const uniqueTagCount = new Set(groups.filter(g => g.id !== "__views__").flatMap(g => g.tags)).size;
    dom.statusSummary.textContent = `${store.runs.length} runs · ${uniqueTagCount} tags (${groups.length} groups)`;

    if (store.runs.length === 0) {
      dom.cardList.innerHTML = `<div class="empty-state">No runs with scalar events found under logdir.</div>`;
      return;
    }
    if (groups.length === 0) {
      dom.cardList.innerHTML = `<div class="empty-state">No tags match your filter.</div>`;
      return;
    }

    const isSearching = store.searchQuery.trim().length > 0;
    const frag = document.createDocumentFragment();
    for (const group of groups) {
      frag.appendChild(this.createGroup(group, isSearching || store.expandedGroups.has(group.id)));
    }
    dom.cardList.innerHTML = "";
    dom.cardList.appendChild(frag);
  }

  createGroup(group, isExpanded) {
    const store = this.app.store;
    const isViews = group.id === "__views__";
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

    // A card joins the poll/fetch set when the observer reports it inside the
    // viewport margin, so Expand All does not fetch every card at once.
    const mount = () => {
      if (body.childElementCount > 0) return;
      const mounted = [];
      for (const id of group.tags) {
        if (isViews && !store.views.some(v => v.id === id)) continue;
        const card = isViews ? new ViewCard(this.app, id) : new TagCard(this.app, group.id, id);
        this.cards.set(card.key, card);
        body.appendChild(card.el);
        mounted.push(card);
      }
      mounted.forEach(card => this.observer.observe(card.el));
      this.app.loader.scheduleFetch();
    };

    headerBtn.addEventListener("click", () => {
      const nowExpanded = !section.classList.contains("expanded");
      section.classList.toggle("expanded", nowExpanded);
      headerBtn.setAttribute("aria-expanded", String(nowExpanded));
      if (nowExpanded) {
        store.expandedGroups.add(group.id);
        mount();
      } else {
        store.expandedGroups.delete(group.id);
        for (const id of group.tags) this.drop(makeCardKey(group.id, id));
        body.innerHTML = "";
      }
      store.save();
    });

    section.appendChild(headerBtn);
    section.appendChild(body);
    if (isExpanded) mount();
    return section;
  }
}
