// Base class for the three chart render paths (tag card, view card, detail
// modal): chart lifetime, dataZoom with Y auto-rescale, axes, tooltip and
// the nearest-point highlight.
import { formatNumber, formatRelHm, formatStep } from "./format.js";
import { bindMouse } from "./mouse.js";
import { bindPinch } from "./pinch.js";
import {
  alignedAxisScale, buildProtectedYs, computeBaseRangeBounds, computeYBoundsForXWindow, nearestPointIndex
} from "./series-math.js";
import {
  buildTooltipHtml, buildTooltipRows, hideTouchTip, installTooltipClickToggle,
  isNarrowViewport, resetTooltip, showTouchTip, tooltipState
} from "./tooltip.js";

const HOVER_MS = 100;
export const FULL_ZOOM = () => ({ start: 0, end: 100 });

export class ChartPanel {
  constructor(app) {
    this.app = app;
    this.chart = null;
    this.dataCache = null; // {xMin, xMax, axes:[{seriesList, baseLatestY}]} for Y rescaling
    this.zoomPrefix = "dz";
    this.highlightSize = 9;
  }

  // ---- hooks ----
  zoomActive() { return true; }
  autoRescaleY() { return true; }
  getXZoom() { throw new Error("not implemented"); }
  getYZoom() { throw new Error("not implemented"); }
  setXZoom() { throw new Error("not implemented"); }
  setYZoom() { throw new Error("not implemented"); }
  toggleZoom() { throw new Error("not implemented"); }
  // yAxis patch for a datazoom rescale; null = leave the chart alone
  yAxisPatch([b]) { return b ? { min: b.min, max: b.max } : null; }
  tooltipRows(lines, axisX, xMode) {
    const store = this.app.store;
    return buildTooltipRows(lines, axisX, xMode, store.baseRun, (r) => store.runColor(r));
  }

  // ---- lifetime ----
  initChart(el) {
    this.chart = echarts.init(el, null, { renderer: "canvas" });
    installTooltipClickToggle(this.chart);
    this.chart.on("datazoom", () => this.onDataZoom());
    if (!el.dataset.pinch) bindMouse(el, this); // bindPinch marks a bound box
    bindPinch(el, this);
  }

  // Whether a pinch can start (subclasses switch zoom mode on first)
  beginPinch() {
    if (!this.chart) return false;
    hideTouchTip();
    return true;
  }

  // Set both zoom windows from outside the sliders (pinch). The Y limits stay
  // put while the fingers move.
  applyZoom(x, y) {
    this.setXZoom(x);
    this.setYZoom(y);
    this.pushZoom(x, y, false);
  }

  // Fingers lifted: refit Y to the X window, unless the user zoomed Y
  endPinch() {
    const y = this.getYZoom();
    if (this.chart && y.start <= 0.05 && y.end >= 99.95) this.pushZoom(this.getXZoom(), y, true);
  }

  // Send the windows to the chart, refitting the Y range to the X window
  pushZoom(x, y, refit = true) {
    const c = this.dataCache;
    const patch = {};
    if (refit && this.autoRescaleY() && c && Number.isFinite(c.xMin) && Number.isFinite(c.xMax)) {
      const win = this.zoomWindow(c.xMin, c.xMax, x);
      const yAxis = this.yAxisPatch(c.axes.map(a => this.yBounds(a, win, x)));
      if (yAxis) patch.yAxis = yAxis;
    }
    const p = this.zoomPrefix;
    patch.dataZoom = [
      { id: `${p}_x_in`, start: x.start, end: x.end },
      { id: `${p}_x_sl`, start: x.start, end: x.end },
      { id: `${p}_y_sl`, start: y.start, end: y.end }
    ];
    this.chart.setOption(patch);
  }

  destroyChart() {
    if (this.chart) this.chart.dispose();
    this.chart = null;
    this.dataCache = null;
  }

  resize() {
    if (this.chart) this.chart.resize();
  }

  onDataZoom() {
    if (!this.chart || !this.zoomActive()) return;
    const opt = this.chart.getOption();
    if (!opt || !opt.dataZoom) return;
    const find = (key) => opt.dataZoom.find(d => d[key] === 0 || (Array.isArray(d[key]) && d[key][0] === 0));
    const dzX = find("xAxisIndex");
    const dzY = find("yAxisIndex");
    const prevX = this.getXZoom();
    const nextX = dzX ? { start: dzX.start ?? 0, end: dzX.end ?? 100 } : prevX;
    const xChanged = Math.abs(nextX.start - prevX.start) > 0.05 || Math.abs(nextX.end - prevX.end) > 0.05;
    this.setXZoom(nextX);

    if (xChanged && this.autoRescaleY()) {
      // Auto-rescale Y to min/max of the newly zoomed X window
      this.setYZoom(FULL_ZOOM());
      const c = this.dataCache;
      if (!c || !Number.isFinite(c.xMin) || !Number.isFinite(c.xMax)) return;
      const win = this.zoomWindow(c.xMin, c.xMax, nextX);
      const yAxis = this.yAxisPatch(c.axes.map(a => this.yBounds(a, win, nextX)));
      if (!yAxis) return;
      const p = this.zoomPrefix;
      this.chart.setOption({
        yAxis,
        dataZoom: [
          { id: `${p}_x_in`, start: nextX.start, end: nextX.end },
          { id: `${p}_x_sl`, start: nextX.start, end: nextX.end },
          { id: `${p}_y_sl`, start: 0, end: 100 }
        ]
      });
    } else if (dzY) {
      this.setYZoom({ start: dzY.start ?? 0, end: dzY.end ?? 100 });
    }
  }

  // ---- ranges ----
  theme() {
    const dark = !!(window.matchMedia && window.matchMedia("(prefers-color-scheme: dark)").matches);
    return {
      dark,
      axisColor: dark ? "#94a3b8" : "#64748b",
      splitColor: dark ? "rgba(148,163,184,0.16)" : "rgba(100,116,139,0.16)"
    };
  }

  // Base Range clip of one tag: {min, max}, or nulls when the base run has no data
  baseRangeClip(tag, runs, xOf, isHidden) {
    const store = this.app.store;
    const basePts = store.baseRun ? store.series(store.baseRun, tag) : [];
    if (basePts.length === 0) return { min: null, max: null };
    const baseMax = xOf(basePts[basePts.length - 1]);
    let refMax = baseMax;
    for (const r of runs) {
      if (isHidden(r)) continue;
      const rp = store.series(r, tag);
      if (rp.length > 0) refMax = Math.max(refMax, xOf(rp[rp.length - 1]));
    }
    return computeBaseRangeBounds(xOf(basePts[0]), baseMax, refMax, store.settings.baseRangeExtra);
  }

  // The X window the zoom percentages select out of [min, max]
  zoomWindow(min, max, zoom) {
    if (!zoom || !Number.isFinite(min) || !Number.isFinite(max) || !(max > min)) return { min, max };
    const span = max - min;
    return { min: min + span * (zoom.start / 100), max: min + span * (zoom.end / 100) };
  }

  // axis.overlay: {points, xMin, xMax} drawn past the data (the forecast); the
  // range widens to keep the part inside the zoom window on screen
  yBounds(axis, win, zoom) {
    const store = this.app.store;
    const pYs = buildProtectedYs(store.outlierMode, axis.seriesList, axis.baseLatestY, win.min, win.max,
      store.baseRun, store.settings.outlierRecent, store.settings.outlierMargin);
    const bounds = computeYBoundsForXWindow(axis.seriesList, win.min, win.max, store.outlierMode, pYs);
    if (!bounds || !axis.overlay) return bounds;
    // The zoom percentages span the overlay's extent too, not only the data's
    const { points, xMin, xMax } = axis.overlay;
    const shown = this.zoomWindow(xMin, xMax, zoom);
    let { min, max } = bounds;
    for (const [x, y] of points) {
      if (!Number.isFinite(y) || (shown.min !== null && x < shown.min) || (shown.max !== null && x > shown.max)) continue;
      if (y < min) min = y;
      if (y > max) max = y;
    }
    const pad = (max - min) * 0.05;
    return {
      min: min < bounds.min ? min - pad : bounds.min,
      max: max > bounds.max ? max + pad : bounds.max
    };
  }

  // Rel mode: align X ticks to 10m boundaries (1m when the span is under 1h)
  relAxisScale(xMode, min, max, extendTo = null) {
    if (xMode !== "rel") return null;
    if (extendTo !== null && Number.isFinite(max)) max = Math.max(max, extendTo);
    if (!Number.isFinite(min) || !Number.isFinite(max) || !(max > min)) return null;
    return alignedAxisScale(min, max, (max - min) < 3600 ? 60 : 600);
  }

  // ---- option parts ----
  xAxisOption({ xMode, scale, clipMin, clipMax, fontSize, splitLine }) {
    const { axisColor, splitColor } = this.theme();
    return {
      type: xMode === "wall" ? "time" : "value",
      scale: true,
      min: scale ? scale.min : (clipMin !== null ? clipMin : undefined),
      max: scale ? scale.max : (clipMax !== null ? clipMax : undefined),
      interval: scale ? scale.interval : undefined,
      axisLabel: {
        color: axisColor, fontSize, fontFamily: "monospace",
        formatter: xMode === "rel" ? (v) => formatRelHm(v) : undefined
      },
      axisLine: { lineStyle: { color: splitColor } },
      splitLine
    };
  }

  yLabel(fontSize) {
    return { color: this.theme().axisColor, fontSize, fontFamily: "monospace", formatter: (v) => formatNumber(v) };
  }

  dataZoomOption(xZoom, yZoom, yAxisIndex, xSlider, ySlider) {
    const p = this.zoomPrefix;
    // A plain drag selects a zoom box (mouse.js); on touch, panning is
    // hold-and-move (pinch.js)
    const touch = !!globalThis.matchMedia?.("(pointer: coarse)").matches;
    return [
      { id: `${p}_x_in`, moveOnMouseMove: touch ? false : "shift", type: "inside", xAxisIndex: 0, start: xZoom.start, end: xZoom.end, filterMode: "none" },
      { id: `${p}_x_sl`, type: "slider", xAxisIndex: 0, start: xZoom.start, end: xZoom.end, handleSize: "120%", ...xSlider },
      {
        id: `${p}_y_sl`, type: "slider", yAxisIndex, start: yZoom.start, end: yZoom.end,
        handleSize: "120%", showDetail: false, filterMode: "none", ...ySlider
      }
    ];
  }

  headerFor(xMode, axisX) {
    if (xMode === "wall") return new Date(axisX).toLocaleString();
    return xMode === "rel" ? `Rel. Time: ${formatRelHm(axisX)}` : `Step: ${formatStep(axisX)}`;
  }

  tooltipOption(lines, xMode) {
    const { dark } = this.theme();
    const narrow = isNarrowViewport();
    return {
      ...tooltipState(this.chart?.__tip), // survives the re-render of a poll
      trigger: "axis",
      confine: true,
      appendToBody: true,
      backgroundColor: narrow ? "transparent" : (dark ? "#1e293b" : "#ffffff"),
      borderColor: narrow ? "transparent" : (dark ? "#334155" : "#cbd5e1"),
      extraCssText: narrow ? "box-shadow:none;padding:0;" : "",
      textStyle: { color: dark ? "#f1f5f9" : "#0f172a", fontSize: 12, fontFamily: "monospace" },
      formatter: (params) => {
        if (!Array.isArray(params) || params.length === 0) return "";
        if (isNarrowViewport()) return ""; // content goes to the fixed touch panel
        const axisX = params[0].axisValue;
        return buildTooltipHtml(this.headerFor(xMode, axisX), this.tooltipRows(lines, axisX, xMode), this.app.store.ema > 0);
      }
    };
  }

  // Optional contrast edge drawn under the Base line
  haloSeries(run, z, data) {
    return {
      name: `${run} (halo)`,
      type: "line",
      z,
      showSymbol: false,
      silent: true,
      smooth: false,
      lineStyle: {
        width: this.app.store.settings.widthBase + 1,
        color: this.theme().dark ? "rgba(255,255,255,0.9)" : "rgba(15,23,42,0.45)",
        opacity: 0.9
      },
      emphasis: { focus: "none" },
      data
    };
  }

  // How a line series shows its point while highlighted; the line stays as is
  styleHighlight(lines) {
    const { dark } = this.theme();
    for (const s of lines) {
      s.symbol = "circle";
      s.symbolSize = this.highlightSize;
      s.emphasis = {
        focus: "none",
        scale: false,
        lineStyle: { width: s.lineStyle.width },
        itemStyle: { borderColor: dark ? "#1e293b" : "#fff", borderWidth: 2 }
      };
    }
  }

  // lines: the highlighted (non-raw, non-forecast) series of the current option
  bindPointer(lines, xMode, anchorEl) {
    const chart = this.chart;
    // Move the highlight at most every HOVER_MS, ending on the latest position.
    // Actions only restyle: unlike setOption they do not reprocess the series
    let axisX, shown, timer = null, last = 0, marked = [];
    const downplay = () => {
      if (marked.length > 0) chart.dispatchAction({ type: "downplay", batch: marked });
      marked = [];
    };
    const cancel = () => {
      clearTimeout(timer);
      timer = null;
    };
    this.cancelHover?.();
    this.cancelHover = cancel;
    const draw = () => {
      timer = null;
      if (chart.isDisposed() || axisX === shown) return;
      shown = axisX;
      last = performance.now();
      downplay();
      marked = lines
        .filter(s => s.data && s.data.length > 0)
        .map(s => ({ seriesName: s.name, dataIndex: nearestPointIndex(s.data, axisX, 0) }));
      if (marked.length > 0) chart.dispatchAction({ type: "highlight", batch: marked });
      if (isNarrowViewport() && chart.__tip !== 2) {
        showTouchTip(anchorEl, this.headerFor(xMode, axisX), this.tooltipRows(lines, axisX, xMode), this.app.store.ema > 0);
      }
    };
    chart.off("updateAxisPointer");
    chart.on("updateAxisPointer", (params) => {
      if (chart.__tip === 1 || !params.axesInfo || params.axesInfo.length === 0) return;
      axisX = params.axesInfo[0].value;
      timer ??= setTimeout(draw, Math.max(0, last + HOVER_MS - performance.now()));
    });
    chart.off("globalout");
    chart.on("globalout", () => {
      cancel();
      shown = undefined;
      downplay();
      resetTooltip(chart);
      hideTouchTip();
    });
  }
}

