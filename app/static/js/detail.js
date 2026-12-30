// Fullscreen detail modal (X + Y zoom sliders, X-zoom auto Y-rescale).
import { applyEMA } from "./series-math.js";
import { ChartPanel, FULL_ZOOM } from "./chart-panel.js";
import { hideTouchTip } from "./tooltip.js";

export class DetailModal extends ChartPanel {
  constructor(app) {
    super(app);
    this.zoomPrefix = "det";
    this.highlightSize = 10;
    this.tag = null;
    this.xZoom = FULL_ZOOM();
    this.yZoom = FULL_ZOOM();
  }

  getXZoom() { return this.xZoom; }
  setXZoom(z) { this.xZoom = z; }
  setYZoom(z) { this.yZoom = z; }
  getYZoom() { return this.yZoom; }
  // The modal has no unzoomed mode: a right click resets the zoom
  toggleZoom() { this.app.dom.detailResetZoomBtn.click(); }
  autoRescaleY() { return this.app.dom.detailYScale.value === "auto" && !!this.dataCache; }

  bind() {
    const { dom } = this.app;
    dom.detailCloseBtn.addEventListener("click", () => this.close());
    dom.detailResetZoomBtn.addEventListener("click", () => {
      this.xZoom = FULL_ZOOM();
      this.yZoom = FULL_ZOOM();
      this.render();
    });
    dom.detailYScale.addEventListener("change", () => {
      this.showManualInputs(dom.detailYScale.value === "manual");
      this.render();
    });
    for (const el of [dom.detailXAxis, dom.detailYMin, dom.detailYMax, dom.detailStepMin, dom.detailStepMax, dom.detailShowRaw]) {
      el.addEventListener("change", () => this.render());
    }
  }

  showManualInputs(manual) {
    const { dom } = this.app;
    dom.detailYMin.style.display = manual ? "" : "none";
    dom.detailYMax.style.display = manual ? "" : "none";
  }

  isOpen() {
    return this.app.dom.detailModal.classList.contains("open");
  }

  open(tag) {
    const { dom, store } = this.app;
    this.tag = tag;
    this.xZoom = FULL_ZOOM();
    this.yZoom = FULL_ZOOM();
    dom.detailTitle.textContent = tag;
    dom.detailXAxis.value = store.cardXMode.get(tag) || "step";
    dom.detailYScale.value = "auto";
    this.showManualInputs(false);
    dom.detailYMin.value = "";
    dom.detailYMax.value = "";
    dom.detailStepMin.value = "";
    dom.detailStepMax.value = "";
    dom.detailShowRaw.checked = true;
    dom.detailModal.classList.add("open");

    if (window.echarts) {
      this.destroyChart();
      this.initChart(dom.detailChart);
    }
    this.app.loader.scheduleFetch();
  }

  close() {
    hideTouchTip();
    this.app.dom.detailModal.classList.remove("open");
    this.tag = null;
    this.destroyChart();
  }

  render() {
    if (!this.tag || !this.chart) return;
    const { dom, store } = this.app;
    const tag = this.tag;
    const runs = store.getDisplayedRuns(tag);
    const baseRun = store.baseRun;
    const xMode = dom.detailXAxis.value;
    const yMode = dom.detailYScale.value;
    const numberIn = (input) => input.value !== "" ? parseFloat(input.value) : null;
    const yMin = numberIn(dom.detailYMin);
    const yMax = numberIn(dom.detailYMax);
    const stepMin = numberIn(dom.detailStepMin);
    const stepMax = numberIn(dom.detailStepMax);
    const showRaw = dom.detailShowRaw.checked && store.ema > 0;
    const { axisColor, splitColor } = this.theme();

    const mapX = (p) => {
      if (xMode === "wall") return p[2] * 1000;
      if (xMode === "rel") return p[3];
      return p[0];
    };

    const clip = store.baseRangeOnly
      ? this.baseRangeClip(tag, runs, mapX, (r) => store.hiddenRuns.has(r))
      : { min: null, max: null };

    const series = [];
    const seriesList = [];
    let baseLatestY = null;
    let xMin = Infinity;
    let xMax = -Infinity;

    for (const run of runs) {
      // Unlike the cards, filter first and smooth what is left
      const filtered = store.series(run, tag).filter(p => {
        if (stepMin !== null && p[0] < stepMin) return false;
        if (stepMax !== null && p[0] > stepMax) return false;
        if (yMode === "log" && p[1] <= 0) return false;
        const xVal = mapX(p);
        if (clip.min !== null && xVal < clip.min) return false;
        if (clip.max !== null && xVal > clip.max) return false;
        return true;
      });
      const smoothed = applyEMA(filtered, store.ema);
      const color = store.runColor(run);
      const isBase = run === baseRun;
      const isVisible = !store.hiddenRuns.has(run);

      const data = filtered.map((p, idx) => {
        const xv = mapX(p);
        if (xv < xMin) xMin = xv;
        if (xv > xMax) xMax = xv;
        return [xv, smoothed[idx], p[0], p[3], p[1]]; // [x, yEma, step, rel, raw]
      });
      if (isBase && smoothed.length > 0 && isVisible) baseLatestY = smoothed[smoothed.length - 1];
      seriesList.push({ visible: isVisible, run, data });

      if (showRaw && isVisible) {
        series.push({
          name: `${run} (raw)`,
          type: "line",
          z: store.runZIndex(run, tag) - 1,
          showSymbol: false,
          silent: true,
          lineStyle: { width: 1, opacity: store.settings.rawOpacity, color },
          itemStyle: { color },
          data: filtered.map(p => [mapX(p), p[1]])
        });
      }
      if (isVisible && store.hasHalo(run)) series.push(this.haloSeries(run, store.runZIndex(run, tag) - 1, data));
      series.push({
        name: run,
        type: "line",
        z: store.runZIndex(run, tag),
        showSymbol: filtered.length === 1,
        symbolSize: 6,
        lineStyle: { width: store.lineWidth(run), color, type: store.lineType(run) },
        itemStyle: { color },
        data
      });
    }

    const lines = series.filter(s => !s.silent);
    const effXMin = clip.min !== null ? clip.min : (Number.isFinite(xMin) ? xMin : null);
    const effXMax = clip.max !== null ? clip.max : (Number.isFinite(xMax) ? xMax : null);
    // While X-zoomed, Y bounds cover the zoom window (as the datazoom handler
    // does), or a re-render from a poll or EMA change would snap Y back.
    const win = this.zoomWindow(effXMin, effXMax, this.xZoom);
    const relScale = this.relAxisScale(xMode, effXMin, effXMax);
    const axis = { seriesList, baseLatestY };
    this.dataCache = { xMin: effXMin, xMax: effXMax, axes: [axis] };
    const yBounds = yMode === "auto" ? this.yBounds(axis, win) : null;
    const manual = (v, fallback) => yMode === "manual" && Number.isFinite(v) ? v : fallback;

    this.styleHighlight(lines);
    this.chart.setOption(
      {
        animation: false,
        grid: { left: 56, right: 38, top: 36, bottom: 60 },
        tooltip: this.tooltipOption(lines, xMode),
        legend: {
          type: "scroll",
          top: 2,
          formatter: (run) => store.displayName(run),
          textStyle: { color: axisColor, fontSize: 11 },
          data: runs,
          selected: Object.fromEntries(runs.map(r => [r, !store.hiddenRuns.has(r)]))
        },
        dataZoom: this.dataZoomOption(this.xZoom, this.yZoom, 0,
          { height: 26, bottom: 8 },
          { width: 24, right: 6, top: 36, bottom: 60 }),
        xAxis: this.xAxisOption({
          xMode,
          scale: relScale,
          clipMin: clip.min,
          clipMax: clip.max,
          fontSize: 11,
          splitLine: { lineStyle: { color: splitColor } }
        }),
        yAxis: {
          type: yMode === "log" ? "log" : "value",
          scale: yMode !== "linear",
          min: manual(yMin, yBounds ? yBounds.min : undefined),
          max: manual(yMax, yBounds ? yBounds.max : undefined),
          axisLabel: this.yLabel(11),
          splitLine: { lineStyle: { color: splitColor } }
        },
        series
      },
      { notMerge: true }
    );

    this.chart.off("legendselectchanged");
    this.chart.on("legendselectchanged", (params) => {
      for (const r of runs) {
        if (params.selected?.[r] === false) store.hiddenRuns.add(r);
        else store.hiddenRuns.delete(r);
      }
      this.app.refreshRuns();
    });
    this.bindPointer(lines, xMode, dom.detailChart);
  }
}
