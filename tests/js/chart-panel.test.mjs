import { test } from "node:test";
import assert from "node:assert/strict";
import { ChartPanel } from "../../app/static/js/chart-panel.js";
import { Card } from "../../app/static/js/cards.js";
import { defaultSettings } from "../../app/static/js/settings.js";

test("the Y range widens to cover a forecast inside the zoom window", () => {
  const panel = new ChartPanel({ store: { outlierMode: 0, baseRun: "b", settings: defaultSettings() } });
  const data = [[0, 1], [50, 2], [100, 1]];
  const axis = { seriesList: [{ run: "b", visible: true, data }], baseLatestY: 1 };
  const win = { min: 0, max: 100 };
  const plain = panel.yBounds(axis, win, null);

  axis.overlay = { points: [[100, 1], [125, -3]], xMin: 0, xMax: 125 };
  const wide = panel.yBounds(axis, win, null);
  assert.ok(wide.min < -3);
  assert.equal(wide.max, plain.max);

  // zoomed to the first half, the forecast is off screen
  assert.deepEqual(panel.yBounds(axis, { min: 0, max: 50 }, { start: 0, end: 40 }),
    panel.yBounds({ ...axis, overlay: undefined }, { min: 0, max: 50 }));
});

test("a pinch leaves the Y limits alone until the fingers lift", () => {
  const patches = [];
  let x = { start: 0, end: 100 }, y = { start: 0, end: 100 };
  class Panel extends ChartPanel {
    getXZoom() { return x; }
    getYZoom() { return y; }
    setXZoom(z) { x = z; }
    setYZoom(z) { y = z; }
    yBounds() { return { min: 0, max: 1 }; }
    yAxisPatch(bounds) { return bounds; }
  }
  const panel = new Panel({ store: {} });
  panel.chart = { setOption: p => patches.push(p) };
  panel.dataCache = { xMin: 0, xMax: 10, axes: [{}] };
  panel.applyZoom({ start: 25, end: 75 }, y);
  assert.equal(patches.at(-1).yAxis, undefined);
  panel.endPinch();
  assert.ok(patches.at(-1).yAxis);
  panel.applyZoom(x, { start: 10, end: 90 });
  const sent = patches.length;
  panel.endPinch(); // Y was zoomed by hand: nothing to refit
  assert.equal(patches.length, sent);
});

test("zooming freezes the Y axis on what was shown, with the outliers in reach", () => {
  const store = {
    outlierMode: 2, ema: 0, baseRun: "a", settings: defaultSettings(),
    cardZoomActive: new Set(), cardYZoom: new Map(), cardYFrame: new Map(), selectedBranch: () => 1
  };
  const card = Object.create(Card.prototype, {
    app: { value: { store } }, key: { value: "k" }, baseRangeZoom: { value: () => null }
  });
  const data = Array.from({ length: 100 }, (_, i) => [i, i === 50 ? 1000 : i % 2]);
  const axes = () => [{ seriesList: [{ run: "b", visible: true, data }], baseLatestY: null }];
  const plain = card.yAxisBounds(axes(), 0, 99, "step").axes[0];
  assert.ok(plain.max < 1000);

  store.cardZoomActive.add("k");
  const zoomed = card.yAxisBounds(axes(), 0, 99, "step");
  assert.ok(zoomed.axes[0].max >= 1000);
  assert.ok(Math.abs(zoomed.shown[0].min - plain.min) < 1e-9);
  assert.ok(Math.abs(zoomed.shown[0].max - plain.max) < 1e-9);

  data.push([100, 5000]); // new data does not move the frozen axis
  assert.deepEqual(card.yAxisBounds(axes(), 0, 100, "step").axes, zoomed.axes);

  store.cardZoomActive.delete("k");
  card.yAxisBounds(axes(), 0, 100, "step");
  assert.equal(store.cardYZoom.size + store.cardYFrame.size, 0);
});
