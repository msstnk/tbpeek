import { test } from "node:test";
import assert from "node:assert/strict";
import {
  alignedAxisScale, applyEMA, buildProtectedYs, computeBaseRangeBounds, computeYBoundsForXWindow,
  emaToSliderPos, nearestPointIndex, sliderPosToEma
} from "../../app/static/js/series-math.js";

test("EMA slider mapping round-trips", () => {
  assert.equal(sliderPosToEma(0), 0);
  assert.equal(sliderPosToEma(100), 0.999);
  assert.equal(emaToSliderPos(sliderPosToEma(50)), 50);
});

test("bias-corrected EMA", () => {
  const pts = [[1, 2], [2, 4]];
  assert.deepEqual(applyEMA(pts, 0), [2, 4]);
  const [first, second] = applyEMA(pts, 0.5);
  assert.equal(first, 2);
  assert.ok(Math.abs(second - 10 / 3) < 1e-12);
});

test("nearest point: ties go earlier, duplicates give the first", () => {
  const pts = [[0], [10], [10], [20]];
  assert.equal(nearestPointIndex(pts, 5, 0), 0);
  assert.equal(nearestPointIndex(pts, 12, 0), 1);
  assert.equal(nearestPointIndex(pts, 99, 0), 3);
});

test("rel axis uses clock-friendly intervals and a 1% end pad", () => {
  assert.deepEqual(alignedAxisScale(0, 3000, 600), { min: 0, max: 3030, interval: 600 });
  assert.equal(alignedAxisScale(5, 5, 60), null);
});

test("base range extends to at most twice the base span", () => {
  assert.deepEqual(computeBaseRangeBounds(0, 100, 50), { min: 0, max: 100 });
  assert.deepEqual(computeBaseRangeBounds(0, 100, 150), { min: 0, max: 150 });
  assert.deepEqual(computeBaseRangeBounds(0, 100, 900), { min: 0, max: 200 });
});

test("outlier clipping keeps the base run's recent values", () => {
  const data = Array.from({ length: 100 }, (_, i) => [i, i === 10 || i === 95 ? 100 : 1]);
  const list = [{ run: "base", visible: true, data }];
  const bounds = (mode) => computeYBoundsForXWindow(
    list, null, null, mode, buildProtectedYs(mode, list, null, null, null, "base"));
  assert.ok(bounds(0).max > 100);
  assert.ok(bounds(1).max > 100, "spike in the latest 30% is protected");
  data[95] = [95, 1];
  assert.ok(bounds(1).max < 2, "an old spike is clipped");
});
