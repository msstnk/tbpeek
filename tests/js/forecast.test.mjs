import { test } from "node:test";
import assert from "node:assert/strict";
import {
  computeForecastPoints, trendBuildInput, trendComputeChunks, trendFrameScale, trendTailRef
} from "../../app/static/js/forecast.js";

test("frame scale falls back from p90-p10 to std to 1", () => {
  assert.equal(trendFrameScale([0, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100]), 80);
  assert.ok(trendFrameScale([...Array(20).fill(0), 1]) > 0);
  assert.equal(trendFrameScale([3, 3, 3]), 1);
});

test("model input shape and mask cover whole patches", () => {
  const values = Array.from({ length: 64 }, (_, i) => i);
  const built = trendBuildInput(values, 16);
  assert.equal(built.x.length, 256 * 32 * 2);
  assert.equal(built.numPatches, 2);
  assert.deepEqual(Array.from(built.mask.slice(0, 3)), [1, 1, 0]);
  assert.equal(built.mean, 31.5);
});

test("tail reference averages the last horizon/8 values", () => {
  assert.equal(trendTailRef([0, 0, 2, 4], 16), 3);
});

test("chunks are stepped over the horizon with a centred band", () => {
  const points = Array.from({ length: 100 }, (_, i) => [i, 1, 0, i]);
  const q = Array.from({ length: 4 }, () => [-4, -3, -2, -1, 0, 1, 2, 3, 4]);
  const out = trendComputeChunks(points, q, new Float64Array(100), 1, 2);
  assert.equal(out.chunks.length, 4);
  assert.equal(out.line.length, 8);
  assert.equal(out.line[0].step, 100);
  assert.equal(out.line.at(-1).step, 125);
  assert.equal(out.bandHiPts[0].value - out.bandLoPts[0].value, 8);
});

test("power-law fallback starts at the last point and needs 20 points", () => {
  const data = Array.from({ length: 40 }, (_, i) => [i + 1, 1 / (i + 1)]);
  const { points } = computeForecastPoints(data);
  assert.deepEqual(points[0], data.at(-1));
  assert.equal(points.length, 25);
  assert.equal(computeForecastPoints(data.slice(0, 19)), null);
});
