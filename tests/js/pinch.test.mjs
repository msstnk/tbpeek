import { test } from "node:test";
import assert from "node:assert/strict";
import { classify, gestureZoom } from "../../app/static/js/pinch.js";

const rect = { left: 0, bottom: 100, width: 100, height: 100 };
const full = { start: 0, end: 100 };
const half = { start: 25, end: 75 };
const two = [[40, 50], [60, 50]];

test("two fingers are read as a pinch or a swipe", () => {
  assert.equal(classify(two, [[38, 50], [62, 50]]), null);
  assert.equal(classify(two, [[25, 50], [75, 50]]), "pinch");
  assert.equal(classify(two, [[40, 50], [90, 50]]), "pinch"); // one finger resting
  assert.equal(classify(two, [[70, 55], [90, 55]]), "swipeX");
  assert.equal(classify(two, [[42, 20], [62, 20]]), "swipeY");
});

test("a pinch zooms both axes, and back out within 0..100", () => {
  const zoomIn = gestureZoom("pinch", two, [[30, 50], [70, 50]], full, full, rect);
  assert.deepEqual(zoomIn, { x: half, y: half });
  const zoomOut = gestureZoom("pinch", two, [[49, 50], [51, 50]], half, half, rect);
  assert.deepEqual(zoomOut, { x: full, y: full });
});

test("a swipe zooms its own axis: right and up zoom in", () => {
  const right = gestureZoom("swipeX", two, [[90, 50], [110, 50]], full, half, rect);
  assert.deepEqual(right, { x: half, y: half });
  const up = gestureZoom("swipeY", two, [[40, 0], [60, 0]], half, full, rect);
  assert.deepEqual(up, { x: half, y: half });
});

test("panning follows the finger", () => {
  const { x, y } = gestureZoom("pan", [[40, 60]], [[60, 40]], half, half, rect);
  assert.deepEqual(x, { start: 15, end: 65 });
  assert.deepEqual(y, { start: 15, end: 65 });
});
