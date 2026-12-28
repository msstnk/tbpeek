import { test } from "node:test";
import assert from "node:assert/strict";
import { formatSpeed, spreadColors } from "../../app/static/js/format.js";

test("speed is the average seconds per step", () => {
  const run = (steps, sec) => formatSpeed([[0, 1, 0, 0], [steps, 1, 0, sec]]);
  assert.equal(run(100, 3300), "33sec");
  assert.equal(run(100, 25), "0.25sec");
  assert.equal(run(0, 0), "—"); // a single point
});

test("spreadColors gives missing keys distinct colors and keeps the rest", () => {
  const out = spreadColors(["a", "b", "c"], { a: "#ff3333" }, () => 0);
  assert.equal(out.a, "#ff3333");
  assert.equal(new Set(Object.values(out)).size, 3);
  assert.equal(spreadColors(["a", "b", "c"], out), null);
});
