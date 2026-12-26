import { test } from "node:test";
import assert from "node:assert/strict";
import { formatSpeed } from "../../app/static/js/format.js";

test("speed is the average seconds per step", () => {
  const run = (steps, sec) => formatSpeed([[0, 1, 0, 0], [steps, 1, 0, sec]]);
  assert.equal(run(100, 3300), "33sec");
  assert.equal(run(100, 25), "0.25sec");
  assert.equal(run(0, 0), "—"); // a single point
});
