import test from "node:test";
import assert from "node:assert/strict";
import { subWindow } from "../../app/static/js/mouse.js";

test("subWindow cuts the dragged part out of the current window", () => {
  assert.deepEqual(subWindow({ start: 20, end: 60 }, 0.75, 0.25), { start: 30, end: 50 });
  assert.deepEqual(subWindow({ start: 0, end: 100 }, -0.5, 1.5), { start: 0, end: 100 });
});
