import { test } from "node:test";
import assert from "node:assert/strict";
import { defaultSettings, loadSettings, saveSettings } from "../../app/static/js/settings.js";

const memory = (value = null) => {
  let v = value;
  return { getItem: () => v, setItem: (_k, next) => { v = next; } };
};

test("settings round-trip", () => {
  const storage = memory();
  saveSettings(storage, { ...defaultSettings(), halo: true, widthBase: 3 });
  assert.equal(loadSettings(storage).halo, true);
  assert.equal(loadSettings(storage).widthBase, 3);
});

test("broken or out-of-range stored values fall back or clamp", () => {
  assert.deepEqual(loadSettings(memory("{not json")), defaultSettings());
  const loaded = loadSettings(memory(JSON.stringify({ pollSec: 0, maxPoints: 1e9, halo: "yes", widthBase: null })));
  assert.equal(loaded.pollSec, 5);
  assert.equal(loaded.maxPoints, 50000);
  assert.equal(loaded.halo, false);
  assert.equal(loaded.widthBase, 1.5);
});
