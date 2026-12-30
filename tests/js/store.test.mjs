import { test } from "node:test";
import assert from "node:assert/strict";
import { Store } from "../../app/static/js/store.js";

function makeStore(storage = new Map()) {
  const store = new Store({
    storage: { getItem: (k) => storage.get(k) ?? null, setItem: (k, v) => storage.set(k, v) }
  });
  store.runs = [{ run: "new,run" }, { run: "old" }];
  store.tags = [{ tag: "val/loss", runs: ["new,run", "old"] }, { tag: "lr", runs: ["old"] }];
  return { store, storage };
}

function fill(store) {
  store.load();
  store.globalRuns = ["old"];
  store.pinned = new Set(["val/loss"]);
  store.ema = 0.9;
  store.views = [{ id: "v1", name: "損失", tags: ["val/loss"], axes: {} }];
  store.hiddenRuns.add("old");
  store.save();
}

test("state restores from storage", () => {
  const a = makeStore();
  fill(a.store);
  const b = makeStore(a.storage).store;
  b.load();
  assert.equal(b.baseRun, "new,run");
  assert.deepEqual(b.globalRuns, ["old"]);
  assert.deepEqual([...b.pinned], ["val/loss"]);
  assert.equal(b.ema, 0.9);
  assert.equal(b.views[0].name, "損失");
  assert.deepEqual([...b.hiddenRuns], ["old"]);
});

test("displayed runs, grouping and z order", () => {
  const { store } = makeStore();
  store.load();
  store.tagFilter = "none";
  store.pinned.add("lr");
  store.A["val/loss"] = ["old", "new,run"];
  assert.deepEqual(store.getDisplayedRuns("val/loss"), ["new,run", "old"]);
  assert.deepEqual(store.buildGroupedTags().map(g => g.id), ["__pinned__", "val", "other"]);
  assert.ok(store.runZIndex("new,run", "val/loss") > store.runZIndex("old", "val/loss"));
});

test("base range zoom uses the card's X mode and every plotted tag", () => {
  const { store } = makeStore();
  store.baseRun = "old";
  // rows: [step, value, wall_time, rel_time]
  store.seriesCache.set(store.cacheKey("old", "val/loss"), [[0, 1, 0, 0], [100, 1, 0, 50]]);
  store.seriesCache.set(store.cacheKey("old", "lr"), [[0, 1, 0, 0], [400, 1, 0, 100]]);
  assert.deepEqual(store.computeBaseRangeZoom(["val/loss", "lr"], "step"), { start: 0, end: 25 });
  assert.deepEqual(store.computeBaseRangeZoom(["val/loss", "lr"], "rel"), { start: 0, end: 50 });
  assert.deepEqual(store.computeBaseRangeZoom(["val/loss"], "step"), { start: 0, end: 100 });
});

test("a run's line style is saved, and Auto clears it", () => {
  const a = makeStore();
  fill(a.store);
  a.store.setLineStyle("old", "dashed", "2");
  a.store.save();
  const b = makeStore(a.storage).store;
  b.load();
  assert.equal(b.lineType("old"), "dashed");
  assert.equal(b.lineWidth("old"), 2);
  b.setLineStyle("old", "solid", "");
  assert.equal(b.lineStyles.size, 0);
  assert.equal(b.lineType("old"), "solid");
});

test("halo is a solid line with an edge, and is saved", () => {
  const a = makeStore();
  fill(a.store);
  a.store.setLineStyle("old", "halo", 2);
  a.store.save();
  const b = makeStore(a.storage).store;
  b.load();
  assert.equal(b.lineKind("old"), "halo");
  assert.equal(b.lineType("old"), "solid");
  assert.ok(b.hasHalo("old") && !b.hasHalo("new,run"));
});

test("blocked site data does not stop the app", () => {
  Object.defineProperty(globalThis, "localStorage", { configurable: true, get() { throw new Error("SecurityError"); } });
  const store = new Store();
  store.load();
  store.save();
});

test("dragging reorders runs under a fixed Base, and the order is saved", () => {
  const a = makeStore();
  a.store.runs = ["base", "a", "b"].map(run => ({ run }));
  a.store.load();
  a.store.globalRuns = ["a", "b"];
  a.store.moveRun("lr", "b", "a");
  a.store.moveRun("lr", "b", "base"); // cannot pass the Base
  assert.deepEqual(a.store.getDisplayedRuns("lr"), ["base", "b", "a"]);
  assert.ok(a.store.runZIndex("b", "lr") > a.store.runZIndex("a", "lr"));
  a.store.save();
  const b = makeStore(a.storage).store;
  b.runs = a.store.runs;
  b.load();
  b.globalRuns = ["a", "b"];
  assert.deepEqual(b.getDisplayedRuns("lr"), ["base", "b", "a"]);
});

test("the picked branch keys the cache, is saved, and the default keeps following", () => {
  const branches = [{ id: 1 }, { id: 2 }];
  const a = makeStore();
  a.store.runMap = new Map([["old", { run: "old", branches, default_branch: 2 }]]);
  a.store.load();
  assert.equal(a.store.cacheKey("old", "lr"), "old\x002\x00lr");
  a.store.seriesCache.set(a.store.cacheKey("old", "lr"), [[1, 1, 0, 0]]);
  a.store.setBranch("old", 1);
  assert.equal(a.store.seriesCache.size, 0);
  assert.equal(a.store.cacheKey("old", "lr"), "old\x001\x00lr");
  assert.equal(a.store.displayName("old"), "old #1");
  a.store.save();
  const b = makeStore(a.storage).store;
  b.runMap = a.store.runMap;
  b.load();
  assert.equal(b.selectedBranch("old"), 1);
  b.setBranch("old", 2);
  b.runMap.get("old").default_branch = 3;
  b.runMap.get("old").branches.push({ id: 3 });
  assert.equal(b.selectedBranch("old"), 3);
});
