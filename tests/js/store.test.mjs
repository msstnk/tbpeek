import { test } from "node:test";
import assert from "node:assert/strict";
import { Store } from "../../app/static/js/store.js";
import { packSession, unpackSession } from "../../app/static/js/url-state.js";

function makeStore(search = "", storage = new Map()) {
  const location = { pathname: "/", search };
  const store = new Store({
    location,
    history: { replaceState: (_s, _t, url) => { location.search = url.slice(1); } },
    storage: { getItem: (k) => storage.get(k) ?? null, setItem: (k, v) => storage.set(k, v) }
  });
  store.runs = [{ run: "new,run" }, { run: "old" }];
  store.tags = [{ tag: "val/loss", runs: ["new,run", "old"] }, { tag: "lr", runs: ["old"] }];
  return { store, location, storage };
}

function fill(store) {
  store.load();
  store.globalRuns = ["old"];
  store.pinned = new Set(["val/loss"]);
  store.ema = 0.9;
  store.views = [{ id: "v1", name: "損失", tags: ["val/loss"], ownAxes: [] }];
  store.legendHidden.set("val/loss", new Set(["old"]));
  store.save();
}

test("state restores from the URL and from storage", () => {
  const a = makeStore();
  fill(a.store);
  for (const b of [makeStore(a.location.search), makeStore("", a.storage)]) {
    b.store.load();
    assert.equal(b.store.baseRun, "new,run");
    assert.deepEqual(b.store.globalRuns, ["old"]);
    assert.deepEqual([...b.store.pinned], ["val/loss"]);
    assert.equal(b.store.ema, 0.9);
    assert.equal(b.store.views[0].name, "損失");
    assert.deepEqual([...b.store.legendHidden.get("val/loss")], ["old"]);
  }
});

test("displayed runs, grouping and z order", () => {
  const { store } = makeStore();
  store.load();
  store.tagFilter = "none";
  store.pinned.add("lr");
  store.A["val/loss"] = ["old", "new,run"];
  assert.deepEqual(store.getDisplayedRuns("val/loss"), ["new,run", "old"]);
  assert.deepEqual(store.buildGroupedTags().map(g => g.id), ["__pinned__", "val", "other"]);
  assert.ok(store.runZIndex("new,run") > store.runZIndex("old"));
});

test("base range zoom uses the card's X mode and every plotted tag", () => {
  const { store } = makeStore();
  store.baseRun = "old";
  // rows: [step, value, wall_time, rel_time]
  store.seriesCache.set("old\0val/loss", [[0, 1, 0, 0], [100, 1, 0, 50]]);
  store.seriesCache.set("old\0lr", [[0, 1, 0, 0], [400, 1, 0, 100]]);
  assert.deepEqual(store.computeBaseRangeZoom(["val/loss", "lr"], "step"), { start: 0, end: 25 });
  assert.deepEqual(store.computeBaseRangeZoom(["val/loss", "lr"], "rel"), { start: 0, end: 50 });
  assert.deepEqual(store.computeBaseRangeZoom(["val/loss"], "step"), { start: 0, end: 100 });
});

test("the compact URL keeps every piece of view state", () => {
  const { store, location } = makeStore();
  const odd = "val/a,b;c:d&e=f #%";
  store.runs = [{ run: "new,run" }, { run: "old" }];
  store.tags = [{ tag: odd, runs: ["old"] }, { tag: "lr", runs: ["old"] }];
  store.load();
  Object.assign(store, { globalRuns: ["old"], ema: 0.9, outlierMode: 2, baseRangeOnly: true, tagFilter: "none" });
  store.pinned = new Set(["lr", odd]);
  store.collapsedTags.add("lr");
  store.legendExpanded.add(odd);
  store.forecastTags.add(odd);
  store.cardHeightScale.set("lr", 1.5);
  store.A[odd] = ["old"];
  store.legendHidden.set("lr", new Set(["new,run"]));
  store.expandedGroups = new Set(["__pinned__", "__views__", "other"]);
  store.colorOverrides.set("old", "#ff0000");
  store.views = [{ id: "v1", name: "損失; A,B", tags: [odd, "lr"], ownAxes: ["lr"] }];
  store.viewUi.set("v1", { xMode: "rel", heightScale: 2, legendExpanded: true, collapsed: false });
  store.viewHidden.set("v1", new Set(["lr\0old"]));
  store.save();
  assert.match(location.search, /^\?session=[\w-]+$/);
  const query = unpackSession(location.search.slice("?session=".length));
  assert.match(query, /^u=[\w-]{6},[\w-]{6}&/);
  assert.ok(!query.includes("new") && !query.includes("t=lr"), "run and tag names stay out of the URL");
  assert.match(query, /^[\w./\-=&,;:@$]*$/, "no % ? # or spaces");

  const other = makeStore(location.search).store;
  other.runs = store.runs;
  other.tags = store.tags;
  other.load();
  for (const key of ["baseRun", "globalRuns", "A", "pinned", "ema", "outlierMode", "baseRangeOnly", "tagFilter",
    "collapsedTags", "legendExpanded", "forecastTags", "cardHeightScale", "legendHidden", "expandedGroups",
    "colorOverrides", "views", "viewUi", "viewHidden"]) {
    assert.deepEqual(other[key], store[key], key);
  }
});

test("links in the old format still load, and junk is ignored", () => {
  const b64 = (v) => Buffer.from(JSON.stringify(v)).toString("base64url");
  const old = makeStore(`?b=old&g=${b64(["new,run"])}&ema=0.500&ui=${b64({ l: ["lr"] })}`).store;
  old.load();
  assert.equal(old.baseRun, "old");
  assert.deepEqual(old.globalRuns, ["new,run"]);
  assert.equal(old.ema, 0.5);
  assert.deepEqual([...old.legendExpanded], ["lr"]);

  const junk = makeStore("?u=%E0%A4%A&b=9&g=x&t=;p;7&v=;;").store;
  junk.load();
  assert.equal(junk.baseRun, "new,run");
  assert.deepEqual(junk.globalRuns, []);
});

test("an unreadable session falls back to stored state", () => {
  const a = makeStore();
  fill(a.store);
  const b = makeStore("?session=1!!!", a.storage).store;
  b.load();
  assert.deepEqual(b.globalRuns, ["old"]);
  assert.equal(unpackSession(packSession("e=0.5")), "e=0.5");
  assert.equal(unpackSession(Buffer.from([0xff, 0x00, 0x12]).toString("base64url")), null);
});

test("a compact link with tag names spelled out still loads", () => {
  const { store } = makeStore("?u=&t=val/loss;l&t=lr;c");
  store.load();
  assert.deepEqual([...store.legendExpanded], ["val/loss"]);
  assert.deepEqual([...store.collapsedTags], ["lr"]);
});

test("a run's line style survives the URL, and Auto clears it", () => {
  const a = makeStore();
  fill(a.store);
  a.store.setLineStyle("old", "dashed", "2");
  a.store.save();
  const b = makeStore(a.location.search).store;
  b.load();
  assert.equal(b.lineType("old"), "dashed");
  assert.equal(b.lineWidth("old"), 2);
  b.setLineStyle("old", "solid", "");
  assert.equal(b.lineStyles.size, 0);
  assert.equal(b.lineType("old"), "solid");
});
