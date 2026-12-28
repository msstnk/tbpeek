import { test } from "node:test";
import assert from "node:assert/strict";
import { DataLoader } from "../../app/static/js/data-loader.js";
import { Store } from "../../app/static/js/store.js";

const reply = (body, ok = true) => ({ ok, json: async () => structuredClone(body) });
const point = (step) => [step, step, 0, step];

// A loader over a fake server holding one run and one visible tag card
function setup() {
  const server = { points: [point(1), point(2)], fail: false, requests: [], metadataCalls: 0, defaultBranch: 1 };
  const fetch = async (url, init) => {
    if (url === "/api/runs") {
      server.metadataCalls++;
      return reply([{ run: "r", max_step: server.points.at(-1)[0], default_branch: server.defaultBranch }]);
    }
    if (url === "/api/tags") return reply({ tags: [{ tag: "loss", runs: ["r"] }] });
    const { requests } = JSON.parse(init.body);
    server.requests.push(...requests);
    return reply(requests.map(({ run, tag, after_step }) => (
      { run, tag, points: server.points.filter(p => after_step == null || p[0] > after_step) })), !server.fail);
  };
  const store = new Store({ location: { search: "" }, history: {}, storage: {} });
  store.baseRun = "r";
  store.runs = [{ run: "r" }];
  store.runMap = new Map([["r", { run: "r", default_branch: 1 }]]);
  const noop = () => {};
  const app = {
    store,
    dom: { lastUpdated: {} },
    cards: { visibleTags: () => ["loss"], visibleViewIds: () => [], render: noop, renderVisible: noop, renderForTag: noop },
    detail: { tag: null, render: noop },
    renderCharts: noop
  };
  const loader = new DataLoader(app, { fetch });
  loader.knownRuns.add("r");
  const steps = () => store.series("r", "loss").map(p => p[0]);
  return { loader, server, store, steps };
}

test("polling appends only the new points", async () => {
  const { loader, server, steps } = setup();
  await loader.flush();
  server.points.push(point(3));
  await loader.loadMetadata();
  assert.equal(server.requests.at(-1).after_step, 2);
  assert.deepEqual(steps(), [1, 2, 3]);
});

test("a run that rewound its steps is fetched again in full", async () => {
  const { loader, server, steps } = setup();
  await loader.flush();
  server.points = [point(1)];
  await loader.loadMetadata();
  assert.equal(server.requests.at(-1).after_step, null);
  assert.deepEqual(steps(), [1]);
});

test("a new default branch drops the run's series and requests that branch", async () => {
  const { loader, server, store, steps } = setup();
  await loader.loadMetadata();
  server.defaultBranch = 2;
  server.points = [point(1), point(3)];
  await loader.loadMetadata();
  assert.deepEqual([server.requests.at(-1).branch, server.requests.at(-1).after_step], [2, null]);
  assert.deepEqual(steps(), [1, 3]);
  assert.deepEqual([...store.seriesCache.keys()], ["r\x002\x00loss"]);
});

test("loads requested while one is in flight collapse into one rerun", async () => {
  const { loader, server } = setup();
  await Promise.all([loader.loadMetadata(), loader.loadMetadata(), loader.loadMetadata()]);
  await new Promise(setImmediate);
  assert.equal(server.metadataCalls, 2);
});

test("a failed series fetch can be retried", async (t) => {
  t.mock.method(console, "error", () => {});
  const { loader, server, steps } = setup();
  server.fail = true;
  await loader.flush();
  assert.equal(loader.pendingKeys.size, 0);
  server.fail = false;
  await loader.flush();
  assert.deepEqual(steps(), [1, 2]);
});

test("a hidden tab keeps the schedule but does not load", () => {
  const scheduled = [];
  const loader = new DataLoader({ store: { autoRefresh: true, settings: { pollSec: 15 } } }, {
    setTimeout: (fn) => scheduled.push(fn), now: () => 0, isHidden: () => true,
    fetch: () => assert.fail("must not fetch")
  });
  loader.pollTick();
  assert.equal(scheduled.length, 1);
});
