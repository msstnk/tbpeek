import { test } from "node:test";
import assert from "node:assert/strict";
import { Forecaster } from "../../app/static/js/forecast.js";
import { Store } from "../../app/static/js/store.js";

const points = Array.from({ length: 70 }, (_, i) => [i, Math.sin(i), 0, i]);

function setup({ ok = true } = {}) {
  const calls = { raw: 0, feeds: null, model: null, rendered: [] };
  const ort = {
    env: { wasm: {} },
    Tensor: class { constructor(type, data, dims) { Object.assign(this, { type, data, dims }); } },
    InferenceSession: {
      create: async (url) => {
        calls.model = url;
        return { run: async (feeds) => { calls.feeds = feeds; return { q: { data: new Float32Array(36) } }; } };
      }
    }
  };
  const fetch = async () => { calls.raw++; return { ok, status: ok ? 200 : 500, json: async () => ({ points }) }; };
  const app = { store: new Store({ storage: {} }), cards: { renderForTag: (tag) => calls.rendered.push(tag) } };
  return { forecaster: new Forecaster(app, "42", { fetch, ort: () => ort }), calls };
}

const settle = () => new Promise(setImmediate);

test("a forecast is fetched once, cached and rendered", async () => {
  const { forecaster, calls } = setup();
  forecaster.fetch("r", "loss", 69);
  forecaster.fetch("r", "loss", 69);
  await settle();
  assert.equal(calls.raw, 1);
  assert.equal(calls.model, "/trend_predictor.onnx?ts=42");
  // 70 points: the oldest 6 are dropped to leave whole patches
  assert.deepEqual(Array.from(calls.feeds.in_steps.data), [64]);
  assert.deepEqual(calls.feeds.x.dims, [1, 256, 32, 2]);
  const entry = forecaster.cache.get("r\0\0loss");
  assert.equal(entry.status, "ok");
  assert.equal(entry.chunks.length, 4);
  assert.ok(calls.rendered.includes("loss"));
});

test("a failure is cached so the fallback does not refetch", async () => {
  const { forecaster } = setup({ ok: false });
  forecaster.fetch("r", "loss", 69);
  await settle();
  assert.deepEqual(forecaster.cache.get("r\0\0loss"), { status: "error", lastStep: 69, chunks: null });
  assert.equal(forecaster.inFlight.size, 0);
});

test("a missing onnxruntime ends in an error entry", async () => {
  const { forecaster } = setup();
  forecaster.env.ort = () => undefined;
  forecaster.fetch("r", "loss", 69);
  await settle();
  assert.equal(forecaster.cache.get("r\0\0loss").status, "error");
});
