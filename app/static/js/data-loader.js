// Series fetching and metadata polling.
// Wrapped, not aliased: a browser fetch / timer called as env.fetch(...) would
// otherwise throw "Illegal invocation"
const browserEnv = {
  fetch: (...args) => globalThis.fetch(...args),
  setTimeout: (...args) => globalThis.setTimeout(...args),
  clearTimeout: (id) => globalThis.clearTimeout(id),
  requestAnimationFrame: (fn) => globalThis.requestAnimationFrame(fn),
  now: () => performance.now(),
  isHidden: () => document.hidden
};

export class DataLoader {
  // env overrides any part of browserEnv (used by tests)
  constructor(app, env = {}) {
    this.app = app;
    this.env = { ...browserEnv, ...env };
    this.knownRuns = new Set();
    this.defaultBranches = new Map();
    this.pendingKeys = new Set();
    this.debounceTimer = null;
    this.metadataInFlight = false;
    this.metadataPending = false;
    this.pollTimer = null;
    this.pollCycleStart = 0;
    this.progressRunning = false;
  }

  get pollMs() { return this.app.store.settings.pollSec * 1000; }

  // Batched series fetch
  scheduleFetch() {
    if (this.debounceTimer) this.env.clearTimeout(this.debounceTimer);
    this.debounceTimer = this.env.setTimeout(() => this.flush(), 30);
  }

  // Tags whose series must be fetched: visible tag cards, the detail modal,
  // and every tag used by a visible view card.
  activeTags() {
    const { cards, detail, store } = this.app;
    const tags = new Set(cards.visibleTags());
    if (detail.tag) tags.add(detail.tag);
    for (const viewId of cards.visibleViewIds()) {
      const view = store.views.find(v => v.id === viewId);
      if (view) for (const t of view.tags) tags.add(t);
    }
    return tags;
  }

  // Every (run, tag) pair displayed by the active tags, once each, on the
  // run's selected branch
  activeRequests() {
    const { store } = this.app;
    const reqs = new Map();
    for (const tag of this.activeTags()) {
      for (const run of store.getDisplayedRuns(tag)) {
        reqs.set(store.cacheKey(run, tag), { run, tag, branch: store.selectedBranch(run) });
      }
    }
    return reqs;
  }

  fetchSeries(requests) {
    return this.env.fetch("/api/series", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ requests, max_points: this.app.store.settings.maxPoints })
    });
  }

  async flush() {
    this.debounceTimer = null;
    const { store, cards, detail } = this.app;
    const reqs = [];
    const keys = []; // as requested: the selection may change while in flight
    for (const [key, req] of this.activeRequests()) {
      if (store.seriesCache.has(key) || this.pendingKeys.has(key)) continue;
      this.pendingKeys.add(key);
      keys.push(key);
      reqs.push(req);
    }

    if (reqs.length === 0) {
      this.app.renderCharts();
      return;
    }

    try {
      const res = await this.fetchSeries(reqs);
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      // The server answers in request order
      (await res.json()).forEach((item, i) => {
        store.seriesCache.set(keys[i], item.points || []);
        this.pendingKeys.delete(keys[i]);
      });
      // Render every visible card, not only affected tags: a freshly mounted
      // card (e.g. a Pinned duplicate) whose data was already fully cached
      // would otherwise stay blank until its tag happened to change.
      cards.renderVisible();
      if (detail.tag) detail.render();
    } catch (err) {
      for (const key of keys) this.pendingKeys.delete(key);
      console.error("Failed to fetch series batch:", err);
      cards.renderVisible();
    }
  }

  // Overlapping metadata loads (poll tick vs manual Reload, or a response
  // slower than the poll interval) must not interleave: a call made while
  // one is in flight collapses into a single trailing rerun.
  async loadMetadata(isInitial = false) {
    if (this.metadataInFlight) { this.metadataPending = true; return; }
    this.metadataInFlight = true;
    try {
      return await this.loadMetadataInner(isInitial);
    } finally {
      this.metadataInFlight = false;
      if (this.metadataPending) {
        this.metadataPending = false;
        this.loadMetadata(false).catch(err => console.warn("Poll error:", err));
      }
    }
  }

  async loadMetadataInner(isInitial) {
    const { app } = this;
    const { store, dom, cards, detail } = app;
    const [runsRes, tagsRes] = await Promise.all([this.env.fetch("/api/runs"), this.env.fetch("/api/tags")]);
    if (!runsRes.ok || !tagsRes.ok) throw new Error("Metadata fetch failed");

    const runs = await runsRes.json();
    const tags = (await tagsRes.json()).tags || [];

    const newlyDetected = [];
    for (const r of runs) {
      if (!isInitial && !this.knownRuns.has(r.run)) newlyDetected.push(r.run);
      this.knownRuns.add(r.run);
    }

    const tagList = () => store.tags.map(t => t.tag).join("\0");
    const prevTagList = tagList();
    store.runs = runs;
    store.runMap = new Map(runs.map(r => [r.run, r]));

    // A new default branch means the run was restarted or resumed. The
    // incremental append below can never revise cached steps, so drop the
    // run's cached series and let them refetch in full.
    for (const r of runs) {
      const prev = this.defaultBranches.get(r.run);
      if (prev !== undefined && prev !== r.default_branch) store.dropSeries(r.run);
      this.defaultBranches.set(r.run, r.default_branch);
    }
    store.tags = tags;

    dom.lastUpdated.textContent = new Date().toTimeString().slice(0, 8);

    if (isInitial) {
      store.load();
      app.syncEmaControls();
      store.save();
      app.updateGlobalBar();
      cards.render();
      return;
    }

    if (newlyDetected.length > 0) {
      dom.newRunBannerText.textContent =
        newlyDetected.length === 1
          ? `New run detected: ${newlyDetected[0]}`
          : `${newlyDetected.length} new runs detected: ${newlyDetected[0]}, ...`;
      dom.newRunBanner.classList.add("visible");
    }

    // Rebuild for a new tag set, then fall through: existing tags still
    // receive their incremental series update in this same cycle.
    if (prevTagList !== tagList()) cards.render();

    // A run whose files were removed or rewritten rewinds its steps: the
    // branch's max_step then falls below the cached last step. Drop those
    // cache entries so they refetch in full — the incremental after_step
    // filter could never merge the rewound points.
    for (const [key, pts] of store.seriesCache.entries()) {
      if (!pts || pts.length === 0) continue;
      const [run, branch] = key.split("\0");
      const info = store.runMap.get(run);
      const maxStep = info?.branches?.find(b => String(b.id) === branch)?.max_step ?? info?.max_step;
      if (typeof maxStep === "number" && pts[pts.length - 1][0] > maxStep) {
        store.seriesCache.delete(key);
      }
    }

    const active = [...this.activeRequests()];
    const incReqs = active.map(([key, req]) => {
      const existing = store.seriesCache.get(key);
      return { ...req, after_step: existing && existing.length > 0 ? existing[existing.length - 1][0] : null };
    });
    if (incReqs.length === 0) return;

    const res = await this.fetchSeries(incReqs);
    if (!res.ok) return;
    const changedTags = new Set();

    for (const [i, item] of (await res.json()).entries()) {
      if (!item.points || item.points.length === 0) continue;
      const key = active[i][0];
      const prev = store.seriesCache.get(key);
      if (prev && prev.length > 0) {
        const lastStep = prev[prev.length - 1][0];
        let appended = false;
        for (const pt of item.points) {
          if (pt[0] > lastStep) {
            prev.push(pt);
            appended = true;
          }
        }
        if (appended) {
          const max = store.settings.maxPoints;
          if (prev.length > max) prev.splice(0, prev.length - max);
          changedTags.add(item.tag);
        }
      } else if (incReqs[i].after_step === null) { // not a tail of a dropped entry
        store.seriesCache.set(key, item.points);
        changedTags.add(item.tag);
      }
    }

    for (const tag of changedTags) cards.renderForTag(tag);
    if (detail.tag && changedTags.has(detail.tag)) detail.render();
  }

  // ---- polling ----
  startPolling() {
    this.resetPollCycle();
    this.startProgress();
  }

  // The bar and the schedule share pollCycleStart: the bar fills over
  // pollMs and the tick reloads and restarts the cycle.
  resetPollCycle() {
    this.pollCycleStart = this.env.now();
    if (this.pollTimer) this.env.clearTimeout(this.pollTimer);
    this.pollTimer = this.env.setTimeout(() => this.pollTick(), this.pollMs);
  }

  pollTick() {
    this.pollCycleStart = this.env.now();
    this.pollTimer = this.env.setTimeout(() => this.pollTick(), this.pollMs);
    if (!this.app.store.autoRefresh || this.env.isHidden()) return;
    this.loadMetadata(false).catch(err => console.warn("Poll error:", err));
  }

  // The progress bar animates only while Auto is on; the rAF loop stops
  // when it is off instead of writing the same width every frame.
  startProgress() {
    if (this.progressRunning) return;
    this.progressRunning = true;
    this.env.requestAnimationFrame(() => this.updateProgress());
  }

  updateProgress() {
    const { pollProgress: bar, pollProgressFill: fill } = this.app.dom;
    if (!this.app.store.autoRefresh) {
      this.progressRunning = false;
      if (bar && fill) {
        bar.classList.add("paused");
        fill.style.width = "0%";
      }
      return;
    }
    if (bar && fill) {
      bar.classList.remove("paused");
      const t = (this.env.now() - this.pollCycleStart) / this.pollMs;
      fill.style.width = `${Math.min(100, Math.max(0, t * 100))}%`;
    }
    this.env.requestAnimationFrame(() => this.updateProgress());
  }
}
