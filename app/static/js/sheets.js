// Bottom sheets and dialogs. Each holds its own draft selection until applied.
import { setDebugOverlay } from "./debug-overlay.js";
import { BIG_PALETTE, colorDist, escapeHtml, formatStep, formatTime, hashColor } from "./format.js";
import { runControls } from "./run-controls.js";
import { coerce, defaultSettings, saveSettings, SETTINGS } from "./settings.js";

// Clicking the backdrop itself (not the sheet on it) closes it
function closeOnBackdrop(backdrop, close) {
  backdrop.addEventListener("click", (e) => { if (e.target === backdrop) close(); });
}

// Shared run selection (Base = single radio, Global / Compare = multi checkbox)
export class RunSheet {
  constructor(app) {
    this.app = app;
    this.mode = null; // "base" | "global" | "compare"
    this.targetTag = null;
    this.draftSet = new Set();
    this.draftBase = null;
    this.frontRuns = [];
  }

  bind() {
    const { dom } = this.app;
    dom.runSheetSearch.addEventListener("input", () => this.renderList());
    dom.runSheetCancel.addEventListener("click", () => this.close());
    dom.runSheetClear.addEventListener("click", () => {
      this.draftSet.clear();
      this.renderList();
    });
    dom.runSheetReroll.addEventListener("click", () => this.rerollColors());
    dom.runSheetConfirm.addEventListener("click", () => this.apply());
    closeOnBackdrop(dom.runSheetBackdrop, () => this.close());
  }

  isOpen() { return this.app.dom.runSheetBackdrop.classList.contains("open"); }

  open(mode, targetTag = null) {
    const { dom, store } = this.app;
    this.mode = mode;
    this.targetTag = targetTag;
    dom.runSheetSearch.value = "";

    if (mode === "base") {
      dom.runSheetTitle.textContent = "Select Base Run (Single)";
      dom.runSheetHint.textContent = "Always displayed on top; used for diffs, outlier protection, and Base Range";
      this.draftBase = store.baseRun;
      dom.newRunBanner.classList.remove("visible");
    } else if (mode === "global") {
      dom.runSheetTitle.textContent = "Select Global Runs (Multi)";
      dom.runSheetHint.textContent = "Displayed across all tags alongside the Base Run";
      this.draftSet = new Set(store.globalRuns);
    } else {
      dom.runSheetTitle.textContent = `Compare Runs: ${targetTag}`;
      dom.runSheetHint.textContent = "Added only to this tag";
      this.draftSet = new Set(store.A[targetTag] || []);
    }
    dom.runSheetReroll.style.display = mode === "global" ? "" : "none";
    // The runs selected at open time are listed first, in every mode. The
    // set is frozen here, so toggling inside the sheet never reshuffles it
    this.frontRuns = mode === "base" ? [store.baseRun]
      : mode === "global" ? [...store.globalRuns]
      : [...(store.A[targetTag] || [])];

    this.renderList();
    dom.runSheetBackdrop.classList.add("open");
  }

  close() {
    this.app.dom.runSheetBackdrop.classList.remove("open");
    this.mode = null;
    this.targetTag = null;
  }

  renderList() {
    const { dom, store } = this.app;
    const q = dom.runSheetSearch.value.trim().toLowerCase();
    const isBaseMode = this.mode === "base";
    const filtered = store.runs.filter(r => !q || r.run.toLowerCase().includes(q));

    dom.runSheetCount.textContent = isBaseMode
      ? (this.draftBase ? "1 selected" : "0 selected")
      : `${this.draftSet.size} selected`;
    dom.runSheetConfirm.disabled = isBaseMode && !this.draftBase;
    // Single-choice Base mode always keeps one run, so it has nothing to clear
    dom.runSheetClear.style.display = isBaseMode ? "none" : "";
    dom.runSheetClear.disabled = this.draftSet.size === 0;

    if (filtered.length === 0) {
      dom.runSheetList.innerHTML = `<div class="empty-state" style="border:none;">No matching runs.</div>`;
      return;
    }

    const front = new Map(this.frontRuns.map((name, i) => [name, i]));
    const ordered = front.size === 0 ? filtered
      : [...filtered].sort((a, b) => (front.get(a.run) ?? 1e9) - (front.get(b.run) ?? 1e9));

    const frag = document.createDocumentFragment();
    for (const r of ordered) {
      const label = document.createElement("label");
      label.className = "run-option";

      const input = document.createElement("input");
      if (isBaseMode) {
        input.type = "radio";
        input.name = "baseRunRadio";
        input.checked = this.draftBase === r.run;
        input.addEventListener("change", () => {
          this.draftBase = r.run;
          this.renderList();
        });
      } else {
        input.type = "checkbox";
        input.checked = this.draftSet.has(r.run);
        input.addEventListener("change", () => {
          if (input.checked) this.draftSet.add(r.run);
          else this.draftSet.delete(r.run);
          this.renderList();
        });
      }

      const isCurrentBase = !isBaseMode && r.run === store.baseRun;
      const isCurrentGlobal = this.mode === "compare" && store.globalRuns.includes(r.run);
      const badge = isCurrentBase
        ? '<span class="pill">Base</span>'
        : (isCurrentGlobal ? '<span class="pill pill-global">Global</span>' : "");

      const info = document.createElement("div");
      info.className = "run-option-info";
      info.innerHTML = `
        <div class="run-option-top">
          <span class="run-option-name">${escapeHtml(r.run)}</span>
          ${badge}
        </div>
        <div class="run-option-meta mono">
          <span>Updated: ${formatTime(r.last_wall_time)}</span>
          <span>Step: ${formatStep(r.max_step)}</span>
          <span>Tags: ${r.tags.length}</span>
        </div>
      `;

      info.appendChild(this.lineControls(r.run));
      if (r.branches?.length > 1) info.appendChild(this.branchControl(r));

      label.appendChild(input);
      label.appendChild(info);
      label.insertAdjacentHTML("beforeend", runControls(store, r.run));
      frag.appendChild(label);
    }

    dom.runSheetList.innerHTML = "";
    dom.runSheetList.appendChild(frag);
  }

  // Line type and width of one run; like the color, applied at once
  lineControls(run) {
    const { store } = this.app;
    const box = document.createElement("div");
    box.className = "run-line-style";
    const select = (name, value, options) => {
      const el = document.createElement("select");
      el.className = `tag-filter-select run-line-${name}`;
      el.setAttribute("aria-label", `Line ${name} of ${run}`);
      for (const [v, text] of options) {
        el.appendChild(Object.assign(document.createElement("option"), { value: v, textContent: text }));
      }
      el.value = value;
      box.appendChild(el);
      return el;
    };
    const type = select("type", store.lineKind(run),
      [["solid", "Solid"], ["dashed", "Dashed"], ["dotted", "Dotted"], ["halo", "Halo"]]);
    const width = select("width", String(store.ownWidth(run) || ""),
      [["", "Width: auto"], ...["1", "1.5", "2", "3", "4"].map(w => [w, `${w} px`])]);
    box.addEventListener("change", () => {
      store.setLineStyle(run, type.value, width.value);
      this.app.refreshRuns();
    });
    return box;
  }

  // Which incarnation of a rewound run is drawn; applied at once. A select
  // inside the row's label does not toggle the row
  branchControl({ run, branches }) {
    const { app } = this;
    const box = document.createElement("div");
    box.className = "run-line-style";
    const el = document.createElement("select");
    el.className = "tag-filter-select run-branch";
    el.setAttribute("aria-label", `Branch of ${run}`);
    for (const b of branches) {
      const text = `#${b.id} · ${formatTime(b.start_wall_time).slice(-5)} · step ${formatStep(b.max_step)}` +
        (b.is_default ? " (latest)" : "");
      el.appendChild(Object.assign(document.createElement("option"), { value: String(b.id), textContent: text }));
    }
    el.value = String(app.store.selectedBranch(run));
    el.addEventListener("change", () => {
      app.store.setBranch(run, Number(el.value));
      app.store.save();
      app.loader.scheduleFetch(); // refetches the dropped series and rerenders
    });
    box.appendChild(el);
    return box;
  }

  // Reassign colors to the selected global runs, far apart from each other
  rerollColors() {
    const { store } = this.app;
    const runs = [...this.draftSet];
    if (runs.length === 0) return;
    // Shuffle for variety on repeated clicks
    for (let i = runs.length - 1; i > 0; i--) {
      const j = Math.floor(Math.random() * (i + 1));
      [runs[i], runs[j]] = [runs[j], runs[i]];
    }
    // Start with base run's color as a fixed anchor to avoid
    const used = store.baseRun ? [hashColor(store.baseRun)] : [];
    for (const run of runs) {
      // Pick the BIG_PALETTE color that maximizes min-distance to all already-used colors
      let bestColor = BIG_PALETTE[0], bestDist = -1;
      for (const c of BIG_PALETTE) {
        const minDist = used.length === 0 ? Infinity
          : used.reduce((m, u) => Math.min(m, colorDist(c, u)), Infinity);
        if (minDist > bestDist) { bestDist = minDist; bestColor = c; }
      }
      store.colorOverrides.set(run, bestColor);
      used.push(bestColor);
    }
    store.save();
    this.renderList();
    this.app.renderCharts();
  }

  apply() {
    const { app } = this;
    const { store } = app;
    const picked = () => store.runs.map(r => r.run).filter(name => this.draftSet.has(name));
    if (this.mode === "base") {
      if (!this.draftBase) return;
      store.baseRun = this.draftBase;
    } else if (this.mode === "global") {
      store.globalRuns = picked();
    } else if (this.mode === "compare" && this.targetTag) {
      const nextA = picked();
      if (nextA.length > 0) store.A[this.targetTag] = nextA;
      else delete store.A[this.targetTag];
      store.save();
      this.close();
      app.loader.scheduleFetch();
      return;
    } else {
      return;
    }
    store.save();
    app.updateGlobalBar();
    this.close();
    app.cards.render(); // #3: re-filter tags by the new base / global set
  }
}

// View create / edit sheet plus the name dialog that follows creation
export class ViewSheet {
  constructor(app) {
    this.app = app;
    this.mode = null; // "create" | "edit"
    this.targetId = null;
    this.draftTags = new Set();
    this.nameDraftTags = null;
  }

  bind() {
    const { dom } = this.app;
    dom.newViewBtn.addEventListener("click", () => this.open("create"));
    dom.viewSheetSearch.addEventListener("input", () => this.renderList());
    dom.viewSheetCancel.addEventListener("click", () => this.close());
    dom.viewSheetConfirm.addEventListener("click", () => this.apply());
    dom.viewSheetDelete.addEventListener("click", () => this.deleteView());
    dom.viewNameCancel.addEventListener("click", () => this.closeName());
    dom.viewNameConfirm.addEventListener("click", () => this.confirmName());
    dom.viewNameInput.addEventListener("keydown", (e) => { if (e.key === "Enter") this.confirmName(); });
    closeOnBackdrop(dom.viewSheetBackdrop, () => this.close());
    closeOnBackdrop(dom.viewNameBackdrop, () => this.closeName());
  }

  isOpen() { return this.app.dom.viewSheetBackdrop.classList.contains("open"); }
  isNameOpen() { return this.app.dom.viewNameBackdrop.classList.contains("open"); }

  open(mode, viewId = null) {
    const { dom, store } = this.app;
    this.mode = mode;
    this.targetId = viewId;
    dom.viewSheetSearch.value = "";
    if (mode === "edit") {
      const view = store.views.find(v => v.id === viewId);
      if (!view) return;
      dom.viewSheetTitle.textContent = "Edit View";
      dom.viewSheetName.value = view.name;
      dom.viewSheetName.style.display = "";
      this.draftTags = new Set(view.tags);
      dom.viewSheetDelete.style.display = "";
      dom.viewSheetConfirm.textContent = "Save";
    } else {
      dom.viewSheetTitle.textContent = "Create View: select tags";
      dom.viewSheetName.value = "";
      dom.viewSheetName.style.display = "none";
      this.draftTags = new Set();
      dom.viewSheetDelete.style.display = "none";
      dom.viewSheetConfirm.textContent = "Next";
    }
    // Frozen at open time, as in the run sheet: toggling never reshuffles
    this.frontTags = new Set(this.draftTags);
    this.renderList();
    dom.viewSheetBackdrop.classList.add("open");
  }

  close() {
    this.app.dom.viewSheetBackdrop.classList.remove("open");
  }

  closeName() {
    this.app.dom.viewNameBackdrop.classList.remove("open");
  }

  renderList() {
    const { dom, store } = this.app;
    const q = dom.viewSheetSearch.value.trim().toLowerCase();
    const frag = document.createDocumentFragment();
    const ordered = [...store.tags].sort((a, b) => this.frontTags.has(b.tag) - this.frontTags.has(a.tag));
    for (const t of ordered) {
      if (q && !t.tag.toLowerCase().includes(q)) continue;
      const label = document.createElement("label");
      label.className = "run-option";
      const input = document.createElement("input");
      input.type = "checkbox";
      input.checked = this.draftTags.has(t.tag);
      input.addEventListener("change", () => {
        if (input.checked) this.draftTags.add(t.tag);
        else this.draftTags.delete(t.tag);
        dom.viewSheetConfirm.disabled = this.draftTags.size === 0;
      });
      const info = document.createElement("div");
      info.className = "run-option-info";
      info.innerHTML = `
        <div class="run-option-top">
          <span class="run-option-name">${escapeHtml(t.tag)}</span>
        </div>
        <div class="run-option-meta mono">
          <span>Runs: ${t.runs.length}</span>
        </div>`;
      label.appendChild(input);
      label.appendChild(info);
      frag.appendChild(label);
    }
    dom.viewSheetList.innerHTML = "";
    dom.viewSheetList.appendChild(frag);
    dom.viewSheetConfirm.disabled = this.draftTags.size === 0;
  }

  apply() {
    const { dom, store, cards } = this.app;
    const tags = store.tags.map(t => t.tag).filter(t => this.draftTags.has(t));
    if (tags.length === 0) return;
    if (this.mode === "edit") {
      const view = store.views.find(v => v.id === this.targetId);
      if (!view) { this.close(); return; }
      view.tags = tags;
      const name = dom.viewSheetName.value.trim();
      if (name) view.name = name;
      view.axes = Object.fromEntries(Object.entries(view.axes).filter(([t]) => tags.includes(t)));
      store.save();
      this.close();
      cards.render();
    } else {
      this.nameDraftTags = tags;
      this.close();
      dom.viewNameInput.value = tags.join(" + ");
      dom.viewNameBackdrop.classList.add("open");
      dom.viewNameInput.focus();
      dom.viewNameInput.select();
    }
  }

  confirmName() {
    const { dom, store, cards } = this.app;
    const tags = this.nameDraftTags;
    this.closeName();
    if (!tags || tags.length === 0) return;
    const name = dom.viewNameInput.value.trim() || tags.join(" + ");
    const id = `v${Date.now().toString(36)}${Math.floor(Math.random() * 1e4).toString(36)}`;
    store.views.push({ id, name, tags, axes: {} });
    this.nameDraftTags = null;
    store.expandedGroups.add("__views__");
    store.save();
    cards.render();
  }

  deleteView() {
    const { store, cards } = this.app;
    const id = this.targetId;
    store.views = store.views.filter(v => v.id !== id);
    store.viewUi.delete(id);
    store.save();
    this.close();
    cards.render();
  }
}

// Global reset confirmation
export class ResetSheet {
  constructor(app) {
    this.app = app;
  }

  bind() {
    const { dom } = this.app;
    dom.resetSheetCancel.addEventListener("click", () => this.close());
    dom.resetSheetConfirm.addEventListener("click", () => this.execute());
    closeOnBackdrop(dom.resetSheetBackdrop, () => this.close());
  }

  isOpen() { return this.app.dom.resetSheetBackdrop.classList.contains("open"); }

  open() {
    const { dom, store } = this.app;
    const latest = store.runs.length > 0 ? store.runs[0].run : "none";
    dom.resetConfirmBody.innerHTML = `
      Reset Base Run to the latest run (<strong class="mono">${escapeHtml(latest)}</strong>), clear Global Runs, and clear all per-tag comparisons?
    `;
    dom.resetSheetBackdrop.classList.add("open");
  }

  close() {
    this.app.dom.resetSheetBackdrop.classList.remove("open");
  }

  execute() {
    const { app } = this;
    const { store, dom } = app;
    store.baseRun = store.runs.length > 0 ? store.runs[0].run : null;
    store.globalRuns = [];
    store.A = {};
    store.hiddenRuns.clear();
    dom.newRunBanner.classList.remove("visible");
    store.save();
    app.updateGlobalBar();
    this.close();
    app.cards.render(); // #3: re-filter tags by reset base
  }
}

// Display settings; every change applies and persists immediately
export class SettingsSheet {
  constructor(app) {
    this.app = app;
  }

  bind() {
    const { dom } = this.app;
    dom.settingsBtn.addEventListener("click", () => this.open());
    dom.settingsClose.addEventListener("click", () => this.close());
    dom.settingsDefaults.addEventListener("click", () => {
      this.update(defaultSettings());
      this.renderList();
    });
    closeOnBackdrop(dom.settingsSheetBackdrop, () => this.close());
  }

  isOpen() { return this.app.dom.settingsSheetBackdrop.classList.contains("open"); }

  open() {
    this.renderList();
    this.app.dom.settingsSheetBackdrop.classList.add("open");
  }

  close() {
    this.app.dom.settingsSheetBackdrop.classList.remove("open");
  }

  renderList() {
    const { dom, store } = this.app;
    dom.settingsList.innerHTML = "";
    for (const spec of SETTINGS) {
      const isBool = typeof spec.def === "boolean";
      const label = document.createElement("label");
      label.className = "setting-row";
      const text = document.createElement("span");
      text.textContent = spec.label;
      const input = document.createElement("input");
      input.dataset.key = spec.key;
      if (isBool) {
        input.type = "checkbox";
        input.checked = store.settings[spec.key];
      } else {
        input.type = "number";
        input.className = "mono";
        Object.assign(input, { min: spec.min, max: spec.max, step: spec.step });
        input.value = store.settings[spec.key];
      }
      input.addEventListener("change", () => {
        const value = coerce(spec, isBool ? input.checked : input.value);
        if (!isBool) input.value = value; // show what was actually applied
        this.update({ ...store.settings, [spec.key]: value });
      });
      label.append(text, input);
      dom.settingsList.appendChild(label);
    }
  }

  update(next) {
    const { store, loader } = this.app;
    const prev = store.settings;
    store.settings = next;
    saveSettings(store.storage, next);
    setDebugOverlay(next.debug);
    if (next.pollSec !== prev.pollSec) loader.resetPollCycle();
    if (next.maxPoints !== prev.maxPoints) {
      // Cached series were downsampled for the old limit
      store.seriesCache.clear();
      loader.scheduleFetch();
    } else {
      this.app.renderCharts();
    }
  }
}
