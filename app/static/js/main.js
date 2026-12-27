// Entry point: builds the objects, wires the global controls and boots.
import "./debug-overlay.js";
import { escapeHtml } from "./format.js";
import { emaToSliderPos, sliderPosToEma } from "./series-math.js";
import { Store } from "./store.js";
import { Forecaster } from "./forecast.js";
import { CardList } from "./cards.js";
import { DetailModal } from "./detail.js";
import { ResetSheet, RunSheet, SettingsSheet, ViewSheet } from "./sheets.js";
import { bindRunControls } from "./run-controls.js";
import { DataLoader } from "./data-loader.js";
import { hideTouchTip, isTouchTipOpen } from "./tooltip.js";

const DOM_IDS = [
  "baseChipBtn", "baseChipText", "globalChipBtn", "globalChipText", "globalResetBtn", "autoRefreshBtn",
  "autoLabel", "reloadBtn", "pollProgress", "pollProgressFill", "tagSearchInput", "hideOutliersBtn",
  "baseRangeBtn", "emaSlider", "emaValue", "newRunBanner", "newRunBannerText", "statusSummary",
  "expandAllBtn", "tagFilterSelect", "newViewBtn", "viewSheetBackdrop", "viewSheetTitle", "viewSheetName",
  "viewSheetSearch", "viewSheetList", "viewSheetCancel", "viewSheetDelete", "viewSheetConfirm",
  "viewNameBackdrop", "viewNameInput", "viewNameCancel", "viewNameConfirm", "collapseAllBtn", "lastUpdated",
  "cardList", "runSheetBackdrop", "runSheetTitle", "runSheetCount", "runSheetHint", "runSheetSearch",
  "runSheetList", "runSheetCancel", "runSheetReroll", "runSheetConfirm", "resetSheetBackdrop",
  "resetConfirmBody", "resetSheetCancel", "resetSheetConfirm", "detailModal", "detailTitle",
  "detailResetZoomBtn", "detailCloseBtn", "detailXAxis", "detailYScale", "detailYMin", "detailYMax",
  "detailStepMin", "detailStepMax", "detailShowRaw", "detailChart",
  "runSheetClear", "settingsBtn", "settingsSheetBackdrop", "settingsList", "settingsClose", "settingsDefaults"
];

class App {
  constructor() {
    this.dom = Object.fromEntries(DOM_IDS.map(id => [id, document.getElementById(id)]));
    this.store = new Store();
    this.forecaster = new Forecaster(this, document.body.dataset.trendModelTs);
    this.cards = new CardList(this);
    this.detail = new DetailModal(this);
    this.runSheet = new RunSheet(this);
    this.viewSheet = new ViewSheet(this);
    this.resetSheet = new ResetSheet(this);
    this.settingsSheet = new SettingsSheet(this);
    this.loader = new DataLoader(this);
  }

  renderCharts() {
    this.cards.renderVisible();
    if (this.detail.tag) this.detail.render();
  }

  // After a run's color, line style or visibility changed
  refreshRuns() {
    this.store.save();
    this.renderCharts();
    if (this.runSheet.isOpen()) this.runSheet.renderList();
  }

  syncEmaControls() {
    this.dom.emaSlider.value = String(emaToSliderPos(this.store.ema));
    this.dom.emaValue.textContent = this.store.ema.toFixed(3);
  }

  updateGlobalBar() {
    const { dom, store } = this;
    const [first] = store.globalRuns;
    const count = store.globalRuns.length;
    dom.baseChipText.textContent = store.baseRun || "No runs";
    dom.globalChipText.textContent = count === 0 ? "0" : (count === 1 ? first : `${first} +${count - 1}`);

    dom.globalResetBtn.disabled = store.runs.length === 0;
    dom.autoLabel.textContent = store.autoRefresh ? "Auto: ON" : "Auto: OFF";
    dom.autoRefreshBtn.classList.toggle("btn-toggle-on", store.autoRefresh);
    dom.autoRefreshBtn.setAttribute("aria-pressed", String(store.autoRefresh));

    dom.hideOutliersBtn.textContent = ["Outliers: Off", "Outliers: Base", "Outliers: All"][store.outlierMode] || "Outliers: Off";
    dom.hideOutliersBtn.classList.toggle("btn-toggle-on", store.outlierMode !== 0);

    dom.tagFilterSelect.value = store.tagFilter;

    dom.baseRangeBtn.classList.toggle("btn-toggle-on", store.baseRangeOnly);
    dom.baseRangeBtn.setAttribute("aria-pressed", String(store.baseRangeOnly));
  }

  bindGlobalBar() {
    const { dom, store, loader, cards } = this;
    const on = (el, type, handler) => el.addEventListener(type, handler);
    const reload = () => loader.loadMetadata(false).catch(() => {});
    const saveAndRenderCharts = () => {
      store.save();
      this.updateGlobalBar();
      this.renderCharts();
    };

    on(dom.baseChipBtn, "click", () => this.runSheet.open("base"));
    on(dom.globalChipBtn, "click", () => this.runSheet.open("global"));
    on(dom.newRunBanner, "click", () => this.runSheet.open("base"));
    on(dom.globalResetBtn, "click", () => this.resetSheet.open());
    // The menu closes on any tap but the one on its own icon
    on(document, "click", (e) => {
      if (!e.target.closest("#appMenu > summary")) document.getElementById("appMenu").open = false;
    });

    on(dom.autoRefreshBtn, "click", () => {
      store.autoRefresh = !store.autoRefresh;
      this.updateGlobalBar();
      if (store.autoRefresh) {
        loader.startProgress();
        reload();
      }
      loader.resetPollCycle();
    });
    on(dom.reloadBtn, "click", () => {
      reload();
      loader.resetPollCycle();
    });

    on(dom.hideOutliersBtn, "click", () => {
      store.outlierMode = (store.outlierMode + 1) % 3;
      saveAndRenderCharts();
    });
    on(dom.baseRangeBtn, "click", () => {
      store.baseRangeOnly = !store.baseRangeOnly;
      saveAndRenderCharts();
    });

    on(dom.tagSearchInput, "input", () => {
      store.searchQuery = dom.tagSearchInput.value;
      cards.render();
    });
    on(dom.emaSlider, "input", () => {
      store.ema = sliderPosToEma(dom.emaSlider.value);
      dom.emaValue.textContent = store.ema.toFixed(3);
      store.save();
      this.renderCharts();
    });
    on(dom.tagFilterSelect, "change", () => {
      store.tagFilter = dom.tagFilterSelect.value;
      store.save();
      cards.render();
    });

    on(dom.expandAllBtn, "click", () => {
      for (const g of store.buildGroupedTags()) store.expandedGroups.add(g.id);
      store.save();
      cards.render();
    });
    on(dom.collapseAllBtn, "click", () => {
      store.expandedGroups.clear();
      store.save();
      cards.render();
    });
  }

  bindWindow() {
    // Escape closes the topmost open sheet / modal
    document.addEventListener("keydown", (e) => {
      if (e.key !== "Escape") return;
      if (this.viewSheet.isNameOpen()) this.viewSheet.closeName();
      else if (this.viewSheet.isOpen()) this.viewSheet.close();
      else if (this.runSheet.isOpen()) this.runSheet.close();
      else if (this.resetSheet.isOpen()) this.resetSheet.close();
      else if (this.settingsSheet.isOpen()) this.settingsSheet.close();
      else if (this.detail.isOpen()) this.detail.close();
    });

    let resizeRafPending = false;
    window.addEventListener("resize", () => {
      if (resizeRafPending) return;
      resizeRafPending = true;
      requestAnimationFrame(() => {
        resizeRafPending = false;
        this.cards.resizeAll();
        this.detail.resize();
      });
    });

    window.addEventListener("scroll", () => {
      if (isTouchTipOpen()) hideTouchTip();
    }, { capture: true, passive: true });

    if (window.matchMedia) {
      window.matchMedia("(prefers-color-scheme: dark)").addEventListener("change", () => this.renderCharts());
    }

    // #4: track global-bar height → CSS var --global-bar-h for sticky group headers
    const globalBar = document.querySelector(".global-bar");
    const setGlobalBarHeight = () => {
      document.documentElement.style.setProperty("--global-bar-h", `${globalBar.offsetHeight}px`);
    };
    setGlobalBarHeight();
    new ResizeObserver(setGlobalBarHeight).observe(globalBar);
  }

  start() {
    this.bindGlobalBar();
    this.runSheet.bind();
    this.viewSheet.bind();
    this.resetSheet.bind();
    this.settingsSheet.bind();
    this.detail.bind();
    bindRunControls(this);
    this.bindWindow();
    this.loader.loadMetadata(true)
      .then(() => this.loader.startPolling())
      .catch((err) => {
        this.dom.statusSummary.textContent = "Load error";
        this.dom.cardList.innerHTML = `<div class="empty-state">Failed to fetch data from server: ${escapeHtml(err.message)}</div>`;
      });
  }
}

new App().start();
