// Eye / color dot / line buttons shown beside a run name, their clicks, and
// dragging a legend row by that name to reorder runs.
import { escapeHtml, seriesKey } from "./format.js";

const svg = (body) => `<svg viewBox="0 0 20 14" width="20" height="14" fill="none" stroke="currentColor" stroke-width="1.5" aria-hidden="true">${body}</svg>`;
const EYE = '<path d="M2 7q8-9 16 0q-8 9-16 0z"/>';
const LINE_ICON = {
  solid: '<path d="M1 7h18" stroke-width="2"/>',
  dashed: '<path d="M1 7h18" stroke-width="2" stroke-dasharray="5 3"/>',
  dotted: '<path d="M1 7h18" stroke-width="2" stroke-dasharray="2 3"/>',
  halo: '<path d="M1 7h18" stroke-width="8" opacity="0.3"/><path d="M1 7h18" stroke-width="2"/>'
};
// Dotted is only offered in the run sheet; a click leads it back to solid
const NEXT_LINE = { solid: "dashed", dashed: "halo", halo: "solid", dotted: "solid" };

// style: a view's own look for the line; elsewhere the run's
export function runControls(store, run, style) {
  const { color, kind, hidden } = style ||
    { color: store.runColor(run), kind: store.lineKind(run), hidden: store.hiddenRuns.has(run) };
  const button = (act, label, content, attrs = "") =>
    `<button type="button" class="run-ctl" data-act="${act}" data-run="${escapeHtml(run)}" title="${label}" aria-label="${label} of ${escapeHtml(run)}"${attrs}>${content}</button>`;
  return `<span class="run-ctls">` +
    button("eye", "Visibility", svg(hidden ? EYE + '<path d="M3 13L17 1"/>' : EYE + '<circle cx="10" cy="7" r="2.5"/>'),
      ` aria-pressed="${!hidden}"`) +
    `<label class="run-ctl" data-act="color" data-run="${escapeHtml(run)}" for="runColorPicker" title="Color" aria-label="Color of ${escapeHtml(run)}"><span class="color-dot" style="background:${color}"></span></label>` +
    button("line", `Line style (${kind})`, svg(LINE_ICON[kind])) +
    `</span>`;
}

// One delegated listener for every place the buttons (and legend rows) appear
export function bindRunControls(app) {
  const { store } = app;
  // Kept outside the legends: a poll re-renders those and would close the picker
  const picker = Object.assign(document.createElement("input"), { type: "color", className: "run-picker", id: "runColorPicker", tabIndex: -1 });
  document.body.appendChild(picker);
  picker.addEventListener("change", () => {
    const { run, tag, view: viewId } = picker.dataset;
    if (viewId) {
      const view = store.views.find(v => v.id === viewId);
      if (view) view.colors = { ...view.colors, [seriesKey(run, tag)]: picker.value };
    } else store.colorOverrides.set(run, picker.value);
    app.refreshRuns();
  });

  let dragged = false; // a drag ends in a click that must not toggle the row
  document.addEventListener("pointerdown", (e) => {
    dragged = false;
    const row = e.target.closest(".run-cell-name")?.closest("tr[data-run]");
    if (!row || e.button !== 0 || row.dataset.run === store.baseRun) return;
    const { run, tag } = row.dataset;
    const body = row.parentElement;
    const startY = e.clientY;
    let over = null;
    // The dashed line sits where the run will land: under a row below the
    // dragged one, over a row above it
    const mark = (next) => {
      over?.classList.remove("drop-before", "drop-after");
      over = next;
      if (!over) return;
      const runs = store.getDisplayedRuns(tag);
      over.classList.add(runs.indexOf(over.dataset.run) > runs.indexOf(run) ? "drop-after" : "drop-before");
    };
    const move = (ev) => {
      if (!dragged && Math.abs(ev.clientY - startY) < 5) return;
      dragged = true;
      const tr = document.elementFromPoint(ev.clientX, ev.clientY)?.closest("tr[data-run]");
      const ok = tr && tr.parentElement === body && tr.dataset.tag === tag &&
        tr.dataset.run !== run && tr.dataset.run !== store.baseRun;
      mark(ok ? tr : null);
    };
    const end = (ev) => {
      document.removeEventListener("pointermove", move);
      document.removeEventListener("pointerup", end);
      document.removeEventListener("pointercancel", end);
      const target = over?.dataset.run;
      mark(null);
      if (ev.type !== "pointerup" || !target) return;
      store.moveRun(tag, run, target);
      app.refreshRuns();
    };
    document.addEventListener("pointermove", move);
    document.addEventListener("pointerup", end);
    document.addEventListener("pointercancel", end);
  });

  document.addEventListener("click", (e) => {
    if (dragged) {
      dragged = false;
      return;
    }
    const button = e.target.closest("[data-act]");
    const el = button || e.target.closest(".latest-tbody tr[data-run]");
    if (!el) return;
    const { run } = el.dataset;
    // In a view card everything applies to this (run, tag) line only
    const viewId = el.closest(".view-card")?.dataset.viewId || "";
    const view = store.views.find(v => v.id === viewId);
    const tag = el.closest("tr[data-run]")?.dataset.tag;
    const style = view && store.viewStyle(view, tag, run);
    const act = button ? button.dataset.act : "eye";
    if (act === "color") {
      const r = button.getBoundingClientRect();
      Object.assign(picker.style, { left: `${r.left}px`, top: `${r.top}px`, width: `${r.width}px`, height: `${r.height}px` });
      Object.assign(picker.dataset, { run, tag: tag || "", view: viewId });
      picker.value = style ? style.color : store.runColor(run);
      return;
    }
    if (view) {
      const key = seriesKey(run, tag);
      if (act === "line") view.lines = { ...view.lines, [key]: NEXT_LINE[style.kind] };
      else view.hidden = { ...view.hidden, [key]: !style.hidden };
    } else if (act === "line") store.setLineStyle(run, NEXT_LINE[store.lineKind(run)], store.ownWidth(run));
    else if (!store.hiddenRuns.delete(run)) store.hiddenRuns.add(run);
    app.refreshRuns();
  });
}
