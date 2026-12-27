// Eye / color dot / line buttons shown beside a run name, and their clicks.
import { escapeHtml } from "./format.js";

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

export function runControls(store, run) {
  const hidden = store.hiddenRuns.has(run);
  const kind = store.lineKind(run);
  const button = (act, label, content, attrs = "") =>
    `<button type="button" class="run-ctl" data-act="${act}" data-run="${escapeHtml(run)}" title="${label}" aria-label="${label} of ${escapeHtml(run)}"${attrs}>${content}</button>`;
  return `<span class="run-ctls">` +
    button("eye", "Visibility", svg(hidden ? EYE + '<path d="M3 13L17 1"/>' : EYE + '<circle cx="10" cy="7" r="2.5"/>'),
      ` aria-pressed="${!hidden}"`) +
    button("color", "Color", `<span class="color-dot" style="background:${store.runColor(run)}"></span>`) +
    button("line", `Line style (${kind})`, svg(LINE_ICON[kind])) +
    `</span>`;
}

// One delegated listener for every place the buttons (and legend rows) appear
export function bindRunControls(app) {
  const { store } = app;
  // Kept outside the legends: a poll re-renders those and would close the picker
  const picker = Object.assign(document.createElement("input"), { type: "color", className: "run-picker", tabIndex: -1 });
  document.body.appendChild(picker);
  picker.addEventListener("change", () => {
    store.colorOverrides.set(picker.dataset.run, picker.value);
    app.refreshRuns();
  });

  document.addEventListener("click", (e) => {
    const button = e.target.closest("[data-act]");
    const el = button || e.target.closest(".latest-tbody tr[data-run]");
    if (!el) return;
    const { run } = el.dataset;
    const act = button ? button.dataset.act : "eye";
    if (act === "color") {
      const r = button.getBoundingClientRect();
      Object.assign(picker.style, { left: `${r.left}px`, top: `${r.bottom}px` });
      picker.dataset.run = run;
      picker.value = store.runColor(run);
      picker.click();
      return;
    }
    if (act === "line") store.setLineStyle(run, NEXT_LINE[store.lineKind(run)], store.ownWidth(run));
    else if (!store.hiddenRuns.delete(run)) store.hiddenRuns.add(run);
    app.refreshRuns();
  });
}
