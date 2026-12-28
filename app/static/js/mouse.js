// Mouse gestures on a chart:
//   drag          zoom into the box (a flat or narrow box zooms one axis only)
//   right click   Zoom / no Zoom
//   Shift + drag  pan (ECharts)
import { hideTooltip, resetTooltip } from "./tooltip.js";

const DRAG_PX = 4; // zrender still reports a click up to this far

// The part of a {start, end} percentage window between two fractions of it
export function subWindow(zoom, f0, f1) {
  const at = (f) => Math.min(100, Math.max(0, zoom.start + (zoom.end - zoom.start) * f));
  return { start: at(Math.min(f0, f1)), end: at(Math.max(f0, f1)) };
}

const gridRect = (chart) => chart.getModel().getComponent("grid", 0).coordinateSystem.getRect();

function zoomToBox(panel, from, to, useX, useY) {
  const grid = { gridIndex: 0 };
  // As data values: switching Zoom on and refitting Y both move the pixels
  const values = [from, to].map(p => panel.chart.convertFromPixel(grid, p));
  if (!panel.beginPinch()) return;
  const fractions = () => {
    const r = gridRect(panel.chart);
    return values.map(v => panel.chart.convertToPixel(grid, v))
      .map(([px, py]) => [(px - r.x) / r.width, (r.y + r.height - py) / r.height]);
  };
  let x = panel.getXZoom();
  if (useX) {
    const [a, b] = fractions();
    x = subWindow(x, a[0], b[0]);
    const y = panel.autoRescaleY() ? { start: 0, end: 100 } : panel.getYZoom();
    panel.setXZoom(x);
    panel.setYZoom(y);
    panel.pushZoom(x, y);
  }
  if (useY) {
    const [a, b] = fractions();
    panel.applyZoom(x, subWindow(panel.getYZoom(), a[1], b[1]));
  }
}

export function bindMouse(el, panel) {
  let mouse = false; // a touch long press also raises contextmenu
  el.addEventListener("mousedown", (e) => { if (e.button === 0) e.preventDefault(); }); // no text selection
  el.addEventListener("contextmenu", (e) => {
    e.preventDefault();
    if (!mouse || !panel.chart) return;
    resetTooltip(panel.chart);
    panel.toggleZoom();
  });
  el.addEventListener("pointerdown", (e) => {
    mouse = e.pointerType === "mouse";
    if (!mouse || e.button !== 0 || e.shiftKey || !panel.chart) return;
    const local = (ev) => {
      const r = el.getBoundingClientRect();
      return [ev.clientX - r.left, ev.clientY - r.top];
    };
    const from = local(e);
    if (!panel.chart.containPixel("grid", from)) return; // sliders, legend
    let box = null;
    const measure = (ev) => {
      const r = gridRect(panel.chart);
      const p = local(ev);
      const to = [Math.min(r.x + r.width, Math.max(r.x, p[0])), Math.min(r.y + r.height, Math.max(r.y, p[1]))];
      const useX = Math.abs(to[0] - from[0]) > DRAG_PX;
      const useY = Math.abs(to[1] - from[1]) > DRAG_PX;
      return { r, to, useX, useY };
    };
    const move = (ev) => {
      if (!panel.chart) return;
      const { r, to, useX, useY } = measure(ev);
      if (!useX && !useY) return;
      if (!box) {
        box = document.body.appendChild(document.createElement("div"));
        box.className = "zoom-box";
      }
      hideTooltip(panel.chart); // each move: leaving the chart mid-drag resets it
      const origin = el.getBoundingClientRect();
      const [x0, x1] = useX ? [from[0], to[0]] : [r.x, r.x + r.width];
      const [y0, y1] = useY ? [from[1], to[1]] : [r.y, r.y + r.height];
      box.style.left = `${origin.left + Math.min(x0, x1)}px`;
      box.style.top = `${origin.top + Math.min(y0, y1)}px`;
      box.style.width = `${Math.abs(x1 - x0)}px`;
      box.style.height = `${Math.abs(y1 - y0)}px`;
    };
    const end = (ev) => {
      window.removeEventListener("pointermove", move);
      window.removeEventListener("pointerup", end);
      window.removeEventListener("pointercancel", end);
      if (!box) return;
      box.remove();
      if (!panel.chart) return;
      resetTooltip(panel.chart);
      if (ev.type !== "pointerup") return;
      const { to, useX, useY } = measure(ev);
      if (!useX && !useY) return;
      zoomToBox(panel, from, to, useX, useY);
    };
    window.addEventListener("pointermove", move);
    window.addEventListener("pointerup", end);
    window.addEventListener("pointercancel", end);
  });
}
