// Touch gestures on a chart. ECharts' own pinch only zooms X, so it is replaced:
//   pinch                      zoom X and Y together
//   two-finger swipe  ← →      zoom X (right zooms in)
//   two-finger swipe  ↑ ↓      zoom Y (up zooms in)
//   hold one finger, then move pan (stays on for 2s after lifting)
const MIN_SPAN_X = 2; // percent
// Y is frozen over all of the data, so the shown part can be a sliver of it
const MIN_SPAN_Y = 0.001;
const DECIDE_PX = 12; // two-finger travel before pinch / swipe is settled
const HOLD_MS = 350;
const HOLD_SLOP_PX = 8;
const PAN_KEEP_MS = 2000;

const clamp = (v, min, max) => Math.min(max, Math.max(min, v));
const mid = (p) => (p.length > 1 ? [(p[0][0] + p[1][0]) / 2, (p[0][1] + p[1][1]) / 2] : p[0]);
const gap = (p) => Math.hypot(p[0][0] - p[1][0], p[0][1] - p[1][1]);

// Scale a {start, end} percentage window, keeping the value that was at
// fraction f0 of the chart under f1
function scaleWindow(zoom, ratio, f0, f1, min) {
  const span = zoom.end - zoom.start;
  const next = clamp(span * ratio, Math.min(span, min), 100);
  const start = clamp(zoom.start + f0 * span - f1 * next, 0, 100 - next);
  return { start, end: start + next };
}

// Which two-finger gesture this is; null while the fingers have barely moved
export function classify(from, to) {
  const spread = Math.abs(gap(to) - gap(from));
  const dx = mid(to)[0] - mid(from)[0];
  const dy = mid(to)[1] - mid(from)[1];
  const travel = Math.hypot(dx, dy);
  if (Math.max(spread, travel) < DECIDE_PX) return null;
  if (spread > travel) return "pinch";
  return Math.abs(dx) > Math.abs(dy) ? "swipeX" : "swipeY";
}

// from / to: [clientX, clientY] points (one for "pan", two otherwise); rect: the
// chart box. Returns the new windows.
export function gestureZoom(kind, from, to, x, y, rect) {
  // Screen y grows downward, the Y axis upward
  const fx = (p) => clamp((mid(p)[0] - rect.left) / rect.width, 0, 1);
  const fy = (p) => clamp((rect.bottom - mid(p)[1]) / rect.height, 0, 1);
  if (kind === "swipeX") {
    // Half the chart width doubles or halves the zoom
    const ratio = 2 ** (-(mid(to)[0] - mid(from)[0]) / (rect.width / 2));
    return { x: scaleWindow(x, ratio, fx(from), fx(from), MIN_SPAN_X), y };
  }
  if (kind === "swipeY") {
    const ratio = 2 ** ((mid(to)[1] - mid(from)[1]) / (rect.height / 2));
    return { x, y: scaleWindow(y, ratio, fy(from), fy(from), MIN_SPAN_Y) };
  }
  const ratio = kind === "pinch" ? gap(from) / Math.max(gap(to), 1) : 1;
  return {
    x: scaleWindow(x, ratio, fx(from), fx(to), MIN_SPAN_X),
    y: scaleWindow(y, ratio, fy(from), fy(to), MIN_SPAN_Y)
  };
}

const zoomed = (z) => z.start > 0.05 || z.end < 99.95;

// Feeds the gestures on el to the panel. They are kept from ECharts (capture
// phase) so it does not react at the same time.
export function bindPinch(el, panel) {
  if (el.dataset.pinch) return; // the detail chart box outlives its charts
  el.dataset.pinch = "1";
  let gesture = null;
  let hold = null; // pending long press
  let keep = null; // timer while panning needs no new long press
  const setKeep = (on) => {
    clearTimeout(keep);
    keep = on ? setTimeout(() => setKeep(false), PAN_KEEP_MS) : null;
    el.classList.toggle("pan-ready", on);
  };
  const points = (e) => [...e.touches].slice(0, 2).map(t => [t.clientX, t.clientY]);
  const take = (e) => {
    e.stopPropagation();
    if (e.cancelable) e.preventDefault(); // or the page scrolls along
  };
  const options = { capture: true, passive: false };
  const cancelHold = () => {
    if (hold) clearTimeout(hold.timer);
    hold = null;
  };
  const start = (kind, from) => {
    const ready = panel.beginPinch();
    console.debug("[gesture] start", { kind, ready, points: from.map(p => p.map(Math.round)) });
    if (ready) gesture = { kind, from, x: panel.getXZoom(), y: panel.getYZoom(), rect: el.getBoundingClientRect(), moved: false };
    return ready;
  };

  el.addEventListener("touchstart", (e) => {
    cancelHold();
    const panReady = keep !== null;
    setKeep(false);
    if (e.touches.length === 2) {
      if (start(null, points(e))) take(e);
    } else if (e.touches.length === 1 && !gesture) {
      const from = points(e);
      if (panReady) {
        start("pan", from);
        return;
      }
      hold = {
        from: from[0],
        timer: setTimeout(() => {
          hold = null;
          // Nothing to pan on an unzoomed chart
          if (!zoomed(panel.getXZoom()) && !zoomed(panel.getYZoom())) return;
          if (start("pan", from)) globalThis.navigator?.vibrate?.(10);
        }, HOLD_MS)
      };
    }
  }, options);

  el.addEventListener("touchmove", (e) => {
    const p = points(e);
    if (hold && Math.hypot(p[0][0] - hold.from[0], p[0][1] - hold.from[1]) > HOLD_SLOP_PX) cancelHold();
    if (!gesture) return;
    take(e);
    if (p.length !== (gesture.kind === "pan" ? 1 : 2)) return; // a finger was lifted
    gesture.kind ??= classify(gesture.from, p);
    if (!gesture.kind) return;
    const { x, y } = gestureZoom(gesture.kind, gesture.from, p, gesture.x, gesture.y, gesture.rect);
    console.debug("[gesture] move", { kind: gesture.kind, x: [Math.round(x.start), Math.round(x.end)], y: [Math.round(y.start), Math.round(y.end)] });
    gesture.moved = true;
    panel.applyZoom(x, y);
  }, options);

  const end = (e) => {
    cancelHold();
    if (!gesture || e.touches.length > 0) return;
    const { moved, kind } = gesture;
    gesture = null;
    if (moved) panel.endPinch();
    if (kind === "pan") setKeep(true);
  };
  el.addEventListener("touchend", end, options);
  el.addEventListener("touchcancel", end, options);
  // A long press must not open the browser menu
  el.addEventListener("contextmenu", (e) => e.preventDefault());
}
