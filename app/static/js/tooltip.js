// Tooltip body, the narrow-screen touch panel, and click to pin / hide.
import { escapeHtml, formatNumber, formatRelHm, formatStep } from "./format.js";
import { nearestPointIndex } from "./series-math.js";

const NARROW_VIEWPORT_PX = 820; // at/below this width the touch tooltip panel is used

// Tooltip body: header + aligned table (Run | EMA | Raw | @other-axis).
// rows: [{name, color, ema, raw, atText, isBase}] pre-sorted by ema desc.
export function buildTooltipHtml(header, rows, showEmaRaw) {
  const head = showEmaRaw
    ? `<tr><td></td><td style="text-align:right;padding:0 0 2px 12px;opacity:0.65;">EMA</td><td style="text-align:right;padding:0 0 2px 12px;opacity:0.65;">Raw</td><td></td></tr>`
    : "";
  const body = rows.map(row => {
    const nameHtml = row.isBase ? `<strong>${escapeHtml(row.name)}</strong>` : escapeHtml(row.name);
    const dot = `<span style="display:inline-block;width:8px;height:8px;border-radius:50%;background:${row.color};margin-right:6px;"></span>`;
    const vals = showEmaRaw
      ? `<td style="text-align:right;padding-left:12px;">${formatNumber(row.ema)}</td><td style="text-align:right;padding-left:12px;">${formatNumber(row.raw)}</td>`
      : `<td style="text-align:right;padding-left:12px;">${formatNumber(row.ema)}</td>`;
    const at = row.atText ? `<td style="padding-left:12px;opacity:0.85;">@${row.atText}</td>` : "<td></td>";
    return `<tr><td style="white-space:nowrap;">${dot}${nameHtml}</td>${vals}${at}</tr>`;
  }).join("");
  return `${header}<table style="border-collapse:collapse;margin-top:2px;">${head}${body}</table>`;
}

// Nearest-point rows shared by the ECharts tooltip and the touch panel.
export function buildTooltipRows(seriesLike, axisX, xMode, baseRun, colorOf) {
  const rows = [];
  for (const s of seriesLike) {
    if (!s.data || s.data.length === 0 || s.silent || s.name.endsWith(" (raw)")) continue;
    const best = s.data[nearestPointIndex(s.data, axisX, 0)];
    rows.push({
      name: s.name, color: colorOf(s.name), ema: best[1], raw: best[4], isBase: s.name === baseRun,
      atText: xMode === "rel" ? `${formatStep(best[2])} steps`
        : (xMode === "step" ? formatRelHm(best[3]) : `${formatStep(best[2])} steps`)
    });
  }
  rows.sort((a, b) => b.ema - a.ema);
  return rows;
}

export function isNarrowViewport() { return window.innerWidth <= NARROW_VIEWPORT_PX; }

const touchTip = () => document.getElementById("touchTip");

// On narrow screens the tooltip content goes to a fixed panel at the top
// or bottom of the viewport (whichever side has more room), so it does not
// sit on the chart under the user's finger.
export function showTouchTip(anchorEl, header, rows, showEmaRaw) {
  const el = touchTip();
  if (!el || !anchorEl) return;
  el.innerHTML = buildTooltipHtml(header, rows, showEmaRaw);
  const r = anchorEl.getBoundingClientRect();
  const gap = 8;
  const spaceAbove = r.top;
  const spaceBelow = window.innerHeight - r.bottom;
  el.style.left = `${Math.max(0, r.left)}px`;
  el.style.right = `${Math.max(0, window.innerWidth - r.right)}px`;
  if (spaceAbove >= spaceBelow) {
    el.style.top = "auto";
    el.style.bottom = `${window.innerHeight - r.top + gap}px`;
    el.style.maxHeight = `${Math.max(80, Math.min(window.innerHeight * 0.45, spaceAbove - gap - 4))}px`;
  } else {
    el.style.bottom = "auto";
    el.style.top = `${r.bottom + gap}px`;
    el.style.maxHeight = `${Math.max(80, Math.min(window.innerHeight * 0.45, spaceBelow - gap - 4))}px`;
  }
  el.style.display = "block";
}

export function hideTouchTip() {
  const el = touchTip();
  if (el) el.style.display = "none";
}

export function isTouchTipOpen() {
  return touchTip()?.style.display === "block";
}

// chart.__tip, cycled by left clicks in the plot: 0 follows the pointer,
// 1 pinned, 2 hidden. Leaving the chart goes back to 0.
export function tooltipState(state = 0) {
  return { showContent: state !== 2, triggerOn: state === 1 ? "none" : "mousemove|click" };
}

function setTooltipState(chart, state) {
  chart.__tip = state;
  chart.setOption({ tooltip: tooltipState(state) });
  if (state !== 1) chart.dispatchAction({ type: "hideTip" });
}

export function installTooltipClickToggle(chart) {
  chart.getZr().on("click", (e) => {
    if (!chart.containPixel("grid", [e.offsetX, e.offsetY])) return;
    let next = ((chart.__tip || 0) + 1) % 3;
    if (next === 1 && e.event?.zrByTouch) next = 2; // a tap only shows / hides
    setTooltipState(chart, next);
    if (next === 2) hideTouchTip();
  });
}

export function hideTooltip(chart) {
  if (chart.__tip === 2) return;
  setTooltipState(chart, 2);
  hideTouchTip();
}

export function resetTooltip(chart) {
  if (chart.__tip) setTooltipState(chart, 0);
}
