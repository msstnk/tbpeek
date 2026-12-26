// "Debug log on screen" setting: mirrors console.debug and errors onto the page,
// for phones without a console. Turned on at import time when stored, so the
// boot logs show up too.
import { loadSettings } from "./settings.js";

const lines = [];
let box = null;
let off = null;

function show(...args) {
  lines.push(args.map(a => (typeof a === "string" ? a : a instanceof Error ? a.message : JSON.stringify(a))).join(" ").slice(0, 160));
  if (lines.length > 14) lines.shift();
  box.textContent = lines.join("\n");
}

export function setDebugOverlay(on) {
  if (on === !!box) return;
  if (!on) {
    off();
    box.remove();
    box = null;
    lines.length = 0;
    return;
  }
  box = document.body.appendChild(document.createElement("pre"));
  box.style.cssText = "position:fixed;left:0;right:0;bottom:0;z-index:9999;margin:0;padding:4px;"
    + "max-height:40vh;overflow:hidden;pointer-events:none;background:rgba(0,0,0,.8);color:#0f0;"
    + "font:10px/1.3 monospace;white-space:pre-wrap;word-break:break-all";
  const debug = console.debug;
  console.debug = (...args) => { debug.apply(console, args); show(...args); };
  const onError = e => show("error:", e.message, `${e.filename}:${e.lineno}`);
  const onRejection = e => show("rejected:", String(e.reason));
  // Every touch on the page, so a finger that misses the chart shows up too
  const onTouch = e => show(`[touch] ${e.type} fingers=${e.touches.length} on`,
    String(e.target.className || e.target.tagName));
  const listeners = [["error", onError], ["unhandledrejection", onRejection],
    ...["touchstart", "touchend", "touchcancel"].map(type => [type, onTouch])];
  const options = { capture: true, passive: true };
  for (const [type, fn] of listeners) addEventListener(type, fn, options);
  off = () => {
    console.debug = debug;
    for (const [type, fn] of listeners) removeEventListener(type, fn, options);
  };
}

if (globalThis.document) {
  let storage = null;
  try { storage = globalThis.localStorage; } catch (_) {}
  setDebugOverlay(loadSettings(storage).debug);
}
