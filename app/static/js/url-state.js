// The shareable view state as ?session=<base64url of the compact query below>.
//
// The compact query (JSON-free):
//
//   u=id,id              run table (nameId of each name); every run below is an
//                        index into it. Tags are written as nameId too.
//   b=0  g=1,2           base and global runs
//   e=0.9 o=2 r=1 f=base EMA, outliers, Base Range, tag filter
//   x=val,@p             expanded groups (@p = Pinned, @v = Views)
//   c=1:ff0000           run color overrides
//   s=1:d2               run line styles (d dashed, t dotted, then width)
//   t=tag;flags;cmp;hid  one per tag: flags p(inned) c(ollapsed) l(egend)
//                        f(orecast) m/x(1.5x/2x), compare and hidden runs.
//                        Pinned tags come in pinned order.
//   v=id;name;tags;own;;flags;hidden
//                        one per view; own indexes its tags, flags are
//                        r(el) m/x l c, hidden is tag:run pairs
//
// Names made of A-Z a-z 0-9 _ . / - are written as they are; any other name is
// $ + base64url(UTF-8), so no name puts % ? & # or a delimiter into the URL.

import { nameId } from "./format.js";

const toBase64 = (bytes) => {
  let bin = "";
  for (const b of bytes) bin += String.fromCharCode(b);
  return btoa(bin).replace(/\+/g, "-").replace(/\//g, "_").replace(/=+$/, "");
};
const fromBase64 = (s) => Uint8Array.from(atob(s.replace(/-/g, "+").replace(/_/g, "/")), c => c.charCodeAt(0));
const enc = (s) => (/^[\w./-]*$/.test(s) ? s : "$" + toBase64(new TextEncoder().encode(s)));
// Some apps percent-encode $ or @ when a link is pasted, so undo that first
const percentDecode = (s) => { try { return decodeURIComponent(s); } catch (_) { return ""; } };
const dec = (s) => {
  const text = percentDecode(s);
  if (!text.startsWith("$")) return text;
  try {
    return new TextDecoder().decode(fromBase64(text.slice(1)));
  } catch (_) {
    return "";
  }
};
const split = (s, sep = ",") => (s ? s.split(sep) : []);
const HEIGHT_FLAG = { 1.5: "m", 2: "x" };
const heightOf = (flags) => (flags.includes("x") ? 2 : flags.includes("m") ? 1.5 : 1);
const GROUP_ALIAS = { "__pinned__": "@p", "__views__": "@v" };
const GROUP_NAME = { "@p": "__pinned__", "@v": "__views__" };
// Join fields, dropping the empty ones at the end
const record = (fields) => fields.join(";").replace(/;+$/, "");

export const isCompactQuery = (search) => /[?&]u=/.test(search);

export const packSession = (query) => toBase64(new TextEncoder().encode(query));

// Session value -> compact query; null when it is not one (truncated, edited)
export function unpackSession(value) {
  try {
    const query = new TextDecoder().decode(fromBase64(value));
    return /^[\w./\-=&,;:@$]*$/.test(query) ? query : null;
  } catch (_) {
    return null;
  }
}

// state has the shape of the localStorage payload
export function encodeQuery(state) {
  const runs = [];
  const ref = (run) => {
    const i = runs.indexOf(run);
    return i >= 0 ? i : runs.push(run) - 1;
  };
  const refs = (list = []) => list.map(ref).join(",");
  const out = [];
  const add = (key, value) => { if (value !== "") out.push(`${key}=${value}`); };

  add("b", state.baseRun ? String(ref(state.baseRun)) : "");
  add("g", refs(state.globalRuns));
  if (state.ema > 0) add("e", String(Number(state.ema.toFixed(3))));
  if (state.outlierMode > 0) add("o", String(state.outlierMode));
  if (state.baseRangeOnly) add("r", "1");
  if (state.tagFilter !== "any") add("f", state.tagFilter);
  add("x", state.expandedGroups.map(g => GROUP_ALIAS[g] || enc(g)).join(","));
  add("c", Object.entries(state.colorOverrides).map(([run, color]) => `${ref(run)}:${color.slice(1)}`).join(","));
  add("s", Object.entries(state.lineStyles || {}).map(([run, code]) => `${ref(run)}:${code}`).join(","));

  const flagLists = [["p", state.pinned], ["c", state.collapsedTags], ["l", state.legendExpanded], ["f", state.forecastTags]];
  const tags = new Set([
    ...state.pinned, ...state.collapsedTags, ...state.legendExpanded, ...state.forecastTags,
    ...Object.keys(state.heightScales), ...Object.keys(state.A), ...Object.keys(state.legendHidden)
  ]);
  for (const tag of tags) {
    const flags = flagLists.filter(([, list]) => list.includes(tag)).map(([f]) => f).join("") +
      (HEIGHT_FLAG[state.heightScales[tag]] || "");
    add("t", record([nameId(tag), flags, refs(state.A[tag]), refs(state.legendHidden[tag])]));
  }

  for (const view of state.views) {
    const ui = state.viewUi[view.id] || {};
    const positions = (list = []) => list.map(t => view.tags.indexOf(t)).filter(i => i >= 0).join(",");
    const hidden = (state.viewHidden[view.id] || []).flatMap((key) => {
      const [tag, run] = key.split("\0");
      const i = view.tags.indexOf(tag);
      return i >= 0 ? [`${i}:${ref(run)}`] : [];
    }).join(",");
    const flags = (ui.xMode === "rel" ? "r" : "") + (HEIGHT_FLAG[ui.heightScale] || "") +
      (ui.legendExpanded ? "l" : "") + (ui.collapsed ? "c" : "");
    add("v", record([enc(view.id), enc(view.name), view.tags.map(nameId).join(","),
      positions(view.ownAxes), "", flags, hidden])); // 5th field: unused
  }

  if (runs.length > 0) out.unshift(`u=${runs.map(nameId).join(",")}`);
  return out.join("&");
}

// shortcut: colliding ids resolve to the first name (runs: the newest); with 32
// bits that takes thousands of names to become likely
function idMap(names) {
  const map = new Map();
  for (const name of names) if (!map.has(nameId(name))) map.set(nameId(name), name);
  return map;
}

// Returns the same shape; the Store validates tags and values. runNames and
// tagNames are what the server has: ids are looked up in them.
export function decodeQuery(search, runNames, tagNames) {
  const params = {};
  for (const part of search.replace(/^\?/, "").split("&")) {
    const i = part.indexOf("=");
    if (i > 0) (params[part.slice(0, i)] ||= []).push(part.slice(i + 1));
  }
  const get = (key) => params[key]?.[0] ?? "";
  const runById = idMap(runNames);
  const matches = []; // for the debug console
  const runs = split(get("u")).map((id) => {
    matches.push({ kind: "run", id, name: runById.get(id) ?? "(no match)" });
    return runById.get(id);
  });
  // Links from before tags were hashed carry the name itself
  const tagById = idMap(tagNames);
  const known = new Set(tagNames);
  const tagOf = (s) => {
    const name = tagById.get(s) || dec(s);
    matches.push({ kind: "tag", id: s, name: known.has(name) ? name : "(no match)" });
    return name;
  };
  const run = (i) => runs[Number(i)];
  const refs = (s) => split(s).map(run).filter(r => r !== undefined);

  const state = {
    baseRun: get("b") === "" ? undefined : run(get("b")),
    globalRuns: refs(get("g")),
    A: {},
    pinned: [], collapsedTags: [], legendExpanded: [], forecastTags: [],
    heightScales: {}, legendHidden: {},
    ema: parseFloat(get("e")),
    outlierMode: Number(get("o") || 0),
    baseRangeOnly: get("r") === "1",
    tagFilter: get("f") || "any",
    expandedGroups: split(get("x")).map(g => GROUP_NAME[percentDecode(g)] || dec(g)),
    colorOverrides: Object.fromEntries(split(get("c")).map((pair) => {
      const [i, color] = pair.split(":");
      return [run(i), `#${color}`];
    }).filter(([name]) => name !== undefined)),
    lineStyles: Object.fromEntries(split(get("s")).map((pair) => {
      const [i, code] = pair.split(":");
      return [run(i), code];
    }).filter(([name]) => name !== undefined)),
    views: [], viewUi: {}, viewHidden: {}
  };

  for (const value of params.t || []) {
    const [name, flags = "", compare, hidden] = value.split(";");
    const tag = tagOf(name);
    if (flags.includes("p")) state.pinned.push(tag);
    if (flags.includes("c")) state.collapsedTags.push(tag);
    if (flags.includes("l")) state.legendExpanded.push(tag);
    if (flags.includes("f")) state.forecastTags.push(tag);
    if (heightOf(flags) !== 1) state.heightScales[tag] = heightOf(flags);
    if (compare) state.A[tag] = refs(compare);
    if (hidden) state.legendHidden[tag] = refs(hidden);
  }

  for (const value of params.v || []) {
    const [rawId, name = "", tagList, own, , flags = "", hidden] = value.split(";");
    const id = dec(rawId);
    const tags = split(tagList).map(tagOf);
    const at = (s) => split(s).map(i => tags[Number(i)]).filter(t => t !== undefined);
    state.views.push({ id, name: dec(name), tags, ownAxes: at(own) });
    state.viewUi[id] = {
      xMode: flags.includes("r") ? "rel" : "step",
      heightScale: heightOf(flags),
      legendExpanded: flags.includes("l"),
      collapsed: flags.includes("c")
    };
    state.viewHidden[id] = split(hidden).flatMap((pair) => {
      const [t, r] = pair.split(":");
      return tags[Number(t)] !== undefined && run(r) !== undefined ? [`${tags[Number(t)]}\0${run(r)}`] : [];
    });
  }
  console.debug("[url] name matching", matches);
  return state;
}
