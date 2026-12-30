# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""SVG post-processing and interactive HTML/UX viewer for Psyre schematics."""

import atexit
import base64
from collections.abc import Iterable, Mapping, Sequence
import dataclasses
import gzip
import html
import json
import math
import os
import re
import tempfile
import threading
from typing import Any, Literal
import uuid
import xml.etree.ElementTree as ET

_LAZY_GZIP_THRESHOLD_BYTES = 256 * 1024
_FONT_STACK = (
    '-apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif'
)
_EMBED_DOC_HEAD = (
    '<!DOCTYPE html>\n'
    '<html>\n'
    '<head>\n'
    '<meta charset="utf-8">\n'
    '<style>'
    'html,body{margin:0;padding:0;background:transparent;}'
    '.psyre-viz-card{margin:0!important;}'
    '</style>\n'
    '</head>\n'
    '<body>\n'
)


def canonical_state_key(expanded: Iterable[str]) -> str:
  """Encodes a set of expanded prefixes into a `|`-joined state key."""
  return '|'.join(
      p.replace('%', '%25').replace('|', '%7C') for p in sorted(set(expanded))
  )


_JS_PLACEHOLDER_RE = re.compile(
    '|'.join(
        re.escape(tok)
        for tok in (
            '__UID__',
            '__ALL_PREFIXES__',
            '__AVAIL_KEYS__',
            '__GZ_VIEWS__',
            '__INIT_KEY__',
            '__DEFAULT_HINT__',
            '__EXPAND_ALL_EXPR__',
            '__EXPAND_ALL_MSG__',
            '__LEVELS__',
            '__H__',
        )
    )
)


def _safe_inline_json(value: Any) -> str:
  """Serializes `value` as JSON escaped for inline `<script>` embedding."""
  return (
      json.dumps(value, separators=(',', ':'))
      .replace('<', '\\u003c')
      .replace('>', '\\u003e')
      .replace('&', '\\u0026')
  )


RankDir = Literal['LR', 'TB']
SplineMode = Literal[
    'spline', 'rounded', 'polyline', 'curved', 'ortho', 'line'
]
NodeKind = Literal[
    'when',
    'whennot',
    'merge',
    'current',
    'fby',
    'post',
    'shift',
    'ifthenelse',
    'sigma',
    'fifo',
    'counter',
    'and_gate',
    'or_gate',
    'not_gate',
    'static_stream',
    'static_stream_node',
    'other',
]

# Schematic color palette (fill, border, text).
STYLE_SELECTOR = ('#FEF3C7', '#D97706', '#78350F')
STYLE_MUX = ('#CCFBF1', '#0D9488', '#134E4A')
STYLE_FBY = ('#EDE9FE', '#6D28D9', '#3B0764')
STYLE_POST = ('#6D28D9', '#3B0764', '#FFFFFF')
STYLE_STATEFUL = ('#F3E8FF', '#7C3AED', '#3B0764')
STYLE_STATIC_STREAM = ('#FFFFFF', '#475569', '#0F172A')
STYLE_AGGREGATE = ('#FCE7F3', '#DB2777', '#831843')
STYLE_AGGREGATE_CLUSTER = ('#FDF2F8', '#EC4899', '#831843')
STYLE_COMB = ('#F8FAFC', '#475569', '#0F172A')
STYLE_INPUT = ('#ECFDF5', '#059669', '#065F46')
STYLE_CONST = ('#F1F5F9', '#94A3B8', '#334155')
STYLE_NET_REF = ('#F0F9FF', '#0284C7', '#0C4A6E')
STYLE_RST_REF = ('#FFF1F2', '#E11D48', '#881337')
STYLE_OUTPUT = ('#EFF6FF', '#2563EB', '#1E3A8A')
STYLE_CYCLE = ('#FEE2E2', '#DC2626', '#7F1D1D')

_SVG_NS = 'http://www.w3.org/2000/svg'
ET.register_namespace('', _SVG_NS)
_TAG_A = f'{{{_SVG_NS}}}a'
_TAG_G = f'{{{_SVG_NS}}}g'
_TAG_POLYGON = f'{{{_SVG_NS}}}polygon'
_TAG_POLYLINE = f'{{{_SVG_NS}}}polyline'
_TAG_PATH = f'{{{_SVG_NS}}}path'
_TAG_CIRCLE = f'{{{_SVG_NS}}}circle'
_TAG_ELLIPSE = f'{{{_SVG_NS}}}ellipse'
_TAG_LINE = f'{{{_SVG_NS}}}line'
_TAG_RECT = f'{{{_SVG_NS}}}rect'
_TAG_TEXT = f'{{{_SVG_NS}}}text'
_TAG_TSPAN = f'{{{_SVG_NS}}}tspan'
_TAG_TITLE = f'{{{_SVG_NS}}}title'
_TAG_DESC = f'{{{_SVG_NS}}}desc'
_KEEP_WS_TAGS = frozenset({_TAG_TEXT, _TAG_TSPAN, _TAG_TITLE, _TAG_DESC})
_STATIC_DROP_TAGS = frozenset({_TAG_POLYGON, _TAG_PATH})
_TRAP_SHAPES = {
    'current': 'current-trapezoid',
    'merge': 'mux-trapezoid',
    'when': 'selector-trapezoid',
    'whennot': 'selector-trapezoid',
}
_LOGIC_GATE_SHAPES = {
    'and_gate': 'and-gate',
    'or_gate': 'or-gate',
    'not_gate': 'not-gate',
}

_NUM = r'-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?'
_PATH_COORD_RE = re.compile(rf'({_NUM}),({_NUM})')
_PATH_TOKEN_RE = re.compile(rf'([A-Za-z])|({_NUM})')
_TRANSLATE_RE = re.compile(rf'translate\(\s*({_NUM})[,\s]+({_NUM})\s*\)')
_SVG_ANCHOR_RE = re.compile(r'<(?:[A-Za-z_][\w.-]*:)?a\b')
_STATIC_EXP_RE = re.compile(
    r"'(?:\\.|[^'\\])*'|\"(?:\\.|[^\"\\])*\"|(?<=[)\]])(\d+|\*)"
)

_TEMP_EXPORT_LOCK = threading.Lock()
_TEMP_EXPORT_DIR: tempfile.TemporaryDirectory[str] | None = None

_LEGEND_ITEMS: tuple[tuple[str, str], ...] = (
    (
        f'background:{STYLE_SELECTOR[0]};border:1px solid {STYLE_SELECTOR[1]}',
        'when',
    ),
    (f'background:{STYLE_MUX[0]};border:1px solid {STYLE_MUX[1]}', 'merge'),
    (f'background:{STYLE_MUX[0]};border:3px double {STYLE_MUX[1]}', 'current'),
    (
        f'background:{STYLE_FBY[0]};border:1px solid {STYLE_FBY[1]}',
        'fby/pre (∨)',
    ),
    (
        (
            f'background:linear-gradient(90deg,{STYLE_FBY[0]} 60%,'
            f'{STYLE_SELECTOR[0]} 60%);border:1px solid {STYLE_FBY[1]}'
        ),
        'shift (∨»)',
    ),
    (
        f'background:{STYLE_POST[0]};border:1px solid {STYLE_POST[1]}',
        'post (∧)',
    ),
    (
        f'background:{STYLE_STATEFUL[0]};border:1px solid {STYLE_STATEFUL[1]}',
        'morph · Σ · FIFO',
    ),
    (
        (
            f'background:{STYLE_STATIC_STREAM[0]};'
            f'border:1px solid {STYLE_STATIC_STREAM[1]}'
        ),
        'u(v)<sup>*</sup> static',
    ),
    (
        (
            'background:#F8FAFC;border:1px dashed #94A3B8;'
            'width:13px;border-radius:4px'
        ),
        'clock domain',
    ),
    (
        (
            'background:transparent;border-top:2px dashed #7C3AED;'
            'width:16px;height:0;border-radius:0'
        ),
        'back-edge',
    ),
    (
        (
            'background:transparent;border-top:2px dotted #E11D48;'
            'width:16px;height:0;border-radius:0'
        ),
        'reset',
    ),
)

_VIEWER_CSS = (
    '__R__.psyre-viz-card{font-family:__FONT__;border:1px solid #CBD5E1;'
    'border-radius:10px;background:#FFF;color:#0F172A;overflow:hidden;'
    'overflow-anchor:none;box-shadow:0 1px 3px rgba(15,23,42,.06);'
    'margin:8px 0;user-select:none}'
    '__R__ .psyre-viz-toolbar{display:flex;align-items:center;'
    'justify-content:space-between;gap:8px;padding:8px 12px;'
    'background:#F8FAFC;border-bottom:1px solid #E2E8F0;font-size:12.5px}'
    '__R__ .psyre-viz-title{font-weight:600;color:#0F172A;display:flex;'
    'align-items:center;gap:8px}'
    '__R__ .psyre-viz-badge{font-size:11px;font-weight:600;padding:2px 7px;'
    'border-radius:999px;background:#E2E8F0;color:#334155}'
    '__R__ .psyre-viz-controls{display:flex;align-items:center;gap:4px}'
    '__R__ .psyre-viz-btn{border:1px solid #CBD5E1;background:#FFF;'
    'color:#1E293B;border-radius:6px;padding:3px 9px;font-size:12px;'
    'font-weight:500;cursor:pointer;line-height:1.4}'
    '__R__ .psyre-viz-btn:hover{background:#F1F5F9;border-color:#94A3B8}'
    '__R__ .psyre-viz-zoom-label{min-width:46px;text-align:center;'
    'font-variant-numeric:tabular-nums;color:#475569;font-size:11.5px}'
    '__R__ .psyre-viz-crumbs{display:flex;flex-wrap:wrap;align-items:center;'
    'gap:4px;padding:5px 12px;background:#F1F5F9;'
    'border-bottom:1px solid #E2E8F0;font-size:11.5px;color:#475569}'
    '__R__ .psyre-viz-crumb{border:none;background:transparent;color:#2563EB;'
    'padding:1px 5px;border-radius:4px;font:inherit;font-weight:500;'
    'cursor:pointer}'
    '__R__ .psyre-viz-crumb:hover{background:#E2E8F0;text-decoration:underline}'
    '__R__ .psyre-viz-crumb-cur{font-weight:600;color:#0F172A;padding:1px 4px}'
    '__R__ .psyre-viz-crumb-tpl{font-weight:400;color:#64748B;margin-left:3px}'
    '__R__ .psyre-viz-crumb-sep{color:#94A3B8}'
    '__R__ .psyre-viz-up{margin-right:4px;padding:1px 7px;font-size:11px}'
    '__R__ .psyre-viz-up:disabled{opacity:.45;cursor:default}'
    '__R__ g.node[data-psyre-drilldown]:hover polygon,'
    '__R__ g.node[data-psyre-drilldown]:hover path{'
    'stroke:#0284C7;stroke-width:2.8px}'
    '__R__ .psyre-viz-stage{position:relative;width:100%;height:__H__px;'
    'overflow:hidden;overflow:clip;overflow-anchor:none;cursor:grab;'
    'background-color:#FFF;'
    'background-image:radial-gradient(#E2E8F0 1px,transparent 1px);'
    'background-size:18px 18px;touch-action:none}'
    '__R__ .psyre-viz-stage.dragging{cursor:grabbing}'
    '__R__ .psyre-viz-zoom-rail{position:absolute;left:12px;top:50%;'
    'transform:translateY(-50%);z-index:10;display:flex;'
    'flex-direction:column;align-items:center;gap:4px;padding:6px 5px;'
    'background:rgba(248,250,252,.95);border:1px solid #CBD5E1;'
    'border-radius:8px;box-shadow:0 2px 6px rgba(15,23,42,.08);'
    'cursor:default}'
    '__R__ .psyre-viz-zoom-rail .psyre-viz-btn{width:24px;height:22px;'
    'padding:0;display:flex;align-items:center;justify-content:center;'
    'font-size:13px;font-weight:600;line-height:1}'
    '__R__ .psyre-viz-zoom-track{position:relative;width:24px;height:140px;'
    'cursor:ns-resize;touch-action:none;border-radius:4px}'
    '__R__ .psyre-viz-zoom-track:focus-visible{'
    'outline:2px solid #2563EB;outline-offset:1px}'
    '__R__ .psyre-viz-zoom-bar{position:absolute;left:50%;top:8px;'
    'bottom:8px;width:4px;transform:translateX(-50%);background:#CBD5E1;'
    'border-radius:999px}'
    '__R__ .psyre-viz-zoom-tick{position:absolute;left:4px;right:4px;'
    'height:1.5px;background:#94A3B8;pointer-events:none}'
    '__R__ .psyre-viz-zoom-thumb{position:absolute;left:50%;top:0;'
    'width:18px;height:10px;transform:translate(-50%,65px);'
    'background:#2563EB;border:1.5px solid #FFF;border-radius:5px;'
    'box-shadow:0 1px 3px rgba(15,23,42,.3);cursor:grab;'
    'transition:background .1s ease}'
    '__R__ .psyre-viz-zoom-thumb:hover,'
    '__R__ .psyre-viz-zoom-thumb.dragging{background:#1D4ED8}'
    '__R__ .psyre-viz-zoom-thumb.dragging{cursor:grabbing}'
    '__R__ .psyre-viz-zoom-readout{font-size:10px;'
    'font-variant-numeric:tabular-nums;color:#475569;line-height:1.2;'
    'min-width:32px;text-align:center}'
    '__R__ .psyre-viz-canvas{position:absolute;left:0;top:0;'
    'transform-origin:0 0;will-change:transform}'
    '__R__ .psyre-viz-view{display:none}'
    '__R__ .psyre-viz-view.active{display:block}'
    '__R__ .psyre-viz-view svg{display:block;overflow:visible}'
    '__R__ g.node,__R__ g.edge{cursor:pointer}'
    '__R__ g.node[data-psyre-fsm-box]:hover polygon,'
    '__R__ g.node[data-psyre-fsm-box]:hover path{'
    'stroke-width:2.6px;filter:brightness(.96)}'
    '__R__ g.cluster[data-psyre-fsm-cluster]{cursor:pointer}'
    '__R__ g.cluster[data-psyre-fsm-cluster]:hover>polygon,'
    '__R__ g.cluster[data-psyre-fsm-cluster]:hover>path{stroke-width:2.3px}'
    '__R__.has-selection g.node,__R__.has-selection g.edge{opacity:.22}'
    '__R__.has-selection g.node.selected,'
    '__R__.has-selection g.edge.selected{opacity:1}'
    '__R__ .psyre-viz-footer{display:flex;flex-direction:column;'
    'align-items:stretch;gap:5px;padding:6px 12px;'
    'background:#F8FAFC;border-top:1px solid #E2E8F0;font-size:11.5px;'
    'color:#475569;font-family:ui-monospace,SFMono-Regular,Menlo,monospace}'
    '__R__ .psyre-viz-info{height:18px;line-height:18px;min-width:0;'
    'white-space:nowrap;overflow:hidden;text-overflow:ellipsis;'
    'contain:layout style}'
    '__R__ .psyre-viz-legend{display:flex;flex-wrap: wrap;'
    'align-items:center;gap:10px;font-family:__FONT__;white-space:nowrap;'
    'color:#64748B}'
    '__R__ .psyre-swatch{display:inline-block;width:9px;height:9px;'
    'border-radius:2px;margin-right:4px;vertical-align:middle}'
)

_VIEWER_JS = r"""(() => {
const $ = (s) => document.getElementById("__UID__" + s);
const root = $("_root"), stage = $("_stage"), canvas = $("_canvas");
const zoomEl = $("_zoom"), zoomRail = $("_zoom_rail");
const zoomTrack = $("_zoom_track"), zoomThumb = $("_zoom_thumb");
const zoomTick = $("_zoom_tick"), zoomRailVal = $("_zoom_rail_val");
const infoEl = $("_info"), badgeEl = $("_badge"), crumbsEl = $("_crumbs");
if (!root || !stage || !canvas) return;
const hasOwn = (o, k) => Object.prototype.hasOwnProperty.call(o, k);
const allPrefixes = __ALL_PREFIXES__, allPrefixSet = new Set(allPrefixes);
const availableKeys = __AVAIL_KEYS__, availableKeySet = new Set(availableKeys);
const levels = __LEVELS__;
const expandBtn = $("_expand_all"), collapseBtn = $("_collapse_all");
let curLevelId = "", curLocalKey = __INIT_KEY__;
let curPrefixes = allPrefixes, curPrefixSet = allPrefixSet;
let curKeys = availableKeys, curKeySet = availableKeySet;
let curDrilldown = hasOwn(levels, "") ? levels[""].drilldown : {};
let navStack = hasOwn(levels, "") ? [{
  level: "", label: levels[""].label, viewKey: curLocalKey,
  scale: 1, tx: 0, ty: 0, userMoved: false,
}] : [];
const gzViews = __GZ_VIEWS__;
const lazyMode = Object.keys(gzViews).length > 0;
const viewCache = new Map(), pendingViews = new Map();
const svgIndexCache = new WeakMap();
let curViewEl = null, curSvg = null;
for (const el of canvas.querySelectorAll(".psyre-viz-view")) {
  viewCache.set(el.getAttribute("data-psyre-view") || "", el);
  if (!curViewEl || el.classList.contains("active")) curViewEl = el;
}
curSvg = curViewEl ? curViewEl.querySelector("svg") : null;
if (!curSvg) return;
let switchSeq = 0;
const expandedSet = new Set();
const encodeStateKey = (ps) => Array.from(new Set(ps)).sort()
  .map((p) => p.replace(/%/g, "%25").replace(/\|/g, "%7C")).join("|");
const decodeStateKey = (k) => !k ? [] : k.split("|").filter(Boolean)
  .map((p) => p.replace(/%7C/g, "|").replace(/%25/g, "%"));
const decodeLabel = (p) => p.replace(/%2F/g, "/").replace(/%25/g, "%");
const setExpandedFromKey = (k) => {
  expandedSet.clear();
  for (const p of decodeStateKey(k)) expandedSet.add(p);
};
setExpandedFromKey(__INIT_KEY__);
const defaultMsg = __DEFAULT_HINT__;
const BASE_MAX_SCALE = 12.0, TRACK_PAD = 8;
let scale = 1, tx = 0, ty = 0, minScale = 0.03, maxScale = BASE_MAX_SCALE;
let logMin = Math.log(minScale), logMax = Math.log(maxScale);
let logSpan = logMax - logMin;
let dragging = false, moved = false, startX = 0, startY = 0;
let userMoved = false, lockedEl = null, lockedInfo = null, hoverG = null;
let selectedEls = [], trackH = 140, tickDirty = true;
let rafId = 0, dirtyScale = false, lastStageW = 0, lastStageH = 0;
// Update the fixed-height info bar without causing outer layout reflow.
const setInfo = (msg) => {
  const text = msg || defaultMsg;
  if (infoEl.textContent === text) return;
  infoEl.textContent = text;
  infoEl.title = text;
};
const setZoomBounds = (lo, hi) => {
  if (lo === minScale && hi === maxScale) return;
  minScale = lo; maxScale = hi;
  logMin = Math.log(lo); logMax = Math.log(hi); logSpan = logMax - logMin;
  tickDirty = true;
  if (zoomTrack) {
    zoomTrack.setAttribute(
      "aria-valuemin", String(Math.max(0.05, +(lo * 100).toFixed(2))));
    zoomTrack.setAttribute("aria-valuemax", String(Math.round(hi * 100)));
  }
};
const formatPct = (s) => {
  const raw = s * 100;
  if (raw < 1) return +raw.toFixed(2);
  if (raw < 10) return +raw.toFixed(1);
  return Math.round(raw);
};
const scaleToRatio = (s) =>
  (Math.log(Math.min(maxScale, Math.max(minScale, s))) - logMin) / logSpan;
const ratioToScale = (r) =>
  Math.exp(logMin + Math.min(1, Math.max(0, r)) * logSpan);
const updateZoomCursor = () => {
  const pct = formatPct(scale), pctText = `${pct}%`;
  zoomEl.textContent = pctText;
  if (zoomRailVal) zoomRailVal.textContent = pctText;
  if (!zoomTrack || !zoomThumb) return;
  const usable = Math.max(1, trackH - 2 * TRACK_PAD);
  const y = TRACK_PAD + (1 - scaleToRatio(scale)) * usable - 5;
  zoomThumb.style.transform = `translate(-50%,${y.toFixed(1)}px)`;
  zoomTrack.setAttribute("aria-valuenow", String(pct));
  if (zoomTick && tickDirty) {
    zoomTick.style.top =
      `${(TRACK_PAD + (1 - scaleToRatio(1.0)) * usable).toFixed(1)}px`;
    tickDirty = false;
  }
};
const commitTransform = () => {
  rafId = 0;
  const sStr = scale.toFixed(scale < 0.05 ? 6 : 4);
  canvas.style.transform =
    `translate(${tx.toFixed(1)}px,${ty.toFixed(1)}px) scale(${sStr})`;
  if (dirtyScale) { dirtyScale = false; updateZoomCursor(); }
};
const scheduleRender = (scaleChanged, immediate = false) => {
  if (scaleChanged) dirtyScale = true;
  if (immediate) {
    if (rafId) { cancelAnimationFrame(rafId); rafId = 0; }
    commitTransform();
  } else if (!rafId) rafId = requestAnimationFrame(commitTransform);
};
const svgNaturalSize = () => {
  if (!curSvg) return { w: 400, h: 300 };
  const vb = curSvg.viewBox && curSvg.viewBox.baseVal;
  if (vb && vb.width > 0 && vb.height > 0) {
    return { w: vb.width * (96 / 72), h: vb.height * (96 / 72) };
  }
  const r = curSvg.getBoundingClientRect();
  return { w: (r.width / scale) || 400, h: (r.height / scale) || 300 };
};
const refreshTrackH = () => {
  const h = zoomTrack ? zoomTrack.clientHeight : 0;
  if (h > 0 && h !== trackH) { trackH = h; tickDirty = true; }
};
const fitToStage = () => {
  refreshTrackH();
  const sw = stage.clientWidth || 640, sh = stage.clientHeight || __H__;
  lastStageW = sw; lastStageH = sh;
  const { w, h } = svgNaturalSize();
  const availW = Math.max(1, sw - 28), availH = Math.max(1, sh - 28);
  const fit = Math.min(availW / w, availH / h);
  const span = Math.max(w / availW, h / availH);
  const lo = Math.min(0.03, Math.max(0.0005, fit * 0.5));
  const hi = Math.min(
    64.0, Math.max(BASE_MAX_SCALE, fit * 6, BASE_MAX_SCALE * (span / 4)));
  setZoomBounds(lo, hi);
  scale = Math.min(2.0, Math.max(minScale, fit));
  tx = (sw - w * scale) * 0.5; ty = (sh - h * scale) * 0.5;
  scheduleRender(true, true);
};
const resetOneToOne = () => {
  userMoved = true; scale = 1;
  const { w, h } = svgNaturalSize();
  tx = Math.max(12, ((stage.clientWidth || 640) - w) * 0.5);
  ty = Math.max(12, ((stage.clientHeight || __H__) - h) * 0.5);
  scheduleRender(true, true);
};
const setScaleAtLocal = (targetScale, px, py) => {
  userMoved = true;
  const next = Math.min(maxScale, Math.max(minScale, targetScale));
  const ratio = next / scale;
  tx = px - (px - tx) * ratio; ty = py - (py - ty) * ratio; scale = next;
  scheduleRender(true);
};
const zoomAtClient = (factor, clientX, clientY) => {
  const r = stage.getBoundingClientRect();
  setScaleAtLocal(scale * factor, clientX - r.left, clientY - r.top);
};
const zoomCenter = (factor) => setScaleAtLocal(
  scale * factor, (stage.clientWidth || 640) * 0.5,
  (stage.clientHeight || __H__) * 0.5);
const clearSelection = () => {
  lockedEl = null; lockedInfo = null;
  root.classList.remove("has-selection");
  for (const el of selectedEls) el.classList.remove("selected");
  selectedEls = [];
  setInfo(defaultMsg);
};
const applySelection = (els, targetEl, info) => {
  for (const el of selectedEls) el.classList.remove("selected");
  selectedEls = els;
  for (const el of els) el.classList.add("selected");
  lockedEl = targetEl; lockedInfo = info;
  root.classList.add("has-selection");
  setInfo(info);
};
const getSvgIndex = (svg) => {
  let idx = svgIndexCache.get(svg);
  if (idx) return idx;
  const nodes = new Map(), nets = new Map(), edges = new Map();
  const push = (m, k, v) => {
    let a = m.get(k); if (!a) { a = []; m.set(k, a); } a.push(v);
  };
  for (const n of svg.querySelectorAll("g.node")) {
    const k = n.getAttribute("data-psyre-key") || "";
    if (!k) continue;
    push(nodes, k, n);
    const net = n.getAttribute("data-psyre-net") || "";
    if (net) push(nets, net, k);
  }
  for (const e of svg.querySelectorAll("g.edge")) {
    const s = e.getAttribute("data-psyre-src") || "";
    const d = e.getAttribute("data-psyre-dst") || "";
    if (s) push(edges, s, e);
    if (d && d !== s) push(edges, d, e);
  }
  idx = { nodes, nets, edges };
  svgIndexCache.set(svg, idx);
  return idx;
};
const decodeGzSvg = async (b64) => {
  if (typeof DecompressionStream === "undefined") {
    throw new Error("DecompressionStream unavailable");
  }
  const bin = atob(b64), bytes = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
  return await new Response(
    new Blob([bytes]).stream().pipeThrough(new DecompressionStream("gzip"))
  ).text();
};
const ensureViewEl = (key) => {
  const cached = viewCache.get(key);
  if (cached) return Promise.resolve(cached);
  const inflight = pendingViews.get(key);
  if (inflight) return inflight;
  const b64 = hasOwn(gzViews, key) ? gzViews[key] : "";
  if (!b64) return Promise.resolve(null);
  setInfo("Decompressing view...");
  const p = decodeGzSvg(b64).then((svgMarkup) => {
    const div = document.createElement("div");
    div.className = "psyre-viz-view";
    div.setAttribute("data-psyre-view", key);
    div.innerHTML = svgMarkup;
    viewCache.set(key, div);
    delete gzViews[key];
    pendingViews.delete(key);
    return div;
  }, (err) => { pendingViews.delete(key); throw err; });
  pendingViews.set(key, p);
  return p;
};
const renderCrumbs = () => {
  if (!crumbsEl) return;
  crumbsEl.textContent = "";
  const up = document.createElement("button");
  up.type = "button";
  up.className = "psyre-viz-btn psyre-viz-up";
  up.textContent = "↑ Up";
  up.title = "Return to parent level (Alt+←)";
  up.disabled = navStack.length <= 1;
  up.addEventListener("click", () => jumpToCrumb(navStack.length - 2));
  crumbsEl.appendChild(up);
  navStack.forEach((entry, idx) => {
    if (idx > 0) {
      const sep = document.createElement("span");
      sep.className = "psyre-viz-crumb-sep";
      sep.textContent = "›";
      crumbsEl.appendChild(sep);
    }
    const isLast = idx === navStack.length - 1;
    if (isLast) {
      const cur = document.createElement("span");
      cur.className = "psyre-viz-crumb-cur";
      cur.setAttribute("aria-current", "location");
      cur.textContent = entry.label;
      const lvl = hasOwn(levels, entry.level) ? levels[entry.level] : null;
      if (entry.level && lvl && lvl.label && lvl.label !== entry.label) {
        const tag = document.createElement("span");
        tag.className = "psyre-viz-crumb-tpl";
        tag.textContent = `(${lvl.label})`;
        cur.appendChild(tag);
      }
      crumbsEl.appendChild(cur);
    } else {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "psyre-viz-crumb";
      btn.textContent = entry.label;
      btn.addEventListener("click", () => jumpToCrumb(idx));
      crumbsEl.appendChild(btn);
    }
  });
};
const syncLevelChrome = (lvlId) => {
  const lvl = hasOwn(levels, lvlId) ? levels[lvlId] : null;
  if (!lvl) return;
  curLevelId = lvlId;
  curPrefixes = lvl.prefixes; curPrefixSet = new Set(curPrefixes);
  curKeys = lvl.keys; curKeySet = new Set(curKeys);
  curDrilldown = lvl.drilldown || {};
  if (badgeEl) badgeEl.textContent = lvl.badge;
  if (expandBtn) expandBtn.hidden = !lvl.showExpand;
  if (collapseBtn) collapseBtn.hidden = !lvl.showCollapse;
  renderCrumbs();
};
const mountView = async (lvlId, localKey, statusMsg, nextStack, restoreCam) => {
  const lvl = hasOwn(levels, lvlId) ? levels[lvlId] : null;
  const keyOk = lvl
    ? hasOwn(lvl.viewIds, localKey) : availableKeySet.has(localKey);
  if (!keyOk) return;
  const storageKey = lvl ? lvl.viewIds[localKey] : localKey;
  const seq = ++switchSeq;
  let targetEl;
  try { targetEl = await ensureViewEl(storageKey); } catch (err) {
    if (seq === switchSeq) setInfo(`Failed to render view: ${err}`);
    return;
  }
  if (seq !== switchSeq || !targetEl) return;
  if (nextStack) { navStack = nextStack; syncLevelChrome(lvlId); }
  curLocalKey = localKey;
  setExpandedFromKey(localKey);
  if (curViewEl && curViewEl !== targetEl) {
    curViewEl.classList.remove("active");
    if (lazyMode) curViewEl.remove();
  }
  if (lazyMode && targetEl.parentNode !== canvas) canvas.appendChild(targetEl);
  targetEl.classList.add("active");
  curViewEl = targetEl; curSvg = targetEl.querySelector("svg"); hoverG = null;
  clearSelection();
  if (statusMsg) setInfo(statusMsg);
  userMoved = false; fitToStage();
  if (restoreCam && restoreCam.userMoved) {
    scale = Math.min(maxScale, Math.max(minScale, restoreCam.scale));
    tx = restoreCam.tx; ty = restoreCam.ty; userMoved = true;
    scheduleRender(true, true);
  }
};
const switchView = (nextKey, statusMsg) =>
  mountView(curLevelId, nextKey, statusMsg, null, null);
const snapshotTop = () => {
  if (!navStack.length) return;
  const top = navStack[navStack.length - 1];
  top.viewKey = curLocalKey; top.scale = scale;
  top.tx = tx; top.ty = ty; top.userMoved = userMoved;
};
const drillInto = (pfx, targetId) => {
  if (!hasOwn(levels, targetId)) return;
  const tpl = levels[targetId];
  snapshotTop();
  const seg = decodeLabel(pfx.split("/").filter(Boolean).pop() || pfx);
  const nextStack = navStack.concat([{
    level: targetId, label: seg, viewKey: tpl.initKey,
    scale: 1, tx: 0, ty: 0, userMoved: false,
  }]);
  const note = tpl.label && tpl.label !== seg ? ` (${tpl.label})` : "";
  mountView(
    targetId, tpl.initKey,
    `Opened '${seg}'${note} · click breadcrumb or Alt+← to return`,
    nextStack, null);
};
const jumpToCrumb = (idx) => {
  if (idx < 0 || idx >= navStack.length - 1) return;
  const nextStack = navStack.slice(0, idx + 1);
  const entry = nextStack[idx];
  mountView(
    entry.level, entry.viewKey, `Returned to '${entry.label}'`,
    nextStack, entry);
};
const ancestorPrefixes = (pfx, includeSelf) => {
  const parts = pfx.split("/").filter(Boolean);
  const lim = includeSelf ? parts.length : parts.length - 1, res = [];
  for (let i = 1; i <= lim; i++) {
    const anc = parts.slice(0, i).join("/");
    if (curPrefixSet.has(anc)) res.push(anc);
  }
  return res;
};
const expandPrefix = (pfx) => {
  if (pfx && hasOwn(curDrilldown, pfx)) {
    drillInto(pfx, curDrilldown[pfx]);
    return;
  }
  if (pfx && !curPrefixSet.has(pfx)) {
    setInfo(`${decodeLabel(pfx)} expansion omitted in compact view.`);
    return;
  }
  const ancs = ancestorPrefixes(pfx, true), cand = new Set(expandedSet);
  for (const a of ancs) cand.add(a);
  let nextKey = encodeStateKey(cand);
  if (!curKeySet.has(nextKey)) nextKey = encodeStateKey(ancs);
  if (!curKeySet.has(nextKey)) {
    let bestKey = encodeStateKey(curPrefixes), bestLen = Infinity;
    for (const k of curKeys) {
      const ks = decodeStateKey(k);
      if (ancs.every((a) => ks.includes(a)) && ks.length < bestLen) {
        bestKey = k; bestLen = ks.length;
      }
    }
    if (bestLen === Infinity) {
      setInfo(`${decodeLabel(pfx)} expansion omitted in compact view.`);
      return;
    }
    nextKey = bestKey;
  }
  switchView(
    nextKey,
    `Expanded '${decodeLabel(pfx)}' (click cluster header/box to collapse)`);
};
const collapsePrefix = (pfx) => {
  const cand = Array.from(expandedSet).filter(
    (it) => it !== pfx && !it.startsWith(pfx + "/"));
  let nextKey = encodeStateKey(cand);
  if (!curKeySet.has(nextKey)) {
    nextKey = encodeStateKey(ancestorPrefixes(pfx, false));
  }
  if (!curKeySet.has(nextKey)) nextKey = "";
  switchView(
    nextKey, `Collapsed '${decodeLabel(pfx)}' (click ⊞ box to expand)`);
};
stage.addEventListener("wheel", (ev) => {
  if (!ev.ctrlKey && !ev.metaKey) return;
  ev.preventDefault();
  const ms = ev.deltaMode === 1 ? 32 : (ev.deltaMode === 2 ? 320 : 1);
  zoomAtClient(Math.exp(-ev.deltaY * ms * 0.032), ev.clientX, ev.clientY);
}, { passive: false });
let lastGestureScale = 1;
stage.addEventListener("gesturestart", (ev) => {
  ev.preventDefault(); lastGestureScale = ev.scale || 1;
}, { passive: false });
stage.addEventListener("gesturechange", (ev) => {
  ev.preventDefault();
  const cs = ev.scale || 1;
  if (lastGestureScale > 0 && cs > 0) {
    zoomAtClient(Math.pow(cs / lastGestureScale, 2.2), ev.clientX, ev.clientY);
  }
  lastGestureScale = cs;
}, { passive: false });
if (zoomRail) {
  for (const e of ["pointerdown", "mousedown", "click", "dblclick"]) {
    zoomRail.addEventListener(e, (ev) => ev.stopPropagation());
  }
}
if (zoomTrack && zoomThumb) {
  zoomTrack.addEventListener("keydown", (ev) => {
    const k = ev.key;
    if (k === "ArrowUp" || k === "ArrowRight" || k === "+") zoomCenter(1.25);
    else if (k === "ArrowDown" || k === "ArrowLeft" || k === "-") zoomCenter(0.8);
    else if (k === "PageUp") zoomCenter(1.8);
    else if (k === "PageDown") zoomCenter(1 / 1.8);
    else if (k === "Home") fitToStage();
    else if (k === "End") zoomCenter(maxScale / scale);
    else if (k === "0") resetOneToOne();
    else if (k === "Escape") clearSelection();
    else return;
    ev.preventDefault();
  });
  let cursorDragging = false, trackRect = null;
  const applyCursorY = (clientY) => {
    const tr = trackRect || zoomTrack.getBoundingClientRect();
    const usable = Math.max(1, (tr.height || 140) - 2 * TRACK_PAD);
    const r = 1 - Math.min(
      1, Math.max(0, (clientY - tr.top - TRACK_PAD) / usable));
    setScaleAtLocal(
      ratioToScale(r), (stage.clientWidth || 640) * 0.5,
      (stage.clientHeight || __H__) * 0.5);
  };
  zoomTrack.addEventListener("pointerdown", (ev) => {
    if (ev.button !== 0) return;
    ev.preventDefault(); ev.stopPropagation();
    cursorDragging = true;
    trackRect = zoomTrack.getBoundingClientRect();
    trackH = trackRect.height || trackH;
    zoomThumb.classList.add("dragging");
    try { zoomTrack.setPointerCapture(ev.pointerId); } catch (_) {}
    applyCursorY(ev.clientY);
  });
  zoomTrack.addEventListener("pointermove", (ev) => {
    if (!cursorDragging) return;
    if (ev.pointerType === "mouse" && !(ev.buttons & 1)) {
      endCursorDrag(ev); return;
    }
    ev.preventDefault(); applyCursorY(ev.clientY);
  });
  const endCursorDrag = (ev) => {
    if (!cursorDragging) return;
    cursorDragging = false; trackRect = null;
    zoomThumb.classList.remove("dragging");
    try { zoomTrack.releasePointerCapture(ev.pointerId); } catch (_) {}
  };
  for (const e of ["pointerup", "pointercancel", "lostpointercapture"]) {
    zoomTrack.addEventListener(e, endCursorDrag);
  }
}
let downTarget = null, downX = 0, downY = 0;
const activePointers = new Map();
let prevPinchDist = 0, prevMidX = 0, prevMidY = 0;
const pairMetrics = () => {
  const it = activePointers.values();
  const a = it.next().value, b = it.next().value;
  return [Math.hypot(b.x - a.x, b.y - a.y), 0.5 * (a.x + b.x), 0.5 * (a.y + b.y)];
};
stage.addEventListener("pointerdown", (ev) => {
  if (ev.pointerType === "mouse" && ev.button !== 0) return;
  if (ev.pointerType !== "mouse") {
    activePointers.set(ev.pointerId, { x: ev.clientX, y: ev.clientY });
    if (activePointers.size === 2) {
      dragging = false; moved = true; stage.classList.remove("dragging");
      [prevPinchDist, prevMidX, prevMidY] = pairMetrics();
      return;
    }
    if (activePointers.size > 2) return;
  }
  dragging = true; moved = false; downTarget = ev.target;
  downX = ev.clientX; downY = ev.clientY;
  startX = ev.clientX - tx; startY = ev.clientY - ty;
});
stage.addEventListener("pointermove", (ev) => {
  const pt = activePointers.get(ev.pointerId);
  if (pt) { pt.x = ev.clientX; pt.y = ev.clientY; }
  if (activePointers.size === 2) {
    const [dist, midX, midY] = pairMetrics();
    tx += midX - prevMidX; ty += midY - prevMidY;
    if (prevPinchDist > 4 && dist > 4) {
      zoomAtClient(Math.pow(dist / prevPinchDist, 1.8), midX, midY);
    } else scheduleRender(false);
    prevPinchDist = dist; prevMidX = midX; prevMidY = midY;
    return;
  }
  if (!dragging) return;
  if (ev.pointerType === "mouse" && !(ev.buttons & 1)) {
    endDrag(ev); return;
  }
  if (!moved && Math.hypot(ev.clientX - downX, ev.clientY - downY) > 4) {
    moved = true; userMoved = true; stage.classList.add("dragging");
    try { stage.setPointerCapture(ev.pointerId); } catch (_) {}
  }
  if (!moved) return;
  tx = ev.clientX - startX; ty = ev.clientY - startY;
  scheduleRender(false);
});
const endDrag = (ev) => {
  activePointers.delete(ev.pointerId);
  if (activePointers.size < 2) prevPinchDist = 0;
  if (activePointers.size === 1) {
    const rem = activePointers.values().next().value;
    dragging = true; moved = true; startX = rem.x - tx; startY = rem.y - ty;
    return;
  }
  if (!dragging) return;
  dragging = false; stage.classList.remove("dragging");
  if (moved) try { stage.releasePointerCapture(ev.pointerId); } catch (_) {}
};
for (const e of ["pointerup", "pointercancel", "lostpointercapture"]) {
  stage.addEventListener(e, endDrag);
}
window.addEventListener("blur", () => {
  activePointers.clear(); prevPinchDist = 0;
  if (dragging) { dragging = false; stage.classList.remove("dragging"); }
});
stage.addEventListener("scroll", () => {
  if (stage.scrollLeft || stage.scrollTop) {
    stage.scrollLeft = 0; stage.scrollTop = 0;
  }
});
stage.addEventListener("dblclick", fitToStage);
root.addEventListener("keydown", (ev) => {
  if (ev.key === "Escape" && lockedEl) clearSelection();
  else if (ev.altKey && ev.key === "ArrowLeft" && navStack.length > 1) {
    ev.preventDefault(); jumpToCrumb(navStack.length - 2);
  }
});
for (const btn of root.querySelectorAll(".psyre-viz-btn")) {
  btn.addEventListener("click", () => {
    const act = btn.getAttribute("data-act");
    if (act === "in") zoomCenter(1.4);
    else if (act === "out") zoomCenter(1 / 1.4);
    else if (act === "fit") { userMoved = false; fitToStage(); }
    else if (act === "reset") resetOneToOne();
    else if (act === "expand-all") {
      const lvl = hasOwn(levels, curLevelId) ? levels[curLevelId] : null;
      if (lvl) switchView(lvl.expandKey, lvl.expandMsg);
      else switchView(__EXPAND_ALL_EXPR__, __EXPAND_ALL_MSG__);
    } else if (act === "collapse-all") {
      const ck = curKeySet.has("") || !hasOwn(levels, curLevelId)
        ? "" : levels[curLevelId].initKey;
      switchView(ck, "Collapsed all blocks");
    }
  });
}
const infoTarget = (t) =>
  t && t.closest ? t.closest("g[data-psyre-info]") : null;
canvas.addEventListener("mouseover", (ev) => {
  if (lockedInfo || dragging) return;
  const g = infoTarget(ev.target);
  if (g === hoverG) return;
  hoverG = g;
  setInfo(g ? g.getAttribute("data-psyre-info") : defaultMsg);
});
canvas.addEventListener("mouseout", (ev) => {
  if (lockedInfo || dragging || !hoverG) return;
  const next = infoTarget(ev.relatedTarget);
  if (next === hoverG) return;
  hoverG = next;
  setInfo(next ? next.getAttribute("data-psyre-info") : defaultMsg);
});
stage.addEventListener("click", (ev) => {
  if (moved) return;
  const rawTarget = (ev.target && ev.target !== stage && ev.target !== canvas &&
    typeof ev.target.closest === "function") ? ev.target : (
    downTarget && typeof downTarget.closest === "function"
      ? downTarget : document.elementFromPoint(ev.clientX, ev.clientY));
  if (!rawTarget || typeof rawTarget.closest !== "function") {
    clearSelection(); return;
  }
  const fsmBox = rawTarget.closest("g.node[data-psyre-fsm-box]");
  if (fsmBox) {
    const pfx = fsmBox.getAttribute("data-psyre-fsm-box");
    if (pfx) expandPrefix(pfx);
    return;
  }
  const g = rawTarget.closest("g.node");
  if (!g) {
    const edgeEl = rawTarget.closest("g.edge");
    if (edgeEl) {
      if (edgeEl === lockedEl) { clearSelection(); return; }
      if (!curSvg) return;
      const idx = getSvgIndex(curSvg);
      const src = edgeEl.getAttribute("data-psyre-src") || "";
      const dst = edgeEl.getAttribute("data-psyre-dst") || "";
      const keep = [edgeEl];
      for (const k of [src, dst]) {
        const ns = k && idx.nodes.get(k);
        if (ns) keep.push(...ns);
      }
      applySelection(
        keep, edgeEl,
        edgeEl.getAttribute("data-psyre-info") || `${src} -> ${dst}`);
      return;
    }
    const fsmCluster = rawTarget.closest("g.cluster[data-psyre-fsm-cluster]");
    if (fsmCluster) {
      const pfx = fsmCluster.getAttribute("data-psyre-fsm-cluster");
      if (pfx) { collapsePrefix(pfx); return; }
    }
    clearSelection(); return;
  }
  if (g === lockedEl) { clearSelection(); return; }
  if (!curSvg) return;
  const idx = getSvgIndex(curSvg);
  const dotKey = g.getAttribute("data-psyre-key") || "";
  const netKey = g.getAttribute("data-psyre-net") || "";
  const seedKeys = new Set();
  if (dotKey) seedKeys.add(dotKey);
  const netKeys = netKey ? idx.nets.get(netKey) : null;
  if (netKeys) for (const k of netKeys) seedKeys.add(k);
  const keepSet = new Set([g]), keepNodeKeys = new Set(seedKeys);
  for (const sk of seedKeys) {
    const inc = idx.edges.get(sk);
    if (!inc) continue;
    for (const e of inc) {
      keepSet.add(e);
      const s = e.getAttribute("data-psyre-src") || "";
      const d = e.getAttribute("data-psyre-dst") || "";
      if (s) keepNodeKeys.add(s);
      if (d) keepNodeKeys.add(d);
    }
  }
  for (const nk of keepNodeKeys) {
    const ns = idx.nodes.get(nk);
    if (ns) for (const n of ns) keepSet.add(n);
  }
  applySelection(
    Array.from(keepSet), g, g.getAttribute("data-psyre-info") || dotKey);
});
if (typeof ResizeObserver !== "undefined") {
  new ResizeObserver((entries) => {
    const cr = entries[0] && entries[0].contentRect;
    const w = cr ? cr.width : 0, h = cr ? cr.height : 0;
    refreshTrackH();
    if (w > 4 && !userMoved &&
        (Math.abs(w - lastStageW) > 1 || Math.abs(h - lastStageH) > 1)) {
      fitToStage();
    }
  }).observe(stage);
}
if (crumbsEl) renderCrumbs();
if ((stage.clientWidth || 0) > 4) fitToStage();
else requestAnimationFrame(fitToStage);
})();"""


def validate_height_px(height_px: int) -> int:
  """Validates interactive viewer stage height as a positive integer."""
  if isinstance(height_px, bool) or not isinstance(height_px, int):
    raise TypeError(
        f'height_px must be a positive int, got {type(height_px).__name__}.'
    )
  if height_px <= 0:
    raise ValueError(f'height_px must be > 0, got {height_px}.')
  return height_px


@dataclasses.dataclass(frozen=True)
class NodeShapeSpec:
  """Metadata driving SVG post-processing for custom node schematic shapes."""

  kind: NodeKind
  border_color: str
  label: str = ''
  text_color: str = ''
  port_labels: tuple[str, ...] = ()


@dataclasses.dataclass(frozen=True)
class SchematicView:
  """Raw Graphviz output and DOM metadata for a single expansion view."""

  raw_svg: str
  dot_src: str
  rankdir: RankDir = 'LR'
  shape_specs: Mapping[str, NodeShapeSpec] = dataclasses.field(
      default_factory=dict
  )
  info_by_dom_id: Mapping[str, str] = dataclasses.field(default_factory=dict)
  signature_by_dom_id: Mapping[str, str] = dataclasses.field(
      default_factory=dict
  )
  net_by_dom_id: Mapping[str, str] = dataclasses.field(default_factory=dict)
  fsm_box_by_dom_id: Mapping[str, str] = dataclasses.field(default_factory=dict)
  fsm_cluster_by_dom_id: Mapping[str, str] = dataclasses.field(
      default_factory=dict
  )
  static_edge_to_node: Mapping[str, str] = dataclasses.field(
      default_factory=dict
  )
  static_seq_start_by_dom_id: Mapping[str, int] = dataclasses.field(
      default_factory=dict
  )
  reversed_edge_ids: frozenset[str] = frozenset()
  reset_edge_ids: frozenset[str] = frozenset()
  round_edge_corners: bool = False


@dataclasses.dataclass(frozen=True)
class SchematicBundle:
  """Complete multi-view schematic payload communicated from visualize to gui."""

  views: Mapping[str, SchematicView]
  initial_view_key: str = ''
  fsm_prefixes: Sequence[str] = ()
  title: str = ''
  semantics_label: str = 'Psyre'
  node_count: int = 0
  height_px: int = 560
  embed_document: bool = False
  has_pruned_prefixes: bool = False
  include_expand_all: bool = True
  label: str = ''
  drilldown_targets: Mapping[str, str] = dataclasses.field(default_factory=dict)
  templates: Mapping[str, 'SchematicBundle'] = dataclasses.field(
      default_factory=dict
  )

  def __post_init__(self) -> None:
    validate_height_px(self.height_px)


def _parse_polygon_points(points_attr: str) -> list[tuple[float, float]]:
  """Parses an SVG polygon `points` attribute into `(x, y)` float pairs."""
  pts: list[tuple[float, float]] = []
  for pair in points_attr.strip().split():
    x_str, y_str = pair.split(',', 1)
    pts.append((float(x_str), float(y_str)))
  return pts


def _extract_path_coords(d_attr: str) -> list[tuple[float, float]]:
  """Extracts `(x, y)` float coordinate pairs from an SVG `<path d>` string."""
  return [
      (float(m.group(1)), float(m.group(2)))
      for m in _PATH_COORD_RE.finditer(d_attr)
  ]


def _points_bounds(
    pts: Sequence[tuple[float, float]],
) -> tuple[float, float, float, float]:
  """Returns `(min_x, min_y, max_x, max_y)` for non-empty `(x, y)` pairs."""
  x0 = x1 = pts[0][0]
  y0 = y1 = pts[0][1]
  for x, y in pts[1:]:
    if x < x0:
      x0 = x
    elif x > x1:
      x1 = x
    if y < y0:
      y0 = y
    elif y > y1:
      y1 = y
  return x0, y0, x1, y1


def _format_pts(pts: Iterable[tuple[float, float]]) -> str:
  """Formats `(x, y)` pairs for an SVG `points` attribute."""
  return ' '.join(f'{x:.2f},{y:.2f}' for x, y in pts)


def _rect_pts(x0: float, y0: float, x1: float, y1: float) -> str:
  """Formats axis-aligned rectangle corners for an SVG `points` attribute."""
  return _format_pts(((x0, y0), (x1, y0), (x1, y1), (x0, y1)))


def _rounded_rect_path(
    x0: float, y0: float, x1: float, y1: float, radius: float = 12.0
) -> str:
  """Formats a rounded axis-aligned rectangle as an SVG `<path d>` string."""
  r = max(0.0, min(radius, 0.5 * (x1 - x0), 0.5 * (y1 - y0)))
  return (
      f'M{x0 + r:.2f},{y0:.2f} L{x1 - r:.2f},{y0:.2f} '
      f'Q{x1:.2f},{y0:.2f} {x1:.2f},{y0 + r:.2f} L{x1:.2f},{y1 - r:.2f} '
      f'Q{x1:.2f},{y1:.2f} {x1 - r:.2f},{y1:.2f} L{x0 + r:.2f},{y1:.2f} '
      f'Q{x0:.2f},{y1:.2f} {x0:.2f},{y1 - r:.2f} L{x0:.2f},{y0 + r:.2f} '
      f'Q{x0:.2f},{y0:.2f} {x0 + r:.2f},{y0:.2f} Z'
  )


def _svg_el(
    tag: str, attrs: Mapping[str, str], text: str | None = None
) -> ET.Element:
  """Creates an SVG-namespaced `ET.Element` with optional text content."""
  el = ET.Element(f'{{{_SVG_NS}}}{tag}', dict(attrs))
  if text is not None:
    el.text = text
  return el


def _svg_text(
    cls: str,
    x: float,
    y: float,
    text: str,
    *,
    fill: str,
    font_size: float,
    anchor: str = 'middle',
    line_step: float = 12.0,
) -> ET.Element:
  """Builds a styled `<svg:text>`, stacking multi-line text via `<tspan>`."""
  lines = text.splitlines()
  el = _svg_el(
      'text',
      {
          'class': cls,
          'x': f'{x:.2f}',
          'y': f'{y:.2f}',
          'text-anchor': anchor,
          'font-family': 'Helvetica, sans-serif',
          'font-size': f'{font_size:.1f}',
          'fill': fill,
      },
      text=lines[0] if len(lines) <= 1 and lines else ('' if lines else text),
  )
  if len(lines) > 1:
    el.text = None
    start_y = y - 0.5 * (len(lines) - 1) * line_step
    for idx, line in enumerate(lines):
      span = ET.SubElement(
          el,
          _TAG_TSPAN,
          {'x': f'{x:.2f}', 'y': f'{start_y + idx * line_step:.2f}'},
      )
      span.text = line
  return el


def _format_static_stream_text(text_el: ET.Element, start: int = 0) -> None:
  """Rewrites `k` and `*` repetitions from `start` on as superscript tspans."""
  raw = ''.join(text_el.itertext())
  if start < 0 or start >= len(raw):
    return
  matches = [
      m
      for m in _STATIC_EXP_RE.finditer(raw, start)
      if m.group(1) is not None and m.start() > start
  ]
  if not matches:
    return
  text_el[:] = ()
  text_el.text = raw[: matches[0].start()]
  in_sup = False
  for idx, match in enumerate(matches):
    exp = match.group(1)
    attrs = {'font-size': '0.75em'}
    if not in_sup:
      attrs['dy'] = '-0.36em'
      in_sup = True
    ET.SubElement(text_el, _TAG_TSPAN, attrs).text = exp
    next_start = (
        matches[idx + 1].start() if idx + 1 < len(matches) else len(raw)
    )
    if tail_txt := raw[match.end() : next_start]:
      # Reset baseline: -0.36 * 0.75em == -0.27em in parent font units.
      ET.SubElement(text_el, _TAG_TSPAN, {'dy': '0.27em'}).text = tail_txt
      in_sup = False


def _find_first_polygon(
    group: ET.Element,
) -> tuple[ET.Element, int, ET.Element] | None:
  """Finds `(parent, index, polygon)` for the first `<svg:polygon>` in `group`."""
  for parent in group.iter():
    for idx, child in enumerate(parent):
      if child.tag == _TAG_POLYGON:
        return parent, idx, child
  return None


def _build_left_port_pins(
    x0: float,
    y0: float,
    height: float,
    port_labels: tuple[str, ...],
    *,
    border_color: str,
    label_color: str,
    pin_class: str,
) -> tuple[list[ET.Element], float]:
  """Builds left-side interior pin labels (and `tick` caret) for LR nodes."""
  n_ports = len(port_labels)
  if not n_ports or not any(port_labels):
    return [], 0.0
  row_h = height / n_ports
  ch = min(4.2, 0.34 * row_h)
  cw = min(6.2, 1.35 * ch)
  elems: list[ET.Element] = []
  max_w = 0.0
  for idx, pin in enumerate(port_labels):
    if not pin:
      continue
    py = y0 + (idx + 0.5) * row_h
    if pin == 'tick':
      c_pts = ((x0, py - ch), (x0 + cw, py), (x0, py + ch))
      elems.append(
          _svg_el(
              'polyline',
              {
                  'class': 'psyre-counter-clock',
                  'points': _format_pts(c_pts),
                  'fill': 'none',
                  'stroke': border_color,
                  'stroke-width': '1.3',
                  'stroke-linejoin': 'miter',
              },
          )
      )
      offset = cw + 3.0
    else:
      offset = 4.5
    max_w = max(max_w, offset + 4.8 * len(pin))
    elems.append(
        _svg_text(
            pin_class,
            x0 + offset,
            py + 2.8,
            pin,
            fill=label_color,
            font_size=8.0,
            anchor='start',
        )
    )
  return elems, max_w + 4.0


def _right_of_pin_cx(left_x: float, right_x: float, left_col_w: float) -> float:
  """Returns horizontal center of `[left_x, right_x]` right of `left_col_w`."""
  span = max(0.0, right_x - left_x)
  return left_x + 0.5 * (span + min(left_col_w, span))


def _shift_texts_right(
    text_els: Sequence[ET.Element],
    left_x: float,
    right_x: float,
    left_col_w: float,
) -> None:
  """Re-centers label `<svg:text>` elements right of an interior pin column."""
  if left_col_w <= 0.0 or not text_els:
    return
  label_cx = _right_of_pin_cx(left_x, right_x, left_col_w)
  for text_el in text_els:
    text_el.set('text-anchor', 'middle')
    text_el.set('x', f'{label_cx:.2f}')


def _build_logic_gate(
    kind: NodeKind,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    rankdir: RankDir,
    *,
    fill: str,
    stroke: str,
    stroke_width: str,
) -> tuple[ET.Element, list[ET.Element], float | None, float]:
  """Builds an IEEE AND/OR/NOT gate `<path>`, extra marks, and label offsets."""
  cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
  w, h = x1 - x0, y1 - y0
  extra: list[ET.Element] = []
  text_x: float | None = None
  text_dy = 0.0
  if kind == 'and_gate':
    if rankdir == 'LR':
      rx, ry = min(0.5 * h, 0.55 * w), 0.5 * h
      ax = x1 - rx
      d = (
          f'M {x0:.2f},{y0:.2f} L {ax:.2f},{y0:.2f} '
          f'A {rx:.2f},{ry:.2f} 0 0 1 {ax:.2f},{y1:.2f} '
          f'L {x0:.2f},{y1:.2f} Z'
      )
      text_x = x0 + 0.44 * w
    else:
      rx, ry = 0.5 * w, min(0.5 * w, 0.55 * h)
      ay = y1 - ry
      d = (
          f'M {x0:.2f},{y0:.2f} L {x1:.2f},{y0:.2f} L {x1:.2f},{ay:.2f} '
          f'A {rx:.2f},{ry:.2f} 0 0 1 {x0:.2f},{ay:.2f} Z'
      )
      text_dy = -0.06 * h
  elif kind == 'or_gate':
    if rankdir == 'LR':
      curve = min(0.22 * w, 0.28 * h)
      d = (
          f'M {x0:.2f},{y0:.2f} L {x0 + 0.28 * w:.2f},{y0:.2f} '
          f'C {x0 + 0.66 * w:.2f},{y0:.2f} '
          f'{x0 + 0.88 * w:.2f},{y0 + 0.22 * h:.2f} {x1:.2f},{cy:.2f} '
          f'C {x0 + 0.88 * w:.2f},{y1 - 0.22 * h:.2f} '
          f'{x0 + 0.66 * w:.2f},{y1:.2f} {x0 + 0.28 * w:.2f},{y1:.2f} '
          f'L {x0:.2f},{y1:.2f} '
          f'Q {x0 + curve:.2f},{cy:.2f} {x0:.2f},{y0:.2f} Z'
      )
      stub_x = x0 + 0.375 * curve
      for frac in (0.25, 0.75):
        py = y0 + frac * h
        extra.append(
            _svg_el(
                'line',
                {
                    'class': 'psyre-or-lead',
                    'x1': f'{x0:.2f}',
                    'y1': f'{py:.2f}',
                    'x2': f'{stub_x:.2f}',
                    'y2': f'{py:.2f}',
                    'stroke': stroke,
                    'stroke-width': stroke_width,
                },
            )
        )
      text_x = x0 + 0.48 * w
    else:
      curve = min(0.22 * h, 0.28 * w)
      d = (
          f'M {x0:.2f},{y0:.2f} L {x0:.2f},{y0 + 0.28 * h:.2f} '
          f'C {x0:.2f},{y0 + 0.66 * h:.2f} '
          f'{x0 + 0.22 * w:.2f},{y0 + 0.88 * h:.2f} {cx:.2f},{y1:.2f} '
          f'C {x1 - 0.22 * w:.2f},{y0 + 0.88 * h:.2f} '
          f'{x1:.2f},{y0 + 0.66 * h:.2f} {x1:.2f},{y0 + 0.28 * h:.2f} '
          f'L {x1:.2f},{y0:.2f} '
          f'Q {cx:.2f},{y0 + curve:.2f} {x0:.2f},{y0:.2f} Z'
      )
      text_dy = -0.04 * h
  else:  # not_gate
    if rankdir == 'LR':
      br = min(3.4, 0.14 * h, 0.12 * w)
      tip_x = x1 - 2.0 * br
      d = f'M {x0:.2f},{y0:.2f} L {tip_x:.2f},{cy:.2f} L {x0:.2f},{y1:.2f} Z'
      bx, by = x1 - br, cy
      text_x = x0 + 0.35 * (tip_x - x0)
    else:
      br = min(3.4, 0.14 * w, 0.12 * h)
      tip_y = y1 - 2.0 * br
      d = f'M {x0:.2f},{y0:.2f} L {x1:.2f},{y0:.2f} L {cx:.2f},{tip_y:.2f} Z'
      bx, by = cx, y1 - br
      text_dy = -0.14 * h
    extra.append(
        _svg_el(
            'circle',
            {
                'class': 'psyre-not-bubble',
                'cx': f'{bx:.2f}',
                'cy': f'{by:.2f}',
                'r': f'{br:.2f}',
                'fill': '#FFFFFF',
                'stroke': stroke,
                'stroke-width': '1.5',
            },
        )
    )
  path_el = _svg_el(
      'path',
      {
          'data-psyre-shape': _LOGIC_GATE_SHAPES[kind],
          'd': d,
          'fill': fill,
          'stroke': stroke,
          'stroke-width': stroke_width,
          'stroke-linejoin': 'round',
      },
  )
  return path_el, extra, text_x, text_dy


def _apply_custom_glyph(
    group: ET.Element, spec: NodeShapeSpec, rankdir: RankDir
) -> tuple[float, float, float] | None:
  """Rewrites `<g class="node">` into its glyph, returning output anchor."""
  if spec.kind == 'static_stream':
    for parent in group.iter():
      for child in list(parent):
        if child.tag in _STATIC_DROP_TAGS:
          parent.remove(child)
    return None

  has_pins = any(spec.port_labels)
  found = (
      None
      if (spec.kind == 'other' and not has_pins)
      else _find_first_polygon(group)
  )
  if found is None:
    return None
  poly_parent, poly_index, poly = found
  orig_pts = _parse_polygon_points(poly.get('points', ''))
  if not orig_pts:
    return None
  x0, y0, x1, y1 = _points_bounds(orig_pts)
  cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
  width, height = x1 - x0, y1 - y0
  existing_fill = (poly.get('fill') or '').upper()
  label_color = spec.text_color or (
      STYLE_CYCLE[2] if existing_fill == STYLE_CYCLE[0] else STYLE_STATEFUL[2]
  )

  def make_pins(
      px0: float, pin_class: str = 'psyre-port-pin'
  ) -> tuple[list[ET.Element], float]:
    if not has_pins:
      return [], 0.0
    return _build_left_port_pins(
        px0,
        y0,
        height,
        spec.port_labels,
        border_color=spec.border_color,
        label_color=label_color,
        pin_class=pin_class,
    )

  elems: list[ET.Element] = []

  if spec.kind == 'other':
    elems, left_col_w = make_pins(x0)
    _shift_texts_right(group.findall(f'.//{_TAG_TEXT}'), x0, x1, left_col_w)
  elif spec.kind == 'static_stream_node':
    poly.set('data-psyre-shape', 'static-stream-rect')
    poly.set(
        'fill',
        STYLE_CYCLE[0]
        if existing_fill == STYLE_CYCLE[0]
        else STYLE_STATIC_STREAM[0],
    )
    poly.set('stroke', spec.border_color)
    poly.set('stroke-width', '1.6')
    text_els = group.findall(f'.//{_TAG_TEXT}')
    pin_elems, left_col_w = make_pins(x0)
    text_x = x0 + (left_col_w + 4.0 if left_col_w > 0.0 else 8.0)
    orig_ys = [float(t.get('y')) for t in text_els if t.get('y') is not None]
    dy = (cy + 5.0) - (0.5 * (min(orig_ys) + max(orig_ys)) if orig_ys else cy)
    for text_el in text_els:
      text_el.set('text-anchor', 'start')
      text_el.set('x', f'{text_x:.2f}')
      old_y = text_el.get('y')
      text_el.set('y', f'{(float(old_y) + dy if old_y else cy + 5.0):.2f}')
    badge = _svg_text(
        'psyre-static-badge',
        x1 - 5.0,
        y0 + 10.5,
        'u(v)',
        fill=spec.border_color,
        font_size=8.0,
        anchor='end',
    )
    sup = ET.SubElement(
        badge, _TAG_TSPAN, {'dy': '-0.35em', 'font-size': '0.78em'}
    )
    sup.text = '*'
    elems = [badge, *pin_elems]
  elif spec.kind in ('fby', 'post', 'shift'):
    side = max(width, height)
    sx0, sx1 = cx - 0.5 * side, cx + 0.5 * side
    sy0, sy1 = cy - 0.5 * side, cy + 0.5 * side
    is_post = spec.kind == 'post'
    is_sr = spec.kind == 'shift'
    hat_size = min(9.0, 0.21 * side)
    hat_cx = cx
    if is_sr:
      wing = 0.20 * side
      taper = 0.16 * side
      in_cycle = existing_fill == STYLE_CYCLE[0]
      wing_fill = STYLE_CYCLE[0] if in_cycle else STYLE_SELECTOR[0]
      div_stroke = STYLE_CYCLE[1] if in_cycle else STYLE_SELECTOR[1]
      if rankdir == 'LR':
        xm = sx1 - wing
        poly.set(
            'points',
            _format_pts((
                (sx0, sy0),
                (xm, sy0),
                (sx1, sy0 + taper),
                (sx1, sy1 - taper),
                (xm, sy1),
                (sx0, sy1),
            )),
        )
        wing_pts = (
            (xm, sy0 + 0.8),
            (sx1 - 0.8, sy0 + taper + 0.5),
            (sx1 - 0.8, sy1 - taper - 0.5),
            (xm, sy1 - 0.8),
        )
        div_coords = (xm, sy0 + 0.8, xm, sy1 - 0.8)
        hat_cx = 0.5 * (sx0 + xm)
      else:
        ym = sy1 - wing
        poly.set(
            'points',
            _format_pts((
                (sx0, sy0),
                (sx1, sy0),
                (sx1, ym),
                (sx1 - taper, sy1),
                (sx0 + taper, sy1),
                (sx0, ym),
            )),
        )
        wing_pts = (
            (sx0 + 0.8, ym),
            (sx1 - 0.8, ym),
            (sx1 - taper - 0.5, sy1 - 0.8),
            (sx0 + taper + 0.5, sy1 - 0.8),
        )
        div_coords = (sx0 + 0.8, ym, sx1 - 0.8, ym)
      poly.set('data-psyre-shape', 'shift-reg-trapezoid')
      wing_el = _svg_el(
          'polygon',
          {
              'class': 'psyre-shift-reg-wing',
              'points': _format_pts(wing_pts),
              'fill': wing_fill,
              'stroke': 'none',
          },
      )
      div_el = _svg_el(
          'line',
          {
              'class': 'psyre-shift-reg-divider',
              'x1': f'{div_coords[0]:.2f}',
              'y1': f'{div_coords[1]:.2f}',
              'x2': f'{div_coords[2]:.2f}',
              'y2': f'{div_coords[3]:.2f}',
              'stroke': div_stroke,
              'stroke-width': '1.3',
              'stroke-dasharray': '2.5,2',
          },
      )
      elems.extend((wing_el, div_el))
    else:
      poly.set('points', _rect_pts(sx0, sy0, sx1, sy1))
      poly.set('data-psyre-shape', 'post-square' if is_post else 'fby-square')
    hat_y, tip_y, text_dy = (
        (sy1, sy1 - hat_size, -0.35 * hat_size)
        if is_post
        else (sy0, sy0 + hat_size, 0.35 * hat_size)
    )
    if is_sr and rankdir == 'TB':
      text_dy = 0.25 * hat_size - 0.35 * wing
    hat_stroke = (
        STYLE_POST[2]
        if is_post and existing_fill == STYLE_POST[0]
        else spec.border_color
    )
    hat_pts = (
        (hat_cx - hat_size, hat_y),
        (hat_cx, tip_y),
        (hat_cx + hat_size, hat_y),
    )
    hat_el = _svg_el(
        'polyline',
        {
            'class': 'psyre-post-hat' if is_post else 'psyre-fby-hat',
            'points': _format_pts(hat_pts),
            'fill': 'none',
            'stroke': hat_stroke,
            'stroke-width': '1.6',
            'stroke-linejoin': 'miter',
            'stroke-linecap': 'round',
        },
    )
    text_els = group.findall(f'.//{_TAG_TEXT}')
    pin_elems, left_col_w = make_pins(sx0)
    for text_el in text_els:
      text_el.set('y', f'{float(text_el.get("y", f"{cy:.2f}")) + text_dy:.2f}')
    body_x1 = (sx1 - 0.20 * side) if (is_sr and rankdir == 'LR') else sx1
    if is_sr and rankdir == 'LR':
      text_cx = 0.5 * (sx0 + left_col_w + body_x1)
      for text_el in text_els:
        text_el.set('text-anchor', 'middle')
        text_el.set('x', f'{text_cx:.2f}')
    else:
      _shift_texts_right(text_els, sx0, sx1, left_col_w)
    elems.extend((hat_el, *pin_elems))
  elif spec.kind in _TRAP_SHAPES:
    is_mux = spec.kind in ('merge', 'current')
    inner_inset = 0.0
    if rankdir == 'LR':
      s = -0.18 * height if is_mux else 0.18 * height
      poly.set(
          'points',
          _format_pts(
              ((x0, y0 + s), (x1, y0 - s), (x1, y1 + s), (x0, y1 - s))
          ),
      )
      if spec.kind == 'current' and width > 8.0 and height > 8.0:
        inset = min(3.4, 0.14 * width, 0.14 * height)
        dy_dx = (-2.0 * s) / width
        v_in = inset * math.hypot(1.0, dy_dx)
        top_l = (y0 + s) + dy_dx * inset + v_in
        top_r = (y0 - s) - dy_dx * inset + v_in
        bot_r = (y1 + s) + dy_dx * inset - v_in
        bot_l = (y1 - s) - dy_dx * inset - v_in
        if bot_r > top_r + 2.0 and bot_l > top_l + 2.0:
          inner_inset = inset
          ix0, ix1 = x0 + inset, x1 - inset
          inner = ((ix0, top_l), (ix1, top_r), (ix1, bot_r), (ix0, bot_l))
          elems.append(
              _svg_el(
                  'polygon',
                  {
                      'class': 'psyre-current-inner',
                      'points': _format_pts(inner),
                      'fill': 'none',
                      'stroke': spec.border_color,
                      'stroke-width': '1.3',
                  },
              )
          )
      if has_pins:
        px0, px1 = x0 + inner_inset, x1 - inner_inset
        pin_elems, left_col_w = make_pins(px0)
        _shift_texts_right(
            group.findall(f'.//{_TAG_TEXT}'), px0, px1, left_col_w
        )
        elems.extend(pin_elems)
    poly.set('data-psyre-shape', _TRAP_SHAPES[spec.kind])
    if spec.kind == 'whennot':
      if rankdir == 'LR':
        bx, by = cx, y0 - 3.2
      else:
        left_xs = sorted(px for px, _ in set(orig_pts))[:2]
        bx = (0.5 * sum(left_xs) if left_xs else x0) - 3.2
        by = cy
      elems.append(
          _svg_el(
              'circle',
              {
                  'class': 'psyre-whennot-bubble',
                  'cx': f'{bx:.2f}',
                  'cy': f'{by:.2f}',
                  'r': '3.2',
                  'fill': '#FFFFFF',
                  'stroke': spec.border_color,
                  'stroke-width': '1.5',
              },
          )
      )
  elif spec.kind == 'ifthenelse':
    poly.set(
        'points', _format_pts(((cx, y0), (x1, cy), (cx, y1), (x0, cy)))
    )
    poly.set('data-psyre-shape', 'ifthenelse-diamond')
  elif spec.kind in _LOGIC_GATE_SHAPES:
    gate_path, elems, text_x, text_dy = _build_logic_gate(
        spec.kind,
        x0,
        y0,
        x1,
        y1,
        rankdir,
        fill=poly.get('fill') or STYLE_COMB[0],
        stroke=poly.get('stroke') or spec.border_color,
        stroke_width=poly.get('stroke-width') or '1.6',
    )
    poly_parent[poly_index] = gate_path
    for text_el in group.findall(f'.//{_TAG_TEXT}'):
      if text_x is not None:
        text_el.set('text-anchor', 'middle')
        text_el.set('x', f'{text_x:.2f}')
      if text_dy:
        old_y = float(text_el.get('y', f'{cy:.2f}'))
        text_el.set('y', f'{old_y + text_dy:.2f}')
  elif spec.kind == 'sigma':
    poly.set('data-psyre-shape', 'sigma-box')
    if has_pins:
      elems, left_col_w = make_pins(x0)
      _shift_texts_right(group.findall(f'.//{_TAG_TEXT}'), x0, x1, left_col_w)
  elif spec.kind in ('fifo', 'counter'):
    for parent in group.iter():
      for child in list(parent):
        if child.tag == _TAG_TEXT:
          parent.remove(child)
    if spec.kind == 'fifo':
      poly.set('data-psyre-shape', 'fifo-buffer')
      poly.set('stroke', 'none')
      if rankdir == 'TB':
        frame_pts = ((x0, y0), (x0, y1), (x1, y1), (x1, y0))
        dividers = (
            (x0, y0 + f * height, x1, y0 + f * height)
            for f in (0.25, 0.5, 0.75)
        )
        lbl_x, lbl_anchor = x0 - 4.0, 'end'
      else:
        frame_pts = ((x0, y0), (x1, y0), (x1, y1), (x0, y1))
        dividers = (
            (x0 + f * width, y0, x0 + f * width, y1) for f in (0.25, 0.5, 0.75)
        )
        lbl_x, lbl_anchor = cx, 'middle'
      elems = [
          _svg_el(
              'polyline',
              {
                  'class': 'psyre-fifo-frame',
                  'points': _format_pts(frame_pts),
                  'fill': 'none',
                  'stroke': spec.border_color,
                  'stroke-width': '1.6',
                  'stroke-linejoin': 'miter',
                  'stroke-linecap': 'butt',
              },
          ),
          *(
              _svg_el(
                  'line',
                  {
                      'class': 'psyre-fifo-divider',
                      'x1': f'{lx0:.2f}',
                      'y1': f'{ly0:.2f}',
                      'x2': f'{lx1:.2f}',
                      'y2': f'{ly1:.2f}',
                      'stroke': spec.border_color,
                      'stroke-width': '1.4',
                  },
              )
              for lx0, ly0, lx1, ly1 in dividers
          ),
      ]
      if spec.label:
        n_lbl = max(1, len(spec.label.splitlines()))
        elems.append(
            _svg_text(
                'psyre-fifo-label',
                lbl_x,
                y0 - 4.0 - 6.0 * (n_lbl - 1),
                spec.label,
                fill=label_color,
                font_size=10.0,
                anchor=lbl_anchor,
            )
        )
    else:  # counter: digital counter block rectangle with left-side pin labels.
      poly.set('data-psyre-shape', 'counter-rect')
      poly.set('stroke', spec.border_color)
      poly.set('stroke-width', '1.6')
      elems, left_col_w = make_pins(x0, 'psyre-counter-pin')
      if spec.label:
        elems.append(
            _svg_text(
                'psyre-counter-label',
                _right_of_pin_cx(x0, x1, left_col_w),
                cy + 3.8,
                spec.label,
                fill=label_color,
                font_size=11.0,
            )
        )

  if elems:
    poly_parent[poly_index + 1 : poly_index + 1] = elems
  if spec.kind in _LOGIC_GATE_SHAPES:
    return (x1, cy, cy) if rankdir == 'LR' else (cx, y1, y1)
  if rankdir == 'LR' and spec.kind in ('merge', 'current'):
    return (x1, y0 + 0.18 * height, y1 - 0.18 * height)
  if rankdir == 'LR' and spec.kind == 'shift':
    side = max(width, height)
    taper = 0.16 * side
    return (cx + 0.5 * side, cy - 0.5 * side + taper, cy + 0.5 * side - taper)
  return None


def _is_collinear_ctrl(
    px: float,
    py: float,
    ax: float,
    ay: float,
    dx: float,
    dy: float,
    len2: float,
) -> bool:
  """Returns True when control point `(px, py)` lies within 0.15pt of chord."""
  rx, ry = px - ax, py - ay
  if len2 < 1e-12:
    return rx * rx + ry * ry <= 0.0225
  cross = dx * ry - dy * rx
  return cross * cross <= 0.0225 * len2


def _extract_polyline_vertices(d_attr: str) -> list[tuple[float, float]] | None:
  """Extracts vertices from an `M`/`L` or collinear-`C` SVG polyline path."""
  tokens = [
      (m.lastindex == 1, m.group(0)) for m in _PATH_TOKEN_RE.finditer(d_attr)
  ]
  verts: list[tuple[float, float]] = []
  idx, n_tok, cmd = 0, len(tokens), ''
  cur = (0.0, 0.0)
  while idx < n_tok:
    is_cmd, tok = tokens[idx]
    if is_cmd:
      if tok not in ('M', 'L', 'C'):
        return None
      cmd = tok
      idx += 1
      continue
    if cmd in ('M', 'L') and idx + 1 < n_tok and not tokens[idx + 1][0]:
      cur = (float(tok), float(tokens[idx + 1][1]))
      verts.append(cur)
      idx += 2
      cmd = 'L'
    elif cmd == 'C' and idx + 5 < n_tok and all(
        not tokens[idx + k][0] for k in range(1, 6)
    ):
      p1x, p1y = float(tok), float(tokens[idx + 1][1])
      p2x, p2y = float(tokens[idx + 2][1]), float(tokens[idx + 3][1])
      p3 = (float(tokens[idx + 4][1]), float(tokens[idx + 5][1]))
      dx, dy = p3[0] - cur[0], p3[1] - cur[1]
      len2 = dx * dx + dy * dy
      if not (
          _is_collinear_ctrl(p1x, p1y, cur[0], cur[1], dx, dy, len2)
          and _is_collinear_ctrl(p2x, p2y, cur[0], cur[1], dx, dy, len2)
      ):
        return None
      cur = p3
      verts.append(cur)
      idx += 6
    else:
      return None
  clean: list[tuple[float, float]] = []
  for pt in verts:
    if not clean:
      clean.append(pt)
    else:
      ddx, ddy = pt[0] - clean[-1][0], pt[1] - clean[-1][1]
      if ddx * ddx + ddy * ddy > 0.0625:
        clean.append(pt)
  return clean


def _round_polyline_path(d_attr: str, *, radius: float = 9.0) -> str:
  """Replaces interior polyline corners with degree-2 quadratic `Q` fillets."""
  pts = _extract_polyline_vertices(d_attr)
  if pts is None or len(pts) < 2:
    return d_attr
  if len(pts) == 2:
    return f'M{pts[0][0]:.2f},{pts[0][1]:.2f} L{pts[1][0]:.2f},{pts[1][1]:.2f}'
  parts = [f'M{pts[0][0]:.2f},{pts[0][1]:.2f}']
  for k in range(1, len(pts) - 1):
    p0, p1, p2 = pts[k - 1], pts[k], pts[k + 1]
    dx1, dy1 = p1[0] - p0[0], p1[1] - p0[1]
    dx2, dy2 = p2[0] - p1[0], p2[1] - p1[1]
    d1, d2 = math.hypot(dx1, dy1), math.hypot(dx2, dy2)
    if d1 < 1e-6 or d2 < 1e-6:
      continue
    if (dx1 * dx2 + dy1 * dy2) > 0.9994 * d1 * d2:  # < ~2 deg turn: collapse.
      continue
    fillet = min(radius, 0.4 * d1, 0.4 * d2)
    if fillet < 0.75:
      parts.append(f'L{p1[0]:.2f},{p1[1]:.2f}')
      continue
    s1, s2 = fillet / d1, fillet / d2
    parts.append(f'L{p1[0] - dx1 * s1:.2f},{p1[1] - dy1 * s1:.2f}')
    parts.append(
        f'Q{p1[0]:.2f},{p1[1]:.2f} '
        f'{p1[0] + dx2 * s2:.2f},{p1[1] + dy2 * s2:.2f}'
    )
  parts.append(f'L{pts[-1][0]:.2f},{pts[-1][1]:.2f}')
  return ' '.join(parts)


def _shorten_static_stream_edges(
    view: SchematicView,
    graph_g: ET.Element | None,
    group_by_id: dict[str, ET.Element],
    node_by_key: Mapping[str, ET.Element],
    cluster_shapes: Sequence[tuple[ET.Element, list[float]]],
) -> None:
  """Shortens inline stream arrows and places their label at the arrow tail."""
  rankdir = view.rankdir
  dirty_clusters: set[int] = set()
  tb_tip_counts: dict[tuple[int, int], int] = {}
  for e_dom, c_dom in view.static_edge_to_node.items():
    edge_g = group_by_id.get(e_dom)
    if edge_g is None:
      continue
    node_g = group_by_id.get(c_dom)
    if node_g is None:
      spec = view.shape_specs.get(c_dom)
      if spec is None or graph_g is None:
        continue
      src_key = c_dom.removeprefix('psyre_')
      edge_g.set('data-psyre-src', src_key)
      node_attrs = {
          'id': c_dom,
          'class': 'node',
          'data-psyre-key': src_key,
          'data-psyre-kind': spec.kind,
      }
      for attr, mapping in (
          ('data-psyre-net', view.net_by_dom_id),
          ('data-psyre-fsm-box', view.fsm_box_by_dom_id),
          ('data-psyre-info', view.info_by_dom_id),
          ('data-psyre-signature', view.signature_by_dom_id),
      ):
        if (val := mapping.get(c_dom)) is not None:
          node_attrs[attr] = val
      node_g = ET.SubElement(graph_g, _TAG_G, node_attrs)
      if info := view.info_by_dom_id.get(c_dom):
        ET.SubElement(node_g, _TAG_TITLE).text = info
      stub_text = ET.SubElement(
          node_g,
          _TAG_TEXT,
          {
              'font-family': 'Helvetica,sans-serif',
              'font-size': '9.5',
              'fill': spec.border_color,
          },
      )
      stub_text.text = spec.label
      if (
          static_start := view.static_seq_start_by_dom_id.get(c_dom)
      ) is not None:
        _format_static_stream_text(stub_text, static_start)
      group_by_id[c_dom] = node_g
    path_el = edge_g.find(f'.//{_TAG_PATH}')
    poly_el = edge_g.find(f'.//{_TAG_POLYGON}')
    text_el = node_g.find(f'.//{_TAG_TEXT}')
    if path_el is None or poly_el is None or text_el is None:
      continue
    pts = _extract_path_coords(path_el.get('d', ''))
    poly_pts = _parse_polygon_points(poly_el.get('points', ''))
    if len(pts) < 2 or len(poly_pts) < 3:
      continue
    x_start, y_start = pts[0]
    x_end, y_end = pts[-1]
    tip_x, tip_y = max(
        poly_pts,
        key=lambda pt, xe=x_end, ye=y_end: (
            (pt[0] - xe) ** 2 + (pt[1] - ye) ** 2
        ),
    )
    dst_port = edge_g.get('data-psyre-dst-port', '')
    is_lr_top_sel = dst_port == 'n' and rankdir == 'LR'
    if is_lr_top_sel:
      dst_g = node_by_key.get(edge_g.get('data-psyre-dst', ''))
      if dst_g is not None:
        best: tuple[float, ET.Element, list[tuple[float, float]],
                    tuple[float, float, float, float]] | None = None
        for p in dst_g.findall(f'.//{_TAG_POLYGON}'):
          if not (p_str := p.get('points')):
            continue
          p_list = _parse_polygon_points(p_str)
          if not p_list:
            continue
          b = _points_bounds(p_list)
          area = (b[2] - b[0]) * (b[3] - b[1])
          if best is None or area > best[0]:
            best = (area, p, p_list, b)
        if best is not None:
          _, dst_poly, dst_pts_list, (dx0, dy0, dx1, _) = best
          tip_x = 0.5 * (dx0 + dx1)
          if (
              dst_poly.get('data-psyre-shape') in _TRAP_SHAPES.values()
              and len(dst_pts_list) == 4
          ):
            top_y = 0.5 * (dst_pts_list[0][1] + dst_pts_list[1][1])
          else:
            top_y = dy0
          tip_y = (
              top_y - 6.4
              if dst_g.get('data-psyre-kind') == 'whennot'
              else top_y
          )
      ux, uy, arrow_len, shaft_len = 0.0, 1.0, 5.5, 8.5
    elif dst_port == 'n':
      ux, uy, arrow_len, shaft_len = 0.0, 1.0, 5.5, 11.0
    elif dst_port == 'w' or dst_port.endswith(':w'):
      ux, uy, arrow_len, shaft_len = 1.0, 0.0, 5.5, 11.0
    else:
      dx, dy = tip_x - x_end, tip_y - y_end
      tip_dist = dist = math.hypot(dx, dy)
      if dist < 1e-3:
        dx, dy = tip_x - x_start, tip_y - y_start
        dist = math.hypot(dx, dy)
      if dist < 1e-3:
        continue
      ux, uy = dx / dist, dy / dist
      if abs(ux) >= 0.85:
        ux, uy = math.copysign(1.0, ux), 0.0
      elif abs(uy) >= 0.85:
        ux, uy = 0.0, math.copysign(1.0, uy)
      arrow_len = max(5.5, min(8.0, tip_dist))
      shaft_len = 14.0

    half_w = 0.36 * arrow_len
    base_x, base_y = tip_x - ux * arrow_len, tip_y - uy * arrow_len
    start_x, start_y = base_x - ux * shaft_len, base_y - uy * shaft_len
    path_el.set(
        'd', f'M{start_x:.2f},{start_y:.2f} L{base_x:.2f},{base_y:.2f}'
    )
    lw = (base_x - uy * half_w, base_y + ux * half_w)
    rw = (base_x + uy * half_w, base_y - ux * half_w)
    poly_el.set('points', _format_pts((lw, (tip_x, tip_y), rw, lw)))
    if is_lr_top_sel:
      anchor, tx_v, ty_v = 'end', tip_x - 3.8, tip_y - 7.0
    elif abs(ux) >= abs(uy):
      anchor = 'end' if ux > 0 else 'start'
      tx_v = start_x - 3.5 if ux > 0 else start_x + 3.5
      ty_v = start_y + 3.8
    else:
      anchor, tx_v = 'middle', start_x
      ty_v = start_y - 4.0 if uy > 0 else start_y + 11.0
      if uy > 0:
        tip_key = (round(tip_x / 4.0), round(tip_y / 4.0))
        stack_idx = tb_tip_counts.get(tip_key, 0)
        tb_tip_counts[tip_key] = stack_idx + 1
        ty_v -= 11.0 * stack_idx
    text_el.set('text-anchor', anchor)
    text_el.set('x', f'{tx_v:.2f}')
    text_el.set('y', f'{ty_v:.2f}')
    if anchor == 'end':
      txt_str = ''.join(text_el.itertext()).strip()
      left_edge = tx_v - max(12.0, 6.8 * len(txt_str)) - 6.0
      for idx, (_, bounds) in enumerate(cluster_shapes):
        bx0, by0, bx1, by1 = bounds
        if (
            bx0 - 2.0 <= tip_x <= bx1 + 2.0
            and by0 - 2.0 <= tip_y <= by1 + 2.0
            and left_edge < bx0
        ):
          bounds[0] = left_edge
          dirty_clusters.add(idx)
    ey = 0.5 * (start_y + base_y) - abs(ux) * 3.2 + abs(uy) * 3.0
    for edge_text_el in edge_g.findall(_TAG_TEXT):
      if is_lr_top_sel:
        edge_text_el.set('text-anchor', 'start')
        edge_text_el.set('x', f'{tip_x + 4.0:.2f}')
      else:
        edge_text_el.set('x', f'{0.5 * (start_x + base_x) - uy * 6.5:.2f}')
      edge_text_el.set('y', f'{ey:.2f}')
  for idx in dirty_clusters:
    c_shape, (bx0, by0, bx1, by1) = cluster_shapes[idx]
    if c_shape.tag == _TAG_PATH:
      c_shape.set('d', _rounded_rect_path(bx0, by0, bx1, by1))
    else:
      c_shape.set('points', _rect_pts(bx0, by0, bx1, by1))


def _reorder_reset_edges_last(
    graph_g: ET.Element, reset_edge_ids: frozenset[str]
) -> None:
  """Moves reset edge groups after primary edges (still behind node glyphs)."""
  edge_pos = [
      i
      for i, ch in enumerate(graph_g)
      if ch.tag == _TAG_G and ch.get('class') == 'edge'
  ]
  ordered = sorted(
      (graph_g[i] for i in edge_pos),
      key=lambda el: el.get('id', '') in reset_edge_ids,
  )
  for pos, el in zip(edge_pos, ordered):
    graph_g[pos] = el


def _expand_svg_viewbox_and_compact(root: ET.Element) -> None:
  """Expands `<svg viewBox>` around all shapes/text and strips blank whitespace."""
  margin_pt, pad = 10.0, 2.0
  view_box = root.get('viewBox')
  parts = [float(x) for x in view_box.split()] if view_box else []
  has_vb = len(parts) == 4
  vx, vy, vw, vh = parts if has_vb else (0.0, 0.0, 0.0, 0.0)
  graph_group = root.find(_TAG_G)
  gx, gy = 0.0, 0.0
  bg_poly: ET.Element | None = None
  if graph_group is not None:
    if m_tr := _TRANSLATE_RE.search(graph_group.get('transform', '')):
      gx, gy = float(m_tr.group(1)), float(m_tr.group(2))
    bg_poly = graph_group.find(_TAG_POLYGON)
  # Track bounds in graph-group coordinates and shift by `(gx, gy)` once.
  min_x, min_y = vx - gx, vy - gy
  max_x, max_y = vx + vw - gx, vy + vh - gy

  def include(x0: float, y0: float, x1: float, y1: float) -> None:
    nonlocal min_x, min_y, max_x, max_y
    if x0 < min_x:
      min_x = x0
    if y0 < min_y:
      min_y = y0
    if x1 > max_x:
      max_x = x1
    if y1 > max_y:
      max_y = y1

  for el in root.iter():
    tag = el.tag
    if el.tail and not el.tail.strip():
      el.tail = None
    if tag not in _KEEP_WS_TAGS and el.text and not el.text.strip():
      el.text = None
    if not has_vb or el is bg_poly:
      continue
    if tag in (_TAG_POLYGON, _TAG_POLYLINE):
      if pts_attr := el.get('points'):
        for pair in pts_attr.strip().split():
          xs, ys = pair.split(',', 1)
          px, py = float(xs), float(ys)
          if px - pad < min_x:
            min_x = px - pad
          if py - pad < min_y:
            min_y = py - pad
          if px + pad > max_x:
            max_x = px + pad
          if py + pad > max_y:
            max_y = py + pad
    elif tag == _TAG_PATH:
      if d_attr := el.get('d'):
        for m in _PATH_COORD_RE.finditer(d_attr):
          px, py = float(m.group(1)), float(m.group(2))
          if px - pad < min_x:
            min_x = px - pad
          if py - pad < min_y:
            min_y = py - pad
          if px + pad > max_x:
            max_x = px + pad
          if py + pad > max_y:
            max_y = py + pad
    elif tag == _TAG_CIRCLE:
      cx_a, cy_a, r_a = el.get('cx'), el.get('cy'), el.get('r')
      if cx_a is not None and cy_a is not None and r_a is not None:
        cx_v, cy_v, r_v = float(cx_a), float(cy_a), float(r_a) + pad
        include(cx_v - r_v, cy_v - r_v, cx_v + r_v, cy_v + r_v)
    elif tag == _TAG_ELLIPSE:
      cx_a, cy_a = el.get('cx'), el.get('cy')
      rx_a, ry_a = el.get('rx'), el.get('ry')
      if None not in (cx_a, cy_a, rx_a, ry_a):
        cx_v, cy_v = float(cx_a), float(cy_a)
        rx_v, ry_v = float(rx_a) + pad, float(ry_a) + pad
        include(cx_v - rx_v, cy_v - ry_v, cx_v + rx_v, cy_v + ry_v)
    elif tag == _TAG_LINE:
      x1_a, y1_a, x2_a, y2_a = (
          el.get('x1'), el.get('y1'), el.get('x2'), el.get('y2')
      )
      if None not in (x1_a, y1_a, x2_a, y2_a):
        lx1, ly1 = float(x1_a), float(y1_a)
        lx2, ly2 = float(x2_a), float(y2_a)
        include(
            min(lx1, lx2) - pad,
            min(ly1, ly2) - pad,
            max(lx1, lx2) + pad,
            max(ly1, ly2) + pad,
        )
    elif tag == _TAG_RECT:
      rx_a, ry_a = el.get('x'), el.get('y')
      rw_a, rh_a = el.get('width'), el.get('height')
      if None not in (rx_a, ry_a, rw_a, rh_a):
        rx0, ry0 = float(rx_a), float(ry_a)
        include(
            rx0 - pad,
            ry0 - pad,
            rx0 + float(rw_a) + pad,
            ry0 + float(rh_a) + pad,
        )
    elif tag == _TAG_TEXT:
      x_a, y_a = el.get('x'), el.get('y')
      if x_a and y_a:
        tx, ty = float(x_a), float(y_a)
        span_ys = [
            float(sy)
            for sp in el
            if sp.tag == _TAG_TSPAN and (sy := sp.get('y'))
        ]
        if span_ys:
          lines = [s.strip() for s in el.itertext() if s.strip()]
          max_chars = max((len(s) for s in lines), default=0)
        else:
          max_chars = len(''.join(el.itertext()).strip())
        est_w = max(10.0, 6.5 * max_chars)
        anchor = el.get('text-anchor', 'middle')
        if anchor == 'end':
          tx0, tx1 = tx - est_w, tx
        elif anchor == 'start':
          tx0, tx1 = tx, tx + est_w
        else:
          tx0, tx1 = tx - 0.5 * est_w, tx + 0.5 * est_w
        include(
            tx0,
            min(ty, *span_ys) - 14.0 if span_ys else ty - 14.0,
            tx1,
            max(ty, *span_ys) + 6.0 if span_ys else ty + 6.0,
        )

  if not has_vb:
    return
  min_x += gx
  min_y += gy
  max_x += gx
  max_y += gy
  new_x, new_y = min_x - margin_pt, min_y - margin_pt
  new_w = (max_x - min_x) + 2.0 * margin_pt
  new_h = (max_y - min_y) + 2.0 * margin_pt
  root.set('viewBox', f'{new_x:.2f} {new_y:.2f} {new_w:.2f} {new_h:.2f}')
  root.set('width', f'{new_w:.0f}pt')
  root.set('height', f'{new_h:.0f}pt')
  if bg_poly is not None and (bg_pts := bg_poly.get('points')):
    bx0, by0, bx1, by1 = _points_bounds(_parse_polygon_points(bg_pts))
    dx_l = vx - min_x + margin_pt
    dx_r = max_x - (vx + vw) + margin_pt
    dy_t = vy - min_y + margin_pt
    dy_b = max_y - (vy + vh) + margin_pt
    bg_poly.set(
        'points', _rect_pts(bx0 - dx_l, by0 - dy_t, bx1 + dx_r, by1 + dy_b)
    )


def _unwrap_svg_anchors(root: ET.Element) -> None:
  """Unwraps nested `<svg:a>` elements so notebook sanitizers never fail."""
  anchor_tags = {_TAG_A, 'a'}
  for parent in root.iter():
    idx = 0
    while idx < len(parent):
      child = parent[idx]
      if child.tag in anchor_tags:
        parent[idx : idx + 1] = list(child)
      else:
        idx += 1


def _snap_edge_tail(
    path_el: ET.Element,
    x_target: float,
    y_min: float,
    y_max: float,
    *,
    reversed_in_dot: bool,
) -> None:
  """Snaps an outgoing edge `<path>` tail onto `(x_target, [y_min, y_max])`."""
  d_attr = path_el.get('d', '')
  if not d_attr:
    return
  if reversed_in_dot:
    matches = list(_PATH_COORD_RE.finditer(d_attr))
    match = matches[-1] if matches else None
  else:
    match = _PATH_COORD_RE.search(d_attr)
  if match is None:
    return
  px, py = float(match.group(1)), float(match.group(2))
  if y_min < y_max:
    if abs(px - x_target) <= 1.5 and y_min <= py <= y_max:
      return
    inset = min(2.0, 0.15 * (y_max - y_min))
    tip_y = min(max(py, y_min + inset), y_max - inset)
    tip_str = f'{x_target:.2f},{tip_y:.2f}'
    new_d = f'{d_attr[:match.start()]}{tip_str}{d_attr[match.end():]}'
  else:
    tip_y = y_min
    tip_str = f'{x_target:.2f},{tip_y:.2f}'
    if math.hypot(px - x_target, py - tip_y) <= 4.0:
      new_d = f'{d_attr[:match.start()]}{tip_str}{d_attr[match.end():]}'
    elif reversed_in_dot:
      new_d = f'{d_attr} L{tip_str}'
    else:
      new_d = (
          f'{d_attr[:match.start()]}{tip_str} L{px:.2f},{py:.2f}'
          f'{d_attr[match.end():]}'
      )
  path_el.set('d', new_d)


def render_view_svg(
    view: SchematicView,
    *,
    drilldown_targets: Mapping[str, str] | None = None,
) -> str:
  """Post-processes a `SchematicView` into custom schematic SVG markup."""
  root = ET.fromstring(view.raw_svg)
  if _SVG_ANCHOR_RE.search(view.raw_svg):
    _unwrap_svg_anchors(root)
  collect_static = bool(view.static_edge_to_node)
  group_by_id: dict[str, ET.Element] = {}
  node_by_key: dict[str, ET.Element] = {}
  cluster_shapes: list[tuple[ET.Element, list[float]]] = []
  out_anchors: dict[str, tuple[float, float, float]] = {}
  edge_groups: list[tuple[str, ET.Element, str]] = []
  attr_maps = (
      ('data-psyre-fsm-box', view.fsm_box_by_dom_id),
      ('data-psyre-fsm-cluster', view.fsm_cluster_by_dom_id),
      ('data-psyre-net', view.net_by_dom_id),
      ('data-psyre-signature', view.signature_by_dom_id),
  )
  for group in root.iter(_TAG_G):
    dom_id = group.get('id', '')
    group_cls = group.get('class', '')
    if collect_static:
      if dom_id:
        group_by_id[dom_id] = group
      if group_cls == 'cluster':
        c_poly = group.find(_TAG_POLYGON)
        if c_poly is not None and (pts_attr := c_poly.get('points')):
          cluster_shapes.append(
              (c_poly, list(_points_bounds(_parse_polygon_points(pts_attr))))
          )
        elif (c_path := group.find(_TAG_PATH)) is not None and (
            d_attr := c_path.get('d')
        ):
          if path_pts := _extract_path_coords(d_attr):
            cluster_shapes.append((c_path, list(_points_bounds(path_pts))))
    title_el = group.find(_TAG_TITLE)
    raw_key = (title_el.text or '').strip() if title_el is not None else ''
    if group_cls == 'node':
      existing_key = group.get('data-psyre-key')
      node_key = existing_key or raw_key
      if node_key and not existing_key:
        group.set('data-psyre-key', node_key)
      if collect_static and node_key:
        node_by_key[node_key] = group
    elif group_cls == 'edge':
      src_port = ''
      if '->' in raw_key:
        src_raw, dst_raw = raw_key.split('->', 1)
        if dom_id in view.reversed_edge_ids:
          src_raw, dst_raw = dst_raw, src_raw
        if ':' in src_raw:
          src_port = src_raw.split(':', 1)[1].strip()
        if not group.get('data-psyre-src'):
          group.set('data-psyre-src', src_raw.split(':', 1)[0].strip())
          group.set('data-psyre-dst', dst_raw.split(':', 1)[0].strip())
          if ':' in dst_raw:
            group.set('data-psyre-dst-port', dst_raw.split(':', 1)[1].strip())
      if dom_id not in view.static_edge_to_node:
        edge_groups.append((dom_id, group, src_port))
      if view.round_edge_corners and dom_id not in view.static_edge_to_node:
        edge_path = group.find(_TAG_PATH)
        if edge_path is None:
          edge_path = group.find(f'.//{_TAG_PATH}')
        if edge_path is not None and (edge_d := edge_path.get('d')):
          edge_path.set('d', _round_polyline_path(edge_d))
    for attr_name, mapping in attr_maps:
      if (val := mapping.get(dom_id)) is not None:
        group.set(attr_name, val)
    if (info := view.info_by_dom_id.get(dom_id)) is not None:
      group.set('data-psyre-info', info)
      if title_el is not None:
        title_el.text = info
    if drilldown_targets and (box_pfx := group.get('data-psyre-fsm-box')):
      if (target_id := drilldown_targets.get(box_pfx)) is not None:
        group.set('data-psyre-drilldown', target_id)
        cur_info = group.get('data-psyre-info', '')
        if cur_info.endswith('Click to expand'):
          new_info = (
              f'{cur_info.removesuffix("Click to expand")}'
              f'Click to open {target_id}'
          )
          group.set('data-psyre-info', new_info)
          if title_el is not None:
            title_el.text = new_info
    if group_cls == 'node' and (
        static_start := view.static_seq_start_by_dom_id.get(dom_id)
    ) is not None:
      text_els = group.findall(f'.//{_TAG_TEXT}')
      if text_els:
        _format_static_stream_text(text_els[-1], static_start)
    if (spec := view.shape_specs.get(dom_id)) is not None:
      group.set('data-psyre-kind', spec.kind)
      anchor = _apply_custom_glyph(group, spec, view.rankdir)
      if anchor is not None and (g_key := group.get('data-psyre-key')):
        out_anchors[g_key] = anchor
  if out_anchors:
    for e_dom_id, edge_g, src_port in edge_groups:
      anchor = out_anchors.get(edge_g.get('data-psyre-src', ''))
      if anchor is None or (anchor[1] < anchor[2] and src_port in ('n', 's')):
        continue
      edge_path = edge_g.find(_TAG_PATH)
      if edge_path is None:
        edge_path = edge_g.find(f'.//{_TAG_PATH}')
      if edge_path is not None:
        _snap_edge_tail(
            edge_path,
            anchor[0],
            anchor[1],
            anchor[2],
            reversed_in_dot=e_dom_id in view.reversed_edge_ids,
        )
  graph_g = root.find(_TAG_G)
  if collect_static:
    _shorten_static_stream_edges(
        view, graph_g, group_by_id, node_by_key, cluster_shapes
    )
  if graph_g is not None and view.reset_edge_ids:
    _reorder_reset_edges_last(graph_g, view.reset_edge_ids)
  _expand_svg_viewbox_and_compact(root)
  return ET.tostring(root, encoding='unicode')


def _expand_all_policy(
    fsm_prefixes: Sequence[str],
    available_keys: Sequence[str] | Mapping[str, Any],
    *,
    include_expand_all: bool,
    has_pruned_prefixes: bool,
) -> tuple[str, bool, str]:
  """Returns `(full_key, show_expand_btn, expand_all_msg)` for one level."""
  full_key = canonical_state_key(fsm_prefixes)
  show_expand = (
      bool(fsm_prefixes)
      and include_expand_all
      and (full_key in available_keys or not has_pruned_prefixes)
  )
  expand_msg = (
      'Expanded all blocks'
      if not has_pruned_prefixes and include_expand_all
      else 'Expanded available blocks'
  )
  return full_key, show_expand, expand_msg


def _wrap_interactive_html(
    svg_views: Mapping[str, str],
    *,
    title: str,
    semantics_label: str,
    node_count: int,
    height_px: int,
    initial_view_key: str,
    fsm_prefixes: Sequence[str],
    embed_document: bool = False,
    has_pruned_prefixes: bool = False,
    include_expand_all: bool = True,
    root_view_keys: Sequence[str] | None = None,
    levels: Mapping[str, Mapping[str, Any]] | None = None,
) -> str:
  """Wraps schematic SVG views in a zoom/pan/expand/inspect HTML widget."""
  uid = f'psyre_viz_{uuid.uuid4().hex[:8]}'
  header_title = html.escape(title or 'Psyre Stage-1 Primitive Graph')
  sem_badge = html.escape(semantics_label)
  eff_root_keys = (
      list(svg_views.keys()) if root_view_keys is None else list(root_view_keys)
  )
  has_hierarchy = bool(levels)
  full_key, show_expand_btn, expand_msg_text = _expand_all_policy(
      fsm_prefixes,
      eff_root_keys,
      include_expand_all=include_expand_all,
      has_pruned_prefixes=has_pruned_prefixes,
  )
  show_collapse_btn = bool(fsm_prefixes)
  emit_expand_btn = show_expand_btn or (
      has_hierarchy
      and levels is not None
      and any(bool(lvl['showExpand']) for lvl in levels.values())
  )
  emit_collapse_btn = show_collapse_btn or (
      has_hierarchy
      and levels is not None
      and any(bool(lvl['showCollapse']) for lvl in levels.values())
  )
  if has_hierarchy:
    default_hint = (
        'Pinch or use left slider to zoom · drag to pan · click ↗ box to '
        'drill down or ⊞/⊟ to expand/collapse · hover or click to inspect'
    )
  elif fsm_prefixes:
    default_hint = (
        'Pinch or use left slider to zoom · drag to pan · click ⊞/⊟ automaton '
        'box to expand/collapse · hover or click a node/edge to inspect'
    )
  else:
    default_hint = (
        'Pinch or use left slider to zoom · drag to pan · hover or click a '
        'node/edge to inspect'
    )
  btn_parts: list[str] = []
  if emit_expand_btn:
    hidden_attr = '' if show_expand_btn else ' hidden'
    btn_parts.append(
        f'<button type="button" id="{uid}_expand_all" class="psyre-viz-btn" '
        'data-act="expand-all" '
        f'title="Expand all blocks"{hidden_attr}>⊞ Expand All</button>'
    )
  if emit_collapse_btn:
    hidden_attr = '' if show_collapse_btn else ' hidden'
    btn_parts.append(
        f'<button type="button" id="{uid}_collapse_all" class="psyre-viz-btn" '
        'data-act="collapse-all" '
        f'title="Collapse all blocks"{hidden_attr}>⊟ Collapse All</button>'
    )
  fsm_buttons_html = ''.join(btn_parts)
  if fsm_prefixes or has_pruned_prefixes or has_hierarchy:
    glyph_hint = '⊞/⊟/↗' if has_hierarchy else '⊞/⊟'
    fsm_legend_html = (
        f'<span><i class="psyre-swatch" style="background:{STYLE_AGGREGATE[0]};'
        f'border:1px solid {STYLE_AGGREGATE[1]}"></i>'
        f'automaton / node ({glyph_hint})</span>'
    )
  else:
    fsm_legend_html = ''
  expand_all_expr = (
      'encodeStateKey(allPrefixes)'
      if not has_pruned_prefixes and include_expand_all
      else _safe_inline_json(full_key)
  )
  expand_all_msg = _safe_inline_json(expand_msg_text)
  encoded_views = (
      {k: v.encode('utf-8') for k, v in svg_views.items()}
      if len(svg_views) > 1
      else {}
  )
  use_lazy_gzip = (
      bool(encoded_views)
      and sum(len(b) for b in encoded_views.values())
      > _LAZY_GZIP_THRESHOLD_BYTES
  )
  view_divs: list[str] = []
  gz_views: dict[str, str] = {}
  for view_key, svg_markup in svg_views.items():
    is_active = view_key == initial_view_key
    if use_lazy_gzip and not is_active:
      compressed = gzip.compress(encoded_views[view_key], compresslevel=6)
      gz_views[view_key] = base64.b64encode(compressed).decode('ascii')
      continue
    active_cls = ' active' if is_active else ''
    escaped_key = html.escape(view_key, quote=True)
    view_divs.append(
        f'<div class="psyre-viz-view{active_cls}" '
        f'data-psyre-view="{escaped_key}">{svg_markup}</div>'
    )
  has_cycle = False
  for svg_markup in svg_views.values():
    low = svg_markup.lower()
    if 'fill="#fee2e2"' in low or 'stroke="#dc2626"' in low:
      has_cycle = True
      break
  if has_cycle:
    cycle_legend_html = (
        f'<span><i class="psyre-swatch" style="background:{STYLE_CYCLE[0]};'
        f'border:1px solid {STYLE_CYCLE[1]}"></i>causality cycle</span>'
    )
  else:
    cycle_legend_html = ''
  legend_html = (
      fsm_legend_html
      + ''.join(
          f'<span><i class="psyre-swatch" style="{st}"></i>{lbl}</span>'
          for st, lbl in _LEGEND_ITEMS
      )
      + cycle_legend_html
  )
  css = (
      _VIEWER_CSS.replace('__R__', f'#{uid}_root')
      .replace('__FONT__', _FONT_STACK)
      .replace('__H__', str(height_px))
  )
  def _inline_json_parse(mapping: Mapping[str, Any]) -> str:
    return (
        'JSON.parse('
        + _safe_inline_json(json.dumps(mapping, separators=(',', ':')))
        + ')'
    )

  js_subs = {
      '__UID__': uid,
      '__ALL_PREFIXES__': _safe_inline_json(list(fsm_prefixes)),
      '__AVAIL_KEYS__': _safe_inline_json(eff_root_keys),
      '__GZ_VIEWS__': (
          _inline_json_parse(gz_views)
          if '__proto__' in gz_views
          else _safe_inline_json(gz_views)
      ),
      '__INIT_KEY__': _safe_inline_json(initial_view_key),
      '__DEFAULT_HINT__': _safe_inline_json(default_hint),
      '__EXPAND_ALL_EXPR__': expand_all_expr,
      '__EXPAND_ALL_MSG__': expand_all_msg,
      '__LEVELS__': _inline_json_parse(dict(levels) if levels else {}),
      '__H__': str(height_px),
  }
  js = _JS_PLACEHOLDER_RE.sub(lambda m: js_subs[m.group(0)], _VIEWER_JS)
  if has_hierarchy:
    crumbs_html = (
        f'<nav class="psyre-viz-crumbs" id="{uid}_crumbs" '
        'aria-label="Hierarchy breadcrumb"></nav>'
    )
  else:
    crumbs_html = ''
  root_tab = ' tabindex="-1"' if has_hierarchy else ''
  card_html = (
      f'<div id="{uid}_root" class="psyre-viz-card"{root_tab}>'
      f'<style>{css}</style>'
      '<div class="psyre-viz-toolbar">'
      f'<div class="psyre-viz-title"><span>{header_title}</span>'
      f'<span id="{uid}_badge" class="psyre-viz-badge">'
      f'{sem_badge} · {node_count} nodes</span>'
      '</div>'
      f'<div class="psyre-viz-controls">{fsm_buttons_html}'
      '<button type="button" class="psyre-viz-btn" data-act="out" '
      'title="Zoom out">−</button>'
      f'<span class="psyre-viz-zoom-label" id="{uid}_zoom">100%</span>'
      '<button type="button" class="psyre-viz-btn" data-act="in" '
      'title="Zoom in">+</button>'
      '<button type="button" class="psyre-viz-btn" data-act="fit" '
      'title="Fit graph to view">Fit</button>'
      '<button type="button" class="psyre-viz-btn" data-act="reset" '
      'title="Reset 1:1 scale">1:1</button>'
      '</div></div>'
      f'{crumbs_html}'
      f'<div class="psyre-viz-stage" id="{uid}_stage">'
      f'<div class="psyre-viz-zoom-rail" id="{uid}_zoom_rail" '
      'title="Drag slider to zoom">'
      '<button type="button" class="psyre-viz-btn" data-act="in" '
      'title="Zoom in">+</button>'
      f'<div class="psyre-viz-zoom-track" id="{uid}_zoom_track" '
      'role="slider" tabindex="0" aria-label="Zoom control cursor" '
      'aria-valuemin="3" aria-valuemax="1200" aria-valuenow="100">'
      '<div class="psyre-viz-zoom-bar"></div>'
      f'<div class="psyre-viz-zoom-tick" id="{uid}_zoom_tick" '
      'title="100% (1:1)"></div>'
      f'<div class="psyre-viz-zoom-thumb" id="{uid}_zoom_thumb"></div>'
      '</div>'
      '<button type="button" class="psyre-viz-btn" data-act="out" '
      'title="Zoom out">−</button>'
      f'<span class="psyre-viz-zoom-readout" id="{uid}_zoom_rail_val">'
      '100%</span></div>'
      f'<div class="psyre-viz-canvas" id="{uid}_canvas">'
      f'{"".join(view_divs)}</div></div>'
      '<div class="psyre-viz-footer">'
      f'<div class="psyre-viz-info" id="{uid}_info" '
      f'title="{html.escape(default_hint, quote=True)}">{default_hint}</div>'
      f'<div class="psyre-viz-legend">{legend_html}</div>'
      f'</div><script>{js}</script></div>'
  )
  if embed_document:
    return f'{_EMBED_DOC_HEAD}{card_html}\n</body>\n</html>\n'
  return card_html


def _resolve_initial_view_key(bundle: SchematicBundle) -> str:
  """Returns the initial view key present in `bundle.views`."""
  if bundle.initial_view_key in bundle.views:
    return bundle.initial_view_key
  if '' in bundle.views:
    return ''
  if bundle.views:
    return next(iter(bundle.views))
  raise ValueError('SchematicBundle.views must contain at least one view.')


def render_bundle_html(bundle: SchematicBundle) -> str:
  """Renders a `SchematicBundle` into a self-contained interactive HTML viewer."""
  return build_visualization(bundle).html


def _get_temp_export_dir() -> str:
  """Returns a process-lifetime temporary directory for exported artifacts."""
  global _TEMP_EXPORT_DIR
  with _TEMP_EXPORT_LOCK:
    if _TEMP_EXPORT_DIR is None:
      _TEMP_EXPORT_DIR = tempfile.TemporaryDirectory(prefix='psyre_viz_')
      atexit.register(_TEMP_EXPORT_DIR.cleanup)
    return _TEMP_EXPORT_DIR.name


def _write_export_text(
    content: str, path: str | None, *, suffix: str
) -> str:
  """Writes `content` to `path` or a session temporary file and returns path."""
  if path is None:
    with tempfile.NamedTemporaryFile(
        mode='w',
        encoding='utf-8',
        dir=_get_temp_export_dir(),
        prefix='psyre_graph_',
        suffix=suffix,
        delete=False,
    ) as tmp_file:
      tmp_file.write(content)
      return tmp_file.name
  if parent_dir := os.path.dirname(path):
    os.makedirs(parent_dir, mode=0o755, exist_ok=True)
  with open(path, 'w', encoding='utf-8') as out_file:
    out_file.write(content)
  return path


@dataclasses.dataclass(frozen=True)
class GraphVisualization:
  """Interactive HTML, standalone SVG, and DOT bundle for a Psyre `Graph`."""

  svg: str
  html: str
  dot: str

  def __repr__(self) -> str:
    return (
        f'GraphVisualization(svg_chars={len(self.svg)}, '
        f'html_chars={len(self.html)}, dot_chars={len(self.dot)})'
    )

  def _repr_html_(self) -> str:
    """Renders the interactive zoomable schematic inline in Colab/Jupyter."""
    return self.html

  def save_svg(self, path: str | None = None) -> str:
    """Writes standalone SVG to `path` (or a temporary file if `None`)."""
    return _write_export_text(self.svg, path, suffix='.svg')

  def save_html(self, path: str | None = None) -> str:
    """Writes standalone UTF-8 interactive HTML to `path` (or a temp file)."""
    doc = (
        self.html
        if self.html.lstrip().lower().startswith('<!doctype')
        else f'<!DOCTYPE html>\n<meta charset="utf-8">\n{self.html}'
    )
    return _write_export_text(doc, path, suffix='.html')


def _collect_templates(
    root: SchematicBundle,
) -> dict[str, SchematicBundle]:
  """Collects nested drill-down templates and validates all target IDs."""
  registry: dict[str, SchematicBundle] = {}
  stack: list[SchematicBundle] = [root]
  visited_ids: set[int] = set()
  while stack:
    cur = stack.pop()
    if id(cur) in visited_ids:
      continue
    visited_ids.add(id(cur))
    for tid, tpl in cur.templates.items():
      if not isinstance(tid, str) or not tid:
        raise ValueError(
            f'Template ID must be a non-empty string, got {tid!r}.'
        )
      prev = registry.get(tid)
      if prev is not None and prev is not tpl and prev != tpl:
        raise ValueError(f'Conflicting template definitions for {tid!r}.')
      if prev is None:
        registry[tid] = tpl
        stack.append(tpl)
  for owner_name, owner in (('', root), *registry.items()):
    for pfx, target_id in owner.drilldown_targets.items():
      if target_id not in registry:
        where = f'template {owner_name!r}' if owner_name else 'root bundle'
        raise ValueError(
            f'Unknown drill-down template {target_id!r} referenced by '
            f'prefix {pfx!r} in {where} (available: {sorted(registry)}).'
        )
  return registry


def _build_level_meta(
    lvl: SchematicBundle,
    view_ids: Mapping[str, str],
    init_key: str,
    label: str,
) -> dict[str, Any]:
  """Builds JSON-serializable viewer metadata for one hierarchy level."""
  full_key, show_expand, expand_msg = _expand_all_policy(
      lvl.fsm_prefixes,
      view_ids,
      include_expand_all=lvl.include_expand_all,
      has_pruned_prefixes=lvl.has_pruned_prefixes,
  )
  return {
      'label': label,
      'prefixes': list(lvl.fsm_prefixes),
      'keys': list(view_ids.keys()),
      'viewIds': dict(view_ids),
      'initKey': init_key,
      'drilldown': dict(lvl.drilldown_targets),
      'badge': f'{lvl.semantics_label} · {lvl.node_count} nodes',
      'expandKey': full_key,
      'expandMsg': expand_msg,
      'showExpand': show_expand,
      'showCollapse': bool(lvl.fsm_prefixes),
  }


def build_visualization(bundle: SchematicBundle) -> GraphVisualization:
  """Builds a `GraphVisualization` from a `SchematicBundle`."""
  initial_key = _resolve_initial_view_key(bundle)
  templates = _collect_templates(bundle)
  root_targets = bundle.drilldown_targets or None
  root_svgs = {
      key: render_view_svg(view, drilldown_targets=root_targets)
      for key, view in bundle.views.items()
  }
  all_svgs: dict[str, str] = dict(root_svgs)
  levels: dict[str, dict[str, Any]] | None = None
  if templates:
    svg_to_key = {markup: key for key, markup in root_svgs.items()}
    levels = {
        '': _build_level_meta(
            bundle,
            {key: key for key in root_svgs},
            initial_key,
            bundle.label or bundle.title or 'root',
        )
    }
    for idx, (tid, tpl) in enumerate(templates.items()):
      tpl_init = _resolve_initial_view_key(tpl)
      tpl_targets = tpl.drilldown_targets or None
      view_ids: dict[str, str] = {}
      for local_key, view in tpl.views.items():
        markup = render_view_svg(view, drilldown_targets=tpl_targets)
        storage_key = svg_to_key.get(markup)
        if storage_key is None:
          storage_key = f'__tpl{idx}:{local_key}'
          suffix = 0
          while storage_key in all_svgs:
            suffix += 1
            storage_key = f'__tpl{idx}_{suffix}:{local_key}'
          all_svgs[storage_key] = markup
          svg_to_key[markup] = storage_key
        view_ids[local_key] = storage_key
      levels[tid] = _build_level_meta(
          tpl, view_ids, tpl_init, tpl.label or tpl.title or tid
      )
  html_markup = _wrap_interactive_html(
      all_svgs,
      title=bundle.title,
      semantics_label=bundle.semantics_label,
      node_count=bundle.node_count,
      height_px=bundle.height_px,
      initial_view_key=initial_key,
      fsm_prefixes=bundle.fsm_prefixes,
      embed_document=bundle.embed_document,
      has_pruned_prefixes=bundle.has_pruned_prefixes,
      include_expand_all=bundle.include_expand_all,
      root_view_keys=tuple(root_svgs.keys()) if templates else None,
      levels=levels,
  )
  return GraphVisualization(
      svg=root_svgs[initial_key],
      html=html_markup,
      dot=bundle.views[initial_key].dot_src,
  )
