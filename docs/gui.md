# `psyre.gui`

Pure-stdlib SVG schematic post-processor and self-contained interactive
HTML/CSS/JS viewer for Psyre Stage-1 graphs.

## Overview & Role

`psyre.gui` decouples browser presentation and SVG geometry rewriting from
Graphviz invocation and core Psyre IR internals. It has **zero dependencies** on
`pydot`, Graphviz, or any other Psyre module: [`psyre.visualize`](visualize.md)
hands it immutable data transfer objects (`NodeShapeSpec`, `SchematicView`,
`SchematicBundle`), and `psyre.gui` transforms raw Graphviz SVGs into
publication-grade schematics and interactive pan/zoom HTML viewers suitable for
Jupyter, Colab, and standalone browser files.

## Design & Key Invariants

### SVG Post-Processing Pipeline (`render_view_svg`)

Raw Graphviz SVG output is parsed with `xml.etree.ElementTree` (with the default
SVG namespace registered to avoid `ns0:` prefixes) and rewritten in a single
pass:

1. **Notebook `<svg:a>` unwrapping**: Strips Graphviz `<svg:a>` anchor wrappers
   in place (re-parenting their children) so strict notebook HTML sanitizers do
   not fail on nested SVG links.
2. **Semantic DOM attributes & direction restoration**: Maps each `<g>` node and
   edge to `data-psyre-key`, `data-psyre-src`, `data-psyre-dst`,
   `data-psyre-dst-port`, `data-psyre-kind`, `data-psyre-info` (also updating
   `<title>` for native tooltips), `data-psyre-signature` (extended clock
   signature on primitive nodes and `@psyre_node` boxes/clusters),
   `data-psyre-net`, `data-psyre-fsm-box`, and `data-psyre-fsm-cluster`. For
   edge IDs in `view.reversed_edge_ids` (emitted with `dir="back"` by
   [`psyre.visualize`](visualize.md) to keep feedback edges constrained), `src`
   and `dst` are swapped back to true producer-to-consumer direction.
3. **Custom schematic glyphs**: Replaces generic Graphviz boxes with domain
   symbols keyed by `NodeShapeSpec.kind`:
   - `fby` / `post` / `shift`: Centered square with a downward `∨` chevron
     on the top wall (`fby`/`pre`, `STYLE_FBY`) or upward `∧` chevron on the
     bottom wall (`post`, dark violet `STYLE_POST` with white text and chevron).
     `shift` (`data-psyre-shape="shift-reg-trapezoid"`) combines the
     lavender `fby`/`pre` register body and top `∨` notch with an amber
     (`STYLE_SELECTOR`) tapered output wing (`psyre-shift-reg-wing`) and dashed
     clock-crossing divider (`psyre-shift-reg-divider`, right side in `LR` with
     outgoing wire tails clamped onto the narrowed right vertical face, bottom
     side in `TB`) to distinguish its clock-shifting semantics. Counted
     `fby`/`pre`/`post`/`morph` nodes with `n > 1` append ` (n=k)` to the
     right-hand side of their label (and `n=k` to tooltips), while `shift`
     displays ` (<stages>)`.
   - `when` / `whennot` / `merge` / `current`: Opposing trapezoids in `LR`
     layout (`when` flares left-to-right; `merge` and `current` narrow
     left-to-right), with an active-low white bubble (`r=3.2`) on the selector
     wall for `whennot`, a double-bordered concentric inner trapezoid
     (`psyre-current-inner`, or `peripheries=2` `invtrapezium` in `TB`) for
     `current`, and outgoing wire tails on `LR` `merge`/`current` glyphs
     anchored/clamped onto the narrowed right vertical face.
   - `ifthenelse`: Symmetric diamond.
   - `and_gate` / `or_gate` / `not_gate`: IEEE-style logic gates (`and-gate`
     D-shape, `or-gate` concave-back shield with port lead-in stubs in `LR`,
     and `not-gate` triangle with `psyre-not-bubble` output inversion circle)
     retaining the `∧`, `∨`, and `¬` glyphs inside (supporting `LR` and `TB`),
     with outgoing wire tails snapped directly onto the exact gate tip
     (`(x1, cy)` in `LR`, `(cx, y1)` in `TB`).
   - `sigma`: Highlighted summation box (`Σ` for `prefix_sum`).
   - `fifo`: Open-ended 3-sided shift-register frame with 3 internal slot
     dividers (for `auto` and `buffer`), with the node's display name
     (`psyre-fifo-label`) centered immediately above the frame.
   - `counter`: Digital counter block rectangle (`counter-rect`) with left-side
     interior pin labels (`psyre-counter-pin`) aligned to visible input/reset
     ports (`start`, edge-triggered clock caret `psyre-counter-clock` next to
     `tick`, optional `max` or `%`, and `rst`) and the node's display name
     (`psyre-counter-label`) centered in the remaining space.
   - `static_stream`: Strips box `<polygon>`/`<path>` strokes on inline
     producer-less static sources, leaving clean boxless label text with `k`
     and `*` repetitions rewritten as `<tspan>` superscripts (including
     virtual 2D-grid stubs).
   - `static_stream_node`: Materialized `static_stream` op nodes render as a
     single-bordered white rectangle (`STYLE_STATIC_STREAM`,
     `data-psyre-shape="static-stream-rect"`) with the node name left-aligned
     at center-left (`k`/`*` rendered as `<tspan>` superscripts when
     showing a sequence) and a `u(v)*` superscript badge (`psyre-static-badge`)
     in the upper-right corner.
   - `other`: Ordinary/double-bordered nodes (shifting labels right of left-side
     reset pins when present).
   - **Shared `LR` reset pin labels (`psyre-port-pin`)**: All non-`auto` /
     non-`buffer` stateful glyphs (`fby`, `post`, `shift`, `current` inside
     its inner trapezoid wall, `sigma`, `static_stream_node`, and
     double-bordered stateful `other`) share `counter`'s left-side interior pin
     renderer in `LR` mode,
     displaying `rst` aligned to each visible reset port (matching
     `spec.text_color`, e.g., white on `post`) and shifting the node label right
     of the reserved pin column. `fifo` (`auto` / `buffer`) is excluded to
     preserve its open shift-register glyph.
4. **Optional rounded polyline fillets (`view.round_edge_corners`)**: When
   enabled (used by `splines='rounded'`), rewrites `M`/`L` and collinear cubic
   `C` polyline paths emitted by Graphviz `splines=polyline` into degree-≤-2
   `M`/`L`/`Q` quadratic Bézier corner fillets (leaving curved cubic paths
   untouched).
5. **Inline static arrow shortening & cluster border widening**: Rewrites inline
   static-source wires (`view.static_edge_to_node`) into short straight arrows
   anchored cleanly to destination walls (accounting for LR trapezoid slant and
   `whennot`'s active-low bubble). When a left-aligned tail label extends past
   an enclosing cluster's left boundary, the enclosing cluster's `<path>`
   (rounded rectangle) or `<polygon>` border is widened automatically so labels
   never clip outside cluster boxes.
6. **Tight `viewBox` expansion**: Recomputes SVG bounds over all transformed
   polygons, polylines, cluster paths, circles, rects, and estimated text widths
   (accounting for Graphviz's root `translate(gx gy)` transform) and expands
   `viewBox`, `width`, `height`, and the background polygon with a 10pt margin.

### Interactive HTML Viewer Architecture

- **DOM scoping**: Each rendered viewer generates a random `psyre_viz_<hex>`
  prefix scoping wrapper element IDs and CSS selectors so multiple schematics
  coexist safely on one page (inner Graphviz SVG `<g id="...">` attributes
  remain unprefixed and are queried strictly within the viewer's root wrapper).
- **Safe inline JSON**: Serialized view metadata escapes `<`, `>`, and `&`
  (`_safe_inline_json`) to prevent `</script>` injection inside inline script
  blocks.
- **Gzip-compressed lazy view mounting**: When a multi-view bundle's combined
  UTF-8 SVG markup exceeds 256 KiB, only `initial_view_key` is inlined into the
  initial HTML; inactive views are gzip-compressed (`compresslevel=6`) and
  base64-encoded, decompressed on demand in the browser via
  `DecompressionStream("gzip")` (deduplicating concurrent inflight decodes and
  releasing each compressed entry once cached), and mounted one view at a time
  to keep DOM size bounded on large hierarchical models. Monotonic sequence
  counters discard stale async view switches.
- **Interactive highlight & pan/zoom performance**: Each SVG builds a lazy
  `WeakMap` adjacency index mapping node keys, logical `data-psyre-net` nets,
  and incident edges so selection runs in $O(\text{degree} + |\text{net}|)$
  time. Dimming uses an inverted `.has-selection` root CSS rule (toggling
  `.selected` only on highlighted elements instead of mutating every node/edge),
  re-clicking the locked element or pressing `Escape` clears selection, and
  pan/zoom updates coalesce into `requestAnimationFrame`.
- **Click precedence**: Clicking inside the interactive canvas resolves targets
  in strict priority order (ignoring drag gestures > 4px):
  1. Collapsed box (`g.node[data-psyre-fsm-box]`): if the prefix is in the
     active level's `drilldown_targets`, navigates into the linked template
     bundle and pushes a breadcrumb entry; otherwise expands that hierarchy
     prefix in place (percent-escaped state keys matching `visualize.py`).
  2. Regular node (`g.node`): locks tooltip info in the footer and highlights
     the node, all stubs sharing its `data-psyre-net`, incident edges, and
     immediate neighbors while dimming the rest (`opacity: 0.22`).
  3. Edge (`g.edge`): checked **before** cluster boxes so clicking a wire inside
     an expanded automaton inspects the edge instead of collapsing the cluster.
  4. Cluster (`g.cluster[data-psyre-fsm-cluster]`): collapses that hierarchy
     prefix and its descendants.
  5. Background: clears selection.
- **Hover & scroll stability**: The footer stacks a single-line, fixed-height
  `.psyre-viz-info` bar (`height: 18px`, `white-space: nowrap`,
  `text-overflow: ellipsis`, `contain: layout style`, with full text mirrored
  in `title`) above `.psyre-viz-legend` so hovering nodes or edges never
  reflows footer height or shifts surrounding notebook/page scroll. The stage
  uses `overflow: clip`, `overflow-anchor: none`, a scroll-reset fallback, and
  an absolutely positioned `.psyre-viz-canvas` so unscaled SVG bounds never
  create an internal scroll range. `ResizeObserver` re-fits only when the
  stage's dimensions change by more than 1px, and `pointermove` / `window.blur`
  guards clear stale mouse drag state when `pointerup` occurs outside the frame.
- **Navigation controls**: Focusable, keyboard-accessible logarithmic vertical
  zoom slider (`tabindex="0"`, `ArrowUp`/`ArrowRight`/`+`,
  `ArrowDown`/`ArrowLeft`/`-`, `PageUp`/`PageDown`, `Home`/`End`, `0`, `Escape`)
  with a 1:1 marker and `viewBox`-adaptive zoom bounds (minimum scale down to
  `0.05%` with fractional readouts below `10%` and 6-digit CSS scale precision
  below `5%`; maximum scale starting at `1200%` and scaling up to `6400%` on
  very small or wide schematics, updating `aria-valuemin`/`aria-valuemax`),
  Ctrl/Meta+wheel zoom, two-finger pinch (with midpoint pan)
  and Safari gesture zoom, drag pan, double-click fit, `Expand all blocks`
  (when `include_expand_all=True`) and `Collapse all blocks` toolbar buttons
  (shown when expandable hierarchies exist), a
  wrapping legend with back-edge/reset/cycle swatches, and `ResizeObserver`
  auto-fit for initially hidden tabs (pausing auto-fit once the user pans or
  zooms).
- **Fragment vs. standalone HTML**: By default (`embed_document=False`),
  `GraphVisualization.html` and `_repr_html_()` return a bare `<div id="...">`
  fragment suitable for notebook cell output; setting `embed_document=True`
  wraps the card in a flush-margin HTML5 document (`<!DOCTYPE html>`), and
  `GraphVisualization.save_html()` prepends
  `<!DOCTYPE html>\n<meta charset="utf-8">\n` when absent so standalone files
  render UTF-8 math and schematic glyphs reliably in browsers.

## Public API Reference

### Types & Palette Constants

- `RankDir = Literal['LR', 'TB']`: Layout orientation.
- `SplineMode = Literal['spline', 'rounded', 'polyline', 'curved', 'ortho', 'line']`:
  Supported edge routing modes.
- `NodeKind`: Supported custom glyph categories (`'when'`, `'whennot'`,
  `'merge'`, `'current'`, `'fby'`, `'post'`, `'ifthenelse'`, `'sigma'`,
  `'fifo'`, `'counter'`, `'static_stream'`, `'static_stream_node'`, `'other'`).
- Palette constants (each a `(fill, border, text)` hex color 3-tuple):
  `STYLE_SELECTOR`, `STYLE_MUX`, `STYLE_FBY`, `STYLE_POST`, `STYLE_STATEFUL`,
  `STYLE_STATIC_STREAM`, `STYLE_AGGREGATE`, `STYLE_AGGREGATE_CLUSTER`,
  `STYLE_COMB`, `STYLE_INPUT`, `STYLE_CONST`, `STYLE_NET_REF`, `STYLE_RST_REF`,
  `STYLE_OUTPUT`, `STYLE_CYCLE`.

### Data Classes

#### `NodeShapeSpec`

```python
@dataclasses.dataclass(frozen=True)
class NodeShapeSpec:
    kind: NodeKind
    border_color: str
    label: str = ''
    text_color: str = ''
    port_labels: tuple[str, ...] = ()
```

Per-node post-processing directive driving custom SVG glyph rewriting.

#### `SchematicView`

```python
@dataclasses.dataclass(frozen=True)
class SchematicView:
    raw_svg: str
    dot_src: str
    rankdir: RankDir = 'LR'
    shape_specs: Mapping[str, NodeShapeSpec] = ...
    info_by_dom_id: Mapping[str, str] = ...
    signature_by_dom_id: Mapping[str, str] = ...
    net_by_dom_id: Mapping[str, str] = ...
    fsm_box_by_dom_id: Mapping[str, str] = ...
    fsm_cluster_by_dom_id: Mapping[str, str] = ...
    static_edge_to_node: Mapping[str, str] = ...
    static_seq_start_by_dom_id: Mapping[str, int] = ...
    reversed_edge_ids: frozenset[str] = frozenset()
    reset_edge_ids: frozenset[str] = frozenset()
    round_edge_corners: bool = False
```

Raw Graphviz output and DOM metadata for one hierarchy expansion view.

#### `SchematicBundle`

```python
@dataclasses.dataclass(frozen=True)
class SchematicBundle:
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
    drilldown_targets: Mapping[str, str] = ...
    templates: Mapping[str, SchematicBundle] = ...
```

Complete multi-view schematic payload transferred from `psyre.visualize` to
`psyre.gui`. Validates `height_px` in `__post_init__` via `validate_height_px`.
When `embed_document=True`, `build_visualization` wraps the viewer card in a
self-contained flush-margin HTML5 document (`<!DOCTYPE html>`) suitable for
iframes. Clicking any collapsed scope box whose prefix is absent from
`fsm_prefixes` (or uncovered by `views`) displays an informative footer message
instead of switching views. When `has_pruned_prefixes=True`,
`build_visualization` keeps the automaton/node legend swatch visible even when
`fsm_prefixes` is empty and changes the `Expand All` status message to
`"Expanded available blocks"`. Setting `include_expand_all=False` omits the
`Expand All` toolbar button.

When `templates` is non-empty, `build_visualization` renders a hierarchical
breadcrumb drill-down viewer (`<nav class="psyre-viz-crumbs">` with an `↑ Up`
button, clickable ancestor crumbs, and `Alt+ArrowLeft` navigation). Each
`drilldown_targets` entry maps an encoded scope prefix to a non-empty template
ID collected recursively from `templates` (rejecting empty IDs, conflicting
duplicate definitions, and dangling target IDs with `ValueError`). Many
instances can share one template bundle, and identical post-processed template
SVGs are stored once in the shared (lazily gzip-compressed) view pool. Root
view keys remain unprefixed, each level updates the header badge and
`Expand All`/`Collapse All` visibility on entry, and returning via a breadcrumb
restores the parent level's active expansion state and pan/zoom camera. `label`
sets the concise breadcrumb/template display name (falling back to `title`, then
the template ID or `'root'`).

#### `GraphVisualization`

```python
@dataclasses.dataclass(frozen=True)
class GraphVisualization:
    svg: str
    html: str
    dot: str
```

Container returned by `build_visualization` and `visualize.visualize_graph`.
`svg` and `dot` hold the initial view; `html` embeds all views in the bundle.

- `_repr_html_() -> str`: Returns `self.html` for automatic rich display in
  Jupyter and Colab.
- `save_svg(path: str | None = None) -> str`: Writes `self.svg` as UTF-8 to
  `path` (creating missing parent directories) or to a process-scoped temporary
  file cleaned up at exit, returning the written file path.
- `save_html(path: str | None = None) -> str`: Writes `self.html` with a
  `<!DOCTYPE html>` + `<meta charset="utf-8">` document header if absent,
  returning the written file path.

### Functions

#### `canonical_state_key`

```python
def canonical_state_key(expanded: Iterable[str]) -> str
```

Encodes a set of expanded scope prefixes into a sorted, percent-escaped
(`%` → `%25`, `|` → `%7C`), `|`-joined state key shared between
`psyre.visualize` and `psyre.gui`.

#### `validate_height_px`

```python
def validate_height_px(height_px: int) -> int
```

Validates that `height_px` is a positive plain `int` (rejecting `bool` with
`TypeError` and `<= 0` with `ValueError`).

#### `render_view_svg`

```python
def render_view_svg(
    view: SchematicView,
    *,
    drilldown_targets: Mapping[str, str] | None = None,
) -> str
```

Runs the complete SVG post-processing pipeline on a single `SchematicView` and
returns the transformed UTF-8 SVG markup. When `drilldown_targets` is provided,
matching `data-psyre-fsm-box` groups receive `data-psyre-drilldown="<id>"` and
any trailing `Click to expand` tooltip becomes `Click to open <id>`.

#### `build_visualization`

```python
def build_visualization(bundle: SchematicBundle) -> GraphVisualization
```

Post-processes every view in `bundle.views`, resolves `initial_view_key`
(falling back to `''`, then the first available key), wraps the interactive HTML
viewer, and returns a `GraphVisualization`. Raises `ValueError` if
`bundle.views` is empty.

#### `render_bundle_html`

```python
def render_bundle_html(bundle: SchematicBundle) -> str
```

Convenience helper returning `build_visualization(bundle).html`.

## See Also

- [`psyre.visualize`](visualize.md) — Stage-1 DOT/SVG compilation and
  multi-view bundling
