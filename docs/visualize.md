# `psyre.visualize`

Stage-1 schematic compiler translating finalized Psyre dataflow graphs into
Graphviz DOT, custom-styled SVG schematics, and interactive multi-view HTML
viewers.

## Overview & Role

`psyre.visualize` bridges Stage-1 graph inspection (`psyre.graph`,
`psyre.analysis`, `psyre.clock`) and browser/notebook presentation
([`psyre.gui`](gui.md)). Because schematic generation depends on `pydot` and
the external Graphviz `dot` executable (installed via `pip install "psyre[viz]"`
plus system `graphviz`), top-level `psyre` does not import `psyre.visualize`
eagerly—keeping core execution pure Python stdlib.

The visualization pipeline is cleanly split across two modules:

1. **`psyre.visualize`** validates the finalized `Graph`, runs clock and
   causality analysis once into a shared `_GraphVizContext` (with lazy cached
   clock strings, downstream reachability bitsets, and collapsed-box port
   tables), computes hierarchical cluster trees and collapsible expansion
   states, tracks constrained-edge reachability via an incremental bitset DAG
   (`_ReachDAG`), emits DOT directly (bypassing `pydot` serialization overhead
   for `render_svg`/`render_html`/`visualize_graph`, while keeping `build_pydot`
   returning a `pydot.Dot`), invokes `dot -Tsvg` in parallel across expansion
   views, and packages results into `SchematicView` / `SchematicBundle` payloads
   (retaining `dot_src` only on the initial view).
2. **[`psyre.gui`](gui.md)** performs pure-stdlib SVG post-processing (custom
   schematic glyphs, inline arrow shortening, cluster border widening, viewBox
   normalization) and wraps views in a self-contained interactive HTML/JS
   viewer.

## Design & Key Invariants

### Single-Pass Graph Pre-Analysis

Before generating any view, the visualizer runs graph-wide analysis once and
shares it immutably across all rendered expansion states:

- **Finalization & clock checking**: Requires `target_graph.require_finalized()`
  and invokes [`check_clocks(target_graph)`](clock.md) upfront, propagating any
  `ClockError` before layout.
- **Causality cycles are rendered, not rejected**: Runs
  [`find_instantaneous_cycle(target_graph, clocks=clocks)`](analysis.md) so
  cycle-breaking `shift` and Moore `auto` nodes do not trigger
  false cycle highlights. Nodes and directed edges participating in a genuine
  instantaneous causality cycle are highlighted in red (`gui.STYLE_CYCLE`,
  `CAUSALITY_CYCLE=true` in hover tooltips) and are never elided into
  net-reference stubs, making causality errors inspectable directly in the
  schematic. Cycles are those of the graph's domain: a cycle through `post` is
  highlighted under `Domain.KAHN` only.
- **Explicit stream aliases & clock signatures**: Preserves both the producer
  node name and any distinct explicit stream alias recorded via
  `Graph.stream_names()`, exposing both in tooltips. Also attaches unified
  clock signatures ([`psyre.clock`](clock.md#unified-dependent--periodic-clock-expression-syntax))
  via `sig=...` in hover tooltips (`data-psyre-info` / `<title>`) and full
  `data-psyre-signature` SVG attributes on every visible primitive node (from
  `ClockAnalysis.format_node_op_signature`), collapsed `@psyre_node` box, and
  expanded `@psyre_node` cluster (from `ClockAnalysis.node_signatures`).
- **`node.prefixes`-driven hierarchy**: Automaton and `@psyre_node` hierarchy
  prefixes are read directly from `node.prefixes` (percent-escaping `%` and `/`
  inside each segment before joining with `'/'`, and decoding back to readable
  labels in titles and `scope=` tooltips). This prevents collisions and
  leading-slash recursion errors when prefix segments themselves contain `'/'`.
- **Base activity clock per hierarchy**: Subclock activity clusters are keyed on
  exact `tuple[ClockStepLike | str, ...]` step chains (covering `ClockStep`,
  `PeriodicStep`, left-shift prefixes, `ClockSymStep`, and polymorphic clock
  variable strings such as `'?a'`). Each prefix's base subclock is the longest common step prefix across
  its clocked member nodes (nodes with at least one input or reset), preventing
  source-less constant nodes from collapsing an entire subclocked automaton back
  to the base clock `base`.

### Strict Tree-Nested Dual Clustering

Graphviz requires clusters to form a strict tree. `psyre.visualize` combines
hierarchy clusters (`@psyre_node` / `automaton` scopes) and synchronous `>>`
subclock boxes (`group_by_activity=True`) into one tree:

- Each hierarchy cluster is placed inside its parent hierarchy at its base
  activity clock.
- Deeper subclocks nest step-by-step inside the hierarchy cluster; members whose
  activity clock diverges from the prefix base are clamped to preserve valid DOT
  cluster nesting.
- Inner subclock clusters inside a hierarchy inherit its collapse target
  (`fsm_cluster_by_dom_id`), so clicking an inner subclock box collapses the
  enclosing hierarchy.
- Visible nodes are sorted by `(len(node.prefixes), len(clock))` for
  deterministic cluster and layout ordering.

### Collapsible Expansion Views & State Enumeration

Interactive views (`visualize_graph` and `render_html`) pre-render multiple
hierarchy expansion states so users can expand and collapse automata/subgraphs
without a live Python kernel:

- **Combinatorial pruning**: For each hierarchy node, sibling combinations take
  a Cartesian product only while the total product is `<= 8`. Parents with `5`
  to `24` leaf children pre-render collapsed, single-leaf (`{c}`), and
  all-leaves states so clicking one leaf (e.g. a single systolic PE) expands
  only that block; parents with more than `24` leaf children group those leaves
  into a single all-or-nothing toggle. Larger branching factors fall back to a
  linear union (`empty`, individual child states, and `all direct children`).
  The fully collapsed (`""`) state is always included, and the fully expanded
  state is included by default (`include_expand_all=True`).
- **Ancestor closure**: In `visualize_graph` / `render_html`, explicitly
  requested `expanded_automata` prefixes are automatically ancestor-closed and
  guaranteed to be included in the rendered view set. In direct single-view
  entry points (`build_pydot`, `render_svg`), `expanded_automata` is validated
  against known prefixes without automatic ancestor closure (passing a child
  without its parent leaves the parent collapsed).
- **State keys**: Multi-prefix state keys are sorted, percent-escaped
  (`%` → `%25`, `|` → `%7C`), and joined with `|`, ensuring prefix names
  containing `|` or `%` round-trip safely with `gui.py`.
- **Collapsed boxes**: A collapsed hierarchy renders as a double-bordered
  `⊞ <prefix> (N nodes)` box whose external input and reset ports deduplicate
  member boundary wires while omitting intra-box wires and unnamed scalar
  constants. Multiple direct incoming streams sharing the same producer,
  reset flag, and feedback direction are bundled into a single thicker bus edge
  labeled `×N` (or `rst ×N`) listing all constituent stream names in its hover
  tooltip.

### Schematic Styling, Vertical Ports & Inline Static Sources

- **Operator glyphs & shapes**: Built-in `Stream` dunder operators map to math
  symbols (`×`, `∧`, `∨`, `⊕`, `¬`, `|·|`, `≤`, `=`, `≠`, `≥`, etc.). Counted
  `fby`/`pre`/`post`/`morph` nodes with `n > 1` append ` (n=k)` to the
  right-hand side of their label (and `n=k` to tooltips), `shift` renders as
  a delay register labeled `<name> (k)` (with `stages=k` in tooltips), and
  `auto` clock-adapting nodes annotate their inferred
  [`BufferPlan`](periodic_clock.md#clock-adapting-auto--shift) above the
  FIFO glyph (`(wire)`, `(sr:k)`, or `(L, moore|mealy)`) and in tooltips
  (`plan=...`). Primitive operators emit `gui.NodeShapeSpec` metadata for custom
  SVG shapes (`fby`/`pre`/`shift`, `post`, `when`, `whennot`,
  `merge`/`switch`, double-bordered `current`, `ifthenelse`, `prefix_sum`,
  `auto`/`buffer`, `counter`, IEEE logic gates for `__and__` (`and_gate`),
  `__or__` (`or_gate`), and `__invert__` (`not_gate`) retaining `∧`/`∨`/`¬`
  inside, boxless inline `static_stream`, and single-bordered white
  `static_stream_node` with upper-right `u(v)*`).
  Aggregate hierarchies use light pink (`STYLE_AGGREGATE` /
  `STYLE_AGGREGATE_CLUSTER`). Primitive identity is checked via
  `node.is_primitive(...)` rather than `node.op` string comparison so user
  functions sharing built-in names are not misstyled.
- **LR vertical input ports**: In left-to-right layout (`rankdir='LR'`), nodes
  with 2 or more non-selector left inputs (excluding `ifthenelse`, which uses
  `:nw`/`:sw` compass ports) render as HTML-like `<TABLE>` labels with stacked
  `<TD PORT="in{idx}">` cells so incoming wires stay visually separated.
  Selector ports (`port 0` on `when`, `whennot`, `merge`, `switch`, `current`,
  `ifthenelse`) enter from the top (`:n` in LR, `:w` in TB).
- **Inline static sources & shared mutable containers**: Static
  constant/periodic streams without a producer node are duplicated per consumer
  as boxless `plaintext` nodes inside the consumer's container and shortened
  into compact labeled stubs during SVG post-processing, avoiding long
  cross-graph constant wires. Static or external streams targeted by
  `Stream.__setitem__` are instead promoted to a single shared double-bordered
  mutable container node (`STYLE_STATEFUL`, never duplicated inline or hidden
  by `show_constants=False`, with stacked LR vertical input ports when
  receiving 2+ non-back collapsed writes). Root-scope, base-clock, un-reset,
  unnamed static-key writes (`target[k] = val` with a single `Stream` or static
  literal value) collapse directly onto purple `[k]=` incoming edges (dashed
  `dir="back"` write-back edges when `val` depends on `target`, or `[k]=val`
  inline stubs for static values); dynamic-key, subclocked, resettable, scoped,
  multi-stream-value, and dynamic-producer-target writes remain explicit nodes
  labeled `[k] ←` / `[k] ← v` / `[·] ←` with `obj`/`key`/`val` LR pin labels.
  Dynamic external inputs remain shared top-level input nodes.
- **Same-name collinear chains**: Causally ordered visible nodes in the same
  cluster sharing a custom non-default local name are linked into disjoint
  maximal chains with high-weight invisible DOT edges (`group="same_name_..."`,
  `weight=20`) to align successive stages of the same signal horizontally,
  without serializing independent parallel operations that happen to share an
  operator name. For very large non-grid views (`> 200` visible nodes),
  Graphviz `mclimit` (and `nslimit` above `400`) are bounded conservatively to
  keep crossing minimization and coordinate assignment fast, and wide-interface
  `@psyre_node` signatures (`> 240` characters) are summarized in hover
  tooltips while preserving the full exact signature in `data-psyre-signature`.
- **2D `<stem>_<row>_<col>` grid alignment**: Collapsed hierarchy boxes and
  visible primitive nodes in the same container whose local names match
  `<stem>_<row>_<col>` across ≥ 2 distinct rows and ≥ 2 distinct columns (with
  unique `(row, col)` coordinates, e.g., `pe_0_0 .. pe_3_3`) are locked onto a
  rectangular grid using `rank=same` subgraphs per column (`LR`) or row (`TB`),
  two-tier invisible HTML `<TABLE>` + per-lane point-proxy head/tail anchors
  (so `mincross`'s median pass sees distinct strictly monotonic neighbor indices
  per lane even when glue nodes interleave between rows/columns), and tapering
  parallel `weight=50` invisible lane chains along the orthogonal axis (so
  single-rank `mincross` sweeps unwind arbitrary external fan-in and
  interior-column ties without triggering `dot`'s `CL_CROSS` `group` local
  minimum). Child scopes forming a 2D scope grid under the same parent are
  placed at the longest common activity clock prefix across all grid cells
  (preserving each cell's exact clock in its hover tooltip and inner subclock
  clusters when expanded), and direct sibling nodes in that grid container stay
  inside the container rather than being split into diagonal `clock:`
  sub-clusters that would shear the grid. Same-rank grid edges route vertically
  via `:s -> :n` (or `:n -> :s`) in
  `LR` and horizontally via `:e -> :w` (or `:w -> :e`) in `TB` with
  `constraint="false"`. Inline static sources and net-reference stubs targeting
  2D-grid cells omit their DOT node and emit a `constraint="false"` self-loop on
  the destination port (so they neither wedge between grid ranks during
  `mincross` nor inflate vertical spline channels);
  [`gui.render_view_svg`](gui.md) materializes each stub's `<g class="node">`
  label in `_shorten_static_stream_edges` at Graphviz's exact port coordinates
  (stacking shared `TB` `:n` tips vertically and widening `LR` `ranksep` when
  needed so stub labels clear the preceding column).

### Constrained `dir="back"` Feedback & Chord-Aligned Routing

Rather than marking all delayed feedback wires `constraint="false"` (which
excludes them from Graphviz crossing minimization and causes long spline
detours) or forcing horizontal `:e`/`:w` compass tangents that create double
180° hairpin U-turns and S-curve inflections, `psyre.visualize` uses
chord-aligned routing and tracks a constrained-edge DAG during emission:

- **Graph layering & nested clusters**: Sets `outputorder="edgesfirst"` so
  wires draw above cluster backgrounds and behind filled custom node polygons
  (`when`/`merge` trapezoids, `fby`/`post` squares), and omits Graphviz's
  `newrank="true"` attribute to avoid `dot` `init_rank` failures on deeply
  nested automaton/subclock cluster trees.
- **Chord-aligned outgoing edges**: Forward non-gate producer endpoints omit
  forced `:e`/`:s` tail compass points so Graphviz clips each wire naturally
  along the chord direction while keeping left-side input ports
  (`:w` / `:in{idx}:w`) and top selector ports (`:n` in LR, `:w` in TB) on
  forward consumers. IEEE logic gates (`and_gate`, `or_gate`, `not_gate`), `LR`
  `merge`/`current` mux trapezoids, `LR` `shift` tapered registers, and
  dashed feedback back-edges pin outgoing tails to `:e` (`LR`) or `:s` (`TB`)
  so they exit from the output side of nodes, glyphs, and collapsed boxes.
- Each visible `fby`/`pre` node designates its lowest-ID forward same-cluster
  consumer as its primary immediate successor (`weight=10`, always kept direct).
- Direct delayed feedback edges (`fby` port `>= 1` and `pre`, excluding
  self-loops and primary forward edges) that would close a cycle in the
  constrained DAG—and semantic feedback edges entering collapsed scope boxes
  from downstream producers (`is_box_back_edge`, keeping forward instantaneous
  exits solid while reversing delayed or disjoint feedback paths when acyclic)—
  are emitted **reversed** in DOT with `dir="back"`,
  `constraint="true"`, `weight="2"`, dashed purple styling (`#7C3AED`), an
  output-side source port (`:e` in `LR`, `:s` in `TB`) unless an intra-rank
  grid compass port already applies, and a **plain destination endpoint** (no
  `:w`/`:n` compass constraint) to avoid hairpin U-turns around the target.
- When `target_graph.domain` is `Domain.SCOTT`, the data input of `post` is a
  delayed input too, so the arrow that closes a cycle through `post`, directly
  or into a collapsed box, is dashed like one closing a cycle through `fby`.
  `_DotBuilder._classify_input_edge` and `_GraphVizContext.is_box_back_edge`
  apply this rule.
- Reversed edge DOM IDs are recorded in `SchematicView.reversed_edge_ids` so
  [`gui.render_view_svg`](gui.md) restores the true producer-to-consumer
  `data-psyre-src` / `data-psyre-dst` attributes for interactive highlighting.
- Direct self-loops (`constraint="false"`), cyclic non-inline reset wires, and
  backward cycle / reverse-time `post` closing edges also omit forced
  destination compass ports so wires do not lasso around target boxes. Non-local
  reset wires are emitted with low priority (`constraint="false"`, letting them
  cross primary data wires freely without perturbing ranks or crossings while
  still routing around node glyphs), use `xlabel` instead of `label` on
  unconstrained non-stub edges (avoiding Graphviz virtual label nodes that can
  trigger `init_rank` failures on clustered graphs), keep left-side `:in{idx}:w`
  destination ports when forward and acyclic, and are deferred to the end of DOT
  emission
  (and reordered to the end of SVG `<g class="edge">` groups via
  `SchematicView.reset_edge_ids`, still behind all `<g class="node">` glyphs).
- **Configurable spline modes (`splines: SplineMode = 'spline'`)**: Supports
  `'spline'` (default smooth Graphviz splines), `'rounded'` (`splines=polyline`
  post-processed in [`psyre.gui`](gui.md) into degree-≤-2 quadratic Bézier `Q`
  corner fillets), `'polyline'`, `'curved'`, `'ortho'`, and `'line'`.

### Large-Graph & Broadcast Net-Reference Stubs

High-fanout broadcast streams are always converted to compact `↪`
net-reference stubs so wide fanouts do not distort sibling blocks or stall
Graphviz spline routing: collapsed-box broadcasts fanning out to more than 8
collapsed boxes (`_BROADCAST_FANOUT_THRESHOLD = 8`, such as control/reset pins
driving all 16 cells of a 4×4 systolic array) and visible-node data or reset
broadcasts fanning out to more than 16 visible nodes in the current view
(`_NODE_BROADCAST_FANOUT_THRESHOLD = 16`). In addition, when a view has more
than 600 visible elements (`visible_nodes + collapsed_boxes > 600`,
`_NET_REF_THRESHOLD`), long, cross-cluster (including cross-cluster
collapsed-box inputs), high-fanout, backward, or non-inline reset wires are
replaced by compact local `↪` net-reference stubs (while keeping causality-cycle
edges, inline static sources, and primary `fby` edges direct). Producers whose
outgoing wires are all replaced receive a `↪ <name> (×N)` fanout badge sharing
the same `net_by_dom_id` identifier, so clicking any stub or regular producer
highlights the full logical net in the viewer (clicking a collapsed hierarchy
box itself expands that box first, per
[`gui.py` click precedence](gui.md#interactive-html-viewer-architecture)).

### Graphviz Subprocess & Parallel Rendering

- **Binary lookup**: Resolves `dot_prog` if explicitly supplied, otherwise
  checks for a bundled `dot` binary relative to the package, then falls back to
  `shutil.which('dot')`, raising `FileNotFoundError` with installation
  instructions if absent.
- **Non-fatal stderr handling**: If `dot` exits non-zero (for example, due to
  headless font warnings) but produces valid `<svg>...</svg>` output, a warning
  is logged via `psyre.common.logger` and the SVG is returned; missing SVG
  markers raise `RuntimeError`.
- **Concurrency**: Multi-view bundles run Graphviz `dot` concurrently across
  expansion states using a `ThreadPoolExecutor` (default cap
  `min(8, num_views, cpu_count)`, overridable via `max_workers`; `max_workers=1`
  runs sequentially without spawning a thread pool).

## Public API Reference

### Re-Exports

- `RankDir`: Type alias `Literal['LR', 'TB']` re-exported from
  [`psyre.gui`](gui.md).
- `SplineMode`: Type alias
  `Literal['spline', 'rounded', 'polyline', 'curved', 'ortho', 'line']`
  re-exported from [`psyre.gui`](gui.md).
- `GraphVisualization`: Frozen dataclass bundling `.svg`, `.html`, and `.dot`
  re-exported from [`psyre.gui`](gui.md).

### Functions

#### `build_pydot`

```python
def build_pydot(
    target_graph: Graph,
    *,
    rankdir: RankDir = 'LR',
    splines: SplineMode = 'spline',
    show_constants: bool = True,
    group_by_activity: bool = True,
    show_reset_edges: bool = True,
    collapse_automata: bool = False,
    expanded_automata: Iterable[str] | None = None,
) -> pydot.Dot
```

Builds the single-view `pydot.Dot` representation of a finalized `Graph`.

- **Parameters**:
  - `target_graph`: Finalized Stage-1 `Graph`.
  - `rankdir`: Graphviz layout direction (`'LR'` or `'TB'`).
  - `splines`: Edge routing style (`'spline'`, `'rounded'`, `'polyline'`,
    `'curved'`, `'ortho'`, or `'line'`).
  - `show_constants`: When `False`, hides unnamed inline scalar constants.
  - `group_by_activity`: When `True`, wraps subclocked nodes in dashed clock
    clusters.
  - `show_reset_edges`: When `False`, omits reset edges from the schematic.
  - `collapse_automata`: When `True`, collapses hierarchy prefixes not listed in
    `expanded_automata` into summary boxes. Defaults to `False` for static
    single-view inspection.
  - `expanded_automata`: Optional hierarchy prefixes to keep expanded (when
    non-`None`, takes precedence over `collapse_automata`, collapsing all other
    prefixes). Always validated against known prefixes, and not
    auto-ancestor-closed in `build_pydot` / `render_svg`.
- **Raises**: `ValueError` on invalid `rankdir`, invalid `splines`, or unknown
  prefix in `expanded_automata`; `RuntimeError` if `target_graph` is not
  finalized; `ClockError` if static clock analysis fails.

#### `render_svg`

```python
def render_svg(
    target_graph: Graph,
    *,
    rankdir: RankDir = 'LR',
    splines: SplineMode = 'spline',
    show_constants: bool = True,
    group_by_activity: bool = True,
    show_reset_edges: bool = True,
    collapse_automata: bool = False,
    expanded_automata: Iterable[str] | None = None,
    dot_prog: str | None = None,
) -> str
```

Compiles a single schematic view through Graphviz `dot -Tsvg` and applies
[`gui.render_view_svg`](gui.md) post-processing, returning a UTF-8 SVG string.

- **Parameters**: Same layout parameters as `build_pydot`, plus optional
  `dot_prog` path to the Graphviz `dot` executable.
- **Raises**: Same validation errors as `build_pydot`, plus `FileNotFoundError`
  if `dot` cannot be found and `RuntimeError` if `dot` fails to produce valid
  SVG.

#### `build_bundle`

Same signature as `visualize_graph`, returning the intermediate
[`gui.SchematicBundle`](gui.md#schematicbundle) instead of wrapping HTML. Use
it to render reusable sub-block templates once and attach them to a parent
bundle via `templates` and `drilldown_targets` for deduplicated breadcrumb
drill-down.

#### `visualize_graph`

```python
def visualize_graph(
    target_graph: Graph,
    *,
    title: str = '',
    height_px: int = 560,
    rankdir: RankDir = 'LR',
    splines: SplineMode = 'spline',
    show_constants: bool = True,
    group_by_activity: bool = True,
    show_reset_edges: bool = True,
    collapse_automata: bool = True,
    expanded_automata: Iterable[str] | None = None,
    skip_prefix_roots: Iterable[str] = (),
    skip_exact_prefixes: Iterable[str] = (),
    max_expand_depth: int | None = None,
    include_expand_all: bool = True,
    max_expand_all_nodes: int | None = None,
    max_workers: int | None = None,
    embed_document: bool = False,
    label: str = '',
    drilldown_targets: Mapping[str, str] | None = None,
    templates: Mapping[str, gui.SchematicBundle] | None = None,
    dot_prog: str | None = None,
) -> GraphVisualization
```

Builds a multi-view `SchematicBundle` (rendering expansion views in parallel)
and returns a [`GraphVisualization`](gui.md#graphvisualization) object that
renders inline in Jupyter/Colab via `_repr_html_()` and supports `.save_svg()`
and `.save_html()`.

- **Notes**: Defaults to `collapse_automata=True` for interactive drill-down;
  automatically ancestor-closes `expanded_automata` and guarantees the requested
  initial state is present in the bundle. Validates `height_px` and optional
  `max_workers` as positive non-boolean `int`s (`TypeError` / `ValueError`);
  `max_workers` overrides the default `min(8, cpu_count)` Graphviz worker cap
  (`1` renders sequentially without a thread pool).
- **Compact pruning & embedding**: `skip_prefix_roots` omits strict descendant
  expansions (`{root}/...`) while keeping `{root}` expandable;
  `skip_exact_prefixes` omits both the named prefixes and their descendants
  (both reject bare `str`/`bytes`/`bytearray` with `TypeError`, and pruning a
  prefix required by `expanded_automata` raises `ValueError`).
  `max_expand_depth` prunes scopes deeper than the given non-negative segment
  count before invoking Graphviz (`0` keeps all scopes collapsed; `1` keeps
  only top-level scopes; `None` imposes no depth limit). Setting
  `include_expand_all=False` omits simultaneous multi-branch union states and
  the `Expand All` toolbar button, keeping only single-branch ancestor chains
  plus the initial and collapsed states; `max_expand_all_nodes` applies the same
  omission automatically when the graph's visible primitive node count exceeds
  the given non-negative threshold (both `max_expand_depth` and
  `max_expand_all_nodes` reject booleans and non-`int`s with `TypeError` and
  negative values with `ValueError`). Setting `embed_document=True` wraps `html`
  in a flush-margin HTML5 document ready for iframe embedding.
- **Deduplicated breadcrumb drill-down**: `drilldown_targets` maps scope
  prefixes in `target_graph` to non-empty template IDs (normalized like
  `skip_exact_prefixes`; unknown prefixes or empty IDs raise `ValueError`).
  Targeted boxes are automatically excluded from in-place Graphviz expansion
  and labeled `↗ <local_name>` with their target template's `label` (or
  `title`/ID) as subtitle. Attach shared [`SchematicBundle`](gui.md#schematicbundle)
  instances via `templates` (either on each parent level or flat on the root)
  and pass `label` for a concise breadcrumb name; `gui.build_visualization`
  validates all template references and deduplicates identical rendered SVGs.
- **Header badge**: Shows the graph's timing and domain (`SYNC + KAHN`,
  `ASYNC + KAHN`, or `SYNC + SCOTT`; `Psyre` when
  `target_graph.timing is None`) and its node count. The label reaches
  [`psyre.gui`](gui.md#schematicbundle) as `SchematicBundle.semantics_label`.

#### `render_html`

```python
def render_html(
    target_graph: Graph,
    *,
    title: str = '',
    height_px: int = 560,
    rankdir: RankDir = 'LR',
    splines: SplineMode = 'spline',
    show_constants: bool = True,
    group_by_activity: bool = True,
    show_reset_edges: bool = True,
    collapse_automata: bool = True,
    expanded_automata: Iterable[str] | None = None,
    skip_prefix_roots: Iterable[str] = (),
    skip_exact_prefixes: Iterable[str] = (),
    max_expand_depth: int | None = None,
    include_expand_all: bool = True,
    max_expand_all_nodes: int | None = None,
    max_workers: int | None = None,
    embed_document: bool = False,
    label: str = '',
    drilldown_targets: Mapping[str, str] | None = None,
    templates: Mapping[str, gui.SchematicBundle] | None = None,
    dot_prog: str | None = None,
) -> str
```

Convenience wrapper returning `visualize_graph(...).html` (an embeddable HTML
`<div>` fragment by default, or a standalone flush-margin HTML5 document when
`embed_document=True`).

## See Also

- [`psyre.gui`](gui.md) — SVG glyph post-processing and interactive viewer
- [`psyre.graph`](graph.md) — Stage-1 `Graph` and `Node` IR
- [`psyre.clock`](clock.md) — Synchronous subclock analysis
- [`psyre.analysis`](analysis.md) — Instantaneous causality cycle detection
