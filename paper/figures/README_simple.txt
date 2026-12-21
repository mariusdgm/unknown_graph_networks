Simplified structured-network schematics for the manuscript main text
====================================================================

Generate with the existing phd_rl_algos environment, from the repository root:

    python paper/figures/generate_structured_networks.py --mode simple

On the current Windows workstation:

    & C:/Users/Chainsword/anaconda3/envs/phd_rl_algos/python.exe paper/figures/generate_structured_networks.py --mode simple

The existing script now supports --mode detailed (the original default) and
--mode simple. Only simple mode was used to write into this directory during
this revision. It writes *_simple outputs, preserving all original detailed
PDF/SVG/PNG files, the old edge inventory, provenance, captions and README.
--output-dir is supported in both modes. The dependencies, original notebook
constructors and scientific audit are shared with detailed mode; see README.txt.

New outputs
-----------
structured_hk_networks_simple.{pdf,svg,png}: 3.5 x 3.5 inches.
structured_broadcast_networks_simple.{pdf,svg,png}: 3.5 x 3.8 inches.
suggested_figures_simple.tex: two complete figure environments with concise
captions for manual insertion. These captions identify the figures as
conceptual schematics and explicitly disclose the drawing conventions.
structured_networks_simple_provenance.json: source hashes, audit results,
reference figure hashes and a complete accounting of drawn, bundled,
caption-summarized and intentionally omitted directed edges.

PDF/SVG remain vector artwork and PNG previews are 300 dpi. Native single-column
width is 3.5 inches; fonts are 7--9 pt. Grayscale widths and shading distinguish
the connection patterns without numerical weights or technical legends.
Panel spacing remains compact. The latest polish retains the layouts, node
styles, fonts and broadcast widths, adds dashed weaker broadcast arrows, and
clarifies HK peer patterns with short paired arcs and one dense-peer text cue.

What was simplified
-------------------
HK: the same 15 nodes and fixed fan positions as the detailed figure remain.
Only bridge nodes 0 and 7 are numbered. Every hub--leaf pair and the sole
intercommunity bridge remains visible. Ordinary peers are thin/light. The two
leaf cycles are explicit in ring-bridge; paired-bridge retains all peer pairs
and the additional weaker, dashed return connection (14,8). Short curved links
below the paired leaves make the pairs explicit without adding connectivity.
Dense-weak-bridge
uses lightly shaded dashed regions for the two complete weak peer subgraphs;
no crossing-heavy clique edges are drawn individually. Those regions summarize
all peer pairs, rather than indicating extra ring edges. A minimal text cue
states that peers interact weakly all-to-all within each shaded region.
The bridge is strong
in every family. Lines show reciprocal potential support before HK gating.
No numerical weights, leaf indices or legend are retained.

Broadcast: the original six leaves of group A and seven leaves of group B are
shown as unnumbered circles in containers. Broadcasters 0 and 1 are dark and
numbered. The same diamond arrangement is used in each panel: 0 above, 1 below,
A left, B right. It avoids all edge crossings. Each of four directed arrows
represents one edge from its broadcaster to EACH leaf of the target group,
not an interaction between aggregate dynamical variables. Arrow widths derive
from the actual nominal per-leaf constructor weights, consistently across panels.

The three broadcast families have identical support and differ in weights:
asymmetric shows thicker solid arrows from 0 to BOTH groups and dashed weaker
arrows from 1; dual uses equal widths and all solid arrows; split shows stronger
solid 0 -> A and 1 -> B arrows, with dashed weaker influence on the other group.
The dashed convention compares incoming per-leaf influence at the same receiving
group. Arrowheads and all previous relative broadcast widths are retained.
Only these defining broadcast differences are drawn. The caption explicitly
preserves the common reciprocal ring through ALL leaves (including both links
across the group boundary) as a shared property. Common leaf-to-broadcaster
feedback and mutual broadcaster coupling are intentionally omitted and explicitly
disclosed. Their omission does not claim that broadcasters are autonomous or
that the full graph is feedforward. Refer to the detailed figure/appendix for
these common connections and exact weights, normalization and jitter.

Scientific verification and edge accounting
-------------------------------------------
The generator compiles only the selected construction definitions and constants
from the actual final 2026-09-30 and 2026-10-04 experiment notebooks. All six
families at all five environment seeds are compared between notebooks, and all
45 saved structured environments are compared exactly when artifacts exist.
Dynamics probes verify A[receiver,source] means source -> receiver. The installed
NetworkGraph source matches the hash recorded by the final experiment.

Additional simple-mode checks verify HK cycles, the dense cliques, the paired
extra weak connection, all broadcast directions, per-group weight uniformity,
and the dominance/equality relationships used for arrow widths. All 397 edges
across the six nominal graphs match the existing detailed CSV inventory. Edge
accounting distinguishes categories rather than claiming that omitted edges
are drawn:

    family                 explicit    bundled    caption-only    omitted/disclosed
    ring_bridge                 54          0               0                    0
    paired_bridge               42          0               0                    0
    dense_weak_bridge           28         72               0                    0
    each broadcast family        0         26              26                   15

Counts refer to directed matrix support: an undirected HK line represents two
directions. The broadcast 26 bundled edges are represented by four arrows; the
26 caption-only edges are the reciprocal leaf ring; 15 omitted edges comprise
13 feedback edges and two broadcaster-coupling directions. No new graph edges
are introduced by the grouping or by the change of layout.

Reproducibility and visual review
--------------------------------
Layouts are analytic and fixed, with no layout randomness. Simple mode uses the
same independent nominal-weight constructor namespace as detailed mode and
never edits experiment code, results, original figures or the manuscript.
PDF/SVG dates are disabled and SVG IDs are deterministic. Versions and source
hashes are recorded; byte-identical regeneration was checked in this environment.

Both exported PDFs were rasterized and visually inspected at approximately
single-column size, alongside their larger PNG previews and the existing
detailed diagrams. Arrow directions, thickness comparisons, ring closures,
paired return link, dense shading, and text readability were checked.
Hashes of all ten pre-existing detailed output/documentation files were checked
to confirm they were unchanged. Detailed-mode drawing compatibility was checked
in a temporary output directory without rewriting the existing figures.
