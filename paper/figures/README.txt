Structured network figures for the IEEE TCSS manuscript
=======================================================

Generate from the repository root in the existing phd_rl_algos environment:

    python paper/figures/generate_structured_networks.py

On the current Windows workstation:

    & C:/Users/Chainsword/anaconda3/envs/phd_rl_algos/python.exe paper/figures/generate_structured_networks.py

The script also works from another working directory and accepts --output-dir.
Dependencies: Python 3.10+, NumPy, Matplotlib, NetworkX and rl_envs_forge (the
experiment environment, used only to verify the installed dynamics). No training,
simulation, notebook execution cells, downloads or external services are used.

Outputs
-------
structured_hk_networks.{pdf,svg,png}: 3.5 x 4.65 inches, three HK panels.
structured_broadcast_networks.{pdf,svg,png}: 3.5 x 5.55 inches, three broadcast panels.
PDF and SVG are vector outputs; PNG previews are 300 dpi. PDF fonts are embedded
TrueType; SVG text remains editable and uses STIXGeneral/DejaVu Serif fallbacks.
The artwork uses black, white and grays, with 7--9 pt text at its native width.
suggested_figures.tex contains two complete figure environments for manual use.
It is a new standalone snippet, not a change to any manuscript file.

Scientific source and reproducibility
------------------------------------
The source is the actual build_hk_graph and build_broadcaster_graph definitions
in the final 2026-09-30 single-shot and 2026-10-04 abundant (25x20, fit20k)
notebooks, with their actual helper functions and constants. The final held-out
validation module points to these same notebooks. The generator selects AST
definitions by name and compiles only those definitions/configuration constants;
it never runs notebook side effects. Graphs are not reconstructed from prose or
an older illustration. structured_benchmarks_redesign.py was not present in this
checkout; it was not needed as a source.

Before drawing, the generator compares both notebook constructors bit for bit
for all six families and environment seeds 0--4 (30 graph/seed pairs). If the
final single-shot RUN_MANIFEST.json is available, all 45 saved structured
environment matrices (raw and normalized) must also match exactly. If that
manifest is absent in a portable checkout, the provenance explicitly records
that the saved-artifact comparison was unavailable; notebook checks still run.
If the manifest exists but any referenced artifact is missing or differs, export
stops. No ignored result files are changed.

The installed HK, FJ and nonlinear-influence update functions are each tested
with the one-edge matrix A[2,0]=1. Their receiving node is 2, confirming that
A[receiver,source] denotes source -> receiver. The environment's supplied-matrix
handling is also checked. The provenance includes the inspected dynamics source
and hashes of the installed environment files, both notebooks, and generator.
When the final manifest is present, its recorded NetworkGraph source hash must
also match the installed implementation.

Coordinates are fixed analytically, identical within each trio; there is no
layout RNG. Original seed formulas and independent per-directed-edge +/-5%
jitter are exercised by the audit. Drawings use a separate builder namespace
with jitter disabled to show nominal raw weights. The exact experiments retain
jitter followed by receiver-row normalization; reciprocal support does not imply
equal normalized weights. The drawing namespace cannot change experiment code.
PDF/SVG dates are disabled and SVG IDs are deterministic. Exact byte equality
of outputs requires the same Python/library/font environment, recorded in JSON.

Schematic conventions (also stated in the suggested captions)
-----------------------------------------------------------
HK: all 15 nodes are shown, with bridge hubs 0 and 7 filled dark. All three
families have 13 strong hub--leaf pairs and the sole intercommunity pair 0--7,
with nominal raw weight 3 in each direction. Thin lines show weaker peers.
Ring-bridge has separate reciprocal leaf cycles on 1--6 and 8--14, weight 0.40.
Paired-bridge has pairs (1,2), (3,4), (5,6), (8,9), (10,11), (12,13), weight
0.55, plus the easily missed reciprocal pair (14,8), weight 0.275. The paired
family therefore has one unpaired leaf on the larger side that connects back
to the first leaf, rather than forming an additional disjoint pair.
Dense-weak-bridge uses complete leaf subgraphs: all 15 pairs among leaves 1--6
and all 21 pairs among leaves 8--14, weight 0.08. Dotted boxes replace their
crossing-heavy edges; they do not represent extra vertices or ring edges.
Every leaf and every hub--leaf/bridge pair remains visible. The intercommunity
bridge itself is strong in all three families. Lines indicate reciprocal
potential support, not symmetric numerical A entries or guaranteed active HK
interactions. Actual confidence gating uses epsilon=0.25. HK includes self with
implicit weight 1 in the update; those algorithmic self terms are not adjacency
self-loops and are not drawn.

Broadcast: these families have identical support and differ in broadcast weight
allocation. Filled nodes 0 and 1 influence every leaf. A denotes leaves 2--7
(six nodes), B leaves 8--14 (seven nodes). Each arrow ending at a group represents
one edge to EACH member; each feedback arrow represents one edge from EACH
member. These are connection bundles, not quotient dynamics or aggregate nodes.
Each leaf receives total nominal broadcaster weight h=0.85, split 75:25 in the
asymmetric family, 50:50 in the dual family, and 85:15 toward its own group's
broadcaster in the split family. Dashed feedback is A -> 0 at 0.80/6 per leaf
and B -> 1 at 0.80/7 per leaf, in all three families. Broadcasters couple in
both directions at 0.20. The common reciprocal leaf cycle is explicitly drawn
once as 2--3--...--14--2, including both links across the A/B boundary, at
0.075 in each direction. Crossing arrows use a white gap to avoid a junction.
Widths distinguish weight levels; numeric labels determine exact raw weights.
Non-social model terms (FJ prejudice, nonlinear response) are outside this
topology schematic.

All 54, 42 and 100 directed HK edges, respectively, and all 67 directed edges
per broadcast family are represented explicitly or by documented bundles.
structured_network_edges.csv lists EVERY nominal directed edge, its source,
receiver, raw weight and normalized weight. structured_networks_provenance.json
records checks and per-family coverage. Drawing coverage and bundle-uniformity
checks fail rather than silently dropping edges when the source changes.

Verification performed for the delivered figures
------------------------------------------------
Both final constructor sets and all 45 saved structured environments matched.
All three directed dynamics probes and all edge coverage/bundle checks passed.
PDF pages were rendered for visual inspection; diagrams were also inspected at
approximately single-column display scale. Grayscale, node/arrow labels, ring
closures, the extra HK (14,8) pair, feedback directions and dense-set annotations
were checked. Regeneration was checked for deterministic output bytes in the
recorded environment. Only paper/figures/ was added; no experiment, result or
manuscript was edited, and no Git commit was made.
