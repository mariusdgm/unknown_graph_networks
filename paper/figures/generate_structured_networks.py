"""Draw two 3.5-inch structured-benchmark schematics from final experiment code.

Run with the existing phd_rl_algos Python environment, from any working directory.
Only selected AST definitions are compiled; notebook execution cells never run.
See README.txt for the schematic conventions and suggested_figures.tex for LaTeX.
Use --mode simple for the main-text versions; see README_simple.txt.
"""
from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import inspect
import json
from pathlib import Path
import platform

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch
import networkx as nx
import numpy as np


ROOT = Path(__file__).resolve().parents[2]
EXPERIMENTS = ROOT / "opinion_dynamics/experiments"
NOTEBOOKS = [EXPERIMENTS / name for name in (
    "experiment_2026_09_30_final_unregularized_single_shot.ipynb",
    "experiment_2026_10_04_final_abundant_25x20_fit20k.ipynb",
)]
SS_RUN = EXPERIMENTS / "results/experiment_2026_09_30_final_unregularized_single_shot"
CONSTANTS = {
    "N", "HK_FAMILIES", "BROADCAST_FAMILIES", "EDGE_WEIGHT_JITTER_FRAC",
    "STRUCTURED_ENVIRONMENT_SEEDS", "HK_LOW_CLUSTER", "HK_HIGH_CLUSTER",
    "HK_LOW_HUB", "HK_HIGH_HUB", "BROADCAST_HUBS", "BROADCAST_LEAVES",
    "BROADCAST_GROUP_A", "BROADCAST_GROUP_B",
}
FUNCTIONS = {"_add_undirected", "_normalize_rows", "_jitter_positive_edges",
             "build_hk_graph", "build_broadcaster_graph"}
WIDTH = 3.5


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_builders(path):
    """Use actual constructors, not a second hand-written network definition."""
    ns = {"np": np}
    selected, locations = [], {}
    notebook = json.loads(path.read_text(encoding="utf-8"))
    for cell_index, cell in enumerate(notebook["cells"]):
        if cell["cell_type"] != "code":
            continue
        source = "".join(cell["source"])
        for node in ast.parse(source).body:
            name = None
            if isinstance(node, ast.FunctionDef) and node.name in FUNCTIONS:
                name = node.name
            elif (isinstance(node, ast.Assign) and len(node.targets) == 1
                  and isinstance(node.targets[0], ast.Name)
                  and node.targets[0].id in CONSTANTS):
                name = node.targets[0].id
            if name is not None:
                if name in locations:
                    raise ValueError(f"Duplicate definition: {name} in {path}")
                locations[name] = {"cell_zero_based": cell_index, "line": node.lineno}
                selected.append(node)
    if set(locations) != CONSTANTS | FUNCTIONS:
        raise ValueError(f"Missing definitions in {path}: {(CONSTANTS | FUNCTIONS) - locations.keys()}")
    tree = ast.Module(body=selected, type_ignores=[])
    exec(compile(tree, str(path), "exec"), ns)
    return ns, locations


def directed_graph(raw):
    # NetworkX's default matrix interpretation is the reverse of this model.
    graph = nx.DiGraph()
    graph.add_nodes_from(range(len(raw)))
    for receiver, source in zip(*np.nonzero(raw)):
        graph.add_edge(int(source), int(receiver), weight=float(raw[receiver, source]))
    return graph


def verify_direction():
    """Probe the installed, final-experiment dynamics with one directed edge."""
    from rl_envs_forge.envs.network_graph import dynamics
    from rl_envs_forge.envs.network_graph.network_graph import NetworkGraph
    A = np.zeros((3, 3))
    A[2, 0] = 1.0
    x = np.array([0.6, 0.0, 0.0])
    fj = dynamics.friedkin_johnsen_step(x, adjacency_matrix=A,
                                       fj_lambda=1.0, prejudice=np.zeros(3))
    np.testing.assert_array_equal(fj, [0.0, 0.0, 0.6])
    hk = dynamics.hegselmann_krause_step(x, adjacency_matrix=A, hk_epsilon=1.0)
    nli = dynamics.nonlinear_influence_step(x, adjacency_matrix=A, t_s=0.1,
                                           nonlinear_beta=4.0)
    for out in (hk, nli):
        np.testing.assert_array_equal(out[:2], x[:2])
        assert out[2] > 0
    # The environment must preserve a supplied nonbinary weighted matrix.
    # Inspect/compile this method alone to avoid constructing any environment.
    method = NetworkGraph._apply_weights_to_binary_connectivity
    dummy = type("Unweighted", (), {"use_weighted_edges": False})()
    np.testing.assert_array_equal(method(dummy, A), A)
    return {
        "convention": "A[receiver, source]; arrow source -> receiver",
        "probe": "A[2,0]=1 changes node 2 via node 0 in HK, FJ and nonlinear influence",
        "dynamics_sha256": sha256(inspect.getsourcefile(dynamics)),
        "network_graph_sha256": sha256(inspect.getsourcefile(NetworkGraph)),
        "dynamics_functions": {
            f.__name__: inspect.getsource(f) for f in (
                dynamics.hegselmann_krause_step, dynamics.friedkin_johnsen_step,
                dynamics.nonlinear_influence_step)
        },
    }


def audit_sources(ss, ab):
    for name in CONSTANTS:
        assert ss[name] == ab[name], f"Final notebook mismatch: {name}"
    assert ss["N"] == 15
    assert ss["HK_LOW_HUB"] == 0 and ss["HK_HIGH_HUB"] == 7
    assert ss["BROADCAST_HUBS"] == (0, 1)
    assert ss["HK_LOW_CLUSTER"] == tuple(range(7))
    assert ss["HK_HIGH_CLUSTER"] == tuple(range(7, 15))
    assert ss["BROADCAST_GROUP_A"] == tuple(range(2, 8))
    assert ss["BROADCAST_GROUP_B"] == tuple(range(8, 15))
    checks = []
    for kind, function, families in (
        ("hk", "build_hk_graph", ss["HK_FAMILIES"]),
        ("broadcast", "build_broadcaster_graph", ss["BROADCAST_FAMILIES"]),
    ):
        for family in families:
            for seed in ss["STRUCTURED_ENVIRONMENT_SEEDS"]:
                raw, A = ss[function](family, seed)
                raw_ab, A_ab = ab[function](family, seed)
                np.testing.assert_array_equal(raw, raw_ab)
                np.testing.assert_array_equal(A, A_ab)
                np.testing.assert_allclose(A.sum(axis=1), 1.0, atol=1e-14)
                assert not np.diag(A).any()
                checks.append({"family": family, "seed": seed,
                               "directed_edges": directed_graph(raw).number_of_edges()})
    # Saved artifacts are optional for a portable checkout; when present every
    # structured environment is checked, never just one representative graph.
    saved = []
    manifest_path = SS_RUN / "RUN_MANIFEST.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        for e in manifest["environments"]:
            if not e["environment_id"].startswith("structured__"):
                continue
            # Use cache basename to remain portable across machines.
            cache = EXPERIMENTS / "results/_trial_cache" / manifest["study_name"] / Path(e["cache_dir"].replace("\\", "/")).name
            function = "build_hk_graph" if e["dynamics"] == "hegselmannkrause" else "build_broadcaster_graph"
            raw, A = ss[function](e["family"], e["environment_seed"])
            with np.load(cache / "environment_definition.npz", allow_pickle=False) as data:
                np.testing.assert_array_equal(raw, data["raw"])
                np.testing.assert_array_equal(A, data["A"])
            saved.append(e["environment_id"])
    return {"cross_notebook_seed_checks": checks, "saved_single_shot_matches": saved,
            "saved_artifacts_available": manifest_path.exists()}


def nominal_graphs(ns):
    # Functions retain their globals, so compile a second, independent namespace.
    nominal, _ = load_builders(NOTEBOOKS[0])
    nominal["EDGE_WEIGHT_JITTER_FRAC"] = 0.0
    result = {}
    for function, families in (("build_hk_graph", ns["HK_FAMILIES"]),
                               ("build_broadcaster_graph", ns["BROADCAST_FAMILIES"])):
        for family in families:
            raw, A = nominal[function](family, 0)
            result[family] = (raw, A, directed_graph(raw))
    # These are drawing/caption contracts, not substitute network constructors.
    # Stop on scientific changes rather than retaining stale annotations.
    for family, peer_weight in zip(
            ["ring_bridge", "paired_bridge", "dense_weak_bridge"], [0.4, 0.55, 0.08]):
        params = ns["HK_FAMILIES"][family]
        assert params["peer_weight"] == peer_weight
        assert params["hub_leaf_weight"] == params["bridge_weight"] == 3.0
    for params in ns["BROADCAST_FAMILIES"].values():
        assert params["hub_influence_total"] == 0.85
    return result


def setup_style():
    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["STIXGeneral", "DejaVu Serif"],
        "mathtext.fontset": "stix", "font.size": 8, "axes.titlesize": 8.5,
        "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
        "svg.hashsalt": "tcss-structured-networks-v1", "savefig.facecolor": "white",
        "text.color": "black", "path.simplify": False,
    })


def node(ax, x, y, label, highlighted=False, radius=0.085):
    ax.add_patch(Circle((x, y), radius, facecolor="0.18" if highlighted else "white",
                        edgecolor="black", linewidth=0.75, zorder=8))
    ax.text(x, y, str(label), ha="center", va="center", fontsize=7,
            color="white" if highlighted else "black", zorder=9)


def arrow(ax, start, end, *, weight=1.0, style="-", rad=0.0, color="0.12", zorder=3):
    patch = FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=7,
                            shrinkA=0, shrinkB=0, linewidth=weight, linestyle=style,
                            color=color, connectionstyle=f"arc3,rad={rad}", zorder=zorder)
    ax.add_patch(patch)
    return patch


def label(ax, x, y, text, **kwargs):
    return ax.text(x, y, text, ha="center", va="center", fontsize=7.5,
                   bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.4},
                   zorder=7, **kwargs)


def hk_positions():
    positions = {0: (0.78, 0.735), 7: (2.46, 0.735)}
    # A fan keeps the bridge separate from every leaf and every peer edge.
    # The cycle's closing edge runs below the leaf row rather than through it.
    for leaves, left, right in ((range(1, 7), 0.13, 1.43),
                                (range(8, 15), 1.80, 3.12)):
        for leaf, x in zip(leaves, np.linspace(left, right, len(leaves))):
            positions[leaf] = (x, 0.315)
    return positions


def draw_hk(graphs):
    fig, axes = plt.subplots(3, 1, figsize=(WIDTH, 4.65))
    fig.subplots_adjust(left=0.025, right=0.975, top=0.94, bottom=0.18, hspace=0.23)
    fig.text(0.5, 0.98, "HK networks (schematics)", ha="center", va="top", fontsize=9)
    positions = hk_positions()
    coverage = {}
    families = ["ring_bridge", "paired_bridge", "dense_weak_bridge"]
    names = ["Ring-bridge", "Paired-bridge", "Dense-weak-bridge"]
    for panel, ax, family, name in zip("abc", axes, families, names):
        raw, _, graph = graphs[family]
        support = nx.Graph(graph)
        ax.set(xlim=(0, 3.25), ylim=(-0.02, 1.05), aspect="equal")
        ax.axis("off")
        ax.text(0.02, 1.04, f"({panel}) {name}", fontsize=8.5, va="top")
        explicit, bundled = set(), set()
        for u, v in support.edges:
            w = max(raw[u, v], raw[v, u])
            peer = u not in (0, 7) and v not in (0, 7)
            if family == "dense_weak_bridge" and peer:
                bundled.update(((u, v), (v, u)))
                continue
            x1, y1 = positions[u]
            x2, y2 = positions[v]
            closing = peer and ((u, v) in ((1, 6), (8, 14)))
            xs, ys = ([x1, x1, x2, x2], [y1, 0.1425, 0.1425, y2]) if closing else ([x1, x2], [y1, y2])
            ax.plot(xs, ys, color="0.15" if not peer else "0.48",
                    lw=1.45 if not peer else (0.7 if w >= 0.4 else 0.55),
                    ls="--" if peer and w < 0.4 else "-", zorder=2)
            explicit.update(((u, v), (v, u)))
        if family == "dense_weak_bridge":
            for hub, count in ((0, 15), (7, 21)):
                cx, _ = positions[hub]
                ax.add_patch(FancyBboxPatch((cx - 0.74, 0.2025), 1.48, 0.225,
                             boxstyle="round,pad=0.005,rounding_size=0.04", facecolor="none",
                             edgecolor="0.45", lw=0.7, ls=(0, (2, 2)), zorder=1))
                label(ax, cx, 0.035, f"{count} leaf pairs, w = 0.08")
        elif family == "paired_bridge":
            label(ax, 0.78, 0.035, "Peer w = 0.55")
            label(ax, 2.46, 0.035, "w = 0.55; 14–8: 0.275")
        else:
            label(ax, 0.78, 0.035, "Peer w = 0.40")
            label(ax, 2.46, 0.035, "Peer w = 0.40")
        for n, (x, y) in positions.items():
            node(ax, x, y, n, n in (0, 7), radius=0.09 if n in (0, 7) else 0.072)
        label(ax, 1.625, 0.845, "w = 3")
        assert explicit.isdisjoint(bundled)
        assert explicit | bundled == set(graph.edges), family
        coverage[family] = {"explicit_directed_edges": len(explicit),
                            "bundled_directed_edges": len(bundled)}
    handles = [Line2D([], [], color="0.15", lw=1.45, label="Hub–leaf / bridge: w = 3"),
               Line2D([], [], color="0.48", lw=0.7, label="Weaker leaf–leaf links")]
    handles.append(Line2D([], [], color="0.45", lw=0.7, ls=":",
                          label="Dotted box: complete leaf subgraph"))
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.040),
               frameon=False, fontsize=7.5, handlelength=2.3)
    fig.text(0.5, 0.013, "Lines denote reciprocal support; nominal raw weights shown.",
             ha="center", fontsize=7)
    return fig, coverage


def broadcast_classes(graph):
    classes = {name: set() for name in ("broadcast", "feedback", "hub_coupling", "leaf_ring")}
    for u, v in graph.edges:
        name = ("hub_coupling" if u < 2 and v < 2 else
                "broadcast" if u < 2 else "feedback" if v < 2 else "leaf_ring")
        classes[name].add((u, v))
    assert [len(classes[k]) for k in classes] == [26, 13, 2, 26]
    assert set().union(*classes.values()) == set(graph.edges)
    expected_ring = {(u, v) for u, v in zip(range(2, 15), list(range(3, 15)) + [2])}
    expected_ring |= {(v, u) for u, v in list(expected_ring)}
    assert classes["leaf_ring"] == expected_ring
    assert classes["broadcast"] == {(hub, leaf) for hub in (0, 1) for leaf in range(2, 15)}
    assert classes["feedback"] == {(leaf, 0 if leaf < 8 else 1) for leaf in range(2, 15)}
    assert classes["hub_coupling"] == {(0, 1), (1, 0)}
    # Verify each bundle's per-member weight before using a single arrow for it.
    for leaves, hub in ((range(2, 8), 0), (range(8, 15), 1)):
        for source in (0, 1):
            weights = [graph[source][leaf]["weight"] for leaf in leaves]
            np.testing.assert_array_equal(weights, np.repeat(weights[0], len(weights)))
        for leaf in leaves:
            np.testing.assert_allclose(graph[leaf][hub]["weight"], 0.8 / len(leaves))
    for u, v in expected_ring:
        np.testing.assert_allclose(graph[u][v]["weight"], 0.075)
    for u, v in classes["hub_coupling"]:
        np.testing.assert_allclose(graph[u][v]["weight"], 0.2)
    return classes


def draw_broadcast(graphs):
    fig, axes = plt.subplots(3, 1, figsize=(WIDTH, 5.55))
    fig.subplots_adjust(left=0.035, right=0.965, top=0.94, bottom=0.21, hspace=0.25)
    fig.text(0.5, 0.98, "FJ / nonlinear influence (schematics)", ha="center", va="top", fontsize=9)
    coverage = {}
    for panel, ax, family, name in zip("abc", axes,
            ["asymmetric_broadcast", "dual_broadcast", "split_broadcast"],
            ["Asymmetric broadcast", "Dual broadcast", "Split broadcast"]):
        raw, _, graph = graphs[family]
        classes = broadcast_classes(graph)
        ax.set(xlim=(0, 3.25), ylim=(-0.12, 1.37), aspect="equal")
        ax.axis("off")
        ax.text(0.0, 1.36, f"({panel}) {name}", fontsize=8.5, va="top")
        # A and B are bundles of original leaves, never supernodes in a model.
        for cx, text in ((0.67, "A: leaves 2–7"), (2.58, "B: leaves 8–14")):
            box = FancyBboxPatch((cx - 0.57, -0.02), 1.14, 0.32,
                                 boxstyle="round,pad=0.025,rounding_size=0.035",
                                 facecolor="0.96", edgecolor="0.35", lw=0.7, zorder=5)
            ax.add_patch(box)
            ax.text(cx, 0.14, text, ha="center", va="center", fontsize=7.7, zorder=6)
        # Mutual broadcaster coupling: two offset directed arrows.
        arrow(ax, (0.80, 1.04), (2.45, 1.04), weight=0.75)
        arrow(ax, (2.45, 0.96), (0.80, 0.96), weight=0.75)
        label(ax, 1.625, 1.15, "0.20 each way")
        for hub, cx in ((0, 0.67), (1, 2.58)):
            node(ax, cx, 1.0, hub, True, radius=0.105)
        # Per-leaf weights come from the actual constructor with jitter disabled.
        # Thickness encodes nominal raw weight consistently across all panels.
        a0, a1, b0, b1 = raw[2, 0], raw[2, 1], raw[8, 0], raw[8, 1]
        width = lambda w: 0.45 + 1.65 * w / 0.85
        arrow(ax, (0.67, 0.89), (0.67, 0.33), weight=width(a0))
        arrow(ax, (2.58, 0.89), (2.58, 0.33), weight=width(b1))
        # A single clean crossing, with a white underlay on the second arrow.
        arrow(ax, (0.78, 0.90), (2.35, 0.33), weight=width(b0))
        arrow(ax, (2.47, 0.90), (0.90, 0.33), weight=4.2, color="white", zorder=3.1)
        arrow(ax, (2.47, 0.90), (0.90, 0.33), weight=width(a1), zorder=3.2)
        # Label fractions of h, without rounding away scientifically relevant splits.
        for x, y, value in ((0.43, 0.62, a0), (2.82, 0.62, b1),
                             (1.13, 0.84, b0), (2.12, 0.84, a1)):
            label(ax, x, y, f"{value / 0.85:.2f}h")
        # Each member of A feeds node 0; each member of B feeds node 1.
        arrow(ax, (0.28, 0.32), (0.55, 0.97), weight=0.65, style="--", rad=-0.65)
        arrow(ax, (2.97, 0.32), (2.70, 0.97), weight=0.65, style="--", rad=0.65)
        label(ax, 0.15, 0.92, "0.80/6", rotation=70)
        label(ax, 3.10, 0.92, "0.80/7", rotation=-70)
        coverage[family] = {k: len(v) for k, v in classes.items()}
    # One shared exact ring key: every leaf, both cross-group links, no omissions.
    ring_ax = fig.add_axes([0.055, 0.085, 0.89, 0.075])
    ring_ax.set(xlim=(-0.35, 12.35), ylim=(-0.65, 0.65))
    ring_ax.axis("off")
    for i in range(12):
        ring_ax.plot([i, i + 1], [0, 0], color="0.4", lw=0.65, zorder=1)
    ring_ax.plot([0, 0, 12, 12], [0, -0.52, -0.52, 0], color="0.4", lw=0.65)
    for i in range(13):
        ring_ax.text(i, 0, str(i + 2), ha="center", va="center", fontsize=7,
                     bbox={"boxstyle": "circle,pad=0.15", "fc": "white", "ec": "0.35", "lw": 0.6})
    fig.text(0.5, 0.175, "Common reciprocal leaf ring: w = 0.075 each way", ha="center", fontsize=7.5)
    fig.text(0.5, 0.057, "h = 0.85. Arrows to/from A or B apply to every leaf.", ha="center", fontsize=7.3)
    fig.text(0.5, 0.030, "Dashed arrows: feedback. Line width: nominal raw weight.", ha="center", fontsize=7.1)
    fig.text(0.5, 0.007, "All weights precede ±5% edge jitter and row normalization.", ha="center", fontsize=7)
    return fig, coverage


def simple_coverage(graph, *, explicit=(), bundled=(), summarized=(), omitted=()):
    """Account separately for drawn, grouped, caption-only and omitted edges."""
    groups = {"explicit": set(explicit), "bundled": set(bundled),
              "caption_summarized": set(summarized), "omitted_disclosed": set(omitted)}
    accounted = set()
    for edges in groups.values():
        assert accounted.isdisjoint(edges)
        accounted.update(edges)
    assert accounted == set(graph.edges), "A simple schematic has unaccounted or invented edges"
    return {name: {"count": len(edges), "source_receiver_pairs": sorted(edges)}
            for name, edges in groups.items()}


def draw_hk_simple(graphs):
    """Keep the verified fan layout, peer patterns and hubs; remove annotations."""
    fig, axes = plt.subplots(3, 1, figsize=(WIDTH, 3.5))
    fig.subplots_adjust(left=0.035, right=0.965, top=0.985, bottom=0.015, hspace=0.13)
    positions = hk_positions()
    coverage = {}
    for panel, ax, family, name in zip("abc", axes,
            ["ring_bridge", "paired_bridge", "dense_weak_bridge"],
            ["Ring-bridge", "Paired-bridge", "Dense-weak-bridge"]):
        raw, _, graph = graphs[family]
        ax.set(xlim=(0, 3.25), ylim=(0.025, 1.05), aspect="equal")
        ax.axis("off")
        ax.text(0.01, 1.04, f"({panel}) {name}", fontsize=9, va="top")
        explicit, bundled = set(), set()
        # All original leaves are retained, but their indices are unnecessary.
        for u, v in nx.Graph(graph).edges:
            peer = u not in (0, 7) and v not in (0, 7)
            if peer and family == "dense_weak_bridge":
                bundled.update(((u, v), (v, u)))
                continue
            x1, y1 = positions[u]
            x2, y2 = positions[v]
            closing = peer and (u, v) in ((1, 6), (8, 14))
            xs, ys = ([x1, x1, x2, x2], [y1, 0.145, 0.145, y2]) if closing else ([x1, x2], [y1, y2])
            weaker_pair = peer and family == "paired_bridge" and raw[u, v] < 0.55
            if peer and family == "paired_bridge" and not weaker_pair:
                # Short under-arcs make individual pairs visible without adding
                # boundaries, nodes or links. Node patches cover the endpoints.
                ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-",
                    connectionstyle="arc3,rad=0.9", shrinkA=0, shrinkB=0,
                    color="0.35", linewidth=0.95, zorder=2))
            else:
                ax.plot(xs, ys, color="0.58" if peer else "0.22",
                        lw=0.65 if peer else (1.7 if (u, v) == (0, 7) else 1.1),
                        ls=(0, (3, 2)) if weaker_pair else "-", zorder=2)
            explicit.update(((u, v), (v, u)))
        if family == "dense_weak_bridge":
            for hub in (0, 7):
                cx, _ = positions[hub]
                ax.add_patch(FancyBboxPatch((cx - 0.74, 0.205), 1.48, 0.22,
                    boxstyle="round,pad=0.005,rounding_size=0.045", facecolor="0.93",
                    edgecolor="0.60", lw=0.65, ls=(0, (3, 2)), zorder=1))
            ax.text(1.625, 0.10, "Weak all-to-all peers within each region",
                    ha="center", va="center", fontsize=7.5, color="0.25")
        for n, (x, y) in positions.items():
            node(ax, x, y, n if n in (0, 7) else "", n in (0, 7),
                 radius=0.085 if n in (0, 7) else 0.055)
        # Verify the defining peer structures independently of drawing coverage.
        for leaves in (range(1, 7), range(8, 15)):
            peers = nx.Graph(graph.subgraph(leaves))
            if family == "ring_bridge":
                assert nx.is_connected(peers) and all(d == 2 for _, d in peers.degree())
            elif family == "dense_weak_bridge":
                assert peers.number_of_edges() == len(leaves) * (len(leaves) - 1) // 2
            else:
                assert peers.number_of_edges() == (3 if len(leaves) == 6 else 4)
        if family == "paired_bridge":
            assert graph.has_edge(14, 8) and graph.has_edge(8, 14)
            assert raw[14, 8] < raw[8, 9]
        coverage[family] = simple_coverage(graph, explicit=explicit, bundled=bundled)
        coverage[family]["convention"] = (
            "All original nodes retained; only hubs numbered. Lines show reciprocal support. "
            "Paired peer links use short under-arcs; the weaker extra pair remains dashed. "
            "Dense weak peer cliques use shaded dashed regions with an all-to-all text cue."
        )
    return fig, coverage


def draw_broadcast_simple(graphs):
    """A planar diamond exposes the four broadcast strengths without crossings."""
    fig, axes = plt.subplots(3, 1, figsize=(WIDTH, 3.8))
    fig.subplots_adjust(left=0.035, right=0.965, top=0.985, bottom=0.015, hspace=0.13)
    coverage = {}
    for panel, ax, family, name in zip("abc", axes,
            ["asymmetric_broadcast", "dual_broadcast", "split_broadcast"],
            ["Asymmetric broadcast", "Dual broadcast", "Split broadcast"]):
        raw, _, graph = graphs[family]
        classes = broadcast_classes(graph)
        ax.set(xlim=(0, 3.25), ylim=(-0.025, 1.25), aspect="equal")
        ax.axis("off")
        ax.text(0.01, 1.24, f"({panel}) {name}", fontsize=9, va="top")
        # Six and seven unnumbered leaves, at the same positions in each panel.
        for cx, leaves, name_group in ((0.55, range(2, 8), "Group A"),
                                       (2.70, range(8, 15), "Group B")):
            ax.add_patch(FancyBboxPatch((cx - 0.43, 0.385), 0.86, 0.33,
                boxstyle="round,pad=0.025,rounding_size=0.04", facecolor="0.97",
                edgecolor="0.65", linewidth=0.65, zorder=4))
            top = len(leaves) - 3
            for count, y in ((top, 0.615), (3, 0.48)):
                for x in np.linspace(cx - 0.255, cx + 0.255, count):
                    node(ax, x, y, "", radius=0.040)
            ax.text(cx, 0.285, name_group, ha="center", va="center", fontsize=8)
        # Bundled arrows point to each group, never from one group to another.
        # Node 0 is above and node 1 below: K_2,2 is planar in this arrangement.
        bundles = []
        for hub, leaves, start, end in (
            (0, range(2, 8), (1.535, 0.93), (1.015, 0.67)),
            (0, range(8, 15), (1.715, 0.93), (2.235, 0.67)),
            (1, range(2, 8), (1.535, 0.17), (1.015, 0.43)),
            (1, range(8, 15), (1.715, 0.17), (2.235, 0.43)),
        ):
            weights = [graph[hub][leaf]["weight"] for leaf in leaves]
            np.testing.assert_array_equal(weights, np.repeat(weights[0], len(weights)))
            line_width = 0.3 + 3.0 * weights[0] / 0.85
            # Compare broadcasters at the same receiver group: equal dual
            # influence stays solid; only the weaker incoming bundle is dashed.
            weaker = weights[0] < max(raw[leaves[0], :2])
            arrow(ax, start, end, weight=line_width,
                  style=(0, (3, 2.5)) if weaker else "-")
            bundles.append({"source": hub, "receivers": list(leaves),
                            "nominal_per_leaf_weight": weights[0], "line_width_pt": line_width,
                            "line_style": "dashed" if weaker else "solid"})
        for hub, y in ((0, 0.98), (1, 0.12)):
            node(ax, 1.625, y, hub, True, radius=0.095)
        # Family comparisons are checked on actual constructor output.
        if family == "asymmetric_broadcast":
            assert raw[2, 0] == raw[8, 0] > raw[2, 1] == raw[8, 1]
        elif family == "dual_broadcast":
            assert raw[2, 0] == raw[2, 1] == raw[8, 0] == raw[8, 1]
        else:
            assert raw[2, 0] == raw[8, 1] > raw[2, 1] == raw[8, 0]
        assert sum(b["line_style"] == "dashed" for b in bundles) == (
            0 if family == "dual_broadcast" else 2)
        coverage[family] = simple_coverage(graph, bundled=classes["broadcast"],
            summarized=classes["leaf_ring"],
            omitted=classes["feedback"] | classes["hub_coupling"])
        coverage[family]["drawn_bundles"] = bundles
        coverage[family]["convention"] = (
            "Four bundled arrows represent broadcaster-to-every-leaf influence; "
            "width reflects per-leaf nominal strength. Weaker incoming influence "
            "at each group is dashed; stronger or equal influence is solid. "
            "All original leaves retained. "
            "Common reciprocal leaf ring is described in the caption. "
            "Common leaf-to-broadcaster feedback and mutual broadcaster coupling "
            "are omitted and disclosed in the caption."
        )
    return fig, coverage


def export(fig, output, stem):
    # Fixed page size, no tight bounding box: \columnwidth preserves font sizes.
    fig.savefig(output / f"{stem}.pdf", metadata={"Creator": "generate_structured_networks.py",
                "CreationDate": None, "ModDate": None})
    fig.savefig(output / f"{stem}.svg", metadata={"Date": None, "Creator": "generate_structured_networks.py"})
    fig.savefig(output / f"{stem}.png", dpi=300)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--mode", choices=("detailed", "simple"), default="detailed",
                        help="simple writes separate *_simple outputs and preserves detailed artifacts")
    args = parser.parse_args()
    ss, ss_locations = load_builders(NOTEBOOKS[0])
    ab, ab_locations = load_builders(NOTEBOOKS[1])
    audit = audit_sources(ss, ab)
    direction = verify_direction()
    manifest_path = SS_RUN / "RUN_MANIFEST.json"
    if manifest_path.exists():
        recorded = json.loads(manifest_path.read_text(encoding="utf-8"))["source_hashes"]["NetworkGraph"]
        assert direction["network_graph_sha256"] == recorded, "Installed NetworkGraph differs from the final experiment"
        direction["matches_final_recorded_network_graph"] = True
    graphs = nominal_graphs(ss)
    setup_style()
    simple = args.mode == "simple"
    hk, hk_coverage = (draw_hk_simple if simple else draw_hk)(graphs)
    broadcast, broadcast_coverage = (draw_broadcast_simple if simple else draw_broadcast)(graphs)
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    suffix = "_simple" if simple else ""
    export(hk, output, "structured_hk_networks" + suffix)
    export(broadcast, output, "structured_broadcast_networks" + suffix)
    # An exhaustive edge table makes schematic bundling independently inspectable.
    if not simple:
        with (output / "structured_network_edges.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(["family", "source", "receiver", "nominal_raw_weight", "nominal_row_normalized_weight"])
            for family, (raw, A, graph) in graphs.items():
                for u, v in sorted(graph.edges):
                    writer.writerow([family, u, v, f"{raw[v,u]:.12g}", f"{A[v,u]:.12g}"])
    provenance = {
        "script_sha256": sha256(__file__), "width_inches": WIDTH,
        "versions": {"python": platform.python_version(), "numpy": np.__version__,
                     "matplotlib": matplotlib.__version__, "networkx": nx.__version__},
        "notebooks": [{"path": p.relative_to(ROOT).as_posix(), "sha256": sha256(p),
                       "definitions": loc} for p, loc in zip(NOTEBOOKS, [ss_locations, ab_locations])],
        "direction_verification": direction, "audit": audit,
        "coverage": {**hk_coverage, **broadcast_coverage},
        "layouts": "Fixed analytic coordinates, identical within each trio; no layout RNG",
        "weights": "Nominal raw constructor weights; jitter disabled only in independent drawing namespace",
        "seed_verification": "Both original builders compared bit-for-bit for environment seeds 0..4",
    }
    if simple:
        provenance["rendering_mode"] = "simple"
        provenance["weights"] = "Unlabelled qualitative widths derived from nominal raw constructor weights"
        reference_inventory = Path(__file__).resolve().parent / "structured_network_edges.csv"
        if reference_inventory.exists():
            with reference_inventory.open(newline="", encoding="utf-8") as handle:
                reference = {(row["family"], int(row["source"]), int(row["receiver"])):
                             (float(row["nominal_raw_weight"]), float(row["nominal_row_normalized_weight"]))
                             for row in csv.DictReader(handle)}
            current = {(family, u, v): (raw[v, u], A[v, u])
                       for family, (raw, A, graph) in graphs.items() for u, v in graph.edges}
            assert current.keys() == reference.keys(), "Detailed edge inventory support changed"
            for key, weights in current.items():
                np.testing.assert_allclose(weights, reference[key], rtol=1e-10, atol=1e-12)
            provenance["reference_inventory_verified_edges"] = len(current)
        provenance["reference_artifacts"] = {
            name: sha256(Path(__file__).resolve().parent / name) for name in (
                "structured_hk_networks.pdf", "structured_broadcast_networks.pdf",
                "structured_network_edges.csv", "structured_networks_provenance.json")
            if (Path(__file__).resolve().parent / name).exists()
        }
    (output / f"structured_networks{suffix}_provenance.json").write_text(
        json.dumps(provenance, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"Verified {len(audit['cross_notebook_seed_checks'])} builder/seed pairs and "
          f"{len(audit['saved_single_shot_matches'])} saved structured environments.")
    print("Verified influence direction for HK, FJ and nonlinear influence; all schematic edge classes accounted for.")
    print(f"Wrote {args.mode} PDF, SVG, PNG and provenance to {output}")


if __name__ == "__main__":
    main()
