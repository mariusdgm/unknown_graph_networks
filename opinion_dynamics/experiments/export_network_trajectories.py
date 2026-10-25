"""Export documentation PNGs from matched, cached network-control experiments.

Run from any directory with the existing phd_rl_algos Python environment.
Only numpy and matplotlib are needed; no training or environment simulation runs.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RUN = (
    REPO_ROOT / "opinion_dynamics" / "experiments" / "results"
    / "experiment_2026_09_30_final_unregularized_single_shot"
)
EXAMPLES = [
    ("laplacian", "Laplacian opinion dynamics",
     "unstructured__laplacian__topo03__x00", ()),
    ("hk_bridge", "Bounded-confidence dynamics: HK bridge network",
     "structured__hegselmannkrause__ring_bridge__env00", (0, 7)),
]
POLICIES = [
    ("uniform", "Uniform control", "#2474B5"),
    ("true_graph", "Near-optimal control (true-graph heuristic)", "#D46A22"),
]


def cached_rollout(path, policy, config):
    """Check recorded states, impulse timing and action feasibility before export."""
    with np.load(path, allow_pickle=False) as arrays:
        boundary = arrays[f"{policy}__states"].copy()
        actions = arrays[f"{policy}__actions"].copy()
        keys = sorted(
            (k for k in arrays.files if k.startswith(f"{policy}__intermediate__")),
            key=lambda k: int(k.rsplit("__", 1)[1]),
        )
        intermediate = [arrays[k].copy() for k in keys]

    campaigns, nodes = int(config["num_campaigns"]), int(config["N"])
    duration, dt = float(config["t_campaign"]), float(config["t_s"])
    substeps = int(round(duration / dt))
    np.testing.assert_allclose(substeps * dt, duration)
    assert boundary.shape == (campaigns + 1, nodes), boundary.shape
    assert actions.shape == (campaigns, nodes), actions.shape
    assert len(intermediate) == campaigns
    assert np.isfinite(boundary).all() and np.isfinite(actions).all()
    assert (boundary >= -1e-8).all() and (boundary <= 1 + 1e-8).all()
    assert (actions >= -1e-8).all()
    assert (actions <= float(config["max_u"]) + 1e-8).all()
    np.testing.assert_allclose(actions[0], 0.0, atol=1e-10)
    np.testing.assert_allclose(actions[1:].sum(axis=1), config["B_campaign"])
    np.testing.assert_allclose(actions.sum(), config["total_controlled_budget"])

    # Duplicate times deliberately draw vertical jumps at campaign impulses.
    # Each cached trace includes the post-impulse state and all propagation steps.
    times, states = [0.0], [boundary[0]]
    for campaign, trace in enumerate(intermediate):
        assert trace.shape == (substeps + 1, nodes), trace.shape
        assert np.isfinite(trace).all()
        assert (trace >= -1e-8).all() and (trace <= 1 + 1e-8).all()
        post_impulse = (
            actions[campaign] * float(config["target"])
            + (1.0 - actions[campaign]) * boundary[campaign]
        )
        np.testing.assert_allclose(trace[0], post_impulse, atol=1e-8)
        np.testing.assert_allclose(trace[-1], boundary[campaign + 1], atol=1e-8)
        times.extend(campaign * duration + np.arange(len(trace)) * dt)
        states.extend(trace)
    times, states = np.asarray(times), np.asarray(states)
    assert (np.diff(times) >= -1e-10).all()
    np.testing.assert_allclose(times[-1], campaigns * duration)
    return dict(times=times, states=states, actions=actions, boundary=boundary)


def style_axis(ax, config):
    ax.axhline(float(config["target"]), color="#64748B", lw=1.2, ls=":")
    ax.set(xlim=(0, config["num_campaigns"] * config["t_campaign"]),
           ylim=(0, 1.04), xlabel="Time")
    ax.set_yticks(np.linspace(0, 1, 6))
    ax.grid(axis="y", alpha=0.16)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(colors="#475569")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN)
    parser.add_argument("--output-dir", type=Path,
                        default=REPO_ROOT / "docs_assets" / "network_graph")
    args = parser.parse_args()
    manifest_path = args.run_dir / "RUN_MANIFEST.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    config = manifest["scientific_config"]
    environments = {e["environment_id"]: e for e in manifest["environments"]}
    output = args.output_dir.resolve()

    # Validate every source before creating output files.
    examples, provenance = [], []
    for slug, title, environment_id, bridges in EXAMPLES:
        entry = environments[environment_id]
        cache = Path(entry["cache_dir"])
        if not cache.is_dir():
            # Cache names remain usable after moving the repository.
            cache = args.run_dir.parent / "_trial_cache" / cache.parent.name / cache.name
        baseline_path = cache / "baselines.npz"
        baseline_manifest = json.loads(
            (cache / "baseline_manifest.json").read_text(encoding="utf-8")
        )
        assert baseline_manifest["status"] == "success"
        runs = {p: cached_rollout(baseline_path, p, config) for p, _, _ in POLICIES}
        np.testing.assert_allclose(
            runs["uniform"]["boundary"][0], runs["true_graph"]["boundary"][0]
        )
        np.testing.assert_allclose(
            runs["uniform"]["actions"].sum(axis=1),
            runs["true_graph"]["actions"].sum(axis=1),
        )
        examples.append((slug, title, bridges, runs))
        provenance.append(dict(
            environment_id=environment_id,
            source=str(baseline_path),
            sha256=hashlib.sha256(baseline_path.read_bytes()).hexdigest(),
            baseline_manifest=baseline_manifest,
            final_mean={p: float(r["boundary"][-1].mean()) for p, r in runs.items()},
            total_budget={p: float(r["actions"].sum()) for p, r in runs.items()},
        ))

    output.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 11,
        "axes.titlesize": 12, "axes.labelsize": 11,
        "figure.facecolor": "white", "axes.facecolor": "white",
        "savefig.facecolor": "white",
    })
    for slug, title, bridges, runs in examples:
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), sharex=True, sharey=True)
        for ax, (policy, label, color) in zip(axes, POLICIES):
            run = runs[policy]
            for node in range(run["states"].shape[1]):
                is_bridge = node in bridges
                ax.plot(run["times"], run["states"][:, node],
                        color="#596779" if is_bridge else color,
                        lw=1.0 if is_bridge else 0.75,
                        alpha=0.85 if is_bridge else 0.32,
                        ls="--" if is_bridge else "-", zorder=2 if is_bridge else 1)
            ax.plot(run["times"], run["states"].mean(axis=1),
                    color=color, lw=2.6, zorder=4)
            style_axis(ax, config)
            ax.set_title(label + "\nFinal mean: " + f'{run["boundary"][-1].mean():.3f}',
                         pad=12)
        axes[0].set_ylabel("Opinion")
        handles = [
            Line2D([], [], color="#64748B", lw=0.8, alpha=0.5, label="Individual nodes"),
            Line2D([], [], color="#334155", lw=2.6, label="Population mean"),
            Line2D([], [], color="#64748B", lw=1.2, ls=":", label="Target opinion"),
        ]
        if bridges:
            handles.append(Line2D([], [], color="#596779", ls="--", label="Bridge nodes"))
        fig.suptitle(title, y=0.97, fontsize=15, fontweight="semibold")
        fig.text(0.5, 0.88,
                 "Same graph and initial opinions | 15 nodes | 20 campaigns | Total budget: 6",
                 ha="center", fontsize=10, color="#475569")
        fig.legend(handles=handles, loc="lower center", ncol=len(handles),
                   bbox_to_anchor=(0.5, 0.01), frameon=False, fontsize=10)
        fig.subplots_adjust(left=0.07, right=0.98, bottom=0.20, top=0.71, wspace=0.10)
        fig.savefig(output / f"{slug}_uniform_vs_near_optimal.png", dpi=300)
        plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), sharex=True, sharey=True)
    for ax, (_, title, _, runs) in zip(axes, examples):
        for policy, label, color in POLICIES:
            run = runs[policy]
            ax.plot(run["times"], run["states"].mean(axis=1), color=color,
                    lw=2.5, ls="--" if policy == "uniform" else "-", label=label)
        style_axis(ax, config)
        ax.set_title("Laplacian" if "Laplacian" in title else "HK bridge network", pad=12)
    axes[0].set_ylabel("Population mean opinion")
    fig.suptitle("Uniform vs near-optimal control", y=0.97, fontsize=15, fontweight="semibold")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2,
               bbox_to_anchor=(0.5, 0.01), frameon=False, fontsize=10)
    fig.subplots_adjust(left=0.08, right=0.98, bottom=0.23, top=0.78, wspace=0.10)
    fig.savefig(output / "mean_opinion_uniform_vs_near_optimal.png", dpi=300)
    plt.close(fig)

    (output / "provenance.json").write_text(json.dumps(dict(
        run_manifest=str(manifest_path.resolve()),
        near_optimal_definition=(
            "Existing true_graph baseline: greedy allocation by true-graph centrality "
            "times distance to target. This heuristic has no global optimality guarantee."
        ),
        scientific_config=config, examples=provenance,
        checks="Matching initial states and per-campaign budgets; valid actions; "
               "cached impulse and boundary consistency; physical timestamps.",
    ), indent=2) + "\n", encoding="utf-8")

    readme = """# Network environment trajectory figures

These 300 dpi PNGs reuse completed single-shot experiment rollouts without training
or resimulating the environment. Examples were fixed in advance: topology seed 3 /
opinion seed 0 for Laplacian dynamics, and environment seed 0 / ring-bridge for HK.

- `laplacian_uniform_vs_near_optimal.png`: node trajectories for linear dynamics.
- `hk_bridge_uniform_vs_near_optimal.png`: node trajectories for bounded confidence.
- `mean_opinion_uniform_vs_near_optimal.png`: compact population mean comparison.

## Policies and comparison conditions

**Uniform** splits the campaign budget equally among the 15 nodes.
**Near-optimal (true-graph heuristic)** is the existing `true_graph` baseline:
it greedily prioritizes true-graph centrality times distance to the target,
respecting the per-node cap. It is a heuristic, with no global optimality guarantee.

Both policies use the same graph and initial opinions in each example. There are
20 campaigns of duration 0.5, propagation samples every 0.1, target opinion 1,
and per-node control cap 0.2. The first campaign has zero control; each subsequent
campaign uses 6/19 control units, for a total budget of 6. Vertical jumps show
control impulses at their actual campaign times. These are illustrative individual
environments, not averages over seeds. Source hashes and all parameters are saved
in `provenance.json`.

## Suggested documentation caption

Uniform and near-optimal (true-graph centrality heuristic) control on the same
network, with identical initial opinions and control budgets. Thin lines show
individual node opinions; thick lines show the population mean; the dotted line
marks the target opinion. Dashed node traces in the HK example identify the two
bridge nodes. Near-optimal denotes the existing true-graph heuristic baseline,
not a certified globally optimal policy.

## Reproduce

From the repository root, use the existing Python environment:

```powershell
& C:/Users/Chainsword/anaconda3/envs/phd_rl_algos/python.exe -B opinion_dynamics/experiments/export_network_trajectories.py
```

The script accepts `--run-dir` and `--output-dir`. It requires the cached experiment
data referenced by the run manifest, plus numpy and matplotlib. Copy the PNGs
to the rl-envs-forge documentation figures directory and use, for example:

```rst
.. image:: figures/network_graph/hk_bridge_uniform_vs_near_optimal.png
   :alt: Uniform and true-graph heuristic control trajectories on an HK bridge network
   :width: 100%
```
"""
    (output / "README.md").write_text(readme, encoding="utf-8")
    for item in provenance:
        print(item["environment_id"], item["final_mean"])
    for path in sorted(output.glob("*.png")):
        print(path)


if __name__ == "__main__":
    main()

