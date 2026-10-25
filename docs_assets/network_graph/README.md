# Network environment trajectory figures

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
