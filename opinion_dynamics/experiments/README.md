```
pip install git+https://github.com/mariusdgm/liftoff.git@windows-compatibility#egg=liftoff --upgrade --no-cache-dir
```

```
liftoff-prepare configs --runs-no 3 --do
```

```
liftoff training_opinion.py .\results\2025Nov07-015250_configs --procs-no 12
```

## Held-out identification accuracy (2026-12-02)

**The full benchmark is now complete** (`full/4013f3c06abbff63`: 195 environments,
1,170 model evaluations and 11,700 rollout measurements). For manuscript work,
run **only section 8, "Independent postprocessing of the completed full
benchmark"**, at the end of the notebook. That cell is self-contained: it does
not execute any earlier training/evaluation cells. Do not use Run All to obtain
the final analysis.

See [IDENTIFICATION_MSE_FINAL_RESULTS.md](IDENTIFICATION_MSE_FINAL_RESULTS.md)
for the final numerical findings, limits, table/figure links and two draft-ready
manuscript paragraphs. Persistence is measured once per saved validation
trajectory and paired with both regimes without creating extra independent
baseline replicates. The evaluator, configuration and checkpoints are unchanged.

```powershell
python -m unittest opinion_dynamics.experiments.test_identification_postprocessing -v
# Regenerate tables, figures and report from the verified numeric analysis:
python -m opinion_dynamics.experiments.analyze_identification_mse --exports-only
# Recompute persistence and all arithmetic from saved truth/prediction arrays:
python -m opinion_dynamics.experiments.analyze_identification_mse
```

Both analysis commands are postprocessing only, with no simulation, model fitting
or benchmark rerun. Numeric analysis outputs and publication exports live under
`results/paper_analysis_2026_12_02_identification_mse/4013f3c06abbff63/`, outside
the immutable completed-run directory. All means and Student-t intervals preserve
the original seed-cluster hierarchy; medians/IQRs, case-wise improvement fractions,
graph-seed transient comparisons and all nonfinite/range failures are retained.
`SOURCE_PRESERVATION.json` records the byte-level integrity check.

A later cache-only invocation of the evaluator can rewrite manifest timestamps
and raw CSV column ordering. Section 8 accepts these rewrites only after checking
the configuration/source fingerprint and exact equality of every trajectory field
against the verified numeric analysis. It records this check in
`ANALYSIS_MANIFEST.json` and retains the original byte-level inventory. Actual
measurement or configuration changes still stop publication export with a
specific error; regenerating publication outputs never launches the evaluator.

The following instructions describe the original execution interface; the
completed benchmark does not need to be executed again for this analysis.

The notebook is the main execution interface. In **section 1, code cell 1**
(zero-based notebook index 1), keep these intended settings and change only
`RUN_MODE` to `"full"` when ready:

```python
RUN_MODE = "smoke"  # change to "full" to select all 195 environments
LEARNING_SEEDS = (0, 1, 2)
VALIDATION_TRAJECTORIES_PER_PATTERN = 5
NUM_CAMPAIGNS = 20
TORCH_THREADS = 2
```

Run the notebook from the top after changing configuration. Section 2 verifies
artifacts without training; section 3 runs scientific tests. Section 4's smoke
execution cell (index 7) uses the first configured seed and at most two
trajectories per pattern. **Section 5's full-execution cell (index 9) is the
only cell that launches the complete benchmark**, and is skipped in smoke mode.
Sections 6 and 7 display results and regenerate publication tables. Merely
opening the notebook or running inspection cells does not start a benchmark.

Open `experiment_2026_12_02_validation_prediction_mse.ipynb` in the existing
`phd_rl_algos` environment. The default smoke configuration covers all six
generic propagation laws and the three applicable structured laws, using one
environment and one original learning seed per case. It retains the complete
original training budgets and evaluates two fresh initial states under each
of two intervention patterns for 20 campaigns (100 sampling steps).

From the repository root, with that environment activated:

```powershell
python -m unittest opinion_dynamics.experiments.test_validation_prediction -v
python -m opinion_dynamics.experiments.validation_prediction --audit-only
python -m opinion_dynamics.experiments.validation_prediction --mode smoke
python -m opinion_dynamics.experiments.validation_prediction --mode full --learning-seeds 0 1 2 --trajectories 5 --campaigns 20 --torch-threads 2
```

`--trajectories` is the count **per intervention pattern**, and `--campaigns`
may be set to 1–20. `--environment-ids` accepts exact IDs from the original
single-shot manifest. An explicitly restricted full-mode run is still marked
as partial. `--no-regenerate` requires the needed full checkpoints to exist.
Full runs are resumable after every environment/learning-seed/regime.
For inspection only, append `--preflight` to the full command above. Completed
measurements require matching evaluator version, configuration, environment,
validation data, prediction checksum and checkpoint checksum. Duplicate,
partial or incompatible cached records are rejected. New metric schemas use a
new run hash and are recomputed from checkpoints rather than mixing old metrics.

The audit found all 585 abundant full checkpoints and all 195 saved environment
definitions. Single-shot saved no full checkpoints. The helper reuses original
notebook functions by name, regenerates the original online runs with unchanged
seeds, and requires their states, actions, intermediate samples, and final A
to reproduce the stored artifacts (rtol 1e-6, atol 1e-7). Only the new study
directory receives writes. The original source hashes for environment and
runner must match. The historical identifier hash/library versions and alpha
weights were not recorded for single-shot; historical alpha equality therefore
cannot be independently proved. Newly saved checkpoints restore all state
exactly and reproduce predictions bit for bit.

The identifier predicts a discrete sampling step directly, using both A and
alpha(x). Validation applies the environment's known impulse once per campaign
and calls the unchanged predictor at every sampling step, without extra
integration or clipping. The full free-running stress test never resets to true
states. The principal multi-step metric is campaign-local MSE: reset to the true
post-impulse state once per campaign, then recurse for five steps. Also report
fifth-step MSE and the original one-step MSE separately.
`first_campaign_mse` averages the initial five recursive errors in the passive
first campaign; `later_campaign_mse` averages the remaining campaigns using
the same campaign-local resets. With only one campaign, later MSE and its CI
are unavailable, not zero. Both metrics are saved at every aggregation level
and separately for uncontrolled/controlled patterns.
FJ prejudices remain fixed. Both regimes share the same held-out initial states,
action sequences, and ground-truth observations. Validation uses a separate seed
range and rejects training initial states and precision-aware transition overlaps;
it never updates learners, stopping rules, or controllers. Original intervention
limits (max_u=0.2, campaign budget 6/19, total <=6) are asserted.

MSE is averaged over agents, time, held-out trajectories/patterns, and learning
seeds in that order. Generic Student-t CIs use five topology-seed clusters after
averaging over the shared five-opinion grid; these intervals are conditional on
that fixed grid, not unconditional crossed-design intervals. Structured CIs use
five environment-seed clusters after averaging the three fixed graph families,
accounting for shared family jitters. Smoke runs have only one cluster per case,
so CIs are unavailable. Adjacency MAE is retained as a secondary metric. The
positive interaction architecture cannot express general repulsion or explicit
FJ prejudice forcing; evaluation preserves and exposes these limitations. Raw
rollouts are not stabilized or clipped. If float32 propagation becomes nonfinite,
the uninterrupted run and all later horizons retain infinite error; campaign-local
prediction can restart at the next actual observation. The table reports
`diverged`, and no finite CI is fabricated. See `divergent_predictions.csv`.
Figures use logarithmic MSE axes, with a linear region near zero for panels
containing exact zero errors, so large free-running instabilities remain visible
alongside small prediction errors.

Results are under
`results/experiment_2026_12_02_validation_prediction_mse/{smoke,full}/<run_hash>/`:

- `AUDIT.json`, `RUN_MANIFEST.json`, and `COST_ESTIMATE.json` record provenance,
  coverage, scientific protocol, versions, and measured cost extrapolation.
- `identification_per_trajectory.csv` and
  `identification_per_environment_seed.csv` preserve raw replicate metrics.
- `identification_independent_units.csv`, `identification_summary.csv`, and
  `identification_by_pattern.csv` provide aggregation and Student-t intervals.
- `horizon_per_trajectory.csv` and `horizon_summary.csv` retain errors versus time.
- `campaign_horizon_summary.csv` and `campaign_horizon_by_pattern.csv` give the
  principal five-step error curves. `prediction_failure_summary.csv` reports
  proportions of trajectories leaving [0,1] or becoming nonfinite.
- `paper_identification_accuracy.tex` and
  `fig01_validation_campaign_mse_bw.{png,pdf}` are the main paper exports.
  The main table compares one-step/five-step MSE. The complete secondary
  `paper_identification_diagnostics.tex` has first/later, fifth-step, full-horizon
  and adjacency MAE plus a failure-proportion panel. Both are full `table*`
  environments with captions/labels and require `booktabs`.
  Per-pattern LaTeX tables and figures are also saved. The original 100-step
  figure remains as `fig01_validation_trajectory_mse_bw.{png,pdf}`.
- `environments/` stores truth/actions, predictions, leakage checks, and model
  provenance, including `ground_truth_sanity.json`. Full regenerated states are
  shared under `regenerated_checkpoints/`.

Full scope is 1,170 model evaluations, including regeneration of up to 585
single-shot models, each with 20 fits of up to 1,000 optimizer steps. The 585
abundant models restore directly. Run the smoke test before the full experiment;
the finalization smoke timings extrapolated to roughly 3.3 hours on this machine
with two PyTorch CPU threads for five trajectories/pattern and 20 campaigns.
The notebook reports a stratified estimate that
accounts for saved replay fit times even on cached reruns. Smoke
results are clearly marked and must not be used as complete manuscript results.
The notebook includes a technical handoff paragraph for manuscript revision.

## FJ investigation and campaign-local extension

See [FJ_VALIDATION_TECHNICAL_REPORT.md](FJ_VALIDATION_TECHNICAL_REPORT.md) for the
equations, distribution-shift evidence, onset/Jacobian diagnostics, focused
learning-seed checks, and scientific limits. The instability is preserved in the
results. It occurs within the first five steps, not only after long rollouts.

```powershell
python -m opinion_dynamics.experiments.diagnose_fj_prediction
python -m opinion_dynamics.experiments.diagnose_fj_prediction --extended
python -m opinion_dynamics.experiments.validation_prediction --mode smoke --no-regenerate
```

The extended diagnostic reuses three additional verified original single-shot
checkpoints (seeds 1/2 on the original FJ environment and seed 0 on topology 4).
It labels training-history probes separately from validation. A float64 replay
is a precision diagnostic only; primary measurements use the original float32
model. Eighteen tests cover all six exact laws under both intervention patterns,
fixed FJ parameters, impulse/timeline corruption, mixed-precision overlap, and
campaign resets. The all-nine smoke run reproduces 36 truth trajectories with
zero discrepancy and preserves old one-step/full-horizon metrics bit for bit.

The prepared full configuration is saved as
`results/experiment_2026_12_02_validation_prediction_mse/FULL_BENCHMARK_CONFIG.json`.
At that preparation stage no full benchmark had been launched. The completed
full-run results now supersede smoke measurements; use the final report above.

Finalization preflight found 195 environment definitions, 585 original abundant
checkpoints and 12 reusable verified single-shot models; 573 original
single-shot replays remain for a full run. A simulated interruption/resume reused
all 18 completed smoke-model results, preserved the 72 trajectory measurements
exactly and produced no duplicate rows. New first/later metrics were also
verified with a one-campaign end-to-end evaluation. Main and diagnostic LaTeX
column/row counts were checked against generated files. Full scope is 1,170
models and 11,700 model/trajectory measurements, using 1,950 shared truth
trajectories. The subsequently completed full run took about 5.77 hours; the
earlier smoke-based cost estimate was optimistic. No rerun is needed for the
final persistence analysis.

