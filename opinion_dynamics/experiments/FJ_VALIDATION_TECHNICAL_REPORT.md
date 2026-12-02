# FJ prediction instability and campaign-local validation

## Finding and scope

The generic single-shot Friedkin–Johnsen (FJ) failure is an instability of the
learned discrete update on held-out states. The evidence supports distribution
shift exposing a noncontractive, misspecified learned map. It does **not** support
an intervention-timing bug, changed prejudice, or float32 overflow as the initial
cause. The omitted prejudice term is a provable representation limitation; the
observed excessive interaction gains are the immediate mechanism of overshoot
and amplification. Their separate causal contributions were not isolated by an
ablation, and the identifier was not changed.

These are diagnostic subsets, **not complete manuscript estimates**: the main
smoke run evaluates nine benchmark/law cases, learning seed 0, two held-out
initial states under two intervention patterns, and 100 sampling steps. Focused
FJ checks additionally cover learning seeds 1 and 2 and a second topology.

## Equations and supported mechanism

The installed `rl_envs_forge` implements the FJ sampling map as

\[
x^+=\Lambda A x+(I-\Lambda)p,\qquad \Lambda=0.98I.
\]

Here `p` is the original environment's initial opinion vector. Both original
training procedures and validation supply it explicitly; resets preserve it.
FJ executes one discrete update per sample, without multiplying its update by
`t_s`. There are five samples per 0.5 campaign, with the original sampling clock
`t_s=0.1`. The true FJ Jacobian has spectral radius 0.98 for these row-stochastic
graphs, and the true map preserves [0,1].

The actual identifier predicts the next sample directly:

\[
\hat x_i^+=x_i+s\sum_j\hat A_{ij}\alpha_\phi(x_i,x_j,|x_j-x_i|)(x_j-x_i),
\qquad s=0.1.
\]

No additional integrator is applied. Define
\(q_i=s\sum_j\hat A_{ij}\alpha_{ij}(x)\). The coefficient of the node's own
opinion in the frozen-interaction update is \(1-q_i\). Although `A_hat` is
nonnegative and row-stochastic, the effective update need not be a convex
combination. At the two problematic held-out initial states:

| Diagnostic, single-shot seed 0 | Initial state 0 | Initial state 1 |
|---|---:|---:|
| Maximum q | 1.643 | 1.739 |
| Full state-dependent Jacobian spectral radius | 1.878 | 2.176 |
| Frozen-interaction update spectral radius | 1.228 | 1.338 |

All nodes initially have q above 1 in these two cases. The negative self
coefficients permit overshoot, and the measured update amplifies perturbations.
Alpha is recomputed from predicted states at every sampling step. State
dependence further affects the Jacobian; it is not replaced by a fixed matrix.
The observed growth, together with these measurements, supports the instability
diagnosis. A Jacobian at one state alone would not prove global instability.

The architecture also has an exact restriction: for every constant opinion
vector `c * ones`, all pairwise differences vanish, so the learned map returns
the same constant vector. FJ generally returns `0.98*c + 0.02*p`, which is
nonconstant when prejudice is heterogeneous. No choice of its current adjacency
and alpha weights can represent the complete fixed-prejudice law globally.

## Onset, nodes, precision, and distribution shift

For `unstructured__friedkinjohnsen__topo03__x00`, learning seed 0:

| Held-out initial state | Pattern | First exit from [0,1] | First exiting node (zero-based) | First MSE > 1 |
|---|---|---:|---:|---:|
| 0 | Uncontrolled | 2 | 12 | 7 |
| 0 | Controlled | 2 | 12 | 7 |
| 1 | Uncontrolled | 1 | 11 | 5 |
| 1 | Controlled | 1 | 11 | 5 |

The first campaign is passive in both patterns, so intervention cannot explain
this onset. Initial one-step MSE is already approximately 0.0315–0.0327; averaging
over the subsequent, much easier nearly converged true states makes the reported
overall one-step MSE look much smaller. By step 10, 14 or 15 nodes are outside the
valid interval. The failure does not remain confined to the first exiting node.
The saved diagnostics also give a declared sustained-growth criterion and
per-node errors, rather than relying on visual impressions of a large final MSE.

A separate diagnostic casts the identical weights to float64 for 15 steps.
It reproduces the first exits and nearly the same early error growth: for
initial state 0, uncontrolled, mean MSE over those steps is about 50,766 in both
precisions. This is diagnostic evidence only; all reported evaluation metrics
continue to use the original float32 predictor. Overflow is a possible later
consequence, not the initiating mechanism.

Validation uses fresh permutations of the same [0,1] grid. Thus scalar opinion
support is unchanged, but the joint state/topology/prejudice relationship differs:
training begins at `x0=p`, whereas validation begins at a different permutation
with the **same fixed p**. The two initial states are approximately 1.05 and 1.21
in Euclidean distance from their nearest single-shot training input. A single
rapidly converging controlled trajectory does not adequately constrain this
state-dependent model throughout that state space.

**In-sample diagnostic:** the final frozen single-shot identifier, evaluated on
its original training history, has one-step MSE approximately 1.7e-5 and full
replay MSE 0.00357, with no range exit. This is not independent validation. The
campaign-local MSE is 6.1949e-5 and fifth-step MSE is 1.2100e-4 on that history.
These are retrospective final-identifier diagnostics, not measurements of each
historical online model before its next control campaign. The
exact true simulator reproduces that original history with zero discrepancy,
using the same prejudice and actions. Abundant-model probes on this history are
explicitly labeled as probes of the single-shot history, not as abundant
in-sample results.

## Campaign-local accuracy and other instances

Campaign-local prediction restarts from the actual **post-impulse** state once
per campaign, then makes five recursive predictions without teacher forcing.
The next reset occurs only at the next campaign. The table retains one-step
prediction and uninterrupted 100-step prediction as distinct metrics.

| Metric, original generic FJ smoke case | Single-shot | Abundant |
|---|---:|---:|
| One-step MSE | 3.7297e-4 | 2.5914e-5 |
| Campaign-local MSE, steps 1–5 | 1.0916e-2 | 6.6556e-5 |
| Campaign-local fifth-step MSE | 3.4555e-2 | 9.6911e-5 |
| Full-horizon stress-test MSE | 1.3044e61 | 8.5693e-4 |
| Trajectories leaving [0,1], full / campaign-local | 4/4 / 4/4 | 0/4 / 0/4 |
| Trajectories becoming nonfinite, full / campaign-local | 0/4 / 0/4 | 0/4 / 0/4 |

The single-shot failure therefore exists **within five steps**. Its mean local
MSE in the first campaign is 0.21705, versus 6.6853e-5 across the later 19
campaigns. It is reasonably accurate on those later, less diverse observed
states, but inaccurate on the initial held-out transient. The overall local
metric must not be used to hide that failure. Controlled/uncontrolled local
means are 0.010936 / 0.010895; abundant values are 7.7945e-5 / 5.5166e-5.

The horizon-1 point in the new figure averages campaign starts; the table's
one-step MSE averages **all** true sampling inputs. Those averages need not equal.
Campaign-local accuracy aligns with the observation interval. The actual policy
uses the current model's effective-matrix centrality at observed states; it does
not optimize a five-step forecast. These metrics evaluate identification, not
an objective that the controller explicitly solves.

| Additional single-shot FJ case | Campaign-local MSE | Fifth-step MSE | Full-horizon MSE |
|---|---:|---:|---:|
| Topology 3, learning seed 1 | 0.01543 | 0.05766 | 3.256e62 |
| Topology 3, learning seed 2 | 0.01946 | 0.06405 | 3.570e37 |
| Topology 4, learning seed 0 | 0.007680 | 0.01937 | 1.223 |

All these cases show range violations in both patterns. The second topology's
failure is milder than the original exponential blow-up. Only three additional
original single-shot checkpoints were regenerated, with unchanged seeds/budgets
and exact replay verification. No validation data entered training.

Abundant identification avoids range exits on all 16 held-out trajectories in
these focused cases and greatly reduces errors. It does not repair the missing
prejudice term or establish global stability: some local Jacobians remain
slightly above unit spectral radius. On topology 4 its full-horizon MSE is
0.00851; structured FJ's abundant stress-test MSE (0.00259) also exceeds the
single-shot value (0.00148). The supported conclusion is improved observed
prediction behavior, not a universal cure.

Across the nine-case smoke evaluation, only generic single-shot FJ leaves the
valid interval. No predictions become nonfinite. Attraction–repulsion still has
substantial error (single-shot full MSE 0.1348, campaign-local MSE 0.001765), but
does not show a similar escape in this subset. The other laws are not thereby
certified stable outside these tested cases.

## Evaluator checks, inference, and readiness

- Fifteen tests pass, including the six exact propagation laws under both
  intervention patterns. Regression tests deliberately corrupt impulse timing,
  intermediate-state alignment, FJ prejudice, and susceptibility and require
  those checks to fail.
- All 36 actual held-out truth trajectories in the nine-case smoke run match
  the shared full/local evaluator timeline and recorded inputs with **zero**
  discrepancy. This covers the original discrete HK interactions and FJ update
  cadence as well as linear exponential and explicit nonlinear updates.
- The previous one-step and 100-step metrics are preserved **bit for bit**.
  Campaign-local prediction adds a separate measurement, not stabilization of
  the original rollout. Predictions are never clipped or renormalized.
- Exact byte matching was confirmed to miss a float32/64 version of the same
  nominal transition. Separation now relies primarily on reserved independent
  seed streams and fresh initial states, supplemented by exact or demonstrably
  mixed-precision matches. Two distinct full-precision samples merely occupying
  the same float32 bin are not automatically treated as leakage. No broad
  near-equilibrium `allclose` tolerance is used.
- All metrics and failure proportions retain the existing hierarchy: average
  agents, steps, trajectories/patterns, learning seeds, then environment seed
  clusters. Generic CIs use five topology clusters conditional on the fixed
  opinion grid; structured CIs use five environment seeds averaged over fixed
  families. Multiple learning seeds on one graph are not independent graph
  replicates. Smoke CIs remain unavailable.

It is scientifically responsible to use one-step and campaign-local MSE as
identification metrics **if the full benchmark is run, the initial-transient
failure and failure proportions are reported, and no global FJ representation
or stability claim is made**. Retain the uninterrupted rollout as a stress test
and adjacency MAE as a secondary structural diagnostic. Do not select or refit
identifiers using these held-out results.

The full configuration is prepared in
`results/experiment_2026_12_02_validation_prediction_mse/FULL_BENCHMARK_CONFIG.json`:
195 environments, three learning seeds, two regimes, five trajectories per
pattern, and 20 campaigns. It has **not been launched**. Existing abundance
checkpoints and 12 verified single-shot checkpoints are reusable; 573 original
single-shot replays remain. The earlier CPU estimate is roughly three hours,
with additional prediction work for five validation trajectories per pattern.

```powershell
python -m unittest opinion_dynamics.experiments.test_validation_prediction -v
python -m opinion_dynamics.experiments.diagnose_fj_prediction --extended
python -m opinion_dynamics.experiments.validation_prediction --mode smoke --no-regenerate
# Prepared full command; not executed in this investigation:
python -m opinion_dynamics.experiments.validation_prediction --mode full --learning-seeds 0 1 2 --trajectories 5 --campaigns 20
```

A separate future architecture experiment could condition on fixed prejudices
or add a justified forcing term and stability constraints. None is incorporated
into this evaluation of the identifiers actually used for control.

## Reproducible artifacts

- [Evaluator](validation_prediction.py), [tests](test_validation_prediction.py),
  [FJ diagnostic runner](diagnose_fj_prediction.py), and
  [updated notebook](experiment_2026_12_02_validation_prediction_mse.ipynb).
- [All-nine-case CSV](results/experiment_2026_12_02_validation_prediction_mse/smoke/6577b767e184d94f/identification_per_environment_seed.csv),
  [pattern-specific CSV](results/experiment_2026_12_02_validation_prediction_mse/smoke/6577b767e184d94f/identification_by_pattern.csv),
  [LaTeX table](results/experiment_2026_12_02_validation_prediction_mse/smoke/6577b767e184d94f/paper_identification_accuracy.tex),
  [five-step figure](results/experiment_2026_12_02_validation_prediction_mse/smoke/6577b767e184d94f/fig01_validation_campaign_mse_bw.pdf).
- [FJ onset/stability CSV](results/experiment_2026_12_02_validation_prediction_mse/fj_diagnostics/extended/trajectory_diagnostics.csv),
  [Jacobian CSV](results/experiment_2026_12_02_validation_prediction_mse/fj_diagnostics/extended/all_stability.csv),
  [true/predicted opinions and stepwise error figure](results/experiment_2026_12_02_validation_prediction_mse/fj_diagnostics/extended/unstructured__friedkinjohnsen__topo03__x00/single_shot_seed_0/fj_diagnostic.pdf).
- Focused all-learning-seed FJ outputs:
  `results/experiment_2026_12_02_validation_prediction_mse/smoke/7301af4ac4605fa8/`;
  second-topology outputs: `smoke/5091ff9ca7286ee3/` under the same study root.

Original algorithms, training hyperparameters, policies, and final control
results were preserved. All artifacts above are diagnostic/smoke results.

## Full-run notebook finalization

The notebook now has seven numbered sections: configuration, artifact checks,
scientific checks, smoke execution, full execution, results/figures and LaTeX
generation. Set `RUN_MODE="full"` in section 1 and run from the top to execute
the intended configuration. Section 5's execution cell (notebook index 9) is
the only full-benchmark launch point. The default remains smoke mode.

Evaluator v3 saves `first_campaign_mse` and `later_campaign_mse` at every result
level and for each intervention pattern. Both reuse campaign-local predictions.
In the original FJ smoke case these are 0.21705 and 6.6853e-5 for single-shot,
versus 1.7169e-4 and 6.1022e-5 for abundant. Later MSE is undefined for a
one-campaign evaluation and is exported as unavailable, not zero.

Eighteen tests passed. The reorganized notebook completed its smoke execution
in `phd_rl_algos`; all 36 truth trajectories matched exactly. A simulated
interruption/resume reused all 18 model results, retained the same 72 trajectory
measurements, and introduced no duplicate rows. Earlier prediction metrics
were unchanged bit for bit. Generated main LaTeX has six columns and nine data
rows; the secondary table has 18 rows in each of its two diagnostic panels.
Both are complete captioned/labeled `table*` environments, with pattern-specific
versions and no estimable smoke CIs.

Verified finalization artifacts are under
`results/experiment_2026_12_02_validation_prediction_mse/smoke/4ee2ebc350843d27/`,
including `FINALIZATION_CHECKS.json`. Preflight verified 195 definitions, 585
abundant checkpoints and 12 reusable single-shot models (saved replay error 0).
The remaining 573 single-shot models require original-run replay. Measured
timings extrapolate to approximately 3.3 serial CPU hours for five trajectories
per pattern and 20 campaigns; other learning seeds and hardware can change this.
The full configuration is prepared but **has not been executed**.
