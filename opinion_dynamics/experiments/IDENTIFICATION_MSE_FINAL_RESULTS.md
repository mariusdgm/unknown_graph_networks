# Final identification MSE results

## Verified scope and method

Completed run: `4013f3c06abbff63`; 195 environments, three learning seeds, two regimes, 1,170 model evaluations and 11,700 matched rollout measurements. Persistence uses the 1,950 unique saved truth trajectories. No fitting, simulation, identifier prediction, or benchmark rerun was performed. All learned metrics and range/nonfinite indicators were checked against saved prediction arrays.

Persistence predicts the true sampling input for one-step MSE and holds each true post-impulse campaign-start state fixed for horizons 1–5. It never reapplies an intervention. Baselines are computed once per environment/trajectory and reused for pairing, not counted as three independent learning-seed observations.

Squared errors are averaged over agents, sampling steps, trajectories/patterns, and learning seeds within an environment. Generic inference uses five topology-seed clusters after averaging the fixed shared opinion grid; structured inference uses five environment-seed clusters after averaging fixed families. Student-t intervals use df=4 and are conditional on those fixed grids/training conventions. Paired differences follow the same hierarchy. Improvement fractions and medians/IQRs are descriptive across 75 generic or 45 structured environment/learning-seed cases after trajectory averaging; baseline distributions have 25 or 15 environments. No time steps, duplicated baselines, or correlated trajectories are counted as independent graph replicates.

## Does single-shot prediction beat persistence?

It does consistently for generic linear consensus and nonlinear influence, and all three structured benchmarks: every matched case improves both one-step and five-step MSE. Generic COCA, Hegselmann–Krause, and attraction–repulsion are weaker. Generic FJ improves one-step MSE in every case but has a much worse campaign-local mean despite a majority of case-wise wins.

The compact table gives verified campaign-local means; full one-step/five-step Student-t intervals are in the main LaTeX table and CSV. Negative paired differences favor learning.

| Benchmark / propagation law | Persistence | Single-shot | Abundant | Single-shot improved cases |
|---|---:|---:|---:|---:|
| Generic: Linear consensus | 7.397e-04 | 9.901e-05 | 8.376e-06 | 100.0% |
| Generic: COCA | 1.081e-04 | 4.704e-04 | 9.377e-06 | 38.7% |
| Generic: Hegselmann–Krause | 2.554e-03 | 6.024e-03 | 1.163e-03 | 28.0% |
| Generic: Friedkin–Johnsen | 5.838e-03 | 1.727e-01 | 7.508e-05 | 73.3% |
| Generic: Nonlinear influence | 2.041e-03 | 8.385e-05 | 5.541e-06 | 100.0% |
| Generic: Attraction–repulsion | 2.035e-04 | 3.782e-03 | 1.007e-04 | 9.3% |
| Structured: Hegselmann–Krause | 2.850e-04 | 3.708e-05 | 6.720e-06 | 100.0% |
| Structured: Friedkin–Johnsen | 2.445e-03 | 4.423e-05 | 1.809e-05 | 100.0% |
| Structured: Nonlinear influence | 1.733e-03 | 4.559e-06 | 9.476e-07 | 100.0% |

Single-shot campaign-local means are below persistence in five of the nine groups. For generic Hegselmann–Krause and attraction–repulsion, the paired mean differences are positive with 95% intervals excluding zero; COCA's mean is worse but its interval includes zero. FJ's positive mean difference also has a wide interval spanning zero. These results distinguish mean performance, its uncertainty, and case-wise reliability.

## Initial transients and FJ

Generic FJ single-shot first-campaign MSE is 3.452e+00 [-2.706e+00, 9.609e+00], versus persistence 1.068e-01 [9.830e-02, 1.154e-01]. Later-campaign MSE is 8.494e-05 [5.832e-05, 1.116e-04], versus persistence 5.218e-04 [3.501e-04, 6.934e-04]. First-campaign and overall five-step improvement fractions are both 73.3% (55/75 cases); later-campaign improvement is 100% (75/75).
The first-campaign median is 3.203e-02, with IQR [1.255e-02, 1.832e-01], far below its mean. The campaign-local median is 1.798e-03, IQR [7.098e-04, 9.223e-03], versus mean 1.727e-01. The paired campaign mean difference is 1.668e-01 [-1.414e-01, 4.750e-01]. Symmetric Student-t intervals, including negative lower endpoints for nonnegative MSE, do not adequately summarize this skew; all intervals are retained without truncation.

Initial errors and range violations are not confined to one graph. First-campaign **mean** performance is worse than persistence on topology seeds 3, 5 and 7, and better on 4 and 6. Range violations occur on all five graph seeds. Large errors are most concentrated on seed 3, including the original opinion-seed-1 environment. Each row below averages 15 learning/opinion-seed cases:

| Topology seed | Single-shot first MSE | Persistence first MSE | Paired mean difference | Improved cases |
|---|---:|---:|---:|---:|
| 3 | 1.201e+01 | 9.882e-02 | 1.191e+01 | 26.7% |
| 4 | 4.653e-02 | 1.113e-01 | -6.473e-02 | 100.0% |
| 5 | 2.237e+00 | 1.159e-01 | 2.122e+00 | 80.0% |
| 6 | 1.930e-02 | 1.061e-01 | -8.677e-02 | 100.0% |
| 7 | 2.945e+00 | 1.021e-01 | 2.842e+00 | 60.0% |

COCA also shows a mean/reliability split: first-campaign single-shot MSE exceeds persistence on average despite 72% case-wise wins; later campaigns improve only 32% of cases. Generic Hegselmann–Krause improves first-campaign MSE in 76% of cases and slightly in the mean, but later MSE improves in only 16%. Attraction–repulsion is weaker in both periods (20% first-campaign wins; 8% later). Thus the deficits are not exclusively initial-transient effects, nor identical across laws.

## Supporting abundant-data comparison

Abundant identification lowers the mean one-step and five-step MSE relative to single-shot in all nine groups. Mean five-step reductions range from about 2.45-fold (structured FJ) to 2,300-fold (generic FJ, dominated by single-shot outliers). Against persistence it improves every one-step case and all five-step cases except six generic Hegselmann–Krause cases (69/75 wins, 92%).
The comparison is not a theoretical upper bound or a universal remedy. In later generic Hegselmann–Krause campaigns, abundant MSE exceeds persistence in the mean and improves only 28% of cases. Its first-campaign attraction–repulsion win rate is 98.7%, and some structured first-campaign means favor single-shot. Generic FJ abundant first-campaign MSE is about 2.44e-4 rather than 3.45, but range violations remain. Paired abundant-minus-single-shot results are provided separately for all five prediction metrics.

## Failure frequencies and nonfinite errors

These are strict trajectory-level indicators under the original protocol; near-boundary overshoots are not discarded. Counts are descriptive because trajectories share environments and fitted models.

| Generic law / identifier | Full range violations | Five-step range violations | Nonfinite full rollouts |
|---|---:|---:|---:|
| Friedkin–Johnsen: single-shot | 481/750 (64.1%) | 454/750 (60.5%) | 61/750 (8.1%) |
| Friedkin–Johnsen: abundant | 24/750 (3.2%) | 24/750 (3.2%) | 0/750 (0.0%) |
| Hegselmann–Krause: single-shot | 32/750 (4.3%) | 32/750 (4.3%) | 0/750 (0.0%) |
| Attraction–repulsion: single-shot | 0/750 (0.0%) | 1/750 (0.1%) | 0/750 (0.0%) |

All other benchmark/identifier groups have zero range violations, and no campaign-local rollouts are nonfinite. All 61 nonfinite full-horizon rollouts belong to generic single-shot FJ. Infinite errors remain in the full-horizon summaries; their means are infinite and no finite Student-t interval is fabricated. Descriptive quantiles retain infinite cases rather than using a finite-only subset. `failure_counts.csv` also reports how many distinct fitted-model cases are affected.

## Relation to control and responsible conclusions

Successful control does not establish accurate state prediction. The existing final single-shot control table reports generic COCA final mean opinions 0.7640 versus 0.7365 for uniform control, and Hegselmann–Krause 0.7902 versus 0.6856, despite their weak persistence-relative prediction results. These are existing group-level control results, not a new correlation test. The controller ranks learned interaction scores and observes the actual state each campaign; it does not optimize the five-step prediction objective. Furthermore, this analysis evaluates the final identifier retrospectively, whereas online control used successive fitted models on its evolving trajectory.

The evidence supports useful, law-dependent identification over fixed-network held-out states, not accurate recovery of every propagation law or reliable global free-running prediction. FJ fixed-prejudice forcing is not generally representable by the current pairwise-difference architecture, and new initial opinions expose joint state/prejudice distribution shift. The positive interaction parameterization also constrains attraction–repulsion modeling. Persistence becomes competitive when true states evolve slowly; small absolute MSE alone is insufficient. Report one-step and campaign-local accuracy with baseline differences, initial/later splits and failures. Adjacency MAE remains a structural diagnostic and full-horizon MSE remains supplementary.

## Artifacts and reproducibility

Analysis directory: `results/paper_analysis_2026_12_02_identification_mse/4013f3c06abbff63`. Postprocessing does not modify the evaluator, original results, configuration or checkpoints. `SOURCE_PRESERVATION.json` and `source_inventory_before.json` document the byte-level check of 4,131 protected files during numerical postprocessing. Later cache-only evaluator invocations can rewrite timing metadata and CSV ordering; exports verify unchanged configuration/source identity and exact measurement values, recording any such revalidation separately in `ANALYSIS_MANIFEST.json` without replacing the original inventory. Persistence/aggregation tests cover true inputs, campaign boundaries, one-campaign missingness, intervention handling, paired seed-cluster inference and retention of nonfinite values.

- [Main table](results/paper_analysis_2026_12_02_identification_mse/4013f3c06abbff63/paper_identification_main.tex); [persistence comparisons](results/paper_analysis_2026_12_02_identification_mse/4013f3c06abbff63/paper_identification_persistence.tex); [first/later table](results/paper_analysis_2026_12_02_identification_mse/4013f3c06abbff63/paper_identification_transients.tex); [medians and failures](results/paper_analysis_2026_12_02_identification_mse/4013f3c06abbff63/paper_identification_reliability.tex). All are complete captioned/labeled IEEE-width `table*` environments and use full model names.
- [Prediction means/CIs/medians/IQRs](results/paper_analysis_2026_12_02_identification_mse/4013f3c06abbff63/prediction_summary.csv); [paired differences and case improvements](results/paper_analysis_2026_12_02_identification_mse/4013f3c06abbff63/paired_comparison_summary.csv); [pattern-specific comparisons](results/paper_analysis_2026_12_02_identification_mse/4013f3c06abbff63/paired_by_pattern.csv); [graph-seed transients](results/paper_analysis_2026_12_02_identification_mse/4013f3c06abbff63/transient_by_graph_seed.csv); [failure counts](results/paper_analysis_2026_12_02_identification_mse/4013f3c06abbff63/failure_counts.csv).
- [Five-step figure against persistence](results/paper_analysis_2026_12_02_identification_mse/4013f3c06abbff63/fig_identification_vs_persistence_bw.pdf). This grayscale mean-error curve is supplementary to the distributional diagnostics. Full-horizon figures and all original outputs remain in the completed run directory.
- Run `python -m opinion_dynamics.experiments.analyze_identification_mse` to reproduce from saved arrays. `--exports-only` regenerates publication outputs from the verified numeric analysis without rereading model predictions. The notebook's final independent postprocessing section uses this path and does not invoke training/evaluation cells.

## Draft-ready manuscript paragraphs

Held-out identification was evaluated on 195 fixed-network environments using three learning seeds and matched validation trajectories. The single-shot identifier improved both one-step and campaign-local prediction relative to persistence for generic linear consensus and nonlinear influence, and for all three structured benchmarks, with improvements in every matched environment/learning-seed case in these groups. Performance was less reliable for generic COCA, Hegselmann–Krause and attraction–repulsion. Abundant-data identification, included as a supporting comparison, reduced mean one-step and five-step errors across all nine benchmark/law groups. Prediction errors were evaluated over the controller's observation interval, separately from adjacency recovery and intervention performance.

Predictive accuracy remained law- and state-dependent. For generic Friedkin–Johnsen dynamics, single-shot first-campaign MSE averaged 3.45 against 0.107 for persistence, despite a median of 0.0320 and case-wise improvements in 73.3% of comparisons. Later-campaign MSE was substantially lower and improved on persistence in every case, demonstrating that trajectory-wide averages can conceal initial-transient failure. Single-shot FJ predictions left the valid opinion range in 60.5% of campaign-local rollouts, and 8.1% of uninterrupted rollouts became nonfinite. These skewed errors require medians, interquartile ranges and failure frequencies alongside seed-cluster confidence intervals. Effective influence-score control therefore does not imply accurate identification of every propagation law or stable long-horizon prediction, and abundant identification should not be interpreted as a theoretical upper bound.
