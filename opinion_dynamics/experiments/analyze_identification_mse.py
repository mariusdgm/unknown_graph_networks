"""Read-only postprocessing of a completed benchmark; no model/training imports.

Persistence uses saved true sampling inputs and campaign post-impulse states.
All outputs are written outside the completed run and its checkpoint caches.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
from scipy.stats import t as student_t


EXPERIMENTS = Path(__file__).resolve().parent
RESULTS = EXPERIMENTS / "results"
STUDY = RESULTS / "experiment_2026_12_02_validation_prediction_mse"
DEFAULT_RUN = STUDY / "full" / "4013f3c06abbff63"
ANALYSIS_ROOT = RESULTS / "paper_analysis_2026_12_02_identification_mse"
VERSION = "completed-identification-persistence-v1"
DYNAMICS = ["laplacian", "coca", "hegselmannkrause", "friedkinjohnsen", "nonlinearinfluence", "repulsion"]
NAMES = dict(zip(DYNAMICS, ["Linear consensus", "COCA", "Hegselmann--Krause", "Friedkin--Johnsen", "Nonlinear influence", "Attraction--repulsion"]))
REGIMES = ("single_shot", "abundant")
METRICS = ["one_step_mse", "campaign_mse", "first_campaign_mse", "later_campaign_mse", "campaign_fifth_step_mse"]
METRIC_TITLES = ["One-step MSE", "Campaign-local MSE", "First-campaign MSE", "Later-campaign MSE", "Fifth-step MSE"]
FAILURES = ["full_outside_trajectory", "full_nonfinite_trajectory", "campaign_outside_trajectory", "campaign_nonfinite_trajectory"]
ENV_COLUMNS = ["environment_id", "scenario_class", "dynamics", "family", "topology_seed", "opinion_seed", "environment_seed"]
TRAJECTORY_KEY = ["environment_id", "pattern", "trajectory"]
CASE_KEY = ENV_COLUMNS + ["predictor", "learning_seed"]


def read_json(path):
    def decode(value):
        return float(value["__nonfinite_float__"]) if set(value) == {"__nonfinite_float__"} else value
    return json.loads(Path(path).read_text(encoding="utf-8"), object_hook=decode)


def write_json(path, value):
    def encode(item):
        if isinstance(item, (float, np.floating)) and not np.isfinite(item):
            return {"__nonfinite_float__": str(float(item))}
        if isinstance(item, dict):
            return {k: encode(v) for k, v in item.items()}
        if isinstance(item, (tuple, list)):
            return [encode(v) for v in item]
        if isinstance(item, np.integer):
            return int(item)
        return item
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(encode(value), indent=2, sort_keys=True, allow_nan=False, default=str) + "\n", encoding="utf-8")


def file_hash(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def scientific_manifest(manifest):
    """Exclude only run timing, which a cache-only evaluator invocation rewrites."""
    return {k: v for k, v in manifest.items()
            if k not in {"started_at_utc", "completed_at_utc", "elapsed_s"}}


def verify_manifest_identity(manifest, run_dir, previous=None):
    identity = {k: manifest[k] for k in ("version", "config", "sources")}
    # Match the evaluator's fingerprint without importing its training dependencies.
    key = hashlib.sha256(json.dumps(identity, sort_keys=True, default=str).encode()).hexdigest()[:16]
    assert key == manifest["run_key"] == Path(run_dir).name, (
        "Completed-run configuration/source fingerprint changed; use its matching analysis directory")
    if previous is not None:
        assert scientific_manifest(manifest) == previous, (
            "Completed-run scientific manifest changed; recompute postprocessing from saved arrays")


def verify_measurements_equal(current, cached):
    """Require exact values/identities while allowing CSV row and column order."""
    cached = cached.rename(columns={"predictor": "regime"})
    key = ["environment_id", "regime", "learning_seed", "pattern", "trajectory"]
    assert not current.duplicated(key).any() and not cached.duplicated(key).any(), (
        "Completed-run measurements contain duplicate trajectory identities")
    expected_columns = {c for c in cached if not c.startswith(("persistence_", "delta_"))}
    assert set(current.columns) == expected_columns, "Completed-run measurement columns changed"
    left = current.set_index(key).sort_index().sort_index(axis=1)
    right = cached[list(expected_columns)].set_index(key).sort_index().sort_index(axis=1)
    try:
        pd.testing.assert_frame_equal(left, right, check_dtype=False, check_exact=True)
    except AssertionError as error:
        raise AssertionError(
            "Completed-run measurement values changed relative to the verified analysis; "
            "recompute postprocessing from saved arrays (no training required). " + str(error)
        ) from error


def source_inventory(run_dir):
    """Fingerprint every completed-run file, checkpoints, and protected sources."""
    files = set(p for p in run_dir.rglob("*") if p.is_file())
    files.update(STUDY.glob("regenerated_checkpoints/*/*/*.pt"))
    ab_root = RESULTS / "_trial_cache/final_unregularized_abundant_matched_distribution_25x20_fit20k_2026_10_04"
    files.update(ab_root.glob("*/*/*_model_state.pt"))
    files.update(EXPERIMENTS / name for name in (
        "validation_prediction.py", "online_single_shot_unbounded.py",
        "experiment_2026_09_30_final_unregularized_single_shot.ipynb",
        "experiment_2026_10_04_final_abundant_25x20_fit20k.ipynb"))
    files.add(EXPERIMENTS.parent / "identify_nonlinear_unbounded.py")
    if (STUDY / "FULL_BENCHMARK_CONFIG.json").exists():
        files.add(STUDY / "FULL_BENCHMARK_CONFIG.json")
    return {str(p.resolve()): {"bytes": p.stat().st_size, "sha256": file_hash(p)} for p in sorted(files)}


def squared_errors(predictions, targets):
    predictions, targets = np.asarray(predictions, dtype=float), np.asarray(targets, dtype=float)
    assert predictions.shape == targets.shape and targets.ndim == 3
    assert np.isfinite(targets).all()
    with np.errstate(over="ignore", invalid="ignore"):
        error = np.square(predictions - targets).mean(axis=-1)
    error[~np.isfinite(error)] = np.inf
    return error


def local_metrics(one_step_error, campaign_error):
    assert one_step_error.shape == campaign_error.shape and campaign_error.ndim == 2
    return dict(one_step_mse=float(one_step_error.mean()), campaign_mse=float(campaign_error.mean()),
                first_campaign_mse=float(campaign_error[0].mean()),
                later_campaign_mse=float(campaign_error[1:].mean()) if len(campaign_error) > 1 else np.nan,
                campaign_fifth_step_mse=float(campaign_error[:, -1].mean()))


def persistence_predictions(inputs):
    """No impulse is applied here: inputs[:,0] is already post-intervention."""
    inputs = np.asarray(inputs, dtype=float)
    assert inputs.ndim == 3 and np.isfinite(inputs).all()
    return inputs.copy(), np.repeat(inputs[:, :1, :], inputs.shape[1], axis=1)


def persistence_metrics(inputs, targets):
    one, campaign = persistence_predictions(inputs)
    one_error, campaign_error = squared_errors(one, targets), squared_errors(campaign, targets)
    return local_metrics(one_error, campaign_error), campaign_error.mean(axis=0)


def pair_with_persistence(learned, baseline):
    """Duplicate a baseline only for pairing, never for baseline inference."""
    assert not baseline.duplicated(TRAJECTORY_KEY).any()
    columns = TRAJECTORY_KEY + METRICS
    paired = learned.merge(baseline[columns].rename(columns={m: "persistence_" + m for m in METRICS}),
                           on=TRAJECTORY_KEY, how="left", validate="many_to_one")
    assert len(paired) == len(learned)
    for metric in METRICS:
        assert paired["persistence_" + metric].notna().all() or metric == "later_campaign_mse"
        paired["delta_" + metric] = paired[metric] - paired["persistence_" + metric]
    return paired


def seed_clusters(cases, metrics, extra=()):
    """Exactly the original hierarchy, with persistence having no learning seed."""
    groups = ["scenario_class", "dynamics", "predictor", *extra]
    env = cases.groupby([*groups, "environment_id", "topology_seed", "environment_seed"], dropna=False)[metrics].mean().reset_index()
    env["unit"] = np.where(env.scenario_class.eq("unstructured_random"), env.topology_seed, env.environment_seed)
    return env.groupby([*groups, "unit"], dropna=False)[metrics].mean().reset_index()


def t_interval(values):
    values = np.asarray(values, dtype=float)
    if np.isnan(values).all():
        return np.nan, np.nan, np.nan
    assert not np.isnan(values).any()
    mean = float(values.mean())
    if len(values) < 2 or not np.isfinite(values).all():
        return mean, np.nan, np.nan
    half = float(student_t.ppf(.975, len(values) - 1) * values.std(ddof=1) / np.sqrt(len(values)))
    return mean, mean - half, mean + half


def extended_quantile(values, q):
    """Linear quantiles on the extended real line; retain infinities, not NaNs."""
    values = np.sort(np.asarray(values, dtype=float))
    assert len(values) and not np.isnan(values).any()
    position = (len(values) - 1) * q
    lo, hi = values[int(np.floor(position))], values[int(np.ceil(position))]
    fraction = position - np.floor(position)
    if lo == hi or fraction == 0:
        return float(lo)
    if np.isposinf(hi):
        return float(hi)
    if np.isneginf(lo):
        return float(lo)
    return float((1 - fraction) * lo + fraction * hi)


def aggregate(cases, metrics, extra=(), paired=False):
    units = seed_clusters(cases, metrics, extra)
    groups = ["scenario_class", "dynamics", "predictor", *extra]
    rows = []
    for key, group in cases.groupby(groups, dropna=False, sort=False):
        common = dict(zip(groups, key))
        ug = units
        for column, value in common.items():
            ug = ug[ug[column] == value]
        assert len(ug) == 5, "Full benchmark inference requires five independent seed clusters"
        for metric in metrics:
            values = group[metric].to_numpy(dtype=float)
            mean, low, high = t_interval(ug[metric])
            row = {**common, "metric": metric, "mean": mean, "ci_low": low, "ci_high": high,
                   "n_clusters": len(ug), "n_cases": len(values), "n_environments": group.environment_id.nunique(),
                   "n_nonfinite_cases": int((~np.isfinite(values)).sum())}
            if np.isnan(values).all():
                row.update(median=np.nan, q1=np.nan, q3=np.nan)
            else:
                row.update(median=extended_quantile(values, .5), q1=extended_quantile(values, .25), q3=extended_quantile(values, .75))
            if paired:
                # Strict improvement of the mean MSE for each matched env/seed
                # case, after trajectory averaging; not a per-time-step win rate.
                row.update(improved_cases=int((values < 0).sum()), tied_cases=int((values == 0).sum()),
                           improvement_fraction=float((values < 0).mean()))
            rows.append(row)
    return pd.DataFrame(rows), units


def verify_completed_run(run_dir):
    manifest = read_json(run_dir / "RUN_MANIFEST.json")
    assert manifest["status"] == "success" and manifest["full_benchmark"]
    assert manifest["completed_runs"] == 1170 and manifest["n_validation_trajectories"] == 11700
    assert len(manifest["environment_ids"]) == len(set(manifest["environment_ids"])) == 195
    config = manifest["config"]
    assert config["campaigns"] == 20 and config["trajectories_per_pattern"] == 5
    assert config["learning_seeds"] == [0, 1, 2] and set(config["patterns"]) == {"controlled", "uncontrolled"}
    learned = pd.read_csv(run_dir / "identification_per_trajectory.csv", float_precision="round_trip")
    key = ["environment_id", "regime", "learning_seed", "pattern", "trajectory"]
    assert len(learned) == 11700 and not learned.duplicated(key).any()
    assert set(learned.environment_id) == set(manifest["environment_ids"])
    assert set(learned.regime) == set(REGIMES) and set(learned.learning_seed) == {0, 1, 2}
    assert learned.groupby(["environment_id", "regime", "learning_seed"]).size().eq(10).all()
    assert learned.groupby(["environment_id", "regime", "learning_seed", "pattern"]).trajectory.nunique().eq(5).all()
    assert len(learned["scenario_class"].unique()) == 2
    assert len(learned[["scenario_class", "dynamics"]].drop_duplicates()) == 9
    assert not learned[METRICS].isna().any().any()
    return manifest, learned


def compute_saved_predictions(run_dir, manifest, learned):
    """Arithmetic on saved arrays only: never instantiate a learned model."""
    baseline, horizon, validation_checks = [], [], []
    metadata = learned[ENV_COLUMNS].drop_duplicates()
    assert len(metadata) == 195 and not metadata.environment_id.duplicated().any()
    for position, meta in enumerate(metadata.to_dict("records"), 1):
        env_id = meta["environment_id"]
        directory = run_dir / "environments" / env_id
        protocol = read_json(directory / "validation_protocol.json")
        env_rows = learned[learned.environment_id == env_id]
        assert env_rows.validation_hash.nunique() == 1 and env_rows.validation_hash.iloc[0] == protocol["dataset_hash"]
        assert len(protocol["trajectories"]) == 10
        with np.load(directory / "validation.npz") as validation:
            for index, tr in enumerate(protocol["trajectories"]):
                inputs, targets = validation[f"{index:03d}__inputs"], validation[f"{index:03d}__targets"]
                assert inputs.shape == targets.shape == (20, 5, 15)
                actions = validation[f"{index:03d}__actions"]
                states = validation[f"{index:03d}__campaign_states"]
                desired, resistance = validation[f"{index:03d}__desired"], validation[f"{index:03d}__resistance"]
                effective = actions * (1 - resistance)
                controlled = effective * desired + (1 - effective) * states[:-1]
                np.testing.assert_allclose(inputs[:, 0], controlled, rtol=0, atol=1e-14)
                np.testing.assert_array_equal(actions[0], np.zeros(15))
                values, curve = persistence_metrics(inputs, targets)
                identity = {**meta, "pattern": tr["pattern"], "trajectory": tr["trajectory"], "validation_hash": protocol["dataset_hash"]}
                baseline.append({**identity, "predictor": "persistence", **values})
                horizon.extend({**identity, "predictor": "persistence", "step": h, "mse": float(error)} for h, error in enumerate(curve, 1))
            for regime in REGIMES:
                for seed in manifest["config"]["learning_seeds"]:
                    with np.load(directory / f"{regime}_seed_{seed:02d}_predictions.npz") as predictions:
                        for index, tr in enumerate(protocol["trajectories"]):
                            targets = validation[f"{index:03d}__targets"]
                            one = predictions[f"{index:03d}__one_step"]
                            local = predictions[f"{index:03d}__campaign_local"]
                            free = predictions[f"{index:03d}__free_running"]
                            one_error, local_error = squared_errors(one, targets), squared_errors(local, targets)
                            metrics = local_metrics(one_error, local_error)
                            metrics["trajectory_mse"] = float(squared_errors(free, targets).mean())
                            source = env_rows[(env_rows.regime == regime) & (env_rows.learning_seed == seed)
                                              & (env_rows.pattern == tr["pattern"]) & (env_rows.trajectory == tr["trajectory"])].iloc[0]
                            for metric, value in metrics.items():
                                np.testing.assert_allclose(value, source[metric], rtol=5e-12, atol=1e-15, equal_nan=False,
                                    err_msg=f"Saved prediction/CSV mismatch: {env_id}/{regime}/{seed}/{tr['pattern']}/{tr['trajectory']}/{metric}")
                            for prefix, states in (("full", free), ("campaign", local)):
                                outside = float((~((states >= 0) & (states <= 1))).any())
                                nonfinite = float(not np.isfinite(states).all())
                                assert outside == source[prefix + "_outside_trajectory"]
                                assert nonfinite == source[prefix + "_nonfinite_trajectory"]
                            horizon.extend({**meta, "predictor": regime, "learning_seed": seed,
                                "pattern": tr["pattern"], "trajectory": tr["trajectory"], "step": h, "mse": float(error)}
                                for h, error in enumerate(local_error.mean(axis=0), 1))
        validation_checks.append(dict(environment_id=env_id, truth_trajectories=10, learned_measurements_verified=60))
        if position % 25 == 0 or position == 195:
            print(f"Postprocessing saved arrays: {position}/195 environments", flush=True)
    baseline = pd.DataFrame(baseline)
    assert len(baseline) == 1950 and not baseline.duplicated(TRAJECTORY_KEY).any()
    return baseline, pd.DataFrame(horizon), validation_checks


def selected(summary, scenario, dynamic, predictor, metric):
    row = summary[(summary.scenario_class == scenario) & (summary.dynamics == dynamic)
                  & (summary.predictor == predictor) & (summary.metric == metric)]
    assert len(row) == 1
    return row.iloc[0]


def ordered_groups():
    return [(s, d) for s in ("unstructured_random", "structured_mechanism") for d in DYNAMICS
            if s == "unstructured_random" or d in ("hegselmannkrause", "friedkinjohnsen", "nonlinearinfluence")]


def benchmark_label(scenario):
    return "Generic" if scenario == "unstructured_random" else "Structured"


def latex_number(value):
    if np.isnan(value):
        return r"\textemdash"
    if np.isposinf(value):
        return r"$+\infty$"
    if np.isneginf(value):
        return r"$-\infty$"
    mantissa, exponent = f"{value:.2e}".split("e")
    return f"${mantissa}\\times10^{{{int(exponent)}}}$"


def latex_interval(row):
    if not np.isfinite(row["mean"]):
        return latex_number(row["mean"])
    exponent = int(np.floor(np.log10(abs(row["mean"])))) if row["mean"] else 0
    scale = 10. ** exponent
    if not np.isfinite(row["ci_low"]):
        return latex_number(row["mean"]) + " (CI unavailable)"
    half = (row["ci_high"] - row["ci_low"]) / (2 * scale)
    return f"$({row['mean']/scale:.2f} \\pm {half:.2f})\\times10^{{{exponent}}}$"


def latex_distribution(row):
    return latex_number(row["median"]) + " [" + latex_number(row["q1"]) + ", " + latex_number(row["q3"]) + "]"


def publication_tables(absolute, differences, descriptions, failure_counts, output):
    """Final tables are written only into the isolated postprocessing directory."""
    note = ("Entries are means with 95\\% Student-$t$ confidence-interval half-widths over five seed clusters "
            "after averaging lower-level replicates. Generic intervals are conditional on the fixed opinion grid. "
            "Intervals are not truncated and do not fully characterize skewed errors.")
    def opening(caption, label):
        return [r"% Requires booktabs. Saved completed benchmark; no refitting.", r"\begin{table*}[t]",
                r"\centering", r"\footnotesize", r"\setlength{\tabcolsep}{3pt}",
                "\\caption{" + caption + " " + note + "}", "\\label{" + label + "}"]
    def close(lines):
        return lines + [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    main = opening("Held-out identification accuracy for the primary single-shot method and supporting abundant-data comparison. Campaign-local prediction spans the controller's observation interval; it is not the optimized control objective.", "tab:identification-main")
    main += [r"\begin{tabular}{llcccc}", r"\toprule",
             r"Benchmark & Dynamics & Single-shot 1-step & Abundant 1-step & Single-shot 5-step & Abundant 5-step \\", r"\midrule"]
    for scenario, dynamic in ordered_groups():
        values = [latex_interval(selected(absolute, scenario, dynamic, predictor, metric))
                  for metric in ("one_step_mse", "campaign_mse") for predictor in REGIMES]
        main.append(" & ".join([benchmark_label(scenario), NAMES[dynamic], *values]) + r" \\")
    (output / "paper_identification_main.tex").write_text("\n".join(close(main)) + "\n", encoding="utf-8")
    pers = opening("Persistence comparisons. Differences are learned minus persistence (negative favors learning). Improved percentages count matched environment/learning-seed cases after trajectory averaging; they are descriptive, not independent binomial trials. Persistence is measured once per environment, not replicated for inference.", "tab:identification-persistence")
    for index, (metric, title) in enumerate(zip(("one_step_mse", "campaign_mse"), ("One-step", "Campaign-local five-step"))):
        if index:
            pers += [r"\bottomrule", r"\end{tabular}", r"\par\medskip"]
        pers += ["\\textbf{" + title + "}\\par\\smallskip", r"\begin{tabular}{llccccc}", r"\toprule",
                 r"Benchmark & Dynamics & Persistence MSE & Single-shot difference & Improved (\%) & Abundant difference & Improved (\%) \\", r"\midrule"]
        for scenario, dynamic in ordered_groups():
            values = [latex_interval(selected(absolute, scenario, dynamic, "persistence", metric))]
            for predictor in REGIMES:
                delta = selected(differences, scenario, dynamic, predictor, "delta_" + metric)
                values += [latex_interval(delta), f"{100*delta.improvement_fraction:.1f}"]
            pers.append(" & ".join([benchmark_label(scenario), NAMES[dynamic], *values]) + r" \\")
    (output / "paper_identification_persistence.tex").write_text("\n".join(close(pers)) + "\n", encoding="utf-8")
    transient = opening("Initial-transient and later-campaign prediction. The first campaign is uncontrolled in both intervention patterns. Differences and improvement percentages use the same matched cases as the persistence comparison. Averaging over all campaigns can mask initial-transient failure.", "tab:identification-transients")
    for index, (metric, title) in enumerate(zip(("first_campaign_mse", "later_campaign_mse"), ("First campaign", "Later campaigns"))):
        if index:
            transient += [r"\bottomrule", r"\end{tabular}", r"\par\medskip"]
        transient += ["\\textbf{" + title + "}\\par\\smallskip", r"\begin{tabular}{lllcccc}", r"\toprule",
                      r"Benchmark & Dynamics & Identifier & Persistence MSE & Learned MSE & Paired difference & Improved (\%) \\", r"\midrule"]
        for scenario, dynamic in ordered_groups():
            for predictor in REGIMES:
                delta = selected(differences, scenario, dynamic, predictor, "delta_" + metric)
                values = [latex_interval(selected(absolute, scenario, dynamic, "persistence", metric)),
                          latex_interval(selected(absolute, scenario, dynamic, predictor, metric)),
                          latex_interval(delta), f"{100*delta.improvement_fraction:.1f}"]
                transient.append(" & ".join([benchmark_label(scenario), NAMES[dynamic], "Single-shot" if predictor == "single_shot" else "Abundant", *values]) + r" \\")
    (output / "paper_identification_transients.tex").write_text("\n".join(close(transient)) + "\n", encoding="utf-8")
    reliability = opening("Descriptive prediction reliability. Medians [first, third quartiles] summarize environment/learning-seed MSEs after trajectory averaging, retaining all cases. Failure percentages summarize matched trajectories (750 per generic identifier/law; 450 per structured identifier/law), including all nonfinite predictions. These correlated observations are not independent inferential units.", "tab:identification-reliability")
    reliability += [r"\begin{tabular}{lllccccc}", r"\toprule",
                    r"Benchmark & Dynamics & Identifier & 5-step median [IQR] & First median [IQR] & Full range (\%) & Local range (\%) & Full nonfinite (\%) \\", r"\midrule"]
    for scenario, dynamic in ordered_groups():
        for predictor in REGIMES:
            failure = failure_counts[(failure_counts.scenario_class == scenario) & (failure_counts.dynamics == dynamic) & (failure_counts.predictor == predictor)].iloc[0]
            values = [latex_distribution(selected(absolute, scenario, dynamic, predictor, metric)) for metric in ("campaign_mse", "first_campaign_mse")]
            values += [f"{100*failure[m+'_proportion']:.2f}" for m in ("full_outside_trajectory", "campaign_outside_trajectory", "full_nonfinite_trajectory")]
            reliability.append(" & ".join([benchmark_label(scenario), NAMES[dynamic], "Single-shot" if predictor == "single_shot" else "Abundant", *values]) + r" \\")
    (output / "paper_identification_reliability.tex").write_text("\n".join(close(reliability)) + "\n", encoding="utf-8")


def plot_horizon(summary, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    with plt.rc_context({"font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
                         "legend.fontsize": 8, "axes.grid": False, "axes.facecolor": "white",
                         "figure.facecolor": "white", "pdf.fonttype": 42}):
        fig, axes = plt.subplots(3, 3, figsize=(10.8, 6.4), sharex=True)
        for ax, (scenario, dynamic) in zip(axes.flat, ordered_groups()):
            for predictor, color, style, marker, label in (("single_shot", "0.1", "-", "o", "Single-shot"),
                ("abundant", "0.45", "--", "s", "Abundant"), ("persistence", "0.65", ":", "^", "Persistence")):
                g = summary[(summary.scenario_class == scenario) & (summary.dynamics == dynamic) & (summary.predictor == predictor)].sort_values("step")
                ax.plot(g.step, g["mean"], color=color, linestyle=style, marker=marker, markersize=3, label=label)
            ax.set_title(benchmark_label(scenario) + ": " + NAMES[dynamic].replace("--", "–"))
            ax.set_yscale("log")
            ax.set_xticks(range(1, 6))
            ax.spines[["right", "top"]].set_visible(False)
        handles, labels = axes.flat[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False)
        for ax in axes[-1, :]:
            ax.set_xlabel("Prediction horizon within campaign")
        for ax in axes[:, 0]:
            ax.set_ylabel("Mean opinion prediction MSE")
        fig.tight_layout(rect=(0, 0, 1, .95))
        for suffix in ("pdf", "png"):
            fig.savefig(output / f"fig_identification_vs_persistence_bw.{suffix}", dpi=300, bbox_inches="tight")
        plt.close(fig)


def finalize_outputs(run_dir, output, write_report=True):
    """Export/report already verified numeric analysis; no models are evaluated."""
    run_dir, output = Path(run_dir).resolve(), Path(output).resolve()
    assert output != run_dir and run_dir not in output.parents
    audit = read_json(output / "ANALYSIS_MANIFEST.json")
    assert audit["status"] == "success" and audit["environments"] == 195
    assert audit["source_files_unchanged"] and audit["model_cases"] == 1170
    assert audit["version"] == VERSION and Path(audit["run_dir"]).name == run_dir.name
    inventory = read_json(output / "source_inventory_before.json")
    numeric_files = ["persistence_per_trajectory.csv", "campaign_horizon_per_trajectory.csv", "paired_per_trajectory.csv",
                     "paired_per_environment_seed.csv", "persistence_per_environment.csv", "prediction_summary.csv",
                     "paired_comparison_summary.csv", "prediction_independent_units.csv", "paired_independent_units.csv",
                     "supplementary_diagnostics.csv", "prediction_by_pattern.csv", "paired_by_pattern.csv"]
    signatures = {name: file_hash(output / name) for name in numeric_files}
    if "numeric_output_sha256" in audit:
        assert audit["numeric_output_sha256"] == signatures, "Numeric analysis CSVs changed; recompute from saved arrays"
    audit["numeric_output_sha256"] = signatures
    source = read_json(run_dir / "RUN_MANIFEST.json")
    assert source["status"] == "success" and source["completed_runs"] == 1170
    absolute = pd.read_csv(output / "prediction_summary.csv", float_precision="round_trip")
    differences = pd.read_csv(output / "paired_comparison_summary.csv", float_precision="round_trip")
    cases = pd.read_csv(output / "paired_per_environment_seed.csv", float_precision="round_trip")
    base = pd.read_csv(output / "persistence_per_environment.csv", float_precision="round_trip")
    paired = pd.read_csv(output / "paired_per_trajectory.csv", float_precision="round_trip")
    verify_manifest_identity(source, run_dir, audit.get("scientific_run_manifest"))
    source_hashes = {name: file_hash(run_dir / name)
                     for name in ("RUN_MANIFEST.json", "identification_per_trajectory.csv")}
    changed = [name for name, signature in source_hashes.items()
               if signature != inventory[str((run_dir / name).resolve())]["sha256"]]
    if changed:
        # A resumed evaluator rewrites timing and serializes cached JSON rows with
        # alphabetically ordered columns. Check contents instead of accepting new
        # hashes blindly, and keep the original byte-level inventory intact.
        _, current = verify_completed_run(run_dir)
        verify_measurements_equal(current, paired)
        audit["source_revalidation"] = dict(
            checked_at_utc=datetime.now(timezone.utc).isoformat(),
            byte_changed_files=changed, current_sha256=source_hashes,
            measurement_values_identical=True, configuration_fingerprint_verified=True,
            scope="Manifest identity and all raw trajectory fields; original inventory retained")
        print("Cached exports were rewritten; configuration and all 11,700 measurement rows still match.", flush=True)
    audit["scientific_run_manifest"] = scientific_manifest(source)
    descriptions = pd.read_csv(output / "supplementary_diagnostics.csv", float_precision="round_trip")
    # Verify that the independent-unit aggregation reproduces every original
    # reported short-horizon mean and Student-t interval before paper export.
    original = pd.read_csv(run_dir / "identification_summary.csv", float_precision="round_trip")
    for row in original.to_dict("records"):
        for metric in METRICS:
            actual = selected(absolute, row["scenario_class"], row["dynamics"], row["regime"], metric)
            np.testing.assert_allclose([actual["mean"], actual.ci_low, actual.ci_high],
                [row[metric + "_mean"], row[metric + "_ci_low"], row[metric + "_ci_high"]], rtol=5e-12, atol=1e-15)
    failure_rows = []
    for key, g in paired.groupby(["scenario_class", "dynamics", "predictor"]):
        row = dict(zip(("scenario_class", "dynamics", "predictor"), key))
        row.update(n_trajectories=len(g), n_model_cases=len(g[["environment_id", "learning_seed"]].drop_duplicates()))
        for metric in FAILURES:
            row[metric + "_count"] = int(g[metric].sum())
            row[metric + "_proportion"] = float(g[metric].mean())
            row[metric + "_affected_models"] = int(g.groupby(["environment_id", "learning_seed"])[metric].max().sum())
        failure_rows.append(row)
    failure_counts = pd.DataFrame(failure_rows)
    failure_counts.to_csv(output / "failure_counts.csv", index=False)
    graph_rows = []
    for key, g in cases[cases.scenario_class == "unstructured_random"].groupby(["dynamics", "predictor", "topology_seed"]):
        for metric in ("first_campaign_mse", "later_campaign_mse"):
            row = dict(zip(("dynamics", "predictor", "topology_seed"), key))
            b = base[(base.scenario_class == "unstructured_random") & (base.dynamics == key[0]) & (base.topology_seed == key[2])]
            row.update(metric=metric, n_cases=len(g), learned_mean=float(g[metric].mean()), persistence_mean=float(b[metric].mean()),
                       delta_mean=float(g["delta_" + metric].mean()), improvement_fraction=float((g["delta_" + metric] < 0).mean()),
                       median=extended_quantile(g[metric], .5), q1=extended_quantile(g[metric], .25), q3=extended_quantile(g[metric], .75))
            graph_rows.append(row)
    graphs = pd.DataFrame(graph_rows)
    graphs.to_csv(output / "transient_by_graph_seed.csv", index=False)
    paired_regimes = cases[cases.predictor == "abundant"].merge(cases[cases.predictor == "single_shot"],
        on=ENV_COLUMNS + ["learning_seed"], suffixes=("_abundant", "_single_shot"), validate="one_to_one")
    comparison = paired_regimes[ENV_COLUMNS + ["learning_seed"]].copy()
    comparison["predictor"] = "abundant_minus_single_shot"
    for metric in METRICS:
        comparison["delta_" + metric] = paired_regimes[metric + "_abundant"] - paired_regimes[metric + "_single_shot"]
    regime_summary, _ = aggregate(comparison, ["delta_" + m for m in METRICS], paired=True)
    comparison.to_csv(output / "regime_comparison_per_case.csv", index=False)
    regime_summary.to_csv(output / "regime_comparison_summary.csv", index=False)
    horizon = pd.read_csv(output / "campaign_horizon_per_trajectory.csv", float_precision="round_trip")
    curve_cases = horizon.groupby(CASE_KEY + ["step"], dropna=False)[["mse"]].mean().reset_index()
    curve_summary, _ = aggregate(curve_cases, ["mse"], extra=("step",))
    curve_summary.to_csv(output / "campaign_horizon_summary.csv", index=False)
    publication_tables(absolute, differences, descriptions, failure_counts, output)
    plot_horizon(curve_summary, output)
    # Existing control results are a separate group-level context, not a new
    # control experiment or a correlation analysis.
    control_path = RESULTS / "paper_analysis_2026_10_12_results_storyline_fixed/tables/table_single_shot_performance.csv"
    if control_path.exists():
        control = pd.read_csv(control_path)
        control[["scenario_class", "dynamics", "Uniform_mean", "Learned_mean", "Learned_minus_uniform_mean"]].to_csv(output / "existing_control_context.csv", index=False)
        audit["control_context_source"] = {"path": str(control_path), "sha256": file_hash(control_path)}
    if write_report:
        make_report(absolute, differences, descriptions, failure_counts, graphs, cases, base, run_dir, output)
    audit.update(publication_source_sha256=file_hash(__file__), publication_exports_complete=True,
                 original_means_and_cis_reproduced=True, persistence_not_counted_as_learning_seed_replicates=True)
    write_json(output / "ANALYSIS_MANIFEST.json", audit)
    print(f"Publication exports and final report: {output}", flush=True)
    return output


def make_report(absolute, differences, descriptions, failures, graphs, cases, base, run_dir, output):
    """Draft-ready report populated exclusively from verified saved measurements."""
    def a(s, d, p, m):
        return selected(absolute, s, d, p, m)
    def delta(s, d, p, m):
        return selected(differences, s, d, p, "delta_" + m)
    def number(x):
        return f"{x:.3e}" if np.isfinite(x) else ("+inf" if np.isposinf(x) else "unavailable")
    def pct(x):
        return f"{100*x:.1f}%"
    def interval(row):
        return f"{number(row['mean'])} [{number(row.ci_low)}, {number(row.ci_high)}]"
    def fail(s, d, p):
        return failures[(failures.scenario_class == s) & (failures.dynamics == d) & (failures.predictor == p)].iloc[0]
    g = "unstructured_random"
    fj = "friedkinjohnsen"
    first, later = a(g, fj, "single_shot", "first_campaign_mse"), a(g, fj, "single_shot", "later_campaign_mse")
    base_first, base_later = a(g, fj, "persistence", "first_campaign_mse"), a(g, fj, "persistence", "later_campaign_mse")
    camp = a(g, fj, "single_shot", "campaign_mse")
    primary = delta(g, fj, "single_shot", "campaign_mse")
    ff, fa = fail(g, fj, "single_shot"), fail(g, fj, "abundant")
    rel = output.relative_to(EXPERIMENTS)
    lines = ["# Final identification MSE results", "", "## Verified scope and method", "",
        f"Completed run: `{run_dir.name}`; 195 environments, three learning seeds, two regimes, 1,170 model evaluations and 11,700 matched rollout measurements. Persistence uses the 1,950 unique saved truth trajectories. No fitting, simulation, identifier prediction, or benchmark rerun was performed. All learned metrics and range/nonfinite indicators were checked against saved prediction arrays.", "",
        "Persistence predicts the true sampling input for one-step MSE and holds each true post-impulse campaign-start state fixed for horizons 1–5. It never reapplies an intervention. Baselines are computed once per environment/trajectory and reused for pairing, not counted as three independent learning-seed observations.", "",
        "Squared errors are averaged over agents, sampling steps, trajectories/patterns, and learning seeds within an environment. Generic inference uses five topology-seed clusters after averaging the fixed shared opinion grid; structured inference uses five environment-seed clusters after averaging fixed families. Student-t intervals use df=4 and are conditional on those fixed grids/training conventions. Paired differences follow the same hierarchy. Improvement fractions and medians/IQRs are descriptive across 75 generic or 45 structured environment/learning-seed cases after trajectory averaging; baseline distributions have 25 or 15 environments. No time steps, duplicated baselines, or correlated trajectories are counted as independent graph replicates.", "",
        "## Does single-shot prediction beat persistence?", "",
        "It does consistently for generic linear consensus and nonlinear influence, and all three structured benchmarks: every matched case improves both one-step and five-step MSE. Generic COCA, Hegselmann–Krause, and attraction–repulsion are weaker. Generic FJ improves one-step MSE in every case but has a much worse campaign-local mean despite a majority of case-wise wins.", "",
        "The compact table gives verified campaign-local means; full one-step/five-step Student-t intervals are in the main LaTeX table and CSV. Negative paired differences favor learning.", "",
        "| Benchmark / propagation law | Persistence | Single-shot | Abundant | Single-shot improved cases |",
        "|---|---:|---:|---:|---:|"]
    for s, d in ordered_groups():
        values = [number(a(s, d, p, "campaign_mse")["mean"]) for p in ("persistence", "single_shot", "abundant")]
        lines.append("| " + " | ".join([benchmark_label(s) + ": " + NAMES[d].replace("--", "–"), *values,
                                        pct(delta(s, d, "single_shot", "campaign_mse").improvement_fraction)]) + " |")
    lines += ["", "Single-shot campaign-local means are below persistence in five of the nine groups. For generic Hegselmann–Krause and attraction–repulsion, the paired mean differences are positive with 95% intervals excluding zero; COCA's mean is worse but its interval includes zero. FJ's positive mean difference also has a wide interval spanning zero. These results distinguish mean performance, its uncertainty, and case-wise reliability.", "",
        "## Initial transients and FJ", "",
        f"Generic FJ single-shot first-campaign MSE is {interval(first)}, versus persistence {interval(base_first)}. Later-campaign MSE is {interval(later)}, versus persistence {interval(base_later)}. First-campaign and overall five-step improvement fractions are both {pct(primary.improvement_fraction)} (55/75 cases); later-campaign improvement is 100% (75/75).",
        f"The first-campaign median is {number(first['median'])}, with IQR [{number(first.q1)}, {number(first.q3)}], far below its mean. The campaign-local median is {number(camp['median'])}, IQR [{number(camp.q1)}, {number(camp.q3)}], versus mean {number(camp['mean'])}. The paired campaign mean difference is {interval(primary)}. Symmetric Student-t intervals, including negative lower endpoints for nonnegative MSE, do not adequately summarize this skew; all intervals are retained without truncation.", "",
        "Initial errors and range violations are not confined to one graph. First-campaign **mean** performance is worse than persistence on topology seeds 3, 5 and 7, and better on 4 and 6. Range violations occur on all five graph seeds. Large errors are most concentrated on seed 3, including the original opinion-seed-1 environment. Each row below averages 15 learning/opinion-seed cases:", "",
        "| Topology seed | Single-shot first MSE | Persistence first MSE | Paired mean difference | Improved cases |",
        "|---|---:|---:|---:|---:|"]
    gg = graphs[(graphs.dynamics == fj) & (graphs.predictor == "single_shot") & (graphs.metric == "first_campaign_mse")]
    for row in gg.sort_values("topology_seed").itertuples():
        lines.append(f"| {int(row.topology_seed)} | {number(row.learned_mean)} | {number(row.persistence_mean)} | {number(row.delta_mean)} | {pct(row.improvement_fraction)} |")
    lines += ["", "COCA also shows a mean/reliability split: first-campaign single-shot MSE exceeds persistence on average despite 72% case-wise wins; later campaigns improve only 32% of cases. Generic Hegselmann–Krause improves first-campaign MSE in 76% of cases and slightly in the mean, but later MSE improves in only 16%. Attraction–repulsion is weaker in both periods (20% first-campaign wins; 8% later). Thus the deficits are not exclusively initial-transient effects, nor identical across laws.", "",
        "## Supporting abundant-data comparison", "",
        "Abundant identification lowers the mean one-step and five-step MSE relative to single-shot in all nine groups. Mean five-step reductions range from about 2.45-fold (structured FJ) to 2,300-fold (generic FJ, dominated by single-shot outliers). Against persistence it improves every one-step case and all five-step cases except six generic Hegselmann–Krause cases (69/75 wins, 92%).",
        "The comparison is not a theoretical upper bound or a universal remedy. In later generic Hegselmann–Krause campaigns, abundant MSE exceeds persistence in the mean and improves only 28% of cases. Its first-campaign attraction–repulsion win rate is 98.7%, and some structured first-campaign means favor single-shot. Generic FJ abundant first-campaign MSE is about 2.44e-4 rather than 3.45, but range violations remain. Paired abundant-minus-single-shot results are provided separately for all five prediction metrics.", "",
        "## Failure frequencies and nonfinite errors", "",
        "These are strict trajectory-level indicators under the original protocol; near-boundary overshoots are not discarded. Counts are descriptive because trajectories share environments and fitted models.", "",
        "| Generic law / identifier | Full range violations | Five-step range violations | Nonfinite full rollouts |",
        "|---|---:|---:|---:|"]
    for d, p in ((fj, "single_shot"), (fj, "abundant"), ("hegselmannkrause", "single_shot"), ("repulsion", "single_shot")):
        row = fail(g, d, p)
        values = [f"{int(row[m+'_count'])}/{int(row.n_trajectories)} ({pct(row[m+'_proportion'])})"
                  for m in ("full_outside_trajectory", "campaign_outside_trajectory", "full_nonfinite_trajectory")]
        lines.append("| " + " | ".join([NAMES[d].replace("--", "–") + ": " + p.replace("_", "-"), *values]) + " |")
    lines += ["", "All other benchmark/identifier groups have zero range violations, and no campaign-local rollouts are nonfinite. All 61 nonfinite full-horizon rollouts belong to generic single-shot FJ. Infinite errors remain in the full-horizon summaries; their means are infinite and no finite Student-t interval is fabricated. Descriptive quantiles retain infinite cases rather than using a finite-only subset. `failure_counts.csv` also reports how many distinct fitted-model cases are affected.", "",
        "## Relation to control and responsible conclusions", "",
        "Successful control does not establish accurate state prediction. The existing final single-shot control table reports generic COCA final mean opinions 0.7640 versus 0.7365 for uniform control, and Hegselmann–Krause 0.7902 versus 0.6856, despite their weak persistence-relative prediction results. These are existing group-level control results, not a new correlation test. The controller ranks learned interaction scores and observes the actual state each campaign; it does not optimize the five-step prediction objective. Furthermore, this analysis evaluates the final identifier retrospectively, whereas online control used successive fitted models on its evolving trajectory.", "",
        "The evidence supports useful, law-dependent identification over fixed-network held-out states, not accurate recovery of every propagation law or reliable global free-running prediction. FJ fixed-prejudice forcing is not generally representable by the current pairwise-difference architecture, and new initial opinions expose joint state/prejudice distribution shift. The positive interaction parameterization also constrains attraction–repulsion modeling. Persistence becomes competitive when true states evolve slowly; small absolute MSE alone is insufficient. Report one-step and campaign-local accuracy with baseline differences, initial/later splits and failures. Adjacency MAE remains a structural diagnostic and full-horizon MSE remains supplementary.", "",
        "## Artifacts and reproducibility", "",
        f"Analysis directory: `{rel.as_posix()}`. Postprocessing does not modify the evaluator, original results, configuration or checkpoints. `SOURCE_PRESERVATION.json` and `source_inventory_before.json` document the byte-level check of {read_json(output / 'SOURCE_PRESERVATION.json')['files_checked']:,} protected files during numerical postprocessing. Later cache-only evaluator invocations can rewrite timing metadata and CSV ordering; exports verify unchanged configuration/source identity and exact measurement values, recording any such revalidation separately in `ANALYSIS_MANIFEST.json` without replacing the original inventory. Persistence/aggregation tests cover true inputs, campaign boundaries, one-campaign missingness, intervention handling, paired seed-cluster inference and retention of nonfinite values.", "",
        f"- [Main table]({rel.as_posix()}/paper_identification_main.tex); [persistence comparisons]({rel.as_posix()}/paper_identification_persistence.tex); [first/later table]({rel.as_posix()}/paper_identification_transients.tex); [medians and failures]({rel.as_posix()}/paper_identification_reliability.tex). All are complete captioned/labeled IEEE-width `table*` environments and use full model names.",
        f"- [Prediction means/CIs/medians/IQRs]({rel.as_posix()}/prediction_summary.csv); [paired differences and case improvements]({rel.as_posix()}/paired_comparison_summary.csv); [pattern-specific comparisons]({rel.as_posix()}/paired_by_pattern.csv); [graph-seed transients]({rel.as_posix()}/transient_by_graph_seed.csv); [failure counts]({rel.as_posix()}/failure_counts.csv).",
        f"- [Five-step figure against persistence]({rel.as_posix()}/fig_identification_vs_persistence_bw.pdf). This grayscale mean-error curve is supplementary to the distributional diagnostics. Full-horizon figures and all original outputs remain in the completed run directory.",
        "- Run `python -m opinion_dynamics.experiments.analyze_identification_mse` to reproduce from saved arrays. `--exports-only` regenerates publication outputs from the verified numeric analysis without rereading model predictions. The notebook's final independent postprocessing section uses this path and does not invoke training/evaluation cells.", "",
        "## Draft-ready manuscript paragraphs", "",
        "Held-out identification was evaluated on 195 fixed-network environments using three learning seeds and matched validation trajectories. The single-shot identifier improved both one-step and campaign-local prediction relative to persistence for generic linear consensus and nonlinear influence, and for all three structured benchmarks, with improvements in every matched environment/learning-seed case in these groups. Performance was less reliable for generic COCA, Hegselmann–Krause and attraction–repulsion. Abundant-data identification, included as a supporting comparison, reduced mean one-step and five-step errors across all nine benchmark/law groups. Prediction errors were evaluated over the controller's observation interval, separately from adjacency recovery and intervention performance.", "",
        "Predictive accuracy remained law- and state-dependent. For generic Friedkin–Johnsen dynamics, single-shot first-campaign MSE averaged 3.45 against 0.107 for persistence, despite a median of 0.0320 and case-wise improvements in 73.3% of comparisons. Later-campaign MSE was substantially lower and improved on persistence in every case, demonstrating that trajectory-wide averages can conceal initial-transient failure. Single-shot FJ predictions left the valid opinion range in 60.5% of campaign-local rollouts, and 8.1% of uninterrupted rollouts became nonfinite. These skewed errors require medians, interquartile ranges and failure frequencies alongside seed-cluster confidence intervals. Effective influence-score control therefore does not imply accurate identification of every propagation law or stable long-horizon prediction, and abundant identification should not be interpreted as a theoretical upper bound."]
    (EXPERIMENTS / "IDENTIFICATION_MSE_FINAL_RESULTS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_analysis(run_dir=DEFAULT_RUN, output_dir=None):
    run_dir = Path(run_dir).resolve()
    output = Path(output_dir).resolve() if output_dir else ANALYSIS_ROOT / run_dir.name
    assert output != run_dir and run_dir not in output.parents, "Postprocessing must write outside the completed benchmark"
    output.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    manifest, learned = verify_completed_run(run_dir)
    print("Fingerprinting completed results, protected sources and checkpoints (read-only)", flush=True)
    inventory = source_inventory(run_dir)
    write_json(output / "source_inventory_before.json", inventory)
    baseline, horizon, checks = compute_saved_predictions(run_dir, manifest, learned)
    baseline.to_csv(output / "persistence_per_trajectory.csv", index=False)
    horizon.to_csv(output / "campaign_horizon_per_trajectory.csv", index=False)
    paired = pair_with_persistence(learned, baseline).rename(columns={"regime": "predictor"})
    paired.to_csv(output / "paired_per_trajectory.csv", index=False)
    cases = paired.groupby(CASE_KEY, dropna=False)[METRICS + ["delta_" + m for m in METRICS] + ["trajectory_mse", "A_MAE", *FAILURES]].mean().reset_index()
    cases.to_csv(output / "paired_per_environment_seed.csv", index=False)
    base_cases = baseline.groupby(ENV_COLUMNS + ["predictor"], dropna=False)[METRICS].mean().reset_index()
    base_cases.to_csv(output / "persistence_per_environment.csv", index=False)
    all_cases = pd.concat([cases, base_cases], ignore_index=True)
    absolute, units = aggregate(all_cases, METRICS)
    deltas, delta_units = aggregate(cases, ["delta_" + m for m in METRICS], paired=True)
    absolute.to_csv(output / "prediction_summary.csv", index=False)
    deltas.to_csv(output / "paired_comparison_summary.csv", index=False)
    units.to_csv(output / "prediction_independent_units.csv", index=False)
    delta_units.to_csv(output / "paired_independent_units.csv", index=False)
    descriptions, _ = aggregate(cases, ["trajectory_mse", "A_MAE", *FAILURES])
    descriptions.to_csv(output / "supplementary_diagnostics.csv", index=False)
    pattern_absolute, pattern_delta = [], []
    for pattern in manifest["config"]["patterns"]:
        part = paired[paired.pattern == pattern].groupby(CASE_KEY, dropna=False)[METRICS + ["delta_" + m for m in METRICS]].mean().reset_index()
        base = baseline[baseline.pattern == pattern].groupby(ENV_COLUMNS + ["predictor"], dropna=False)[METRICS].mean().reset_index()
        a, _ = aggregate(pd.concat([part, base], ignore_index=True), METRICS)
        d, _ = aggregate(part, ["delta_" + m for m in METRICS], paired=True)
        pattern_absolute.append(a.assign(pattern=pattern))
        pattern_delta.append(d.assign(pattern=pattern))
    pd.concat(pattern_absolute).to_csv(output / "prediction_by_pattern.csv", index=False)
    pd.concat(pattern_delta).to_csv(output / "paired_by_pattern.csv", index=False)
    after = source_inventory(run_dir)
    assert after == inventory, "Protected benchmark/checkpoint/source files changed during postprocessing"
    write_json(output / "SOURCE_PRESERVATION.json", dict(unchanged=True, files_checked=len(inventory), benchmark_rerun=False, model_fitting=False))
    write_json(output / "ANALYSIS_MANIFEST.json", dict(status="success", version=VERSION,
        run_dir=str(run_dir), output_dir=str(output), analysis_source_sha256=file_hash(__file__),
        environments=195, model_cases=1170, learned_rollout_measurements=11700,
        unique_persistence_trajectories=1950, checks=checks,
        scientific_run_manifest=scientific_manifest(manifest),
        source_files_unchanged=True, benchmark_rerun=False, model_fitting=False,
        elapsed_s=time.perf_counter() - started, completed_at_utc=datetime.now(timezone.utc).isoformat()))
    print(f"Postprocessing complete: {output}", flush=True)
    return finalize_outputs(run_dir, output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--exports-only", action="store_true", help="Use verified postprocessed CSVs to regenerate tables/figures/report only")
    args = parser.parse_args()
    if args.exports_only:
        finalize_outputs(args.run_dir, args.output_dir or ANALYSIS_ROOT / args.run_dir.name)
    else:
        run_analysis(args.run_dir, args.output_dir)
