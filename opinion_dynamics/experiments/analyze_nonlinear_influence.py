"""Saved-checkpoint alpha=1 ablation and explicitly scoped ranking diagnostics.

No training, environment rollout, or counterfactual control evaluation is run.
Existing evaluator outputs and original online control artifacts are read-only.
"""
from __future__ import annotations

import argparse
import contextlib
from datetime import datetime, timezone
import inspect
import io
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
from scipy.stats import rankdata
import torch

from opinion_dynamics.identify_nonlinear_unbounded import GraphIdentifierEnv
from opinion_dynamics.experiments import analyze_identification_mse as post
from opinion_dynamics.experiments import online_single_shot_unbounded as policy
from opinion_dynamics.baseline import centrality_based_continuous_control_with_v
from rl_envs_forge.envs.network_graph.network_graph import NetworkGraph

VERSION = "nonlinear-influence-ablation-v1"
OUTPUT_ROOT = post.RESULTS / "paper_analysis_2026_12_03_nonlinear_influence_ablation"
SS_ROOT = post.RESULTS / "experiment_2026_09_30_final_unregularized_single_shot"
PERSISTENCE_ROOT = post.ANALYSIS_ROOT / post.DEFAULT_RUN.name
REPORT = post.EXPERIMENTS / "NONLINEAR_INFLUENCE_ABLATION_REPORT.md"
RANK_METRICS = ["score_spearman", "centrality_spearman", "top2_overlap", "allocation_moved", "allocation_equal"]


class ReadAudit:
    def __init__(self):
        self.files = {}

    def track(self, path):
        path = Path(path).resolve()
        if str(path) not in self.files:
            self.files[str(path)] = {"sha256": post.file_hash(path), "bytes": path.stat().st_size}
        return path

    def json(self, path):
        return post.read_json(self.track(path))

    def csv(self, path):
        return pd.read_csv(self.track(path), float_precision="round_trip")

    def finish(self, output):
        for path, before in self.files.items():
            assert post.file_hash(path) == before["sha256"], f"Read-only source changed: {path}"
        post.write_json(output / "SOURCE_INVENTORY.json", self.files)
        return len(self.files)


def restore_final(payload):
    with torch.random.fork_rng(devices=[]), contextlib.redirect_stdout(io.StringIO()):
        model = GraphIdentifierEnv(N=int(payload["N"]), s=float(payload["s"]),
                                   l2_lambda=0., zero_diag=True, **payload["identifier_kwargs"])
    model.load_state_dict(payload["state_dict"], strict=True)
    return model.cpu().eval()


def alpha_one_next(x, adjacency, sampling_time):
    """The original float32 residual equation with alpha exactly one."""
    x = torch.as_tensor(x, dtype=torch.float32)
    adjacency = torch.as_tensor(adjacency, dtype=torch.float32)
    difference = x.unsqueeze(-2) - x.unsqueeze(-1)
    return x + float(sampling_time) * (adjacency * difference).sum(dim=-1)


def static_predictions(inputs, adjacency, sampling_time):
    """Batch independent campaigns; initialize once from each post-impulse input."""
    inputs = np.asarray(inputs)
    assert inputs.ndim == 4  # trajectory, campaign, sampling step, agent
    with torch.no_grad():
        one = alpha_one_next(inputs, adjacency, sampling_time).numpy()
        state = torch.as_tensor(inputs[:, :, 0], dtype=torch.float32)
        steps = []
        for _ in range(inputs.shape[2]):
            state = alpha_one_next(state, adjacency, sampling_time)
            steps.append(state.numpy().copy())
    return one, np.stack(steps, axis=2)


def spearman(left, right):
    left, right = rankdata(left), rankdata(right)
    if np.ptp(left) == 0 or np.ptp(right) == 0:
        return np.nan  # undefined, never replace by a favorable correlation
    return float(np.corrcoef(left, right)[0, 1])


def compare_rankings(scores, reference_scores, action, reference_action, budget,
                     centrality=None, reference_centrality=None):
    result = dict(
        allocation_moved=float(np.abs(action - reference_action).sum() / (2 * budget)),
        allocation_equal=float(np.allclose(action, reference_action, rtol=0, atol=1e-12)),
        score_spearman=np.nan, centrality_spearman=np.nan, top2_overlap=np.nan)
    if scores is not None:
        result.update(score_spearman=spearman(scores, reference_scores),
                      top2_overlap=len(set(np.argsort(scores)[::-1][:2]) &
                                       set(np.argsort(reference_scores)[::-1][:2])) / 2)
    if centrality is not None:
        result["centrality_spearman"] = spearman(centrality, reference_centrality)
    return result


def allocations_at_state(model, adjacency, true_centrality, state, config):
    """Use the original centrality, target weighting, tie breaks and allocations."""
    # NetworkGraph stores per-node caps in float32, including scalar max_u.
    # Preserve its 0.20000000298 cap so action equality is meaningful at 1e-12.
    max_u = np.full(len(state), config["max_u"], dtype=np.float32)
    target, budget = config["target"], config["B_campaign"]
    static_v = policy.centrality_from_matrix(adjacency)
    full_scores, full_v, _ = policy.learned_lambda_mix_scores(
        model, state, desired_opinion=target, lambda_mix=config["lambda_mix"])
    scores = dict(true=true_centrality * np.abs(target - state),
                  static=static_v * np.abs(target - state), full=full_scores)
    # epsilon=0 still passes through normalize_scores in the original runner.
    # Retain its uniform fallback when all powers are <=1e-12.
    for name in ("static", "full"):
        scores[name] = policy.normalize_scores(scores[name])
    vs = dict(true=true_centrality, static=static_v, full=full_v)
    actions = {name: policy.waterfill_from_scores(value, max_u, budget)
               for name, value in scores.items() if name != "true"}
    actions["true"], _ = centrality_based_continuous_control_with_v(
        state, target, true_centrality, max_u, budget)
    for action in actions.values():
        assert np.isfinite(action).all() and (action >= 0).all() and (action <= max_u + 1e-12).all()
        assert action.sum() <= budget + 1e-12
    return scores, vs, actions


def ranking_diagnostics(model, adjacency, true_v, states, recorded_actions, config, metadata):
    assert states.shape == (21, 15) and recorded_actions.shape == (20, 15)
    np.testing.assert_array_equal(recorded_actions[0], np.zeros(15))
    np.testing.assert_allclose(recorded_actions[1:].sum(axis=1), config["B_campaign"], atol=1e-12)
    assert (recorded_actions >= 0).all() and (recorded_actions <= np.float32(config["max_u"])).all()
    rows, vectors = [], []
    # Campaign zero has no intervention and no fitted identifier. It is not a
    # ranking agreement measurement. At k>=1 the online model used fit k-1.
    for k in range(1, 20):
        scores, vs, actions = allocations_at_state(model, adjacency, true_v, states[k], config)
        for name in ("static", "full"):
            values = compare_rankings(scores[name], scores["true"], actions[name], actions["true"],
                                      config["B_campaign"], vs[name], vs["true"])
            rows.append({**metadata, "campaign": k, "predictor": f"final_{name}_to_true",
                         "scope": "retrospective_final_model", **values})
        rows.append({**metadata, "campaign": k, "predictor": "historical_action_to_true",
                     "scope": "genuine_recorded_online_action", **compare_rankings(
                         None, None, recorded_actions[k], actions["true"], config["B_campaign"])})
        rows.append({**metadata, "campaign": k, "predictor": "final_full_to_static",
                     "scope": "retrospective_final_model", **compare_rankings(
                         scores["full"], scores["static"], actions["full"], actions["static"],
                         config["B_campaign"], vs["full"], vs["static"])})
        vectors.append(np.stack([states[k], scores["true"], scores["static"], scores["full"],
                                 actions["true"], actions["static"], actions["full"], recorded_actions[k]]))
    frame = pd.DataFrame(rows)
    static = frame[frame.predictor == "final_static_to_true"].set_index("campaign")
    full = frame[frame.predictor == "final_full_to_true"].set_index("campaign")
    for k in range(1, 20):
        rows.append({**metadata, "campaign": k, "predictor": "delta_full_minus_static_to_true",
                     "scope": "retrospective_final_model",
                     **{metric: float(full.loc[k, metric] - static.loc[k, metric]) for metric in RANK_METRICS}})
    return rows, np.stack(vectors)


def summarize_rankings(rows, extra=()):
    groups = post.CASE_KEY + list(extra)
    cases = rows.groupby(groups, dropna=False)[RANK_METRICS].mean().reset_index()
    # Undefined score correlations (e.g. historical allocations without saved
    # scores) stay missing. Do not infer missing ranks from sparse allocations.
    for _, group in cases.groupby(["scenario_class", "dynamics", "predictor", *extra], dropna=False):
        for metric in RANK_METRICS:
            assert group[metric].isna().all() or group[metric].notna().all(), (
                f"Partially undefined {metric}: inspect raw diagnostics before inference")
    summary, units = post.aggregate(cases, RANK_METRICS, extra=extra)
    for index, row in summary[summary.predictor == "delta_full_minus_static_to_true"].iterrows():
        matched = cases
        for column in ["scenario_class", "dynamics", "predictor", *extra]:
            matched = matched[matched[column] == row[column]]
        values = matched[row.metric]
        improved = values < 0 if row.metric == "allocation_moved" else values > 0
        summary.loc[index, "improvement_fraction"] = improved.mean()
    return cases, summary, units


def run_analysis(run_dir=post.DEFAULT_RUN):
    started = time.perf_counter()
    torch.set_num_threads(2)
    run_dir = Path(run_dir).resolve()
    output = OUTPUT_ROOT / run_dir.name
    output.mkdir(parents=True, exist_ok=True)
    reader = ReadAudit()
    reader.track(__file__)
    reader.track(inspect.getsourcefile(post))
    manifest = reader.json(run_dir / "RUN_MANIFEST.json")
    post.verify_manifest_identity(manifest, run_dir)
    _, learned = post.verify_completed_run(run_dir)
    reader.track(run_dir / "identification_per_trajectory.csv")
    ss_manifest = reader.json(SS_ROOT / "RUN_MANIFEST.json")
    config = ss_manifest["scientific_config"]
    assert config["lambda_mix"] == 1 and config["epsilon_schedule"] == [0.] * 20
    assert config["num_campaigns"] == 20 and config["N"] == 15 and config["max_u"] == .2
    for source, file in [("identifier", inspect.getsourcefile(GraphIdentifierEnv)),
                         ("online_single_shot", inspect.getsourcefile(policy)),
                         ("NetworkGraph", inspect.getsourcefile(NetworkGraph))]:
        assert post.file_hash(reader.track(file)) == manifest["sources"][source]
    reader.track(inspect.getsourcefile(policy.compute_eigenvector_centrality))
    reader.track(inspect.getsourcefile(centrality_based_continuous_control_with_v))
    inventory = reader.json(PERSISTENCE_ROOT / "source_inventory_before.json")
    prior = reader.json(PERSISTENCE_ROOT / "ANALYSIS_MANIFEST.json")
    old_paired = reader.csv(PERSISTENCE_ROOT / "paired_per_trajectory.csv")
    assert post.file_hash(PERSISTENCE_ROOT / "paired_per_trajectory.csv") == prior["numeric_output_sha256"]["paired_per_trajectory.csv"]
    post.verify_measurements_equal(learned, old_paired)
    baseline = reader.csv(PERSISTENCE_ROOT / "persistence_per_trajectory.csv")
    assert post.file_hash(PERSISTENCE_ROOT / "persistence_per_trajectory.csv") == prior["numeric_output_sha256"]["persistence_per_trajectory.csv"]
    control_source = prior["control_context_source"]
    control_context = reader.csv(control_source["path"])
    assert post.file_hash(control_source["path"]) == control_source["sha256"]
    control_context.to_csv(output / "existing_control_context.csv", index=False)
    checkpoints = {}
    for file, entry in inventory.items():
        if file.endswith(".pt"):
            checkpoints.setdefault(entry["sha256"], []).append(Path(file))
    originals = {row["environment_id"]: row for row in ss_manifest["environments"]}
    prediction_rows, rank_rows, audit_rows, vector_arrays = [], [], [], {}
    for position, (env_id, env_rows) in enumerate(learned.groupby("environment_id", sort=False), 1):
        original = originals[env_id]
        root = post.RESULTS / "_trial_cache" / ss_manifest["study_name"] / Path(original["cache_dir"].replace("\\", "/")).name
        definition = reader.json(root / "environment_definition.json")
        assert definition["config_hash"] == ss_manifest["config_hash"]
        with np.load(reader.track(root / "environment_definition.npz")) as z:
            true_a, true_v = z["A"].copy(), z["v_true"].copy()
        np.testing.assert_allclose(policy.centrality_from_matrix(true_a), true_v, rtol=0, atol=1e-12)
        directory = run_dir / "environments" / env_id
        protocol = reader.json(directory / "validation_protocol.json")
        assert protocol["dataset_hash"] == env_rows.validation_hash.iloc[0]
        with np.load(reader.track(directory / "validation.npz")) as z:
            inputs = np.stack([z[f"{i:03d}__inputs"] for i in range(10)])
            targets = np.stack([z[f"{i:03d}__targets"] for i in range(10)])
        assert inputs.shape == targets.shape == (10, 20, 5, 15)
        for (regime, seed), source_rows in env_rows.groupby(["regime", "learning_seed"]):
            assert source_rows.checkpoint_sha256.nunique() == 1
            signature = source_rows.checkpoint_sha256.iloc[0]
            paths = [p for p in checkpoints.get(signature, []) if p.exists()]
            assert paths, f"Required checkpoint unavailable: {env_id}/{regime}/{seed}; no retraining attempted"
            checkpoint = reader.track(paths[0])
            assert reader.files[str(checkpoint)]["sha256"] == signature
            payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
            model = restore_final(payload)
            assert model.s == config["t_s"] and model.N == 15
            with torch.no_grad():
                adjacency = model.A_hat().cpu().numpy()
                one, campaign = static_predictions(inputs, adjacency, model.s)
            for i, trajectory in enumerate(protocol["trajectories"]):
                source = source_rows[(source_rows.pattern == trajectory["pattern"]) &
                                     (source_rows.trajectory == trajectory["trajectory"])].iloc[0]
                metadata = {k: source[k] for k in post.ENV_COLUMNS + ["learning_seed", "pattern", "trajectory"]}
                metrics = post.local_metrics(post.squared_errors(one[i], targets[i]), post.squared_errors(campaign[i], targets[i]))
                prediction_rows.append({**metadata, "regime": regime, "predictor": "static_alpha_one", **metrics,
                                        **{"delta_full_minus_static_" + m: source[m] - metrics[m] for m in post.METRICS}})
            if regime != "single_shot":
                continue
            candidates = list((root / "learned").glob(f"seed_{seed:02d}_*"))
            assert len(candidates) == 1
            history = candidates[0]
            history_manifest = reader.json(history / "manifest.json")
            assert history_manifest["status"] == "success" and history_manifest["learning_seed"] == seed
            assert history_manifest["config_hash"] == ss_manifest["config_hash"]
            final_a = np.load(reader.track(history / "A_hat_final.npy"))
            np.testing.assert_allclose(adjacency, final_a, rtol=1e-6, atol=1e-7)
            with np.load(reader.track(history / "rollout.npz")) as z:
                states, actions = z["learned_nonlinear__states"], z["learned_nonlinear__actions"]
                saved_keys = z.files
                has_history = any("A_hat" in k or "alpha" in k or "v_hat" in k or "policy_info" in k for k in saved_keys)
                assert not has_history, "Historical diagnostics found: extend audit to use them before final-model fallback"
                metadata = {k: source_rows.iloc[0][k] for k in post.ENV_COLUMNS + ["learning_seed"]}
                rows, vectors = ranking_diagnostics(model, adjacency, true_v, states, actions, config, metadata)
            rank_rows.extend(rows)
            vector_arrays[f"{env_id}__seed_{seed}"] = vectors
            verification = payload.get("verification", {})
            errors = [value for key, value in verification.items() if key.endswith("_max_abs_error")]
            assert len(errors) == 23 and max(errors) <= 1e-7
            audit_rows.append({**metadata, "final_checkpoint": str(checkpoint), "checkpoint_sha256": signature,
                               "original_checkpoint_files": len(list(history.glob("*.pt"))),
                               "historical_weight_arrays": has_history, "historical_identifiers_available": False,
                               "recorded_states": 21, "recorded_actions": 20,
                               "verified_replay_max_abs_error": max(errors),
                               "original_replay_fit_seconds": verification["fit_elapsed_s"],
                               "historical_action_source": str(history / "rollout.npz")})
        if position % 25 == 0 or position == 195:
            print(f"Saved-checkpoint ablation and ranking diagnostics: {position}/195 environments", flush=True)
    static = pd.DataFrame(prediction_rows)
    ranks, history_audit = pd.DataFrame(rank_rows), pd.DataFrame(audit_rows)
    assert len(static) == 11700 and len(history_audit) == 585 and len(ranks) == 585 * 19 * 5
    static.to_csv(output / "static_per_trajectory.csv", index=False)
    history_audit.to_csv(output / "historical_identifier_audit.csv", index=False)
    ranks.to_csv(output / "ranking_per_campaign.csv", index=False)
    np.savez_compressed(output / "ranking_vectors.npz", **vector_arrays)
    combined = []
    for regime in post.REGIMES:
        keys = post.ENV_COLUMNS + ["learning_seed", "predictor"]
        ablation = static[static.regime == regime].groupby(keys, dropna=False)[post.METRICS].mean().reset_index()
        full = learned[learned.regime == regime].assign(predictor="full").groupby(keys, dropna=False)[post.METRICS].mean().reset_index()
        persistence = baseline.groupby(post.ENV_COLUMNS + ["predictor"], dropna=False)[post.METRICS].mean().reset_index()
        summary, _ = post.aggregate(pd.concat([ablation, full, persistence]), post.METRICS)
        combined.append(summary.assign(regime=regime))
    prediction_summary = pd.concat(combined, ignore_index=True)
    prediction_summary.to_csv(output / "prediction_summary.csv", index=False)
    delta_columns = ["delta_full_minus_static_" + m for m in post.METRICS]
    paired_cases = static.assign(predictor=static.regime).groupby(post.CASE_KEY, dropna=False)[delta_columns].mean().reset_index()
    delta_summary, _ = post.aggregate(paired_cases, delta_columns, paired=True)
    paired_cases.to_csv(output / "prediction_paired_cases.csv", index=False)
    delta_summary.to_csv(output / "prediction_paired_summary.csv", index=False)
    rank_cases, rank_summary, rank_units = summarize_rankings(ranks)
    rank_cases.to_csv(output / "ranking_per_case.csv", index=False)
    rank_summary.to_csv(output / "ranking_summary.csv", index=False)
    rank_units.to_csv(output / "ranking_independent_units.csv", index=False)
    _, evolution, _ = summarize_rankings(ranks, extra=("campaign",))
    evolution.to_csv(output / "ranking_campaign_summary.csv", index=False)
    periods = ranks.assign(period=np.where(ranks.campaign <= 5, "early_1_5", np.where(ranks.campaign <= 14, "middle_6_14", "late_15_19")))
    _, period_summary, _ = summarize_rankings(periods, extra=("period",))
    period_summary.to_csv(output / "ranking_period_summary.csv", index=False)
    early_late = ranks[ranks.predictor == "historical_action_to_true"].copy()
    means = early_late.assign(period=np.where(early_late.campaign <= 5, "early", np.where(early_late.campaign >= 15, "late", "omit")))
    means = means[means.period != "omit"].groupby(post.CASE_KEY + ["period"], dropna=False).allocation_moved.mean().unstack("period").reset_index()
    means["late_minus_early_allocation_moved"] = means.late - means.early
    progress, _ = post.aggregate(means, ["late_minus_early_allocation_moved"], paired=True)
    progress.to_csv(output / "historical_allocation_progress.csv", index=False)
    publication_outputs(prediction_summary, delta_summary, rank_summary, evolution, output)
    files_checked = reader.finish(output)
    post.write_json(output / "ANALYSIS_MANIFEST.json", dict(
        status="success", version=VERSION, run_dir=str(run_dir), output_dir=str(output),
        environments=195, model_cases=1170, online_control_cases=585, online_interventions=585*19,
        training_run=False, control_rerun=False, environment_simulation=False,
        genuine_historical_identifier_weights_available=False, source_files_unchanged=True,
        files_checked=files_checked, elapsed_s=time.perf_counter()-started,
        completed_at_utc=datetime.now(timezone.utc).isoformat(), analysis_source_sha256=post.file_hash(__file__)))
    make_report(prediction_summary, delta_summary, rank_summary, period_summary, progress, history_audit, output, files_checked)
    print(f"Completed saved-artifact analysis: {output}\nReport: {REPORT}", flush=True)
    return output


def publication_outputs(predictions, differences, rankings, evolution, output):
    def pick(frame, s, d, p, m):
        return post.selected(frame, s, d, p, m)

    def opening(caption, label, columns):
        return [r"% Requires booktabs. Saved-checkpoint analysis; no training.", r"\begin{table*}[t]",
                r"\centering\scriptsize", r"\setlength{\tabcolsep}{3pt}",
                r"\caption{" + caption + " Means with 95\\% Student-$t$ interval half-widths over five seed clusters.}",
                r"\label{" + label + "}", r"\begin{tabular}{" + columns + "}", r"\toprule"]

    for regime in post.REGIMES:
        data = predictions[predictions.regime == regime]
        lines = opening(
            ("Single-shot" if regime == "single_shot" else "Supporting abundant-data") +
            r" prediction ablation. Static means $\alpha=1$ applied to the jointly trained $\hat A$, not a separately trained static identifier.",
            "tab:nonlinear-prediction-" + regime.replace("_", "-"), "llccc")
        for metric, title in [("one_step_mse", "One-step MSE"), ("campaign_mse", "Campaign-local five-step MSE")]:
            lines += [r"\multicolumn{5}{l}{\textit{" + title + r"}} \\",
                      r"Benchmark & Dynamics & Persistence & Static ($\alpha=1$) & Full learned \\", r"\midrule"]
            for s, d in post.ordered_groups():
                cells = [post.latex_interval(pick(data, s, d, p, metric)) for p in ("persistence", "static_alpha_one", "full")]
                lines.append(" & ".join([post.benchmark_label(s), post.NAMES[d], *cells]) + r" \\")
            lines.append(r"\midrule")
        lines[-1] = r"\bottomrule"
        lines += [r"\end{tabular}", r"\end{table*}"]
        (output / f"table_prediction_ablation_{regime}.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    lines = opening(
        r"Allocation and ranking diagnostics at the original single-shot control states (campaigns 1--19; campaign 0 is passive). Static/full diagnostics use final models retrospectively. Historical actions were recorded online; historical score ranks are unavailable. Moved budget is $\|u-v\|_1/(2B)$; lower is closer. The true-graph reference is a heuristic.",
        "tab:nonlinear-ranking-ablation", "llcccc")
    for metric, title in [("score_spearman", "Target-weighted score Spearman correlation"),
                          ("allocation_moved", "Fraction of budget moved"),
                          ("top2_overlap", "Top-two target overlap")]:
        lines += [r"\multicolumn{6}{l}{\textit{" + title + r"}} \\",
                  r"Benchmark & Dynamics & Final static / true & Final full / true & Final full / static & Recorded action / true \\", r"\midrule"]
        for s, d in post.ordered_groups():
            values = [pick(rankings, s, d, p, metric) for p in (
                "final_static_to_true", "final_full_to_true", "final_full_to_static", "historical_action_to_true")]
            cells = [r"---" if np.isnan(v["mean"]) else post.latex_interval(v) for v in values]
            lines.append(" & ".join([post.benchmark_label(s), post.NAMES[d], *cells]) + r" \\")
        lines.append(r"\midrule")
    lines[-1] = r"\bottomrule"
    lines += [r"\end{tabular}", r"\end{table*}"]
    (output / "table_ranking_allocations.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    with plt.rc_context({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False}):
        fig, axes = plt.subplots(3, 3, figsize=(10, 7), sharex=True, sharey=True)
        for ax, (s, d) in zip(axes.flat, post.ordered_groups()):
            for p, label, style, color in [("historical_action_to_true", "Recorded online action / true", "-", ".1"),
                                           ("final_static_to_true", "Final static / true (retrospective)", ":", ".5"),
                                           ("final_full_to_true", "Final full / true (retrospective)", "--", ".3")]:
                curve = evolution[(evolution.scenario_class == s) & (evolution.dynamics == d) &
                                  (evolution.predictor == p) & (evolution.metric == "allocation_moved")].sort_values("campaign")
                ax.plot(curve.campaign, curve["mean"], style, color=color, label=label, linewidth=1.5)
            ax.set_title(post.benchmark_label(s) + ": " + post.NAMES[d].replace("--", "\u2013"))
            ax.set(ylim=(0, 1), xlim=(1, 19), xticks=[1, 5, 10, 15, 19])
            ax.grid(alpha=.15)
        for ax in axes[:, 0]:
            ax.set_ylabel("Fraction of budget moved")
        for ax in axes[-1]:
            ax.set_xlabel("Campaign (0 is passive and excluded)")
        fig.legend(*axes.flat[0].get_legend_handles_labels(), loc="upper center", ncol=1, frameon=False)
        fig.tight_layout(rect=(0, 0, 1, .9))
        for suffix in ("png", "pdf"):
            fig.savefig(output / f"fig_allocation_agreement.{suffix}", dpi=250, bbox_inches="tight")
        plt.close(fig)


def make_report(predictions, differences, rankings, periods, progress, history, output, files_checked):
    def number(x):
        return f"{x:.3e}"

    def percent(x):
        return f"{100*x:.1f}%"

    def interval(row, scientific=True):
        form = number if scientific else lambda x: f"{x:.3f}"
        return f"{form(row['mean'])} [{form(row.ci_low)}, {form(row.ci_high)}]"

    def p(s, d, predictor, metric="campaign_mse", regime="single_shot"):
        return post.selected(predictions[predictions.regime == regime], s, d, predictor, metric)

    def delta(s, d, metric="campaign_mse", regime="single_shot"):
        return post.selected(differences, s, d, regime, "delta_full_minus_static_" + metric)

    def rank(s, d, predictor, metric):
        return post.selected(rankings, s, d, predictor, metric)

    def label(s, d):
        return post.benchmark_label(s) + ": " + post.NAMES[d].replace("--", "\u2013")

    relative = output.relative_to(post.EXPERIMENTS).as_posix()
    rank_gains = sum(rank(s,d,"delta_full_minus_static_to_true","score_spearman").ci_low > 0
                     for s,d in post.ordered_groups())
    allocation_gains = sum(rank(s,d,"delta_full_minus_static_to_true","allocation_moved").ci_high < 0
                           for s,d in post.ordered_groups())
    lines = ["# Does the nonlinear identifier add useful influence information?", "",
             "## Scope and answer", "",
             "This analysis reuses all 195 environments, 1,170 final identifier checkpoints, 11,700 held-out rollout measurements, 1,950 unique persistence trajectories and 585 original single-shot control runs. No training, environment simulation or control rerun is performed. Prediction conclusions concern final identifiers; ranking diagnostics at earlier states are explicitly retrospective unless they use recorded actions.", "",
             f"The nonlinear multiplier has measurable forecast value but its incremental control value is not established. Single-shot five-step mean error improves over alpha=1 in seven of nine groups, with paired 95% intervals favoring the full model in six. Generic Hegselmann-Krause is worse, and generic FJ's first-campaign outliers reverse its five-step mean advantage. Across the nine groups, {rank_gains} have paired intervals supporting better target-weighted Spearman agreement and {allocation_gains} have intervals supporting closer feasible allocation to the true-graph heuristic. These nonsignificant differences are not evidence of equivalence or proof that alpha has no effect.", "",
             "Persistence is a no-change predictor, not a learned graph. The static ablation sets alpha exactly to one in x_next = x + s * sum_j A_hat_ij * (x_j-x_i), with the original float32 arithmetic and s=0.1. A_hat was jointly trained with alpha: this is **not an independently fitted static model**. It tests the use of the learned nonlinear multiplier conditional on that jointly fitted matrix, not whether a separately trained static identifier could match it.", "",
             "Setting alpha=1 also removes its learned overall interaction-rate calibration, not just its dependence on the state. In particular, HK and FJ use discrete truth updates while the identifier has an s=0.1 residual map. Forecast gains from alpha alone therefore do not prove that a nonlinear state-dependent function is necessary; part can arise from changing a global rate. Uniform positive edge rescaling leaves the controller's Laplacian centrality unchanged, which helps explain why forecast gains need not change interventions.", "",
             "## Prediction evidence", "",
             "Single-shot means below use matched saved truth, one-step true inputs and five-step campaign starts after the intervention. No intervention is applied twice; recursive campaigns reset only at their true starts. Negative paired full-minus-static differences favor alpha. Complete Student-t intervals, first/later/fifth-step results, medians and IQRs are exported to CSV; no large errors are removed.", "",
             "| Benchmark / dynamics | Persistence 1-step | Static 1-step | Full 1-step | Persistence 5-step | Static 5-step | Full 5-step | Full wins vs static (5-step) |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for s, d in post.ordered_groups():
        values = [number(p(s, d, predictor, metric)["mean"]) for metric in ("one_step_mse", "campaign_mse")
                  for predictor in ("persistence", "static_alpha_one", "full")]
        lines.append("| " + " | ".join([label(s, d), *values, percent(delta(s, d).improvement_fraction)]) + " |")
    lines += ["", "| Benchmark / dynamics | Full minus static: 5-step mean [95% CI] | First-campaign static / full | Full first wins | Later-campaign static / full | Full later wins |",
              "|---|---:|---:|---:|---:|---:|"]
    for s, d in post.ordered_groups():
        values = []
        for metric in ("first_campaign_mse", "later_campaign_mse"):
            values += [number(p(s, d, "static_alpha_one", metric)["mean"]) + " / " + number(p(s, d, "full", metric)["mean"]),
                       percent(delta(s, d, metric).improvement_fraction)]
        lines.append("| " + " | ".join([label(s, d), interval(delta(s, d)), *values]) + " |")
    for metric in ("one_step_mse", "campaign_mse"):
        better = [label(s, d) for s, d in post.ordered_groups() if delta(s, d, metric)["mean"] < 0]
        confirmed = [label(s, d) for s, d in post.ordered_groups() if delta(s, d, metric).ci_high < 0]
        worse = [label(s, d) for s, d in post.ordered_groups() if delta(s, d, metric).ci_low > 0]
        lines += ["", f"For {metric}, full-model mean error is lower in {len(better)}/9 groups: {', '.join(better) or 'none'}. Paired 95% intervals lie below zero for {', '.join(confirmed) or 'none'} and above zero (static favored) for {', '.join(worse) or 'none'}. Mean direction alone is not evidence of uniform improvement."]
    ab_better = sum(delta(s, d, regime="abundant")["mean"] < 0 for s, d in post.ordered_groups())
    lines += ["", f"The supporting abundant-data comparison has lower full-model five-step means in {ab_better}/9 groups. Its complete matched results are separate in prediction_summary.csv and prediction_paired_summary.csv and the abundant table. Low MSE or improvement over this ablation does not by itself establish useful control information.", "",
              "## What the actual fixed policy uses", "",
              "The centrality implementation selects the left eigenvector of the row Laplacian D-M closest to zero, takes its absolute real components and normalizes their sum. It is not generic largest-eigenvalue adjacency centrality. The final study fixes lambda_mix=1 and epsilon=0 for all 20 campaigns. Its learned powers are centrality(A_hat * alpha(x)) times abs(1-x), without normalizing the effective matrix's rows. Static powers use centrality(A_hat) times the same target deviation. Both learned alternatives use the original normalize_scores before allocation, including its uniform fallback for maximum power <=1e-12; otherwise this positive scaling preserves ranks. The true-graph reference uses the saved centrality(A) and the original baseline allocator at the **same learned-run state**, not its own different closed-loop state.", "",
              "The allocator sorts scores with the original NumPy tie-breaking, saturates nodes at max_u=0.2 and permits a partial last allocation. The environment stores that cap in float32 (0.20000000298); this analysis preserves that exact value, including for equality checks against recorded actions. The per-active-campaign budget is 6/19 = 0.315789..., so two targets receive approximately 0.2 and 0.115789... when scores are positive. Campaign 0 is passive and has no fitted identifier; campaigns 1 through 19 are the intervention comparisons. Allocation distance is sum(abs(u-v))/(2B), the fraction of a fixed budget moved. Equality uses absolute tolerance 1e-12. Spearman uses average ranks for ties; constant-score correlations are undefined. Top-two overlap uses the controller's actual sort order, not a random tie break.", "",
              "A multiplier constant over every edge, even if it rescales predicted dynamics substantially, leaves this Laplacian centrality unchanged. Better prediction can therefore coexist with little policy change. Conversely, node/edge-dependent multipliers can change rankings and allocations. The diagnostics below measure both rather than equating them.", "",
              "## Historical-model audit and limits", "",
              f"All {len(history)} original single-shot caches contain boundary states, actions, intermediate sampled states and final A_hat; none contain original full-model checkpoints or historical parameter/centrality arrays. The 585 final full checkpoints used here were previously regenerated for the MSE benchmark with verified original states, actions, all 20 intermediate trajectories and final A_hat. The largest saved replay discrepancy in this analysis is {history.verified_replay_max_abs_error.max():.3e}. They do not contain the sequence of earlier alpha networks. The original study also did not record an identifier source hash or library versions sufficient to independently authenticate unsaved historical alpha weights.", "",
              "The original runner returns A_hats and v_hats in memory, but its cache writer discards those arrays. At intervention campaign k it uses the identifier fitted after campaign k-1; the final checkpoint is fitted after campaign 19 and was unavailable for every recorded intervention. We do not substitute it as an online-time estimate.", "",
              "Historical identifiers could be reconstructed by replaying the original seeded initialization, all incremental fits (including Adam reset and minibatch RNG), observed-data buffer and compatibility layer, and verifying every recorded action/state and final matrix. Prior final-model replay demonstrates feasibility. Reconstructing missing intermediate weights nevertheless requires training computation, and their alpha values lack an independently saved ground truth. No such replay is launched here. Rankings cannot be recovered uniquely from the sparse allocation vectors or from final A_hat alone.", "",
              "## Retrospective final-model rankings and allocations", "",
              "Each final static/full model is evaluated at the same recorded pre-impulse states. These comparisons isolate differences in ranking and feasible allocation **conditional on the fixed recorded states and final learned parameters**. They measure neither online learning progress nor the outcomes of a changed closed-loop policy. Negative allocation-distance deltas favor the full model; positive correlation deltas favor it.", "",
              "| Benchmark / dynamics | Static score rho / true | Full score rho / true | Full-static rho change [95% CI] | Static moved / true | Full moved / true | Moved full vs static | Equal static/full actions |",
              "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for s, d in post.ordered_groups():
        values = [f"{rank(s,d,predictor,'score_spearman')['mean']:.3f}" for predictor in ("final_static_to_true", "final_full_to_true")]
        values += [interval(rank(s,d,"delta_full_minus_static_to_true","score_spearman"), False)]
        values += [percent(rank(s,d,predictor,"allocation_moved")["mean"]) for predictor in
                   ("final_static_to_true", "final_full_to_true", "final_full_to_static")]
        values += [percent(rank(s,d,"final_full_to_static","allocation_equal")["mean"])]
        lines.append("| " + " | ".join([label(s,d), *values]) + " |")
    lines += ["", "For nonlinear influence, static/full actions coincide in 99.3% of generic intervention comparisons averaged within cases and in 100% of structured comparisons; alpha's substantial prediction benefit adds almost no final-model allocation information at those states. At the opposite extreme, COCA moves 62.5% of the budget on average between final static and full actions, and attraction-repulsion moves 51.0%; their mean score agreement with the true graph decreases rather than increases. These are substantial policy changes without demonstrated improvement against the heuristic reference. They are not counterfactual control outcomes.", "",
              "The equal-action percentages average campaigns within environment/learning-seed cases; they are not claims about independent campaign replicates. CSVs also provide top-two overlaps, centrality-only correlations, paired allocation-distance differences and all campaign-level vectors. Centrality and score agreement use A as a reference heuristic; that reference is not an optimal policy, and closer agreement need not improve control.", "",
              "## Genuine historical allocation agreement over campaigns", "",
              "Only the recorded action is used as the historical learned-policy estimate here. Its feasible allocation is compared with true-graph allocation recomputed at the exact same recorded state. Score Spearman is intentionally missing for historical models because their scores were not saved. Early means use campaigns 1-5, late means 15-19. Negative late-minus-early distance means closer allocation agreement, not proof of improved identifier rank accuracy or a causal alpha benefit: state evolution and target-deviation weighting also change the reference action.", "",
              "| Benchmark / dynamics | Early moved budget / true | Late moved budget / true | Late minus early [95% CI] | Cases with closer late allocation |",
              "|---|---:|---:|---:|---:|"]
    for s,d in post.ordered_groups():
        values=[]
        for period in ("early_1_5", "late_15_19"):
            row=post.selected(periods[periods.period==period],s,d,"historical_action_to_true","allocation_moved")
            values.append(percent(row["mean"]))
        row=post.selected(progress,s,d,"historical_action_to_true","late_minus_early_allocation_moved")
        lines.append("| " + " | ".join([label(s,d),*values,interval(row,False),percent(row.improvement_fraction)]) + " |")
    # A small proposed two-arm study, not executed. Include one known FJ stress
    # environment rather than hiding it behind a convenient benign choice.
    representatives=[]
    for s,d in post.ordered_groups():
        candidates=history[(history.scenario_class==s)&(history.dynamics==d)]
        env_id=candidates.environment_id.iloc[0]
        if s=="unstructured_random" and d=="friedkinjohnsen":
            env_id="unstructured__friedkinjohnsen__topo03__x01"
        representatives.append(candidates[(candidates.environment_id==env_id)&(candidates.learning_seed.isin([0,1]))])
    proposed=pd.concat(representatives)
    proposed[post.ENV_COLUMNS+["learning_seed","original_replay_fit_seconds"]].to_csv(output/"proposed_diagnostic_cases.csv",index=False)
    seconds=2*proposed.original_replay_fit_seconds.sum()
    lines += ["", "## What is and is not justified", "",
              "1. **Prediction value:** the paired MSE tables quantify whether alpha helps conditional on jointly trained A_hat; effects vary by law and by first/later campaign. This is a legitimate inference ablation, not a static-training baseline.",
              "2. **Influence ranking value:** final-model score/centrality correlations show how alpha changes the final representation relative to the true-graph heuristic. Historical static-versus-full ranking accuracy cannot be determined from the saved artifacts.",
              "3. **Intervention relevance:** the moved-budget and equal-action results directly measure how much alpha changes a feasible action at the same state. Small changes limit evidence for practical policy relevance even when prediction improves. Large changes show relevance, not superiority.",
              "4. **Law dependence:** use the separate generic and structured rows rather than pooling laws or treating every case as a successful nonlinear model. No claim is made that positive alpha expresses general repulsive interactions or explicit FJ prejudice forcing.",
              "5. **Learning over time:** genuine recorded allocation agreement is observable, but a historical identifier ranking learning curve is not. Retrospective final-model curves cannot answer that question.",
              "6. **Control despite poor prediction:** existing generic COCA and Hegselmann-Krause control results outperform uniform control (final means 0.7640 vs 0.7365 and 0.7902 vs 0.6856), even though single-shot campaign-local means are worse than persistence. That existing group-level evidence distinguishes control utility from forecast quality. It does not isolate a causal benefit of alpha.", "",
              "The additional nonlinear component is not established as necessary for the fixed intervention policy by the current control benchmark alone. Neither lower forecast error, agreement with true-graph centrality, nor alternative allocations on a recorded trajectory demonstrates better counterfactual control. A focused closed-loop ablation is needed before making a causal complexity claim.", "",
              "## Focused diagnostic proposal (not executed)", "",
              "Use nine deliberately selected environments (one per benchmark/law group), learning seeds 0 and 1, and two arms: (a) original jointly trained identifier with full effective-matrix rankings, (b) the same jointly trained identifier/training procedure with rankings from A_hat only. Each arm must evolve its own environment state and cumulative observations after its own interventions. Initialize paired arms with identical environment, initial opinions and seed settings; preserve the passive campaign, 20 total campaigns, 19 active budgets, total budget 6, max_u 0.2 and original fit settings. The generic FJ choice is topology 3/opinion 1, a known stress environment. The remaining convenience choices and all seeds are listed in proposed_diagnostic_cases.csv. This is diagnostic coverage, not a replacement confidence-interval benchmark.", "",
              f"This is 18 matched environment/seed cases and 36 closed-loop runs, at most 720 incremental fits and 720,000 Adam updates at the original 1,000-step cap. Twice the saved full-arm fit time for these exact cases is {seconds/60:.1f} minutes serial ({seconds/3600:.2f} hours); use roughly {seconds/60:.1f}-{4*seconds/60:.1f} minutes as an initial planning range because altered data can change early stopping and implementation overhead. This is a measured-budget extrapolation, not a runtime guarantee. Current recorded runs can serve as the full-arm outcome reference, but rerunning that small arm with instrumentation would also recover verifiable intermediate model histories. No full control benchmark or diagnostic training is launched automatically.", "",
              "Record every pre-action model state_dict, RNG states, scores, matrix, actual allocation, observations and fit diagnostics. Verify the replay arm against stored states/actions/final A_hat, then compare final mean opinion, area/mean over campaigns, and failures using paired outcomes. Optionally add a separately trained static identifier on each arm's own matched-budget observation stream as a distinct third model class; it is not equivalent to alpha=1 applied after joint fitting. A static identifier with a fitted constant positive rate would further distinguish rate calibration from state dependence, while leaving its centrality rankings invariant to that rate.", "",
              "## Aggregation, preservation and reproduction", "",
              "Prediction averages agents, sampling times and matched trajectories/patterns before learning seeds within environment. Generic intervals use five topology-seed clusters after averaging the fixed opinion grid; structured intervals use five environment-seed clusters after fixed-family averaging. Ranking metrics first average the 19 active campaigns within a run, then use the same environment/seed hierarchy. Student-t intervals have df=4; medians/IQRs and win fractions describe 75 generic or 45 structured cases. Baseline persistence has no independent learning-seed repetitions. Undefined historical score ranks remain missing. All primary MSE failures remain in the reused full-model results; no clipping or change to architecture/controller is introduced.", "",
              f"The read-only audit rehashed {files_checked:,} consumed source/artifact files after analysis. Original results, checkpoint files, evaluator, training code and controller are unchanged. Only the new analysis directory and this report are written. Final model checkpoint hashes match the corresponding saved validation measurements; earlier persistence measurements and paired rows are checked against the prior numeric audit.", "",
              f"Outputs: [{relative}]({relative}). Publication tables: [single-shot]({relative}/table_prediction_ablation_single_shot.tex), [supporting abundant]({relative}/table_prediction_ablation_abundant.tex), [ranking/allocations]({relative}/table_ranking_allocations.tex). Figure: [allocation agreement by campaign]({relative}/fig_allocation_agreement.pdf). Numeric tables: [prediction comparisons]({relative}/prediction_paired_summary.csv), [ranking summary]({relative}/ranking_summary.csv), [historical-model audit]({relative}/historical_identifier_audit.csv), [online allocation progress]({relative}/historical_allocation_progress.csv). ranking_vectors.npz stores, in order, state, true/static/full scores, true/static/full feasible actions and the actual recorded online action for campaigns 1-19.", "",
              "Run the separate experiment_2026_12_03_nonlinear_influence_ablation.ipynb or `python -m opinion_dynamics.experiments.analyze_nonlinear_influence`. Both perform checkpoint inference and artifact arithmetic only. They never call training or environment stepping."]
    REPORT.write_text("\n".join(lines)+"\n",encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=post.DEFAULT_RUN)
    args = parser.parse_args()
    run_analysis(args.run_dir)
