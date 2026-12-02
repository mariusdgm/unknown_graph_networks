"""FJ diagnosis using original checkpoints; no modified predictor is fitted.

Default: inspect the previously evaluated environment/seed, with zero training.
--extended adds three narrowly scoped original single-shot checkpoint replays
to check other learning seeds and a second topology. All replay checks apply.
"""
from __future__ import annotations

import argparse
import copy
from pathlib import Path
import time

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
import torch

from opinion_dynamics.experiments import validation_prediction as v


PRIMARY_ENV = "unstructured__friedkinjohnsen__topo03__x00"
SECOND_ENV = "unstructured__friedkinjohnsen__topo04__x00"
ORIGINAL_SMOKE = v.OUTPUT / "smoke" / "5d63831c4875246c"
DIAGNOSTICS = v.OUTPUT / "fj_diagnostics"


def load_saved_validation(directory):
    protocol = v.read_json(directory / "validation_protocol.json")
    with np.load(directory / "validation.npz") as z:
        return [{**meta, **{key.split("__", 1)[1]: z[key].copy()
                            for key in z.files if key.startswith(f"{i:03d}__")}}
                for i, meta in enumerate(protocol["trajectories"])]


def original_training_trajectory(study, spec, seed):
    """Final frozen model evaluated on its training states, clearly in-sample."""
    directory = study.single_shot_directory(spec, seed)
    with np.load(directory / "rollout.npz") as z:
        inter = np.stack([z[k].copy() for k in sorted(z.files) if "__intermediate__" in k])
        actions = z["learned_nonlinear__actions"].copy()
        states = z["learned_nonlinear__states"].copy()
    return dict(pattern="original_online_actions", trajectory=0, seed=None,
                x0=spec["x0"].copy(), inputs=inter[:, :-1], targets=inter[:, 1:],
                actions=actions, desired=np.ones_like(spec["x0"]) * study.ss["TARGET"],
                resistance=np.zeros_like(spec["x0"]), campaign_states=states,
                diagnostic_scope="in_sample_training_history")


def threshold_step(mask):
    positions = np.flatnonzero(mask)
    return int(positions[0] + 1) if len(positions) else None


def effective_update(model, state):
    """Inspect the actual frozen-weight and full state-dependent Jacobians."""
    x = torch.tensor(state, dtype=torch.float32)
    if not torch.isfinite(x).all():
        return {}
    with torch.no_grad():
        A = model.A_hat()
        alpha = model.alpha(x[None, :, None], x[None, None, :])[0]
        W = A * alpha
        q = model.s * W.sum(dim=1)
        # Match the multiplication order of predict_next, which matters once
        # the unstable states are large and terms cancel in float32.
        manual = x + model.s * (A * (alpha * (x[None, :] - x[:, None]))).sum(dim=1)
        predicted = model.predict_next(x[None])[0]
        torch.testing.assert_close(manual, predicted, rtol=2e-6, atol=1e-6)
        frozen = torch.eye(model.N) + model.s * (W - torch.diag(W.sum(dim=1)))
    J = torch.autograd.functional.jacobian(lambda xx: model.predict_next(xx[None])[0], x)
    J = J.detach().numpy().astype(float)
    frozen = frozen.numpy().astype(float)
    if not np.isfinite(J).all():
        return {}
    return dict(q_min=float(q.min()), q_max=float(q.max()),
                negative_self_coefficient_nodes=int((q > 1).sum()),
                alpha_min=float(alpha.min()), alpha_max=float(alpha.max()),
                jacobian_spectral_radius=float(np.abs(np.linalg.eigvals(J)).max()),
                jacobian_spectral_norm=float(np.linalg.norm(J, 2)),
                frozen_weight_spectral_radius=float(np.abs(np.linalg.eigvals(frozen)).max()))


def diagnose_trajectory(model, tr, training_inputs):
    result = v.predict_trajectory(model, tr)
    prediction = result["predictions"].reshape(-1, model.N)
    targets = tr["targets"].reshape(-1, model.N)
    error = result["trajectory_error"]
    outside = (prediction < 0) | (prediction > 1)
    first_escape = threshold_step(outside.any(axis=1))
    # Descriptive, predeclared growth criterion, not a model-selection rule.
    growth = error[1:] / np.maximum(error[:-1], 1e-30)
    sustained = np.convolve((growth >= 2).astype(int), np.ones(3, dtype=int), mode="valid")
    first_growth = threshold_step(sustained >= 3)
    summary = dict(one_step_mse=result["one_step_mse"], full_horizon_mse=result["trajectory_mse"],
                   first_campaign_mse=result["first_campaign_mse"], later_campaign_mse=result["later_campaign_mse"],
                   campaign_mse=result["campaign_mse"], campaign_fifth_step_mse=result["campaign_fifth_step_mse"],
                   first_outside_step=first_escape,
                   first_outside_nodes=",".join(map(str, np.flatnonzero(outside[first_escape - 1]))) if first_escape else "",
                   first_mse_above_0p01=threshold_step(error > 0.01),
                   first_mse_above_1=threshold_step(error > 1),
                   first_sustained_doubling_step=first_growth + 1 if first_growth else None,
                   max_abs_predicted_opinion=float(np.nanmax(np.abs(prediction))),
                   outside_fraction=result["prediction_outside_unit_interval_fraction"],
                   nonfinite_fraction=result["nonfinite_prediction_fraction"],
                   first_step_mse=float(error[0]), fifth_step_mse_first_campaign=float(error[4]),
                   initial_nearest_single_shot_training_state_l2=float(cKDTree(training_inputs).query(tr["x0"])[0]))
    steps = tr["targets"].shape[1]
    stability, node_rows = [], []
    for k in range(len(error)):
        campaign, substep = divmod(k, steps)
        state = tr["x0"] if k == 0 else prediction[k - 1]
        if substep == 0:
            state = v.true_dynamics.apply_impulse_control(state, tr["actions"][campaign], tr["desired"], tr["resistance"])
        # Inspect the growth onset closely and then every fifth step.
        if k < 15 or k % 5 == 4:
            info = effective_update(model, state)
            stability.append(dict(step=k + 1, input_kind="free_running", **info))
            if k < 5:
                stability.append(dict(step=k + 1, input_kind="true_input", **effective_update(model, tr["inputs"].reshape(-1, model.N)[k])))
        for node in range(model.N):
            node_rows.append(dict(step=k + 1, node=node, truth=float(targets[k, node]),
                                  prediction=float(prediction[k, node]), squared_error=float((prediction[k, node].astype(float) - targets[k, node]) ** 2)))
    # Same weights/map, double precision, diagnostic only: tests whether early
    # growth predates float32 range limitations. Never used in primary metrics.
    double_model = copy.deepcopy(model).double()
    x = torch.tensor(tr["x0"], dtype=torch.float64)[None]
    double_states = []
    with torch.no_grad():
        for k in range(min(15, len(error))):
            campaign, substep = divmod(k, steps)
            if substep == 0:
                x_np = v.true_dynamics.apply_impulse_control(x[0].numpy(), tr["actions"][campaign], tr["desired"], tr["resistance"])
                x = torch.tensor(x_np, dtype=torch.float64)[None]
            x = double_model.predict_next(x)
            double_states.append(x[0].numpy().copy())
    double_states = np.asarray(double_states)
    summary["float64_first_15_mse"] = float(np.square(double_states - targets[:len(double_states)]).mean())
    summary["float32_first_15_mse"] = float(np.square(prediction[:len(double_states)].astype(float) - targets[:len(double_states)]).mean())
    summary["float64_first_escape_step"] = threshold_step(((double_states < 0) | (double_states > 1)).any(axis=1))
    return summary, stability, node_rows, result


def plot_diagnosis(trajectories, results, stability, title, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    with plt.rc_context({"font.size": 9, "axes.facecolor": "white", "axes.edgecolor": "0.2",
                         "figure.facecolor": "white", "axes.grid": False, "pdf.fonttype": 42}):
        fig, axes = plt.subplots(4, 2, figsize=(10, 9.5))
        for col, pattern in enumerate(("uncontrolled", "controlled")):
            tr = next(x for x in trajectories if x["pattern"] == pattern and x["trajectory"] == 0)
            result = results[pattern, 0]
            p = result["predictions"].reshape(-1, len(tr["x0"]))
            truth = tr["targets"].reshape(p.shape)
            ax = axes[0, col]
            ax.plot(np.arange(1, 6), truth[:5], color="0.6", alpha=.5, linewidth=.8)
            ax.plot(np.arange(1, 6), p[:5], color="0.1", linestyle="--", alpha=.55, linewidth=.9)
            ax.plot([], [], color="0.6", label="True nodes")
            ax.plot([], [], color="0.1", linestyle="--", label="Predicted nodes")
            ax.set_title(pattern.title() + ": first campaign")
            ax.set_ylabel("Opinion")
            ax.legend(frameon=False, fontsize=8)
            ax = axes[1, col]
            time_steps = np.arange(1, len(p) + 1)
            ax.fill_between(time_steps, truth.min(axis=1), truth.max(axis=1), color="0.8", label="True node range")
            ax.plot(time_steps, p.min(axis=1), color="0.1", label="Predicted min/max")
            ax.plot(time_steps, p.max(axis=1), color="0.1", linestyle="--")
            ax.set_yscale("symlog", linthresh=1)
            largest = float(np.nanmax(np.abs(p)))
            if largest > 1e6:
                # Avoid a crowded cluster of -1/0/+1 labels when a diagnostic
                # spans tens of decades on either side of zero.
                exponents = np.unique(np.linspace(6, int(np.ceil(np.log10(largest))), 3).astype(int))
                ticks = [0.0, *[sign * 10.0 ** e for e in exponents for sign in (-1, 1)]]
                ax.set_yticks(sorted(ticks))
            ax.set_ylabel("Opinion (symlog)")
            ax.legend(frameon=False, fontsize=8)
            ax = axes[2, col]
            ax.plot(time_steps, result["trajectory_error"], color="0.1", label="Free-running MSE")
            ax.plot(time_steps, result["one_step_error"], color="0.55", linestyle="--", label="One-step MSE")
            ax.set_yscale("log")
            ax.set_ylabel("Opinion MSE")
            ax.legend(frameon=False, fontsize=8)
            ax = axes[3, col]
            g = stability[(stability.pattern == pattern) & (stability.trajectory == 0) & (stability.input_kind == "free_running")]
            ax.plot(g.step, g.q_max, color="0.55", linestyle="--", label="max s sum(A alpha)")
            ax.plot(g.step, g.jacobian_spectral_radius, color="0.1", label="Jacobian spectral radius")
            ax.axhline(1, color="0.7", linewidth=.8)
            ax.set_ylabel("Update stability")
            ax.set_xlabel("Sampling step")
            ax.legend(frameon=False, fontsize=8)
        for ax in axes.flat:
            ax.spines[["right", "top"]].set_visible(False)
        fig.suptitle(title, fontsize=11)
        fig.tight_layout()
        for suffix in ("png", "pdf"):
            fig.savefig(path.with_suffix("." + suffix), dpi=300, bbox_inches="tight")
        plt.close(fig)


def run_diagnosis(extended=False):
    torch.set_num_threads(2)
    study = v.FinalExperiments()
    cases = [(PRIMARY_ENV, 0)]
    if extended:
        cases += [(PRIMARY_ENV, 1), (PRIMARY_ENV, 2), (SECOND_ENV, 0)]
    output = DIAGNOSTICS / ("extended" if extended else "primary")
    output.mkdir(parents=True, exist_ok=True)
    summaries, all_stability = [], []
    started = time.perf_counter()
    for env_id, seed in cases:
        spec = next(s for s in study.specs if s["environment_id"] == env_id)
        old_directory = ORIGINAL_SMOKE / "environments" / env_id
        if old_directory.exists():
            trajectories = load_saved_validation(old_directory)
        else:
            trajectories, _ = v.validation_dataset(study, spec, v.EvaluationConfig())
        trajectories = [dict(tr, diagnostic_scope="held_out_validation") for tr in trajectories]
        trajectories.append(original_training_trajectory(study, spec, seed))
        X, _ = v.original_training_pairs(study, spec, seed)
        for regime in v.REGIMES:
            print(f"Diagnose {env_id}, seed {seed}, {regime}", flush=True)
            model, provenance = v.obtain_model(study, spec, seed, regime,
                v.OUTPUT / "regenerated_checkpoints" / study.training_fingerprint[:16], extended)
            results, stability, nodes = {}, [], []
            for tr in trajectories:
                scope = tr["diagnostic_scope"]
                if scope == "in_sample_training_history" and regime == "abundant":
                    scope = "single_shot_history_probe_not_abundant_training_data"
                identity = dict(environment_id=env_id, learning_seed=seed, regime=regime,
                    pattern=tr["pattern"], trajectory=tr["trajectory"], scope=scope)
                summary, info, nr, result = diagnose_trajectory(model, tr, X)
                summary["initial_l2_from_fixed_prejudice"] = float(np.linalg.norm(tr["x0"] - spec["x0"]))
                summaries.append({**identity, **summary})
                stability.extend({**identity, **row} for row in info)
                nodes.extend({**identity, **row} for row in nr)
                results[tr["pattern"], tr["trajectory"]] = result
            directory = output / env_id / f"{regime}_seed_{seed}"
            directory.mkdir(parents=True, exist_ok=True)
            pd.DataFrame(stability).to_csv(directory / "stability.csv", index=False)
            pd.DataFrame(nodes).to_csv(directory / "node_predictions.csv", index=False)
            v.write_json(directory / "provenance.json", provenance)
            if seed == 0 and env_id == PRIMARY_ENV:
                plot_diagnosis(trajectories, results, pd.DataFrame(stability),
                    f"FJ {regime}, topology 3, opinion seed 0, learning seed {seed} (diagnostic subset)", directory / "fj_diagnostic")
            all_stability.extend(stability)
        pd.DataFrame(summaries).to_csv(output / "trajectory_diagnostics.csv", index=False)
    pd.DataFrame(all_stability).to_csv(output / "all_stability.csv", index=False)
    v.write_json(output / "DIAGNOSTIC_MANIFEST.json", dict(
        source_hashes=study.sources, diagnostic_source_sha256=v.file_hash(__file__),
        cases=cases, extended=extended, elapsed_s=time.perf_counter() - started,
        historical_smoke=str(ORIGINAL_SMOKE),
        truth_fj_equation="x_next = 0.98 A x + 0.02 p; p is original x0, fixed across resets",
        learned_equation="x_next_i = x_i + s sum_j Ahat_ij alpha(x_i,x_j,abs(x_j-x_i)) (x_j-x_i)",
        true_fj_spectral_radius=float(np.abs(np.linalg.eigvals(.98 * spec["A"])).max()),
        growth_threshold="first of three consecutive >=2-fold per-step MSE increases; also record crossings of MSE=0.01 and MSE=1",
        precision_probe="Identical checkpoint weights cast to float64, 15 steps, diagnostic only; not substituted for primary float32 metrics",
        in_sample_scope="Frozen final identifier on original online training history; not independent validation"))
    print(f"Diagnostic outputs: {output}", flush=True)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--extended", action="store_true")
    run_diagnosis(parser.parse_args().extended)
