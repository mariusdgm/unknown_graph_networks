"""Held-out prediction evaluation of the identifiers used in the final paper.

Original notebooks and control results are read-only inputs. Only explicitly
selected notebook definitions are compiled; no notebook execution cells run.
"""
from __future__ import annotations

import argparse
import ast
import contextlib
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
import hashlib
import inspect
import io
import json
from pathlib import Path
import random
import sys
import time
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import t as student_t
import torch

from rl_envs_forge.envs.network_graph.network_graph import NetworkGraph
from rl_envs_forge.envs.network_graph import dynamics as true_dynamics
from opinion_dynamics.identify_nonlinear_unbounded import (
    GraphIdentifierEnv, pairs_from_intermediate, train_graph_identifier,
)
import opinion_dynamics.experiments.online_single_shot_unbounded as online


EXPERIMENTS = Path(__file__).resolve().parent
RESULTS = EXPERIMENTS / "results"
SS_NOTEBOOK = EXPERIMENTS / "experiment_2026_09_30_final_unregularized_single_shot.ipynb"
AB_NOTEBOOK = EXPERIMENTS / "experiment_2026_10_04_final_abundant_25x20_fit20k.ipynb"
SS_RESULTS = RESULTS / "experiment_2026_09_30_final_unregularized_single_shot"
AB_RESULTS = RESULTS / "experiment_2026_10_04_final_unregularized_abundant_matched_distribution_25x20_fit20k"
OUTPUT = RESULTS / "experiment_2026_12_02_validation_prediction_mse"
VERSION = "validation-prediction-v3-first-later"
DYNAMICS = ["laplacian", "coca", "hegselmannkrause", "friedkinjohnsen", "nonlinearinfluence", "repulsion"]
LABELS = dict(zip(DYNAMICS, ["Linear", "COCA", "Hegselmann–Krause", "Friedkin–Johnsen", "Nonlinear influence", "Attraction–repulsion"]))
REGIMES = ("single_shot", "abundant")
PREDICTION_METRICS = ["one_step_mse", "campaign_mse", "first_campaign_mse", "later_campaign_mse",
                      "campaign_fifth_step_mse", "trajectory_mse"]
IDENTIFICATION_METRICS = PREDICTION_METRICS + ["A_MAE"]
FAILURE_METRICS = ["full_nonfinite_trajectory", "full_outside_trajectory",
                   "campaign_nonfinite_trajectory", "campaign_outside_trajectory"]
CONSTANTS = {
    "N", "TARGET", "NUM_CAMPAIGNS", "T_CAMPAIGN", "T_S", "MAX_U",
    "TOTAL_CONTROLLED_BUDGET", "B_CAMPAIGN", "LAMBDA_MIX", "FIT_LR",
    "FIT_MAX_STEPS", "FIT_MAE_STOP", "FIT_BATCH_SIZE", "FIT_CHECK_EVERY",
    "IDENTIFIER_KWARGS", "LEARNING_SEEDS", "EXPLORATION_CAMPAIGNS",
    "EPSILON_SCHEDULE", "ABUNDANT_RESETS", "ABUNDANT_CAMPAIGNS_PER_RESET",
    "DATA_SEED_BASE", "HK_OPINION_JITTER", "BROADCAST_OPINION_JITTER",
    "FJ_HUB_LEVEL", "FJ_LEAF_LEVEL", "NLI_HUB_LEVEL", "NLI_LEAF_LEVEL",
    "BROADCAST_LEAVES", "STUDY_NAME", "PIPELINE_VERSION",
}


def read_json(path):
    def decode(value):
        if set(value) == {"__nonfinite_float__"}:
            return float(value["__nonfinite_float__"])
        return value
    return json.loads(Path(path).read_text(encoding="utf-8"), object_hook=decode)


def write_json(path, value):
    def encode(item):
        if isinstance(item, (float, np.floating)) and not np.isfinite(item):
            return {"__nonfinite_float__": str(float(item))}
        if isinstance(item, dict):
            return {k: encode(v) for k, v in item.items()}
        if isinstance(item, (tuple, list)):
            return [encode(v) for v in item]
        return item
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(encode(value), indent=2, sort_keys=True, default=str, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, default=str).encode()).hexdigest()


def array_hash(*arrays):
    h = hashlib.sha256()
    for array in arrays:
        a = np.asarray(array, dtype="<f8", order="C")
        h.update(str(a.shape).encode())
        h.update(a.tobytes())
    return h.hexdigest()


def notebook_namespace(path, functions):
    """Reuse actual final-run functions, without running notebook I/O or workers.

    Function names and constant names, rather than cell numbers, are the API.
    Missing/duplicated functions fail explicitly if the notebooks change.
    """
    ns = dict(np=np, pd=pd, torch=torch, random=random, time=time, Any=Any,
              contextlib=contextlib, io=io, NetworkGraph=NetworkGraph,
              GraphIdentifierEnv=GraphIdentifierEnv, train_graph_identifier=train_graph_identifier,
              pairs_from_intermediate=pairs_from_intermediate, online_single_shot=online,
              online_single_shot_module=online, DEVICE="cpu",
              run_single_shot_online_identification=online.run_single_shot_online_identification)
    found = []
    for index, cell in enumerate(read_json(path)["cells"]):
        if cell["cell_type"] != "code":
            continue
        source = cell["source"]
        tree = ast.parse("".join(source) if isinstance(source, list) else source)
        for node in tree.body:
            keep = isinstance(node, ast.FunctionDef) and node.name in functions
            if keep:
                found.append(node.name)
            # Only configuration assignments; no path creation, hash writes,
            # monkey-patches, graph generation, training, or analysis calls.
            if isinstance(node, ast.Assign):
                keep = all(isinstance(t, ast.Name) and t.id in CONSTANTS for t in node.targets)
            if keep:
                exec(compile(ast.Module(body=[node], type_ignores=[]), f"{path.name}:cell{index}", "exec", flags=__future_annotations()), ns)
    if sorted(found) != sorted(functions):
        raise RuntimeError(f"Notebook function contract changed: requested {functions}, found {found}")
    return ns


def __future_annotations():
    import __future__
    return __future__.annotations.compiler_flag


@dataclass(frozen=True)
class EvaluationConfig:
    mode: str = "smoke"
    trajectories_per_pattern: int = 2
    campaigns: int = 20
    validation_seed: int = 2_000_000_000
    learning_seeds: tuple = (0,)
    patterns: tuple = ("uncontrolled", "controlled")
    environment_ids: tuple = ()
    torch_threads: int = 2
    regenerate_missing: bool = True

    def __post_init__(self):
        if self.mode not in ("smoke", "full"):
            raise ValueError("mode must be smoke or full")
        if not 1 <= self.campaigns <= 20 or self.trajectories_per_pattern < 1:
            raise ValueError("Use 1..20 campaigns and at least one trajectory per pattern")
        if len(set(self.learning_seeds)) != len(self.learning_seeds) or not set(self.learning_seeds) <= {0, 1, 2} or not self.learning_seeds:
            raise ValueError("learning_seeds must be a nonempty subset of original seeds 0,1,2")
        if set(self.patterns) != {"uncontrolled", "controlled"} or len(self.patterns) != 2:
            raise ValueError("Both original validation patterns must be present exactly once")
        if self.validation_seed < 2_000_000_000 or self.validation_seed > 2_100_000_000:
            raise ValueError("Validation seed must lie in the reserved, disjoint range [2e9,2.1e9]")


class FinalExperiments:
    def __init__(self):
        self.manifest = read_json(SS_RESULTS / "RUN_MANIFEST.json")
        self.ab_complete = read_json(AB_RESULTS / "COMPUTATION_COMPLETE.json")
        assert self.ab_complete["status"] == "success"
        self.ab_root = RESULTS / "_trial_cache" / self.ab_complete["study_name"] / self.ab_complete["config_hash"]
        self.ss = notebook_namespace(SS_NOTEBOOK, [
            "_copy_maybe", "patched_env_kwargs_from_env", "patched_make_env_from_template",
            "make_env", "set_state", "set_global_seed", "run_learned",
        ])
        self.ab = notebook_namespace(AB_NOTEBOOK, [
            "make_env", "set_state", "abundant_reset_x0", "collect_abundant_dataset",
            "seed_everything", "fit_abundant_identifier",
        ])
        for key in ["N", "TARGET", "NUM_CAMPAIGNS", "T_CAMPAIGN", "T_S", "MAX_U", "B_CAMPAIGN", "IDENTIFIER_KWARGS", "LEARNING_SEEDS"]:
            assert self.ss[key] == self.ab[key], f"Final regimes no longer match: {key}"
        for key, config_key in {"N": "N", "T_S": "t_s", "T_CAMPAIGN": "t_campaign", "FIT_MAX_STEPS": "fit_max_steps", "IDENTIFIER_KWARGS": "identifier_kwargs", "FIT_LR": "fit_lr", "FIT_MAE_STOP": "fit_mae_stop", "FIT_BATCH_SIZE": "fit_batch_size", "FIT_CHECK_EVERY": "fit_check_every", "LAMBDA_MIX": "lambda_mix", "EPSILON_SCHEDULE": "epsilon_schedule"}.items():
            assert self.ss[key] == self.manifest["scientific_config"][config_key], f"Saved SS configuration mismatch: {key}"
        assert self.ab["FIT_MAX_STEPS"] == 20_000 and self.ss["FIT_MAX_STEPS"] == 1_000
        assert self.ab["ABUNDANT_RESETS"] == 25 and self.ab["ABUNDANT_CAMPAIGNS_PER_RESET"] == 20
        self.sources = {
            "NetworkGraph": file_hash(inspect.getsourcefile(NetworkGraph)),
            "online_single_shot": file_hash(inspect.getsourcefile(online)),
            "identifier": file_hash(inspect.getsourcefile(GraphIdentifierEnv)),
            "dynamics": file_hash(inspect.getsourcefile(true_dynamics)),
            "evaluator": file_hash(__file__),
            "single_shot_notebook": file_hash(SS_NOTEBOOK),
            "abundant_notebook": file_hash(AB_NOTEBOOK),
        }
        # Evaluator/plot changes invalidate measurements, but never require
        # retraining an otherwise identical final identifier.
        self.training_fingerprint = fingerprint({k: v for k, v in self.sources.items() if k != "evaluator"})
        for name, old_hash in self.manifest["source_hashes"].items():
            assert self.sources[name] == old_hash, f"Original {name} changed; cannot claim exact final-run reproduction"
        self.specs = []
        for row in self.manifest["environments"]:
            # Relocate by basename so the study can move between machines.
            directory = RESULTS / "_trial_cache" / self.manifest["study_name"] / Path(row["cache_dir"].replace("\\", "/")).name
            metadata = read_json(directory / "environment_definition.json")
            assert metadata["environment_id"] == row["environment_id"]
            assert metadata["config_hash"] == self.manifest["config_hash"]
            assert metadata["dynamics_params"] == row["dynamics_params"]
            with np.load(directory / "environment_definition.npz") as z:
                spec = {**row, **{k: z[k].copy() for k in z.files}, "cache_dir": directory}
            assert spec["A"].shape == (self.ss["N"], self.ss["N"])
            assert spec["x0"].shape == (self.ss["N"],)
            spec["environment_fingerprint"] = fingerprint({
                "id": spec["environment_id"], "arrays": array_hash(spec["A"], spec["x0"]),
                "parameters": spec["dynamics_params"], "ss_config": self.manifest["config_hash"],
            })
            self.specs.append(spec)
        assert len(self.specs) == 195

    def select_specs(self, config):
        if config.environment_ids:
            chosen = [s for s in self.specs if s["environment_id"] in config.environment_ids]
            assert len(chosen) == len(set(config.environment_ids)), "Unknown environment ID"
            return chosen
        if config.mode == "full":
            return self.specs
        chosen, seen = [], set()
        for spec in self.specs:
            key = spec["scenario_class"], spec["dynamics"]
            if key not in seen:
                chosen.append(spec)
                seen.add(key)
        assert len(chosen) == 9
        return chosen

    def single_shot_directory(self, spec, seed):
        hits = list((spec["cache_dir"] / "learned").glob(f"seed_{seed:02d}_*"))
        if len(hits) != 1:
            raise FileNotFoundError(f"Expected one original single-shot run for {spec['environment_id']}, seed {seed}: {hits}")
        return hits[0]

    def audit(self):
        ab_paths = list(self.ab_root.glob("*/learned_seed_*_model_state.pt"))
        return {
            "environments": len(self.specs), "expected_models_per_regime": 585,
            "abundant_full_checkpoints": len(ab_paths),
            "single_shot_original_checkpoints": len(list((RESULTS / "_trial_cache" / self.manifest["study_name"]).rglob("*.pt"))),
            "original_environment_source_matches": True,
            "single_shot_requires_regeneration": True,
            "checkpoint_contents": "Theta, alpha_net weights and diagonal mask; constructor s and hidden_dim also required",
            "prediction": "predict_next is the learned discrete sampling map (Euler-form residual), not an ODE derivative",
            "interventions": "Known impulse before each campaign; zero inputs for later sampling steps; not fitted by the identifier",
            "ground_truth_sampling": "5 steps/campaign; t_s=0.1, t_campaign=0.5. HK/FJ execute discrete updates and do not scale their updates by t_s; times are the original simulation clock.",
            "representational_limits": "Positive alpha and row-stochastic A cannot express general repulsive edges; FJ prejudice forcing has no explicit identifier term. Preserve these limitations; do not change the predictor.",
            "original_identifier_hash_available": False,
            "historical_restoration_limit": "Original SS recorded environment/runner hashes but not identifier hash or library versions. Exact replay checks validate observed rollout and A; missing historical alpha weights cannot be independently compared.",
            "sources": self.sources,
        }


def restore_model(payload):
    kwargs = dict(N=int(payload["N"]), s=float(payload["s"]),
                  l2_lambda=0.0, zero_diag=True, **payload["identifier_kwargs"])
    # Restoration must not advance the global training RNG.
    with torch.random.fork_rng(devices=[]), contextlib.redirect_stdout(io.StringIO()):
        model = GraphIdentifierEnv(**kwargs)
    model.load_state_dict(payload["state_dict"], strict=True)
    model.cpu().eval()
    for name, value in model.state_dict().items():
        assert torch.equal(value.cpu(), payload["state_dict"][name].cpu()), name
    return model


def checkpoint_roundtrip(model, path, metadata):
    payload = {
        "N": model.N, "s": model.s, "identifier_kwargs": {"hidden_dim": model.hidden_dim},
        "state_dict": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
        **metadata,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)
    loaded = torch.load(path, map_location="cpu", weights_only=False)
    restored = restore_model(loaded)
    probe = torch.linspace(0, 1, model.N).reshape(1, -1)
    with torch.no_grad():
        assert torch.equal(model.cpu().eval().predict_next(probe), restored.predict_next(probe)), "Checkpoint changed predictions"
    return restored


def original_training_pairs(study, spec, seed):
    directory = study.single_shot_directory(spec, seed)
    manifest = read_json(directory / "manifest.json")
    assert manifest["status"] == "success" and manifest["config_hash"] == study.manifest["config_hash"]
    with np.load(directory / "rollout.npz") as z:
        inter = [z[k].copy() for k in sorted(z.files) if "__intermediate__" in k]
    assert len(inter) == study.ss["NUM_CAMPAIGNS"]
    return tuple(np.concatenate(a, axis=0) for a in zip(*(pairs_from_intermediate(x) for x in inter)))


def obtain_model(study, spec, seed, regime, checkpoint_root, regenerate):
    started = time.perf_counter()
    expected = {"environment_fingerprint": spec["environment_fingerprint"],
                "learning_seed": seed, "regime": regime,
                "source_fingerprint": study.training_fingerprint}
    cache = checkpoint_root / spec["environment_id"] / f"{regime}_seed_{seed:02d}.pt"
    original_directory = study.single_shot_directory(spec, seed)
    if regime == "single_shot":
        reference = np.load(original_directory / "A_hat_final.npy")
        if cache.exists():
            payload = torch.load(cache, map_location="cpu", weights_only=False)
            assert all(payload[k] == v for k, v in expected.items()), "Stale regenerated model"
            model = restore_model(payload)
            verification = payload["verification"]
            origin = "regenerated_checkpoint_cache"
        else:
            if not regenerate:
                raise FileNotFoundError("Single-shot full weights are absent. Enable regenerate_missing to replay the original control run.")
            # Install exactly the compatibility layer used by the final notebook,
            # and restore module globals even if training/replay checks fail.
            before = online.env_kwargs_from_env, online.make_env_from_template
            try:
                online.env_kwargs_from_env = study.ss["patched_env_kwargs_from_env"]
                online.make_env_from_template = study.ss["patched_make_env_from_template"]
                with contextlib.redirect_stdout(io.StringIO()):
                    result = study.ss["run_learned"](spec, learning_seed=seed)
            finally:
                online.env_kwargs_from_env, online.make_env_from_template = before
            model = result["model"]
            verification = {}
            with np.load(original_directory / "rollout.npz") as z:
                comparisons = {
                    "states": (result["states"], z["learned_nonlinear__states"]),
                    "actions": (result["actions"], z["learned_nonlinear__actions"]),
                    "A_hat": (result["A_hats"][-1], reference),
                }
                for k, inter in enumerate(result["intermediate_states_list"]):
                    comparisons[f"intermediate_{k:02d}"] = (inter, z[f"learned_nonlinear__intermediate__{k:02d}"])
                for key, (new, old) in comparisons.items():
                    np.testing.assert_allclose(new, old, rtol=1e-6, atol=1e-7,
                                               err_msg=f"Original SS replay mismatch: {spec['environment_id']} / {seed} / {key}")
                    verification[f"{key}_max_abs_error"] = float(np.max(np.abs(new - old)))
            verification["fit_elapsed_s"] = sum(f["fit_elapsed_s"] for f in result["fit_infos"])
            model = checkpoint_roundtrip(model, cache, {**expected, "verification": verification,
                "train_seed": result["train_seed"], "rng_seed": result["rng_seed"]})
            origin = "regenerated_original_online_run_verified"
        source_path = cache
    elif regime == "abundant":
        directory = study.ab_root / spec["environment_id"]
        tag = f"learned_seed_{seed:02d}"
        source_path = directory / f"{tag}_model_state.pt"
        summary = read_json(directory / f"{tag}_summary.json")
        for key in ("environment_id", "scenario_class", "dynamics", "family"):
            assert summary[key] == spec[key], f"AB environment mismatch: {key}"
        assert summary["learning_seed"] == seed
        with np.load(directory / f"{tag}_rollout.npz") as z:
            np.testing.assert_array_equal(z["states"][0], spec["x0"])
            reference = z["A_hat"].copy()
        if source_path.exists():
            payload = torch.load(source_path, map_location="cpu", weights_only=False)
            assert payload["learning_seed"] == seed
            assert payload["config_hash"] == study.ab_complete["config_hash"]
            assert payload["s"] == study.ss["T_S"] and payload["N"] == study.ss["N"]
            assert payload["identifier_kwargs"] == study.ab["IDENTIFIER_KWARGS"]
            model = restore_model(payload)
            origin = "original_abundant_full_checkpoint"
        elif cache.exists():
            payload = torch.load(cache, map_location="cpu", weights_only=False)
            assert all(payload[k] == v for k, v in expected.items())
            model = restore_model(payload)
            source_path = cache
            origin = "regenerated_checkpoint_cache"
        else:
            if not regenerate:
                raise FileNotFoundError(source_path)
            with np.load(directory / "dataset.npz") as z:
                X, Y = z["X"], z["Y"]
            model, _, info = study.ab["fit_abundant_identifier"](X, Y, learning_seed=seed)
            np.testing.assert_allclose(model.A_hat().detach().numpy(), reference, rtol=1e-6, atol=1e-7)
            model = checkpoint_roundtrip(model, cache, {**expected, "fit_info": info})
            source_path = cache
            origin = "regenerated_original_abundant_fit_verified"
        # Confirm alpha weights as well as A by reproducing the recorded
        # full-model training diagnostic. This data is never used to update or
        # select the evaluated checkpoint.
        with np.load(directory / "dataset.npz") as z, torch.no_grad():
            train_pred = model.predict_next(torch.tensor(z["X"], dtype=torch.float32))
            restored_train_mae = float((train_pred - torch.tensor(z["Y"], dtype=torch.float32)).abs().mean())
        np.testing.assert_allclose(restored_train_mae, summary["train_mae"], rtol=1e-5, atol=1e-8,
                                   err_msg="Restored alpha/A model does not reproduce original training MAE")
        verification = {"original_fit_elapsed_s": summary["fit_elapsed_s"], "restored_train_mae": restored_train_mae,
                        "original_train_mae": summary["train_mae"]}
    else:
        raise ValueError(regime)
    with torch.no_grad():
        A_hat = model.A_hat().cpu().numpy()
    np.testing.assert_allclose(A_hat, reference, rtol=1e-6, atol=1e-7)
    return model, {
        "checkpoint_origin": origin, "checkpoint_path": str(source_path),
        "checkpoint_sha256": file_hash(source_path), "restore_or_regenerate_elapsed_s": time.perf_counter() - started,
        "A_MAE": float(np.abs(A_hat - spec["A"]).mean()),
        "verification": verification,
    }


def pair_keys(X, Y):
    """Exact keys retained for audit comparisons; not the sole leakage guard."""
    return {row.tobytes() for row in np.ascontiguousarray(np.concatenate([X, Y], axis=1), dtype="<f8")}


class PrecisionOverlapIndex:
    """Exact or demonstrably mixed float32/64 versions of the same sample.

    A float32 canonical-bin match alone is insufficient: at least one complete
    vector must be exactly float32-representable. Thus distinct full-precision
    continuous states in the same float32 bin are not automatically equated.
    Independent validation seed streams/initial states remain the primary guard.
    No broad allclose tolerance is used to reject nearby equilibria.
    """
    def __init__(self, values):
        values = np.asarray(values, dtype="<f8")
        assert values.ndim == 2 and np.isfinite(values).all()
        self.width = values.shape[1]
        self.exact = set()
        self.canonical = set()
        self.low_precision = set()
        for row in values:
            low = row.astype("<f4")
            self.exact.add(row.tobytes())
            self.canonical.add(low.tobytes())
            if np.array_equal(low.astype("<f8"), row):
                self.low_precision.add(low.tobytes())

    def matches(self, values):
        values = np.asarray(values, dtype="<f8")
        assert values.ndim == 2 and values.shape[1] == self.width
        result = []
        for row in values:
            low = row.astype("<f4")
            canonical = low.tobytes()
            match = row.tobytes() in self.exact or canonical in self.low_precision
            if np.array_equal(low.astype("<f8"), row):
                match |= canonical in self.canonical
            result.append(match)
        return np.asarray(result, dtype=bool)


def validation_dataset(study, spec, config):
    """Create offline truth once per environment, shared across seeds/regimes."""
    started = time.perf_counter()
    n = study.ss["N"]
    steps = int(round(study.ss["T_CAMPAIGN"] / study.ss["T_S"]))
    # Use all original learner histories, not just selected evaluation seeds.
    train_X, train_Y = [], []
    for seed in study.ss["LEARNING_SEEDS"]:
        X, Y = original_training_pairs(study, spec, seed)
        train_X.append(X)
        train_Y.append(Y)
    ab_directory = study.ab_root / spec["environment_id"]
    with np.load(ab_directory / "dataset.npz") as z:
        train_X.append(z["X"].copy())
        train_Y.append(z["Y"].copy())
        abundant_x0 = z["X"][::steps * study.ab["ABUNDANT_CAMPAIGNS_PER_RESET"]].copy()
    data_meta = read_json(ab_directory / "dataset_meta.json")
    assert data_meta["n_resets"] == study.ab["ABUNDANT_RESETS"]
    assert data_meta["campaigns_per_reset"] == study.ab["ABUNDANT_CAMPAIGNS_PER_RESET"]
    assert data_meta["n_pairs"] == len(train_X[-1])
    training_pairs = PrecisionOverlapIndex(np.concatenate([np.concatenate(train_X), np.concatenate(train_Y)], axis=1))
    training_initials = np.vstack([spec["x0"], abundant_x0])
    initial_index = PrecisionOverlapIndex(training_initials)
    seed = config.validation_seed + 100_000 * int(spec["environment_index"])
    training_seed_ids = [int(data_meta["data_seed"]),
                         *[700_000 + 100 * int(spec["environment_index"]) + int(s) for s in study.ss["LEARNING_SEEDS"]],
                         *[800_000 + 100 * int(spec["environment_index"]) + int(s) for s in study.ss["LEARNING_SEEDS"]]]
    assert seed not in training_seed_ids and seed >= 2_000_000_000
    rng = np.random.default_rng(seed)
    used_initials = set()
    rows = []
    for trajectory in range(config.trajectories_per_pattern):
        for attempt in range(100):
            x0 = study.ab["abundant_reset_x0"](spec, rng)
            if initial_index.matches(x0[None])[0] or x0.tobytes() in used_initials:
                continue
            proposals = []
            for pattern in config.patterns:
                env = study.ab["make_env"](spec, seed=seed + trajectory, initial_opinions=x0)
                study.ab["set_state"](env, x0)
                np.testing.assert_array_equal(env.connectivity_matrix, spec["A"])
                if spec["dynamics"] == "friedkinjohnsen":
                    np.testing.assert_array_equal(env.fj_prejudice, spec["x0"])
                actions, inputs, targets, campaign_states = [], [], [], [x0.copy()]
                for campaign in range(config.campaigns):
                    action = np.zeros(n)
                    if pattern == "controlled" and campaign > 0:
                        action = online.waterfill_from_scores(rng.random(n), np.asarray(env.max_u), study.ss["B_CAMPAIGN"])
                    assert np.all(action >= 0) and np.all(action <= np.asarray(env.max_u) + 1e-12)
                    assert action.sum() <= study.ss["B_CAMPAIGN"] + 1e-12
                    state, _, done, trunc, info = env.step(action)
                    assert not done and not trunc
                    inter = np.asarray(info["intermediate_states"])
                    assert inter.shape == (steps + 1, n)
                    expected_controlled = true_dynamics.apply_impulse_control(campaign_states[-1], action, env.desired_opinion_vector, env.control_resistance)
                    np.testing.assert_allclose(inter[0], expected_controlled, rtol=0, atol=1e-14)
                    inputs.append(inter[:-1].copy())
                    targets.append(inter[1:].copy())
                    actions.append(action.copy())
                    campaign_states.append(state.copy())
                inputs, targets, actions = np.asarray(inputs), np.asarray(targets), np.asarray(actions)
                assert actions.sum() <= study.ss["TOTAL_CONTROLLED_BUDGET"] + 1e-12
                if training_pairs.matches(np.concatenate([inputs.reshape(-1, n), targets.reshape(-1, n)], axis=1)).any():
                    break
                if spec["dynamics"] == "friedkinjohnsen":
                    np.testing.assert_array_equal(env.fj_prejudice, spec["x0"])
                proposals.append(dict(pattern=pattern, trajectory=trajectory, seed=seed,
                    x0=x0.copy(), inputs=inputs, targets=targets, actions=actions,
                    desired=np.asarray(env.desired_opinion_vector).copy(),
                    resistance=np.asarray(env.control_resistance).copy(),
                    campaign_states=np.asarray(campaign_states),
                    attempts=attempt + 1))
            if len(proposals) == len(config.patterns):
                rows.extend(proposals)
                used_initials.add(x0.tobytes())
                break
        else:
            raise RuntimeError(f"Could not generate leakage-free trajectories for {spec['environment_id']}")
    return rows, {
        "seed": seed, "training_transition_count": sum(len(x) for x in train_X),
        "training_pairs_sha256": array_hash(np.concatenate(train_X), np.concatenate(train_Y)),
        "abundant_dataset_sha256": file_hash(ab_directory / "dataset.npz"),
        "exact_training_transition_overlap": 0, "training_initial_state_overlap": 0,
        "precision_aware_transition_overlap": 0,
        "overlap_protocol": "Independent reserved validation seed/initial states, plus exact or demonstrably mixed float32/float64 matching; mere proximity of two full-precision samples is not overlap",
        "training_seed_ids": training_seed_ids,
        "fixed_fj_prejudice": spec["x0"].tolist() if spec["dynamics"] == "friedkinjohnsen" else None,
        "collection_elapsed_s": time.perf_counter() - started,
    }


def sampling_rollout(step_fn, trajectory, campaign_local=False):
    """One shared prediction timeline for learned and ground-truth maps.

    Full run applies known impulses to recursively predicted states. Campaign
    local starts from the actual post-impulse state ONCE per campaign; there
    are no true-state resets at the sampling steps within a campaign.
    """
    campaigns, steps, n = trajectory["targets"].shape
    state = trajectory["x0"].copy()
    predictions, first_nonfinite = [], None
    failed = False
    for campaign in range(campaigns):
        if campaign_local:
            state = trajectory["inputs"][campaign, 0].copy()
            failed = False
        elif not failed:
            state = true_dynamics.apply_impulse_control(state, trajectory["actions"][campaign], trajectory["desired"], trajectory["resistance"])
        for _ in range(steps):
            if not failed:
                state = np.asarray(step_fn(state))
                assert state.shape == (n,), "Sampling map returned an incompatible shape"
                failed = not np.isfinite(state).all()
                if failed and first_nonfinite is None:
                    first_nonfinite = len(predictions) + 1
            predictions.append(state.copy() if not failed else np.full(n, np.nan))
    return np.asarray(predictions).reshape(campaigns, steps, n), first_nonfinite


def ground_truth_prediction_check(env, trajectory):
    """Independent exact law through the SAME evaluator timeline, versus env.step.

    Covers exponential linear propagation, explicit updates, discrete HK/FJ,
    fixed prejudice/susceptibility, impulses and recorded intermediate inputs.
    Raises on any law/parameter or input/target alignment mismatch.
    """
    assert trajectory["targets"].shape[1] == int(round(env.t_campaign / env.t_s))
    np.testing.assert_array_equal(trajectory["desired"], env.desired_opinion_vector)
    np.testing.assert_array_equal(trajectory["resistance"], env.control_resistance)
    kwargs = dict(adjacency_matrix=env.connectivity_matrix, L=env.L, t_s=env.t_s,
        expL_ts=env.expL_ts, default_t_s=env.t_s, fj_lambda=env.fj_lambda,
        prejudice=env.fj_prejudice, hk_epsilon=env.hk_epsilon,
        hk_include_self=env.hk_include_self, nonlinear_beta=env.nonlinear_beta,
        repulsion_epsilon=env.repulsion_epsilon, repulsion_strength=env.repulsion_strength)
    step_fn = lambda state: true_dynamics.step_once(env.dynamics_model, state, **kwargs)
    full, failure = sampling_rollout(step_fn, trajectory)
    local, local_failure = sampling_rollout(step_fn, trajectory, campaign_local=True)
    assert failure is None and local_failure is None
    targets = trajectory["targets"]
    np.testing.assert_allclose(full, targets, rtol=2e-12, atol=2e-12, err_msg="Ground-truth free-running timeline mismatch")
    np.testing.assert_allclose(local, targets, rtol=2e-12, atol=2e-12, err_msg="Ground-truth campaign-local timeline mismatch")
    previous = np.vstack([trajectory["x0"], full[:-1, -1]])
    controlled = true_dynamics.apply_impulse_control(previous, trajectory["actions"], trajectory["desired"], trajectory["resistance"])
    expected_inputs = np.concatenate([controlled[:, None, :], full[:, :-1]], axis=1)
    np.testing.assert_allclose(expected_inputs, trajectory["inputs"], rtol=2e-12, atol=2e-12, err_msg="Intermediate input alignment or impulse mismatch")
    if "campaign_states" in trajectory:
        np.testing.assert_allclose(np.vstack([trajectory["x0"], full[:, -1]]), trajectory["campaign_states"], rtol=2e-12, atol=2e-12)
    return {"full_max_abs_error": float(np.abs(full - targets).max()),
            "campaign_max_abs_error": float(np.abs(local - targets).max()),
            "input_max_abs_error": float(np.abs(expected_inputs - trajectory["inputs"]).max()),
            "sampling_steps": targets.shape[0] * targets.shape[1], "impulses": targets.shape[0]}


def predict_trajectory(model, trajectory):
    """One-step uses true inputs; free run reads truth only for scoring.

    No clipping, row renormalization, alternate integrator, or fixed alpha:
    predict_next is called at every sampling step exactly as in training.
    """
    targets = trajectory["targets"]
    campaigns, steps, n = targets.shape
    assert trajectory["inputs"].shape == targets.shape and model.N == n
    before = {k: v.detach().clone() for k, v in model.state_dict().items()}
    with torch.no_grad():
        inputs = torch.tensor(trajectory["inputs"].reshape(-1, n), dtype=torch.float32)
        local_tensor = model.predict_next(inputs)
        assert local_tensor.shape == inputs.shape, "One-step predictor returned an incompatible shape"
        local = local_tensor.cpu().numpy().reshape(targets.shape)
        def learned_step(state):
            predicted = model.predict_next(torch.tensor(state, dtype=torch.float32)[None])
            assert predicted.shape == (1, n)
            return predicted[0].cpu().numpy()
        predictions, first_nonfinite_horizon = sampling_rollout(learned_step, trajectory)
        campaign_predictions, campaign_first_nonfinite = sampling_rollout(learned_step, trajectory, campaign_local=True)
    assert all(torch.equal(value, model.state_dict()[k]) for k, value in before.items())
    with np.errstate(over="ignore", invalid="ignore"):
        local_error = np.square(local.astype(float) - targets).mean(axis=-1).reshape(-1)
        trajectory_error = np.square(predictions.astype(float) - targets).mean(axis=-1).reshape(-1)
        campaign_error = np.square(campaign_predictions.astype(float) - targets).mean(axis=-1)
    local_error[~np.isfinite(local_error)] = np.inf
    trajectory_error[~np.isfinite(trajectory_error)] = np.inf
    campaign_error[~np.isfinite(campaign_error)] = np.inf
    outside = ~((predictions >= 0) & (predictions <= 1))
    campaign_outside = ~((campaign_predictions >= 0) & (campaign_predictions <= 1))
    return {
        "one_step_mse": float(local_error.mean()), "trajectory_mse": float(trajectory_error.mean()),
        "campaign_mse": float(campaign_error.mean()), "campaign_fifth_step_mse": float(campaign_error[:, -1].mean()),
        "first_campaign_mse": float(campaign_error[0].mean()),
        # Undefined when no later campaign was evaluated; never substitute 0.
        "later_campaign_mse": float(campaign_error[1:].mean()) if campaigns > 1 else float("nan"),
        "one_step_error": local_error, "trajectory_error": trajectory_error,
        "campaign_error": campaign_error, "campaign_horizon_error": campaign_error.mean(axis=0),
        "campaign_predictions": campaign_predictions,
        "predictions": predictions, "one_step_predictions": local,
        "prediction_outside_unit_interval_fraction": float(outside.mean()),
        "nonfinite_prediction_fraction": float(np.mean(~np.isfinite(predictions))),
        "first_nonfinite_horizon": first_nonfinite_horizon,
        "full_nonfinite_trajectory": float(not np.isfinite(predictions).all()),
        "full_outside_trajectory": float(outside.any()),
        "campaign_nonfinite_trajectory": float(not np.isfinite(campaign_predictions).all()),
        "campaign_outside_trajectory": float(campaign_outside.any()),
        "campaign_first_nonfinite_horizon": campaign_first_nonfinite,
        "campaign_outside_unit_interval_fraction": float(campaign_outside.mean()),
    }


def student_ci(values):
    values = np.asarray(values, dtype=float)
    assert not np.isnan(values).any() and not np.isneginf(values).any() and len(values)
    mean = float(values.mean())
    if len(values) < 2 or np.isposinf(values).any():
        return mean, np.nan, np.nan
    half = float(student_t.ppf(0.975, len(values) - 1) * values.std(ddof=1) / np.sqrt(len(values)))
    return mean, mean - half, mean + half


def independent_units(frame, metrics, extra=()):
    """Average learning seeds, then cluster dependent environment instances.

    Generic: independent graph seeds, conditional on the fixed shared opinion
    grid. Structured: environment seeds, averaged over the fixed family set.
    No assertion of unconditional independence of crossed graph/opinion cells.
    """
    groups = ["scenario_class", "dynamics", "regime", *extra]
    per_env = frame.groupby([*groups, "environment_id", "topology_seed", "environment_seed"], dropna=False)[metrics].mean().reset_index()
    per_env["unit"] = np.where(per_env.scenario_class.eq("unstructured_random"), per_env.topology_seed, per_env.environment_seed)
    return per_env.groupby([*groups, "unit"], dropna=False)[metrics].mean().reset_index()


def summarize_units(units, metrics, extra=()):
    rows = []
    groups = ["scenario_class", "dynamics", "regime", *extra]
    for key, group in units.groupby(groups, dropna=False, sort=False):
        row = dict(zip(groups, key))
        row["n_independent_units"] = len(group)
        for metric in metrics:
            if metric == "later_campaign_mse" and group[metric].isna().all():
                mean = low = high = np.nan
            else:
                mean, low, high = student_ci(group[metric])
            row.update({metric + "_mean": mean, metric + "_ci_low": low, metric + "_ci_high": high})
        rows.append(row)
    return pd.DataFrame(rows)


def latex_metric(row, metric):
    mean, low, high = [row[metric + suffix] for suffix in ("_mean", "_ci_low", "_ci_high")]
    if np.isnan(mean):
        return r"\textemdash"
    if not np.isfinite(mean):
        return r"$\mathrm{diverged}$"
    exponent = int(np.floor(np.log10(abs(mean)))) if mean != 0 else 0
    scale = 10.0 ** exponent
    if not np.isfinite(low):
        return f"${mean / scale:.2f}\\times10^{{{exponent}}}$ (CI n/a)"
    return f"$({mean / scale:.2f} \\pm {(high - low) / (2 * scale):.2f})\\times10^{{{exponent}}}$"


def publication_tables(summary, output, complete=False, pattern="overall"):
    """Complete IEEE-width table* exports using booktabs; no resizebox needed."""
    status = "Complete benchmark" if complete else "Smoke / partial benchmark; not manuscript estimates"
    suffix = "" if pattern == "overall" else "_" + pattern
    label_suffix = "" if pattern == "overall" else "-" + pattern
    common = ("Entries are means with 95\\% Student-$t$ confidence-interval half-widths "
              "over seed clusters, after averaging lower-level replicates. Generic intervals "
              "are conditional on the fixed opinion grid. CIs are unavailable with fewer "
              "than two clusters. Predictions are not clipped.")
    ordered = []
    for scenario in ("unstructured_random", "structured_mechanism"):
        for dynamic in DYNAMICS:
            g = summary[(summary.scenario_class == scenario) & (summary.dynamics == dynamic)]
            if not g.empty:
                ordered.append(("Generic" if scenario == "unstructured_random" else "Structured", dynamic, g.set_index("regime")))
    def law(dynamic):
        return ("Linear consensus" if dynamic == "laplacian" else LABELS[dynamic]).replace("–", "--")
    def opening(caption, label):
        return [f"% {status}; intervention pattern: {pattern}; requires booktabs",
                r"\begin{table*}[t]", r"\centering", r"\footnotesize",
                r"\setlength{\tabcolsep}{4pt}",
                "\\caption{" + status + ". " + caption + " Pattern: " + pattern + ". " + common + "}",
                "\\label{" + label + label_suffix + "}"]
    main = opening("Identification accuracy over the controller's observation interval; this is not the controller's optimized objective.", "tab:identification-main")
    main += [r"\begin{tabular}{llcccc}", r"\toprule",
             r"Benchmark & Dynamics & Single-shot 1-step & Abundant 1-step & Single-shot 5-step & Abundant 5-step \\", r"\midrule"]
    for benchmark, dynamic, group in ordered:
        assert set(group.index) == set(REGIMES), "Publication tables require matched regimes"
        values = [latex_metric(group.loc[regime], metric) for metric in ("one_step_mse", "campaign_mse") for regime in REGIMES]
        main.append(" & ".join([benchmark, law(dynamic), *values]) + r" \\")
    main += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    main_path = output / ("paper_identification_accuracy.tex" if pattern == "overall" else f"paper_identification_{pattern}.tex")
    main_path.write_text("\n".join(main) + "\n", encoding="utf-8")
    diagnostic = opening("Prediction diagnostics and structural recovery. Campaign 1 is the initial uncontrolled campaign; later MSE is undefined for a one-campaign run. Adjacency MAE measures structural recovery; the full horizon is a stress test. Failure entries are trajectory proportions, with nonfinite forecasts included in range violations.", "tab:identification-diagnostics")
    diagnostic += [r"\textbf{(a) Prediction errors and adjacency recovery}\par\smallskip",
                   r"\begin{tabular}{lllccccc}", r"\toprule",
                   r"Benchmark & Dynamics & Regime & First campaign & Later campaigns & Fifth step & Full horizon & Adjacency MAE \\", r"\midrule"]
    for benchmark, dynamic, group in ordered:
        for regime in REGIMES:
            values = [latex_metric(group.loc[regime], metric) for metric in ("first_campaign_mse", "later_campaign_mse", "campaign_fifth_step_mse", "trajectory_mse", "A_MAE")]
            diagnostic.append(" & ".join([benchmark, law(dynamic), "Single-shot" if regime == "single_shot" else "Abundant", *values]) + r" \\")
    diagnostic += [r"\bottomrule", r"\end{tabular}", r"\par\medskip",
                   r"\textbf{(b) Prediction-failure proportions}\par\smallskip",
                   r"\begin{tabular}{lllcccc}", r"\toprule",
                   r"Benchmark & Dynamics & Regime & Full range & Full nonfinite & Local range & Local nonfinite \\", r"\midrule"]
    for benchmark, dynamic, group in ordered:
        for regime in REGIMES:
            values = [latex_metric(group.loc[regime], metric) for metric in ("full_outside_trajectory", "full_nonfinite_trajectory", "campaign_outside_trajectory", "campaign_nonfinite_trajectory")]
            diagnostic.append(" & ".join([benchmark, law(dynamic), "Single-shot" if regime == "single_shot" else "Abundant", *values]) + r" \\")
    diagnostic += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    (output / f"paper_identification_diagnostics{suffix}.tex").write_text("\n".join(diagnostic) + "\n", encoding="utf-8")


def export_results(raw, horizon, output, config):
    output.mkdir(parents=True, exist_ok=True)
    metrics = IDENTIFICATION_METRICS + FAILURE_METRICS
    units = independent_units(raw, metrics)
    summary = summarize_units(units, metrics)
    units.to_csv(output / "identification_independent_units.csv", index=False)
    summary.to_csv(output / "identification_summary.csv", index=False)
    # Pattern-specific results make dependence on intervention choice visible.
    summarize_units(independent_units(raw, metrics, ("pattern",)), metrics, ("pattern",)).to_csv(output / "identification_by_pattern.csv", index=False)
    horizon_metrics = ["one_step_mse", "campaign_mse", "trajectory_mse"]
    hu = independent_units(horizon, horizon_metrics, ("step", "time"))
    hs = summarize_units(hu, horizon_metrics, ("step", "time"))
    hs.to_csv(output / "horizon_summary.csv", index=False)
    campaign_summary = summarize_units(independent_units(horizon, ["campaign_mse"], ("campaign_step",)), ["campaign_mse"], ("campaign_step",))
    campaign_summary.to_csv(output / "campaign_horizon_summary.csv", index=False)
    campaign_pattern_summary = summarize_units(independent_units(horizon, ["campaign_mse"], ("campaign_step", "pattern")), ["campaign_mse"], ("campaign_step", "pattern"))
    campaign_pattern_summary.to_csv(output / "campaign_horizon_by_pattern.csv", index=False)
    summary[["scenario_class", "dynamics", "regime", "n_independent_units", *[x for x in summary.columns if any(x.startswith(metric) for metric in FAILURE_METRICS)]]].to_csv(output / "prediction_failure_summary.csv", index=False)
    complete = raw.environment_id.nunique() == 195 and set(raw.learning_seed) == {0, 1, 2}
    publication_tables(summary, output, complete)
    # Identical comparison tables for each intervention pattern, without
    # pretending that repeated campaigns/trajectories are independent units.
    for pattern in config.patterns:
        pattern_summary = summarize_units(independent_units(raw[raw.pattern == pattern], metrics), metrics)
        publication_tables(pattern_summary, output, complete, pattern)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "axes.titlesize": 10,
                         "legend.fontsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8,
                         "axes.grid": False, "axes.facecolor": "white", "axes.edgecolor": "0.2",
                         "figure.facecolor": "white", "pdf.fonttype": 42, "ps.fonttype": 42})
    from matplotlib.ticker import LogLocator, SymmetricalLogLocator
    fig, axes = plt.subplots(3, 3, figsize=(10.8, 7.0), sharex=True)
    keys = [(s, d) for s in ("unstructured_random", "structured_mechanism") for d in DYNAMICS
            if not hs[(hs.scenario_class == s) & (hs.dynamics == d)].empty]
    for ax, (scenario, dynamic) in zip(axes.flat, keys):
        for regime, style, color, label in [("single_shot", "-", "0.10", "Single-shot"), ("abundant", "--", "0.55", "Abundant")]:
            g = hs[(hs.scenario_class == scenario) & (hs.dynamics == dynamic) & (hs.regime == regime)].sort_values("step")
            ax.plot(g["time"], g.trajectory_mse_mean, linestyle=style, color=color, label=label, linewidth=1.4)
            if g.trajectory_mse_ci_low.notna().all():
                ax.fill_between(g["time"].to_numpy(), g.trajectory_mse_ci_low.to_numpy(), g.trajectory_mse_ci_high.to_numpy(), color=color, alpha=0.12)
        ax.set_title(("Generic: " if scenario == "unstructured_random" else "Structured: ") + LABELS[dynamic])
        panel = hs[(hs.scenario_class == scenario) & (hs.dynamics == dynamic)]
        positive = panel.trajectory_mse_mean.to_numpy()
        positive = positive[np.isfinite(positive) & (positive > 0)]
        threshold = float(positive.min() / 5) if len(positive) else 1e-10
        if (panel.trajectory_mse_mean == 0).any() or not len(positive):
            ax.set_yscale("symlog", linthresh=threshold, linscale=1.0)
            locator = SymmetricalLogLocator(base=10, linthresh=threshold)
            locator.set_params(numticks=6)
            ax.set_ylim(bottom=0)
        else:
            ax.set_yscale("log")
            locator = LogLocator(base=10, numticks=6)
            ax.set_ylim(bottom=float(positive.min() / 2))
        ax.yaxis.set_major_locator(locator)
        ax.spines[["right", "top"]].set_visible(False)
        divergent = raw[(raw.scenario_class == scenario) & (raw.dynamics == dynamic)]
        divergent = int(np.isinf(divergent.trajectory_mse).sum())
        if divergent:
            ax.text(0.03, 0.94, f"{divergent} divergent rollout(s)", transform=ax.transAxes, fontsize=7, va="top")
    for ax in list(axes.flat)[len(keys):]:
        ax.set_visible(False)
    for ax in axes[-1, :]:
        ax.set_xlabel("Rollout time (original simulation clock)")
    for ax in axes[:, 0]:
        ax.set_ylabel("Free-running opinion MSE")
    axes.flat[0].legend(frameon=False)
    if not complete:
        fig.suptitle("PARTIAL BENCHMARK — smoke/test results; not manuscript estimates", fontsize=10)
    fig.tight_layout()
    fig.text(0.5, -0.01, "Logarithmic MSE axes (linear near zero when needed). Nonfinite rollouts retain infinite error in CSVs.", ha="center", fontsize=8)
    for suffix in ("png", "pdf"):
        fig.savefig(output / f"fig01_validation_trajectory_mse_bw.{suffix}", dpi=300, bbox_inches="tight")
    plt.close(fig)
    plot_campaign_horizon(campaign_summary, output / "fig01_validation_campaign_mse_bw", complete)
    for pattern in config.patterns:
        plot_campaign_horizon(campaign_pattern_summary[campaign_pattern_summary.pattern == pattern], output / f"fig01_validation_campaign_{pattern}_bw", complete, pattern)
    return summary


def plot_campaign_horizon(summary, path, complete, pattern="overall"):
    """The primary figure: recursive horizon 1..5, reset only at campaigns."""
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(3, 3, figsize=(10.8, 6.5), sharex=True)
    keys = [(s, d) for s in ("unstructured_random", "structured_mechanism") for d in DYNAMICS
            if not summary[(summary.scenario_class == s) & (summary.dynamics == d)].empty]
    for ax, (scenario, dynamic) in zip(axes.flat, keys):
        for regime, style, color, label in [("single_shot", "-", "0.1", "Single-shot"), ("abundant", "--", "0.55", "Abundant")]:
            g = summary[(summary.scenario_class == scenario) & (summary.dynamics == dynamic) & (summary.regime == regime)].sort_values("campaign_step")
            ax.plot(g.campaign_step, g.campaign_mse_mean, marker="o", markersize=3, linestyle=style, color=color, label=label)
            if g.campaign_mse_ci_low.notna().all():
                ax.fill_between(g.campaign_step.to_numpy(), g.campaign_mse_ci_low.to_numpy(), g.campaign_mse_ci_high.to_numpy(), color=color, alpha=.12)
        ax.set_title(("Generic: " if scenario == "unstructured_random" else "Structured: ") + LABELS[dynamic])
        positive = summary[(summary.scenario_class == scenario) & (summary.dynamics == dynamic)].campaign_mse_mean
        if (positive > 0).all():
            ax.set_yscale("log")
        else:
            ax.set_yscale("symlog", linthresh=1e-10)
        ax.set_xticks(range(1, 6))
        ax.spines[["right", "top"]].set_visible(False)
    for ax in list(axes.flat)[len(keys):]:
        ax.set_visible(False)
    for ax in axes[-1, :]:
        ax.set_xlabel("Prediction horizon within campaign")
    for ax in axes[:, 0]:
        ax.set_ylabel("Campaign-local opinion MSE")
    axes.flat[0].legend(frameon=False)
    fig.suptitle(("" if complete else "PARTIAL BENCHMARK — ") + f"Campaign-local prediction ({pattern})", fontsize=10)
    fig.tight_layout()
    for suffix in ("png", "pdf"):
        fig.savefig(path.with_suffix("." + suffix), dpi=300, bbox_inches="tight")
    plt.close(fig)


def verify_artifacts(config, sanity_checks=True):
    """Read-only preflight: locate all original artifacts; never train models.

    Restore every available regenerated single-shot checkpoint and compare A to
    its original saved run. Missing full weights are counted for later replay.
    Representative validation sanity checks cover all nine benchmark/law cases;
    the execution loop repeats these checks on every evaluated trajectory.
    """
    torch.set_num_threads(config.torch_threads)
    study = FinalExperiments()
    checkpoint_root = OUTPUT / "regenerated_checkpoints" / study.training_fingerprint[:16]
    original_models, reusable, replay_max_error = 0, 0, 0.0
    for spec in study.specs:
        directory = study.ab_root / spec["environment_id"]
        for required in ("dataset.npz", "dataset_meta.json"):
            if not (directory / required).is_file():
                raise FileNotFoundError(directory / required)
        for seed in study.ss["LEARNING_SEEDS"]:
            original = study.single_shot_directory(spec, seed)
            for name in ("manifest.json", "rollout.npz", "A_hat_final.npy", "summary.json"):
                if not (original / name).is_file():
                    raise FileNotFoundError(original / name)
            for ending in ("model_state.pt", "rollout.npz", "summary.json"):
                path = directory / f"learned_seed_{seed:02d}_{ending}"
                if not path.is_file():
                    raise FileNotFoundError(path)
            original_models += 1
            cache = checkpoint_root / spec["environment_id"] / f"single_shot_seed_{seed:02d}.pt"
            if cache.exists():
                _, provenance = obtain_model(study, spec, seed, "single_shot", checkpoint_root, False)
                verification = provenance["verification"]
                assert {"states_max_abs_error", "actions_max_abs_error", "A_hat_max_abs_error"} <= verification.keys()
                replay_max_error = max(replay_max_error, *[x for k, x in verification.items() if k.endswith("max_abs_error")])
                reusable += 1
    checks = []
    if sanity_checks:
        small = replace(config, mode="smoke", environment_ids=(), learning_seeds=(config.learning_seeds[0],),
                        trajectories_per_pattern=1, campaigns=min(2, config.campaigns))
        for spec in study.select_specs(small):
            dataset, separation = validation_dataset(study, spec, small)
            assert separation["precision_aware_transition_overlap"] == 0
            for tr in dataset:
                env = study.ab["make_env"](spec, seed=tr["seed"], initial_opinions=tr["x0"])
                if spec["dynamics"] == "friedkinjohnsen":
                    np.testing.assert_array_equal(env.fj_prejudice, spec["x0"])
                    np.testing.assert_array_equal(env.fj_lambda, spec["dynamics_params"]["fj_lambda"])
                checks.append({"environment_id": spec["environment_id"], "pattern": tr["pattern"],
                               **ground_truth_prediction_check(env, tr)})
    return {"status": "verified", "version": VERSION, "sources": study.sources,
            "environment_definitions": len(study.specs), "abundant_checkpoints": original_models,
            "reusable_single_shot_checkpoints": reusable, "single_shot_replays_remaining": 585 - reusable,
            "saved_replay_max_abs_error": replay_max_error, "ground_truth_checks": checks,
            "qualification": "No training or model evaluation benchmark was launched. Missing single-shot weights will be regenerated and checked against original runs on demand."}


def prepare_full_configuration(config, preflight, smoke_evidence=None):
    """Save the intended full configuration without executing it."""
    full = replace(config, mode="full", environment_ids=())
    assert tuple(full.learning_seeds) == (0, 1, 2) and full.campaigns == 20
    assert full.trajectories_per_pattern == 5
    assert preflight["status"] == "verified" and preflight["environment_definitions"] == 195
    assert preflight["abundant_checkpoints"] == 585
    assert len(preflight["ground_truth_checks"]) == 18, "Run the representative sanity checks before preparing the full run"
    payload = {"status": "prepared_not_launched", "version": VERSION, "configuration": asdict(full),
               "preflight": preflight, "smoke_evidence": str(smoke_evidence) if smoke_evidence else None,
               "expected_model_evaluations": 1170, "expected_model_trajectory_measurements": 11700,
               "command": "python -m opinion_dynamics.experiments.validation_prediction --mode full --learning-seeds 0 1 2 --trajectories 5 --campaigns 20 --torch-threads " + str(full.torch_threads)}
    write_json(OUTPUT / "FULL_BENCHMARK_CONFIG.json", payload)
    return payload


def validate_cached_measurements(cached, run_key, dataset_hash, spec, seed, regime, config, prediction_path):
    """Reject partial, duplicate, stale, or incompatible per-model results."""
    assert cached.get("run_key") == run_key and cached.get("version") == VERSION, "Incompatible cached evaluation version/configuration"
    assert cached.get("validation_hash") == dataset_hash, "Validation dataset changed"
    assert cached.get("environment_fingerprint") == spec["environment_fingerprint"], "Environment changed"
    assert prediction_path.is_file() and cached.get("prediction_sha256") == file_hash(prediction_path), "Prediction file is incomplete or changed"
    provenance = cached["provenance"]
    assert file_hash(provenance["checkpoint_path"]) == provenance["checkpoint_sha256"], "Checkpoint changed"
    raw_keys = set()
    for row in cached["raw"]:
        assert row["environment_id"] == spec["environment_id"] and row["learning_seed"] == seed and row["regime"] == regime
        assert row["validation_hash"] == dataset_hash
        assert set(IDENTIFICATION_METRICS + FAILURE_METRICS) <= row.keys(), "Cached metrics are incomplete"
        key = row["pattern"], row["trajectory"]
        assert key not in raw_keys, "Duplicate cached trajectory"
        raw_keys.add(key)
    expected = {(pattern, trajectory) for pattern in config.patterns for trajectory in range(config.trajectories_per_pattern)}
    assert raw_keys == expected, "Cached trajectories are incomplete or incompatible"
    keys = [(row["pattern"], row["trajectory"], row["step"]) for row in cached["horizon"]]
    expected_horizon = {(p, t, step) for p, t in expected for step in range(1, config.campaigns * 5 + 1)}
    assert len(keys) == len(set(keys)) and set(keys) == expected_horizon, "Cached horizon rows are duplicate or incomplete"
    assert all(row["environment_id"] == spec["environment_id"] and row["learning_seed"] == seed and row["regime"] == regime for row in cached["horizon"])


def run_evaluation(config=EvaluationConfig(), output_root=OUTPUT):
    torch.set_num_threads(config.torch_threads)
    study = FinalExperiments()
    specs = study.select_specs(config)
    run_key = fingerprint({"version": VERSION, "config": asdict(config), "sources": study.sources})[:16]
    output = Path(output_root) / config.mode / run_key
    output.mkdir(parents=True, exist_ok=True)
    print(f"{config.mode.upper()}: {len(specs)} environments, {len(config.learning_seeds)} learning seeds, "
          f"{config.trajectories_per_pattern} trajectories/pattern, {config.campaigns} campaigns.\nOutput: {output}", flush=True)
    write_json(output / "AUDIT.json", study.audit())
    checkpoint_root = Path(output_root) / "regenerated_checkpoints" / study.training_fingerprint[:16]
    manifest = {
        "status": "running", "version": VERSION, "run_key": run_key,
        "config": asdict(config), "sources": study.sources,
        "environment_ids": [s["environment_id"] for s in specs],
        "expected_runs": len(specs) * len(config.learning_seeds) * 2,
        "full_benchmark": len(specs) == 195 and set(config.learning_seeds) == {0, 1, 2},
        "versions": {"python": sys.version, "numpy": np.__version__, "torch": torch.__version__, "pandas": pd.__version__},
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
        "aggregation": "Mean over agents, sampling steps, trajectories equally across patterns; then learning seeds within environment; generic: opinion-grid mean within topology seed; structured: fixed-family mean within environment seed. Student-t df=n_clusters-1. Generic intervals conditional on shared fixed opinion grid; not unconditional crossed-design intervals.",
        "prediction_protocol": "Known impulse at each campaign start; raw predict_next for each t_s, recomputing alpha from predicted states for free run. Score each propagated state, exclude x0 and instantaneous impulse states. No clipping.",
        "principal_multistep_metric": "Campaign-local mean MSE over 5 recursive steps, restarting at the true post-impulse state once per campaign. Also report fifth-step MSE; full trajectory is a separate stress test.",
    }
    write_json(output / "RUN_MANIFEST.json", manifest)
    started = time.perf_counter()
    raw_rows, horizon_rows, timings = [], [], []
    for env_no, spec in enumerate(specs, 1):
        env_id = spec["environment_id"]
        print(f"[{env_no}/{len(specs)}] {env_id}: generate matched validation", flush=True)
        dataset, separation = validation_dataset(study, spec, config)
        sanity = []
        for tr in dataset:
            env = study.ab["make_env"](spec, seed=tr["seed"], initial_opinions=tr["x0"])
            if spec["dynamics"] == "friedkinjohnsen":
                np.testing.assert_array_equal(env.fj_prejudice, spec["x0"])
                np.testing.assert_array_equal(env.fj_lambda, spec["dynamics_params"]["fj_lambda"])
            sanity.append({"pattern": tr["pattern"], "trajectory": tr["trajectory"], **ground_truth_prediction_check(env, tr)})
        dataset_hash = array_hash(*(a for tr in dataset for a in (tr["x0"], tr["actions"], tr["inputs"], tr["targets"])))
        directory = output / "environments" / env_id
        directory.mkdir(parents=True, exist_ok=True)
        write_json(directory / "ground_truth_sanity.json", sanity)
        write_json(directory / "validation_protocol.json", {**separation, "dataset_hash": dataset_hash,
            "environment_fingerprint": spec["environment_fingerprint"],
            "trajectories": [{k: tr[k] for k in ("trajectory", "pattern", "seed", "attempts")} for tr in dataset]})
        arrays = {f"{i:03d}__{k}": tr[k] for i, tr in enumerate(dataset)
                  for k in ("x0", "actions", "inputs", "targets", "campaign_states", "desired", "resistance")}
        np.savez_compressed(directory / "validation.npz", **arrays)
        for seed in config.learning_seeds:
            for regime in REGIMES:
                result_file = directory / f"{regime}_seed_{seed:02d}.json"
                if result_file.exists():
                    cached = read_json(result_file)
                    validate_cached_measurements(cached, run_key, dataset_hash, spec, seed, regime, config,
                                                 directory / f"{regime}_seed_{seed:02d}_predictions.npz")
                    print(f"  {regime}, seed {seed}: reuse completed evaluation", flush=True)
                    raw_rows.extend(cached["raw"])
                    horizon_rows.extend(cached["horizon"])
                    timings.append(cached["timing"])
                    continue
                print(f"  {regime}, learning seed {seed}: restore/regenerate and evaluate", flush=True)
                run_started = time.perf_counter()
                model, provenance = obtain_model(study, spec, seed, regime, checkpoint_root, config.regenerate_missing)
                common = {k: spec.get(k) for k in ("environment_id", "scenario_class", "dynamics", "family", "topology_seed", "opinion_seed", "environment_seed")}
                common.update(learning_seed=seed, regime=regime, A_MAE=provenance["A_MAE"], validation_hash=dataset_hash,
                              checkpoint_sha256=provenance["checkpoint_sha256"], checkpoint_origin=provenance["checkpoint_origin"])
                run_raw, run_horizon, predictions = [], [], {}
                prediction_started = time.perf_counter()
                for i, tr in enumerate(dataset):
                    result = predict_trajectory(model, tr)
                    identity = {**common, "pattern": tr["pattern"], "trajectory": tr["trajectory"], "validation_seed": tr["seed"]}
                    run_raw.append({**identity, "one_step_mse": result["one_step_mse"], "trajectory_mse": result["trajectory_mse"],
                        "campaign_mse": result["campaign_mse"], "campaign_fifth_step_mse": result["campaign_fifth_step_mse"],
                        "first_campaign_mse": result["first_campaign_mse"], "later_campaign_mse": result["later_campaign_mse"],
                        **{metric: result[metric] for metric in FAILURE_METRICS},
                        "prediction_outside_unit_interval_fraction": result["prediction_outside_unit_interval_fraction"],
                        "nonfinite_prediction_fraction": result["nonfinite_prediction_fraction"],
                        "first_nonfinite_horizon": result["first_nonfinite_horizon"],
                        "n_scored_steps": len(result["trajectory_error"]), "n_agents": model.N})
                    for step, (local, free) in enumerate(zip(result["one_step_error"], result["trajectory_error"]), 1):
                        substeps = tr["targets"].shape[1]
                        run_horizon.append({**identity, "step": step, "time": step * model.s,
                            "campaign_index": (step - 1) // substeps, "campaign_step": (step - 1) % substeps + 1,
                            "one_step_mse": float(local), "trajectory_mse": float(free),
                            "campaign_mse": float(result["campaign_error"].reshape(-1)[step - 1])})
                    predictions[f"{i:03d}__free_running"] = result["predictions"]
                    predictions[f"{i:03d}__one_step"] = result["one_step_predictions"]
                    predictions[f"{i:03d}__campaign_local"] = result["campaign_predictions"]
                prediction_elapsed = time.perf_counter() - prediction_started
                prediction_path = directory / f"{regime}_seed_{seed:02d}_predictions.npz"
                prediction_tmp = prediction_path.with_suffix(".npz.tmp")
                with prediction_tmp.open("wb") as handle:
                    np.savez_compressed(handle, **predictions)
                prediction_tmp.replace(prediction_path)
                timing = {"environment_id": env_id, "learning_seed": seed, "regime": regime,
                          "scenario_class": spec["scenario_class"], "dynamics": spec["dynamics"],
                          "elapsed_s": time.perf_counter() - run_started,
                          "restore_or_regenerate_elapsed_s": provenance["restore_or_regenerate_elapsed_s"],
                          "prediction_elapsed_s": prediction_elapsed,
                          "origin": provenance["checkpoint_origin"]}
                timing["cold_elapsed_s"] = timing["elapsed_s"]
                if regime == "single_shot" and provenance["checkpoint_origin"] == "regenerated_checkpoint_cache":
                    timing["cold_elapsed_s"] += provenance["verification"]["fit_elapsed_s"]
                write_json(result_file, {"run_key": run_key, "version": VERSION,
                    "environment_fingerprint": spec["environment_fingerprint"], "prediction_sha256": file_hash(prediction_path),
                    "validation_hash": dataset_hash, "raw": run_raw, "horizon": run_horizon, "provenance": provenance, "timing": timing})
                raw_rows.extend(run_raw)
                horizon_rows.extend(run_horizon)
                timings.append(timing)
        # Save progress after each environment; restart reuses completed runs.
        pd.DataFrame(raw_rows).to_csv(output / "identification_per_trajectory.csv", index=False)
        pd.DataFrame(timings).to_csv(output / "timings.csv", index=False)
    raw, horizon = pd.DataFrame(raw_rows), pd.DataFrame(horizon_rows)
    identity = ["environment_id", "regime", "learning_seed", "pattern", "trajectory"]
    assert not raw.duplicated(identity).any(), "Duplicate trajectory measurements"
    assert not horizon.duplicated(identity + ["step"]).any(), "Duplicate horizon measurements"
    raw.to_csv(output / "identification_per_trajectory.csv", index=False)
    raw[np.isinf(raw[PREDICTION_METRICS]).any(axis=1)].to_csv(output / "divergent_predictions.csv", index=False)
    horizon.to_csv(output / "horizon_per_trajectory.csv", index=False)
    per_seed = raw.groupby(["environment_id", "scenario_class", "dynamics", "family", "topology_seed", "opinion_seed", "environment_seed", "regime", "learning_seed"], dropna=False)[IDENTIFICATION_METRICS + FAILURE_METRICS].mean().reset_index()
    per_seed.to_csv(output / "identification_per_environment_seed.csv", index=False)
    summary = export_results(raw, horizon, output, config)
    # Stratify the observed timing by benchmark and dynamics, respecting the
    # 25 generic versus 15 structured environments per law. This is a local CPU
    # extrapolation, not a promise about another machine or learning seed.
    td = pd.DataFrame(timings)
    strata = td.groupby(["scenario_class", "dynamics", "regime"])[["elapsed_s", "cold_elapsed_s", "prediction_elapsed_s"]].mean().reset_index()
    strata["full_model_count"] = np.where(strata.scenario_class.eq("unstructured_random"), 25 * 3, 15 * 3)
    prediction_scale = (5 / config.trajectories_per_pattern) * (20 / config.campaigns)
    cold_target = strata.cold_elapsed_s + strata.prediction_elapsed_s * (prediction_scale - 1)
    warm_target = strata.elapsed_s + strata.prediction_elapsed_s * (prediction_scale - 1)
    cost = {"timed_strata": len(strata), "expected_full_strata": 18,
            "target_trajectories_per_pattern": 5, "target_campaigns": 20,
            "serial_full_model_hours_extrapolated": float((cold_target * strata.full_model_count).sum() / 3600),
            "serial_full_cached_model_hours_extrapolated": float((warm_target * strata.full_model_count).sum() / 3600),
            "covers_all_strata": len(strata) == 18,
            "qualification": "Original training budgets. Cold estimate includes recorded original replay fit time even when checkpoints are cached. Prediction time is scaled to five trajectories/pattern and 20 campaigns. Excludes notebook startup, validation data I/O and plotting; early stops, other seeds and hardware can change runtime."}
    write_json(output / "COST_ESTIMATE.json", cost)
    manifest.update(status="success", elapsed_s=time.perf_counter() - started,
                    completed_at_utc=datetime.now(timezone.utc).isoformat(),
                    completed_runs=len(per_seed), n_validation_trajectories=len(raw),
                    result_scope="complete benchmark" if manifest["full_benchmark"] else "partial benchmark; not manuscript estimates")
    assert manifest["completed_runs"] == manifest["expected_runs"]
    write_json(output / "RUN_MANIFEST.json", manifest)
    print(f"Saved {len(per_seed)} model evaluations to {output}", flush=True)
    return output, summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("smoke", "full"), default="smoke")
    parser.add_argument("--trajectories", type=int, default=2, help="per intervention pattern")
    parser.add_argument("--campaigns", type=int, default=20)
    parser.add_argument("--torch-threads", type=int, default=2)
    parser.add_argument("--learning-seeds", type=int, nargs="+")
    parser.add_argument("--environment-ids", nargs="+", default=[])
    parser.add_argument("--no-regenerate", action="store_true")
    parser.add_argument("--audit-only", action="store_true")
    parser.add_argument("--preflight", action="store_true", help="Verify artifacts and representative sanity checks; do not run the benchmark")
    args = parser.parse_args()
    if args.audit_only:
        print(json.dumps(FinalExperiments().audit(), indent=2))
        return
    seeds = tuple(args.learning_seeds) if args.learning_seeds else ((0, 1, 2) if args.mode == "full" else (0,))
    config = EvaluationConfig(mode=args.mode, trajectories_per_pattern=args.trajectories,
        campaigns=args.campaigns, learning_seeds=seeds, environment_ids=tuple(args.environment_ids),
        torch_threads=args.torch_threads, regenerate_missing=not args.no_regenerate)
    if args.preflight:
        print(json.dumps(verify_artifacts(config), indent=2))
        return
    run_evaluation(config)


if __name__ == "__main__":
    main()
