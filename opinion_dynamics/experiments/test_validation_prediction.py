"""Scientific invariants for the held-out prediction experiment.

Run with: python -m unittest opinion_dynamics.experiments.test_validation_prediction -v
"""
import copy
from pathlib import Path
import tempfile
import unittest
import re

import numpy as np
import pandas as pd
import torch
from scipy.stats import t

from opinion_dynamics.experiments.validation_prediction import (
    EvaluationConfig, GraphIdentifierEnv, checkpoint_roundtrip, independent_units,
    predict_trajectory, restore_model, student_ci, read_json, write_json,
    PrecisionOverlapIndex, ground_truth_prediction_check, NetworkGraph, DYNAMICS,
    pair_keys,
    IDENTIFICATION_METRICS, FAILURE_METRICS, publication_tables, validate_cached_measurements,
    file_hash, VERSION, summarize_units,
)


class IncrementModel(torch.nn.Module):
    N = 2
    s = 0.1

    def predict_next(self, x):
        return x + 0.1


def example():
    return dict(x0=np.zeros(2), actions=np.zeros((1, 2)),
                desired=np.ones(2), resistance=np.zeros(2),
                inputs=np.zeros((1, 2, 2)), targets=np.zeros((1, 2, 2)))


class PredictionTests(unittest.TestCase):
    def test_free_run_does_not_teacher_force(self):
        tr = example()
        result = predict_trajectory(IncrementModel(), tr)
        self.assertAlmostEqual(result["one_step_mse"], 0.01, places=7)
        self.assertAlmostEqual(result["trajectory_mse"], 0.025, places=7)
        np.testing.assert_allclose(result["predictions"][0], [[0.1, 0.1], [0.2, 0.2]])
        changed = copy.deepcopy(tr)
        changed["inputs"][:] = 0.9
        changed["targets"][:] = 0.5
        result_changed = predict_trajectory(IncrementModel(), changed)
        np.testing.assert_array_equal(result["predictions"], result_changed["predictions"])

    def test_control_applied_once_per_campaign_with_resistance(self):
        tr = example()
        tr["actions"][0] = [0.2, 0.2]
        tr["resistance"] = np.array([0.0, 0.5])
        result = predict_trajectory(IncrementModel(), tr)
        np.testing.assert_allclose(result["predictions"][0], [[0.3, 0.2], [0.4, 0.3]], atol=1e-7)

    def test_control_between_campaigns_does_not_reset_predicted_state(self):
        tr = example()
        tr["inputs"] = tr["targets"] = np.zeros((2, 2, 2))
        tr["actions"] = np.array([[0, 0], [0.2, 0.2]])
        result = predict_trajectory(IncrementModel(), tr)
        np.testing.assert_allclose(result["predictions"][1], [[0.46, 0.46], [0.56, 0.56]], atol=1e-7)

    def test_raw_predictions_are_not_clipped(self):
        tr = example()
        tr["x0"][:] = 1.0
        result = predict_trajectory(IncrementModel(), tr)
        self.assertGreater(result["predictions"].min(), 1)
        self.assertEqual(result["prediction_outside_unit_interval_fraction"], 1)

    def test_alpha_is_recomputed_from_each_predicted_state(self):
        torch.manual_seed(42)
        model = GraphIdentifierEnv(N=2, s=0.1, hidden_dim=16).eval()
        tr = example()
        tr["x0"] = np.array([0.1, 0.9])
        seen = []
        hook = model.alpha_net.register_forward_pre_hook(lambda module, args: seen.append(args[0].detach().clone()))
        result = predict_trajectory(model, tr)
        hook.remove()
        self.assertEqual(len(seen), 5)  # batched one-step + two full + two campaign steps
        self.assertFalse(torch.equal(seen[1], seen[2]))
        np.testing.assert_allclose(seen[2][0, :, 0, 0].numpy(), result["predictions"][0, 0])

    def test_campaign_rollout_resets_only_between_campaigns(self):
        tr = example()
        tr["inputs"] = np.zeros((2, 5, 2))
        tr["inputs"][1] = 0.2
        tr["targets"] = np.zeros((2, 5, 2))
        tr["actions"] = np.zeros((2, 2))
        result = predict_trajectory(IncrementModel(), tr)
        np.testing.assert_allclose(result["campaign_predictions"][0, :, 0], [.1, .2, .3, .4, .5], atol=1e-7)
        np.testing.assert_allclose(result["campaign_predictions"][1, :, 0], [.3, .4, .5, .6, .7], atol=1e-7)
        self.assertAlmostEqual(result["campaign_mse"], .19, places=6)
        self.assertAlmostEqual(result["campaign_fifth_step_mse"], .37, places=6)
        self.assertAlmostEqual(result["trajectory_mse"], .385, places=6)
        self.assertAlmostEqual(result["first_campaign_mse"], .11, places=6)
        self.assertAlmostEqual(result["later_campaign_mse"], .27, places=6)

    def test_single_campaign_later_mse_is_unavailable_not_zero(self):
        tr = example()
        tr["inputs"] = tr["targets"] = np.zeros((1, 5, 2))
        result = predict_trajectory(IncrementModel(), tr)
        self.assertAlmostEqual(result["first_campaign_mse"], .11, places=6)
        self.assertEqual(result["first_campaign_mse"], result["campaign_mse"])
        self.assertTrue(np.isnan(result["later_campaign_mse"]))
        units = pd.DataFrame([dict(scenario_class="unstructured_random", dynamics="laplacian",
                                   regime="single_shot", later_campaign_mse=np.nan)])
        summary = summarize_units(units, ["later_campaign_mse"])
        self.assertTrue(summary.later_campaign_mse_mean.isna().all())
        self.assertTrue(summary.later_campaign_mse_ci_low.isna().all())

    def test_mixed_precision_overlap_without_broad_nearby_matching(self):
        original = np.array([[.123456789123, .987654321987, .345678912345]])
        lower = original.astype(np.float32).astype(np.float64)
        self.assertFalse(pair_keys(original[:, :1], original[:, 1:]).intersection(pair_keys(lower[:, :1], lower[:, 1:])))
        self.assertTrue(PrecisionOverlapIndex(original).matches(lower)[0])
        self.assertTrue(PrecisionOverlapIndex(lower).matches(original)[0])
        self.assertTrue(PrecisionOverlapIndex(original).matches(original)[0])
        # Two distinct float64 states in the same float32 bin remain distinct.
        nearby = original + 1e-10
        self.assertTrue(np.array_equal(original.astype(np.float32), nearby.astype(np.float32)))
        self.assertFalse(PrecisionOverlapIndex(original).matches(nearby)[0])

    def test_checkpoint_roundtrip_preserves_all_parameters_and_rng(self):
        torch.manual_seed(55)
        model = GraphIdentifierEnv(N=3, s=0.1, hidden_dim=16).eval()
        rng = torch.get_rng_state().clone()
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "model.pt"
            restored = checkpoint_roundtrip(model, path, {"test": True})
            self.assertTrue(torch.equal(rng, torch.get_rng_state()))
            for name, value in model.state_dict().items():
                self.assertTrue(torch.equal(value, restored.state_dict()[name]))
            payload = torch.load(path, weights_only=False)
            del payload["state_dict"]["alpha_net.0.weight"]
            with self.assertRaises(RuntimeError):
                restore_model(payload)

    def test_t_intervals_and_crossed_seed_aggregation(self):
        rows = []
        for graph in range(5):
            for opinion in range(5):
                for learner in range(3):
                    rows.append(dict(scenario_class="unstructured_random", dynamics="laplacian", regime="single_shot",
                                     environment_id=f"{graph}/{opinion}", topology_seed=graph, environment_seed=np.nan,
                                     learning_seed=learner, mse=graph + opinion + learner))
        units = independent_units(pd.DataFrame(rows), ["mse"])
        self.assertEqual(len(units), 5)
        np.testing.assert_allclose(units.mse, [3, 4, 5, 6, 7])
        mean, low, high = student_ci(units.mse)
        self.assertEqual(mean, 5)
        self.assertAlmostEqual(high - mean, t.ppf(.975, 4) * np.std([3, 4, 5, 6, 7], ddof=1) / np.sqrt(5))
        self.assertAlmostEqual(mean - low, high - mean)
        self.assertTrue(np.isnan(student_ci([1])[1]))

    def test_original_budget_limits_and_seed_contract(self):
        for kwargs in (dict(campaigns=21), dict(learning_seeds=(7,)), dict(validation_seed=1200000)):
            with self.assertRaises(ValueError):
                EvaluationConfig(**kwargs)

    def test_structured_families_are_clustered_by_shared_seed(self):
        rows = [dict(scenario_class="structured_mechanism", dynamics="friedkinjohnsen", regime="abundant",
                     environment_id=f"{family}/{seed}", topology_seed=np.nan, environment_seed=seed,
                     family=family, mse=family + seed)
                for family in range(3) for seed in range(5)]
        units = independent_units(pd.DataFrame(rows), ["mse"])
        self.assertEqual(len(units), 5)
        np.testing.assert_array_equal(units.mse, [1, 2, 3, 4, 5])

    def test_divergence_is_retained_and_has_no_misleading_ci(self):
        class DivergentModel(IncrementModel):
            def predict_next(self, x):
                return torch.full_like(x, float("inf"))
        result = predict_trajectory(DivergentModel(), example())
        self.assertTrue(np.isinf(result["trajectory_mse"]))
        self.assertEqual(result["first_nonfinite_horizon"], 1)
        self.assertEqual(result["nonfinite_prediction_fraction"], 1)
        self.assertTrue(np.isinf(result["trajectory_error"]).all())
        mean, low, high = student_ci([0.1, np.inf])
        self.assertTrue(np.isinf(mean))
        self.assertTrue(np.isnan(low) and np.isnan(high))
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "result.json"
            write_json(path, {"mse": result["trajectory_mse"], "ci": low})
            restored = read_json(path)
            self.assertTrue(np.isinf(restored["mse"]) and np.isnan(restored["ci"]))


class ExportAndResumeTests(unittest.TestCase):
    def test_complete_latex_environments_columns_and_rows(self):
        rows = []
        for scenario in ("unstructured_random", "structured_mechanism"):
            for dynamic in DYNAMICS if scenario == "unstructured_random" else DYNAMICS[2:5]:
                for regime in ("single_shot", "abundant"):
                    row = dict(scenario_class=scenario, dynamics=dynamic, regime=regime, n_independent_units=1)
                    for metric in IDENTIFICATION_METRICS + FAILURE_METRICS:
                        row.update({metric + "_mean": 1e-4, metric + "_ci_low": np.nan, metric + "_ci_high": np.nan})
                    row["later_campaign_mse_mean"] = np.nan
                    rows.append(row)
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary)
            publication_tables(pd.DataFrame(rows), output)
            main = (output / "paper_identification_accuracy.tex").read_text(encoding="utf-8")
            secondary = (output / "paper_identification_diagnostics.tex").read_text(encoding="utf-8")
            for source, expected in ((main, [(6, 10)]), (secondary, [(8, 19), (7, 19)])):
                self.assertIn(r"\begin{table*}", source)
                self.assertIn(r"\end{table*}", source)
                self.assertIn(r"\caption{", source)
                self.assertIn(r"\label{", source)
                self.assertIn("Smoke / partial", source)
                self.assertIn("CI n/a", source)
                tabs = re.findall(r"\\begin\{tabular\}\{([^}]+)\}(.*?)\\end\{tabular\}", source, re.S)
                self.assertEqual(len(tabs), len(expected))
                for (columns, body), (ncols, nrows) in zip(tabs, expected):
                    self.assertEqual(len(columns), ncols)
                    data_rows = [line for line in body.splitlines() if " & " in line]
                    self.assertEqual(len(data_rows), nrows)
                    self.assertTrue(all(line.count(" & ") == ncols - 1 for line in data_rows))
            self.assertIn("Linear consensus", main)
            self.assertIn("Hegselmann--Krause", main)
            self.assertIn(r"\textemdash", secondary)

    def test_cache_validation_rejects_duplicates_stale_and_partial_results(self):
        config = EvaluationConfig(trajectories_per_pattern=1, campaigns=1)
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            prediction = directory / "predictions.npz"
            checkpoint = directory / "checkpoint.pt"
            prediction.write_bytes(b"complete predictions")
            checkpoint.write_bytes(b"checkpoint")
            raw, horizon = [], []
            for pattern in config.patterns:
                row = dict(environment_id="example", regime="single_shot", learning_seed=0,
                           validation_hash="validation", pattern=pattern, trajectory=0)
                raw.append({**row, **dict.fromkeys(IDENTIFICATION_METRICS + FAILURE_METRICS, 0.)})
                horizon += [{**row, "step": step} for step in range(1, 6)]
            cached = dict(run_key="run", version=VERSION, validation_hash="validation", environment_fingerprint="environment",
                          prediction_sha256=file_hash(prediction), raw=raw, horizon=horizon,
                          provenance=dict(checkpoint_path=str(checkpoint), checkpoint_sha256=file_hash(checkpoint)))
            def validate(value):
                validate_cached_measurements(value, "run", "validation", {"environment_id": "example", "environment_fingerprint": "environment"}, 0, "single_shot", config, prediction)
            validate(cached)
            duplicate = copy.deepcopy(cached)
            duplicate["raw"].append(duplicate["raw"][0])
            with self.assertRaisesRegex(AssertionError, "Duplicate"):
                validate(duplicate)
            stale = copy.deepcopy(cached)
            stale["run_key"] = "different configuration"
            with self.assertRaisesRegex(AssertionError, "Incompatible"):
                validate(stale)
            partial = copy.deepcopy(cached)
            partial["horizon"].pop()
            with self.assertRaisesRegex(AssertionError, "incomplete"):
                validate(partial)
            missing_metric = copy.deepcopy(cached)
            del missing_metric["raw"][0]["first_campaign_mse"]
            with self.assertRaisesRegex(AssertionError, "metrics"):
                validate(missing_metric)


def simulator_fixture(dynamic, controlled):
    A = np.array([[0, .7, .2, .1], [.2, 0, .5, .3], [.6, .1, 0, .3], [.2, .4, .4, 0]])
    x0 = np.array([.15, .37, .63, .85])
    prejudice = np.array([.12, .48, .55, .91])
    env = NetworkGraph(connectivity_matrix=A, num_agents=4,
        max_u=.2, budget=6, desired_opinion=1., initial_opinions=x0,
        t_campaign=.5, t_s=.1, dynamics_model=dynamic, fj_lambda=.98,
        fj_prejudice=prejudice, hk_epsilon=.5, hk_include_self=True,
        nonlinear_beta=4., repulsion_epsilon=.3, repulsion_strength=.1,
        control_resistance=np.array([0., .1, .2, .3]),
        terminate_when_converged=False, max_steps=10, seed=2)
    env.reset()
    actions, inputs, targets, states = [], [], [], [x0.copy()]
    for campaign in range(3):
        action = np.array([.15, .1, .02, .03]) if controlled and campaign else np.zeros(4)
        state, _, _, _, info = env.step(action)
        inter = info["intermediate_states"]
        actions.append(action)
        inputs.append(inter[:-1])
        targets.append(inter[1:])
        states.append(state.copy())
    tr = dict(x0=x0, desired=env.desired_opinion_vector.copy(),
        resistance=env.control_resistance.copy(), actions=np.asarray(actions),
        inputs=np.asarray(inputs), targets=np.asarray(targets), campaign_states=np.asarray(states))
    return env, tr


class GroundTruthTimelineTests(unittest.TestCase):
    def test_all_six_laws_both_intervention_patterns(self):
        for dynamic in DYNAMICS:
            for controlled in (False, True):
                with self.subTest(dynamic=dynamic, controlled=controlled):
                    env, tr = simulator_fixture(dynamic, controlled)
                    result = ground_truth_prediction_check(env, tr)
                    self.assertLessEqual(result["full_max_abs_error"], 2e-12)
                    self.assertLessEqual(result["campaign_max_abs_error"], 2e-12)
                    self.assertEqual(result["sampling_steps"], 15)
                    self.assertEqual(result["impulses"], 3)

    def test_detects_double_impulse_and_timeline_shift(self):
        env, tr = simulator_fixture("friedkinjohnsen", True)
        changed = copy.deepcopy(tr)
        from opinion_dynamics.experiments.validation_prediction import true_dynamics
        changed["inputs"][1, 0] = true_dynamics.apply_impulse_control(changed["inputs"][1, 0], changed["actions"][1], changed["desired"], changed["resistance"])
        with self.assertRaises(AssertionError):
            ground_truth_prediction_check(env, changed)
        changed = copy.deepcopy(tr)
        changed["targets"] = np.roll(changed["targets"], 1, axis=1)
        with self.assertRaises(AssertionError):
            ground_truth_prediction_check(env, changed)

    def test_fixed_fj_prejudice_and_susceptibility_are_required(self):
        env, tr = simulator_fixture("friedkinjohnsen", False)
        p = env.fj_prejudice.copy()
        env.reset(randomize_opinions=True)
        np.testing.assert_array_equal(env.fj_prejudice, p)
        ground_truth_prediction_check(env, tr)
        env.fj_lambda = .5
        with self.assertRaises(AssertionError):
            ground_truth_prediction_check(env, tr)
        env.fj_lambda = .98
        env.fj_prejudice = tr["x0"]
        with self.assertRaises(AssertionError):
            ground_truth_prediction_check(env, tr)


if __name__ == "__main__":
    unittest.main()
