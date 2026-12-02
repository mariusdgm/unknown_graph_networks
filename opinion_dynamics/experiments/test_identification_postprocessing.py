"""Small numerical tests for saved-array persistence analysis; no fitting."""
import hashlib
import json
import unittest

import numpy as np
import pandas as pd

from opinion_dynamics.experiments.analyze_identification_mse import (
    METRICS, ENV_COLUMNS, CASE_KEY, persistence_predictions, persistence_metrics,
    pair_with_persistence, aggregate, extended_quantile, t_interval, squared_errors,
    scientific_manifest, verify_manifest_identity, verify_measurements_equal,
)


class PersistenceTests(unittest.TestCase):
    def test_one_step_uses_true_input_and_campaign_uses_only_start(self):
        inputs = np.array([[[0.2], [0.3], [0.4], [0.5], [0.6]]])
        targets = inputs + .1
        values, horizon = persistence_metrics(inputs, targets)
        self.assertAlmostEqual(values["one_step_mse"], .01)
        self.assertAlmostEqual(values["campaign_mse"], .11)
        self.assertAlmostEqual(values["first_campaign_mse"], .11)
        self.assertAlmostEqual(values["campaign_fifth_step_mse"], .25)
        self.assertTrue(np.isnan(values["later_campaign_mse"]))
        np.testing.assert_allclose(horizon, [.01, .04, .09, .16, .25])

    def test_campaign_boundaries_reset_to_each_observed_post_impulse_state(self):
        inputs = np.array([[[.2], [.3], [.4], [.5], [.6]], [[.8], [.7], [.6], [.5], [.4]]])
        one, campaign = persistence_predictions(inputs)
        np.testing.assert_array_equal(one, inputs)
        np.testing.assert_allclose(campaign[:, :, 0], [[.2] * 5, [.8] * 5])
        targets = np.array([[[.3], [.4], [.5], [.6], [.7]], [[.7], [.6], [.5], [.4], [.3]]])
        values, _ = persistence_metrics(inputs, targets)
        self.assertAlmostEqual(values["later_campaign_mse"], .11)
        self.assertAlmostEqual(values["campaign_mse"], .11)

    def test_intervention_is_already_in_input_and_must_not_be_applied_twice(self):
        # A known .5 impulse to opinion .2 toward 1 produces post-state .6.
        # The true dynamics then hold .6. Persistence must have zero error.
        inputs = np.full((2, 5, 3), .6)
        values, _ = persistence_metrics(inputs, inputs.copy())
        for metric in METRICS:
            self.assertEqual(values[metric], 0)

    def test_nonfinite_predictions_are_not_dropped(self):
        predictions = np.zeros((2, 5, 2))
        predictions[0, 0, 0] = np.nan
        errors = squared_errors(predictions, np.zeros_like(predictions))
        self.assertTrue(np.isinf(errors[0, 0]))
        self.assertTrue(np.isinf(errors.mean()))
        self.assertEqual(extended_quantile([1, np.inf, np.inf], .5), np.inf)
        self.assertEqual(extended_quantile([1, 2, np.inf, np.inf], .75), np.inf)
        self.assertEqual(t_interval([1, 2, np.inf])[0], np.inf)
        self.assertTrue(np.isnan(t_interval([1, 2, np.inf])[1]))


class ExportIntegrityTests(unittest.TestCase):
    def measurements(self):
        return pd.DataFrame([
            dict(environment_id="e", regime="single_shot", learning_seed=0,
                 pattern="controlled", trajectory=i, campaign_mse=value,
                 trajectory_mse=np.inf if i else .1, full_nonfinite_trajectory=i,
                 checkpoint_sha256="unchanged", first_nonfinite_horizon=np.nan if not i else 15.)
            for i, value in enumerate([.1, .2])])

    def test_reordered_cached_exports_are_equivalent(self):
        current = self.measurements()
        cached = current.rename(columns={"regime": "predictor"}).assign(persistence_campaign_mse=.3, delta_campaign_mse=-.1)
        verify_measurements_equal(current.iloc[::-1, ::-1], cached)

    def test_measurement_changes_including_tiny_changes_and_failures_are_rejected(self):
        original = self.measurements()
        for column, value in [("campaign_mse", np.nextafter(.1, 1.)),
                              ("trajectory_mse", np.inf), ("full_nonfinite_trajectory", 1),
                              ("checkpoint_sha256", "changed"), ("trajectory", 99)]:
            with self.subTest(column=column):
                changed = original.copy()
                changed.loc[0, column] = value
                with self.assertRaisesRegex(AssertionError, "measurement values changed"):
                    verify_measurements_equal(changed, original)

    def test_missing_columns_or_duplicate_identities_are_rejected(self):
        original = self.measurements()
        for changed in [original.drop(columns="checkpoint_sha256"), pd.concat([original, original.iloc[:1]])]:
            with self.assertRaises(AssertionError):
                verify_measurements_equal(changed, original)

    def test_manifest_timing_is_ignored_but_scientific_changes_are_rejected(self):
        identity = dict(version="v1", config={"campaigns": 20}, sources={"evaluator": "original"})
        key = hashlib.sha256(json.dumps(identity, sort_keys=True, default=str).encode()).hexdigest()[:16]
        manifest = dict(identity, run_key=key, status="success", completed_runs=1170,
                        started_at_utc="old", completed_at_utc="old", elapsed_s=20000)
        previous = scientific_manifest(manifest)
        resumed = dict(manifest, started_at_utc="new", completed_at_utc="new", elapsed_s=200)
        verify_manifest_identity(resumed, key, previous)
        with self.assertRaisesRegex(AssertionError, "fingerprint changed"):
            verify_manifest_identity(dict(resumed, config={"campaigns": 10}), key, previous)
        with self.assertRaisesRegex(AssertionError, "scientific manifest changed"):
            verify_manifest_identity(dict(resumed, completed_runs=1), key, previous)


class PairingTests(unittest.TestCase):
    def test_persistence_is_not_replicated_for_inference_and_pairing_is_matched(self):
        baseline, learned = [], []
        for graph in range(5):
            for opinion in range(2):
                for pattern in ("controlled", "uncontrolled"):
                    meta = dict(environment_id=f"{graph}/{opinion}", scenario_class="unstructured_random",
                                dynamics="laplacian", family="graph", topology_seed=graph,
                                opinion_seed=opinion, environment_seed=np.nan, pattern=pattern, trajectory=0)
                    baseline.append({**meta, "predictor": "persistence", **dict.fromkeys(METRICS, 1 + graph)})
                    for seed, offset in ((0, -.25), (1, .5)):
                        learned.append({**meta, "regime": "single_shot", "learning_seed": seed,
                                        **dict.fromkeys(METRICS, 1 + graph + offset)})
        baseline, learned = pd.DataFrame(baseline), pd.DataFrame(learned)
        paired = pair_with_persistence(learned, baseline).rename(columns={"regime": "predictor"})
        self.assertEqual(len(baseline), 20)
        self.assertEqual(len(paired), 40)
        cases = paired.groupby(CASE_KEY, dropna=False)[["delta_campaign_mse", "campaign_mse"]].mean().reset_index()
        base_cases = baseline.groupby(ENV_COLUMNS + ["predictor"], dropna=False)[["campaign_mse"]].mean().reset_index()
        summary, _ = aggregate(pd.concat([cases, base_cases]), ["campaign_mse"])
        p = summary[summary.predictor == "persistence"].iloc[0]
        self.assertEqual(p.n_cases, 10)  # 10 environments, never 20 learning-seed cases
        self.assertEqual(p.n_clusters, 5)
        differences, units = aggregate(cases, ["delta_campaign_mse"], paired=True)
        self.assertAlmostEqual(differences.iloc[0]["mean"], .125)
        self.assertEqual(differences.iloc[0].improvement_fraction, .5)
        self.assertEqual(differences.iloc[0].n_cases, 20)
        self.assertEqual(len(units), 5)

    def test_duplicate_baseline_measurements_are_rejected(self):
        base = pd.DataFrame([dict(environment_id="e", pattern="p", trajectory=0, **dict.fromkeys(METRICS, 0.))] * 2)
        with self.assertRaises(AssertionError):
            pair_with_persistence(base, base)


if __name__ == "__main__":
    unittest.main()
