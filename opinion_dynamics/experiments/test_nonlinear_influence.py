"""Small checks of the ablation equation, timing, rankings and feasible actions."""
import contextlib
import io
import unittest
from unittest.mock import patch

import numpy as np
import torch

from opinion_dynamics.identify_nonlinear_unbounded import GraphIdentifierEnv
from opinion_dynamics.experiments import analyze_nonlinear_influence as analysis


class NonlinearInfluenceTests(unittest.TestCase):
    def test_alpha_one_matches_original_predictor_with_zero_alpha_network(self):
        with contextlib.redirect_stdout(io.StringIO()):
            model = GraphIdentifierEnv(N=3, s=.1, hidden_dim=4)
        with torch.no_grad():
            for parameter in model.alpha_net.parameters():
                parameter.zero_()
            x = torch.tensor([[.1, .6, .9], [.7, .3, .2]])
            expected = model.predict_next(x)
            actual = analysis.alpha_one_next(x, model.A_hat(), model.s)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_campaign_resets_and_post_impulse_is_not_applied_twice(self):
        # Two swap-coupled nodes, s=.1; first recorded post-impulse state .6,.2.
        adjacency = np.array([[0., 1.], [1., 0.]])
        inputs = np.array([[[[.6, .2], [.56, .24]], [[.2, .8], [.26, .74]]]])
        one, campaign = analysis.static_predictions(inputs, adjacency, .1)
        np.testing.assert_allclose(campaign[0, 0], [[.56, .24], [.528, .272]], atol=1e-7)
        np.testing.assert_allclose(campaign[0, 1, 0], [.26, .74], atol=1e-7)
        np.testing.assert_allclose(one[0, 0, 1], [.528, .272], atol=1e-7)

    def test_uniform_positive_edge_rescaling_does_not_change_centrality(self):
        a = np.array([[0, .8, .2], [.1, 0, .9], [.4, .6, 0]])
        np.testing.assert_allclose(analysis.policy.centrality_from_matrix(a),
                                   analysis.policy.centrality_from_matrix(7*a), atol=1e-12)

    def test_different_low_rank_nodes_can_produce_identical_allocations(self):
        left, right = np.array([5., 4, 3, 2]), np.array([5., 4, 2, 3])
        u = analysis.policy.waterfill_from_scores(left, np.full(4, .2), .3)
        v = analysis.policy.waterfill_from_scores(right, np.full(4, .2), .3)
        values = analysis.compare_rankings(left, right, u, v, .3)
        self.assertLess(values['score_spearman'], 1)
        self.assertEqual(values['top2_overlap'], 1)
        self.assertEqual(values['allocation_moved'], 0)
        self.assertEqual(values['allocation_equal'], 1)
        np.testing.assert_allclose(u, [.2, .1, 0, 0])

    def test_allocation_distance_and_undefined_rank_are_explicit(self):
        values = analysis.compare_rankings(None, None, np.array([.2, .1, 0]),
                                           np.array([0., .1, .2]), .3)
        self.assertAlmostEqual(values['allocation_moved'], 2/3)
        self.assertTrue(np.isnan(values['score_spearman']))
        self.assertTrue(np.isnan(analysis.spearman(np.ones(3), np.arange(3))))

    def test_exact_environment_float32_cap_is_preserved_in_reference_actions(self):
        adjacency = np.array([[0., .5, .5], [.5, 0, .5], [.5, .5, 0]])
        centrality = np.array([.5, .3, .2])
        config = dict(max_u=.2, target=1., B_campaign=6/19, lambda_mix=1.)
        with patch.object(analysis.policy, 'learned_lambda_mix_scores',
                          return_value=(centrality, centrality, adjacency)):
            _, _, actions = analysis.allocations_at_state(None, adjacency, centrality, np.zeros(3), config)
        self.assertEqual(actions['true'][0], float(np.float32(.2)))
        self.assertEqual(actions['full'][0], actions['true'][0])
        self.assertAlmostEqual(actions['true'][1], 6/19-float(np.float32(.2)), places=15)

    def test_historical_actions_use_pre_intervention_states_and_no_invented_scores(self):
        config = dict(max_u=.2, B_campaign=6/19)
        states = np.repeat((np.arange(21)/21)[:, None], 15, axis=1)
        action = np.zeros(15)
        action[:2] = [float(np.float32(.2)), 6/19-float(np.float32(.2))]
        recorded = np.vstack([np.zeros(15), np.tile(action, (19, 1))])
        scores = {key: np.arange(15, dtype=float) for key in ['true', 'static', 'full']}
        actions = {key: action for key in scores}
        with patch.object(analysis, 'allocations_at_state', return_value=(scores, scores, actions)) as at_state:
            rows, vectors = analysis.ranking_diagnostics(None, None, None, states, recorded, config, {})
        np.testing.assert_array_equal(np.stack([call.args[3] for call in at_state.call_args_list]), states[1:20])
        historical = [row for row in rows if row['predictor'] == 'historical_action_to_true']
        self.assertEqual([row['campaign'] for row in historical], list(range(1, 20)))
        self.assertTrue(all(np.isnan(row['score_spearman']) for row in historical))
        self.assertTrue(all(row['scope'] == 'genuine_recorded_online_action' for row in historical))
        self.assertTrue(all(row['allocation_moved'] == 0 for row in historical))
        self.assertEqual(vectors.shape, (19, 8, 15))

    def test_tiny_score_fallback_matches_original_policy_before_allocation(self):
        adjacency = np.array([[0., .5, .5], [.5, 0, .5], [.5, .5, 0]])
        centrality = np.array([.5, .3, .2])
        config = dict(max_u=.2, target=1., B_campaign=6/19, lambda_mix=1.)
        with patch.object(analysis.policy, 'learned_lambda_mix_scores',
                          return_value=(np.array([3., 2., 1.])*1e-15, centrality, adjacency)):
            scores, _, actions = analysis.allocations_at_state(None, adjacency, centrality, np.zeros(3), config)
        np.testing.assert_array_equal(scores['full'], np.ones(3))
        self.assertEqual(actions['full'][2], float(np.float32(.2)))
        self.assertEqual(actions['full'][0], 0.)


if __name__ == '__main__':
    unittest.main()
