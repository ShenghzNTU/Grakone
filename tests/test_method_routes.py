"""Regression checks for the ``method`` option."""

import unittest

import cvxpy as cp
import numpy as np
import torch

from grakone import GrakoneLayer
from grakone.core.solve import solve_batch
from grakone.settings import Settings


def _shortest_path():
    """Shortest path across a 5x5 grid with a tiny norm term.

    Returns the problem, its cost parameter and flow variable, and two rows
    of positive edge costs.
    """
    nodes = 25
    edges = []
    for node in range(nodes):
        if (node + 1) % 5 != 0:
            edges.append((node, node + 1))
        if node + 5 < nodes:
            edges.append((node, node + 5))
    incidence = np.zeros((nodes, len(edges)))
    for column, (tail, head) in enumerate(edges):
        incidence[tail, column] = -1.0
        incidence[head, column] = 1.0
    supply = np.zeros(nodes)
    supply[0], supply[-1] = -1.0, 1.0
    cost = cp.Parameter(len(edges))
    flow = cp.Variable(len(edges))
    problem = cp.Problem(
        cp.Minimize(cost @ flow + 1e-6 * cp.pnorm(flow, p=2)),
        [flow >= 0, flow <= 1, incidence @ flow == supply])
    values = 1.0 + 4.0 * np.random.RandomState(0).rand(2, len(edges))
    return problem, cost, flow, torch.tensor(
        values, dtype=torch.float64, device='cuda')


def _settings():
    settings = Settings.with_numeric_focus(
        1, max_iter=200, iterative_refinement_steps=3)
    settings.backward_mu = 1e-7
    settings.backward_centering_tol = 1e-4
    settings.backward_centering_max_iter = 500
    settings.backward_centering_step_fraction = 0.99
    settings.backward_centering_frozen_k_steps = 1
    settings.backward_centering_kkt_refinement_steps = 0
    settings.backward_centering_refinement_steps = 0
    settings.backward_cudss_refinement_steps = 0
    return settings


@unittest.skipUnless(torch.cuda.is_available(), 'CUDA unavailable')
class MethodRouteTests(unittest.TestCase):
    def run_route(self, method, seed):
        """Solve and differentiate once; method None leaves the default."""
        problem, parameter, variable, values = _shortest_path()
        torch.manual_seed(seed)
        upstream = torch.randn(
            values.shape[1], device='cuda', dtype=torch.float64)
        layer = GrakoneLayer(
            problem, parameters=[parameter], variables=[variable],
            settings=_settings())
        parameter_map = layer._parameter_map('cuda')
        self.assertTrue(parameter_map.p_is_zero)
        self.assertEqual(parameter_map.P_gpu.numel(), 0)
        value = values.detach().clone().requires_grad_(True)
        solver_args = {} if method is None else {'method': method}
        solution, = layer(value, solver_args=solver_args)
        (solution @ upstream).sum().backward()
        return (solution.detach(), value.grad.detach(),
                layer.last_backward_stats)

    def test_ori_uses_checkpoint_and_standard_prep_controls(self):
        solution, gradient, stats = self.run_route('ori', seed=37)

        self.assertEqual(stats['method'], 'ori')
        self.assertEqual(stats['preparation_policy'], 'ori')
        self.assertEqual(stats['centering_tolerance'], 1e-4)
        self.assertEqual(stats['centering_frozen_k_steps'], 1)
        self.assertEqual(stats['centering_kkt_refinement_steps'], 0)
        self.assertEqual(stats['main_kkt_refinement_steps'], 0)
        self.assertEqual(stats['backward_refinement_steps_configured'], 0)
        self.assertEqual(stats['final_factorizations'], 1)
        self.assertGreaterEqual(stats['centering_factorizations'], 0)
        self.assertEqual(stats['numeric_factorizations'], sum((
            stats['initialization_factorizations'],
            stats['mehrotra_factorizations'],
            stats['centering_factorizations'],
            stats['final_factorizations'],
        )))
        self.assertTrue(bool(torch.isfinite(solution).all()))
        self.assertTrue(bool(torch.isfinite(gradient).all()))
        torch.testing.assert_close(
            stats['actual_mu_diff'],
            torch.full_like(stats['actual_mu_diff'], 1e-7),
            rtol=1e-12, atol=1e-15)
        self.assertLessEqual(
            float(stats['centering_residual'].max()), 1.0001e-4)
        self.assertTrue(
            bool(torch.isfinite(stats['checkpoint_mu_original']).all()))

        kkt_stats = stats['kkt_stats']
        self.assertGreaterEqual(
            kkt_stats['numeric_factorizations'],
            stats['centering_factorizations']
            + stats['final_factorizations'])
        self.assertGreaterEqual(stats['centering_solve_reuse_rhs'], 0)
        self.assertEqual(stats['backward_solve_reuse_rhs'], 1)

    def test_default_matches_explicit_hsd(self):
        """The default is the ``hsd`` method, forward and backward."""
        explicit = self.run_route('hsd', seed=91)
        default = self.run_route(None, seed=91)

        torch.testing.assert_close(
            default[0], explicit[0], rtol=1e-9, atol=1e-10)
        # Centering stops at a residual of 1e-4, so the gradients of two calls
        # agree to about that, not to the last digit.
        torch.testing.assert_close(
            default[1], explicit[1], rtol=2e-4, atol=2e-7)
        cosine = torch.nn.functional.cosine_similarity(
            default[1].reshape(1, -1), explicit[1].reshape(1, -1), dim=1)
        self.assertGreater(float(cosine), 1.0 - 1e-8)
        self.assertEqual(default[2]['method'], 'hsd')
        self.assertNotIn('preparation_policy', default[2])
        for key in ('centering_iterations', 'centering_factorizations',
                    'final_factorizations'):
            self.assertEqual(default[2][key], explicit[2][key])

    def test_hsd_selects_the_homogeneous_forward_backward_pair(self):
        solution, gradient, stats = self.run_route('hsd', seed=19)
        self.assertEqual(stats['method'], 'hsd')
        self.assertIn('final_hsd_scalar_residual', stats)
        self.assertNotIn('preparation_policy', stats)
        self.assertTrue(bool(torch.isfinite(solution).all()))
        self.assertTrue(bool(torch.isfinite(gradient).all()))


class MethodNameTests(unittest.TestCase):
    def test_removed_method_names_are_rejected(self):
        for method in ('auto', 'original_smooth', 'original_nt_mu',
                       'original_nt_hsd_smooth', 'hsd_baseline',
                       'ipm', 'augmented', 'hsde'):
            with self.subTest(method=method):
                with self.assertRaisesRegex(
                        ValueError, r"\('hsd', 'ori'\)"):
                    solve_batch(None, None, None, None, (), method=method)


if __name__ == '__main__':
    unittest.main(verbosity=2)
