"""Every solve runs on CUDA through cuDSS; unsupported requests are errors."""
import unittest

import torch

from grakone.core.solve import solve, solve_batch
from grakone.settings import Settings


def problem(device):
    """min 0.5 x'x + q'x  subject to  x >= 0."""
    options = dict(dtype=torch.float64, device=device)
    p = torch.eye(2, **options)
    q = torch.tensor([[1.0, -2.0], [-1.0, 0.5]], **options)
    a = -torch.eye(2, **options)
    b = torch.zeros(2, 2, **options)
    return p, q, a, b, [('l', 2)]


def layer_problem():
    """The same problem as a layer whose parameter is q."""
    import cvxpy as cp
    from grakone import GrakoneLayer

    x = cp.Variable(2)
    q = cp.Parameter(2)
    layer = GrakoneLayer(
        cp.Problem(cp.Minimize(0.5 * cp.sum_squares(x) + q @ x), [x >= 0]),
        parameters=[q], variables=[x])
    value = torch.tensor(
        [[1.0, -2.0], [-1.0, 0.5]], dtype=torch.float64, device='cuda')
    return layer, value


class NoFallbackTests(unittest.TestCase):
    def test_positional_backend_cannot_disable_quadratic_term(self):
        p, q, a, b, cones = problem('cpu')
        with self.assertRaises(TypeError):
            solve(p, q[0], a, b[0], cones, None, 'cudss')
        with self.assertRaises(TypeError):
            solve_batch(p, q, a, b, cones, None, 'hsd', True, 'cudss', True)

    def test_cpu_data_is_rejected(self):
        for method in ('hsd', 'ori'):
            with self.subTest(method=method), self.assertRaises(ValueError):
                solve_batch(*problem('cpu'), method=method)

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA required')
    def test_earlier_solve_does_not_change_the_next(self):
        for method in ('hsd', 'ori'):
            with self.subTest(method=method):
                arguments = {'method': method}
                used, value = layer_problem()
                used(3.0 * value.flip(0), solver_args=arguments)
                repeated, = used(value, solver_args=arguments)
                fresh, _ = layer_problem()
                first, = fresh(value, solver_args=arguments)
                torch.testing.assert_close(
                    repeated, first, atol=1e-10, rtol=0)

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA required')
    def test_removed_preparation_mode_is_rejected(self):
        settings = Settings(hsd_soc_preparation='cartesian')
        with self.assertRaises(ValueError):
            solve_batch(*problem('cuda'), settings)

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA required')
    def test_iteration_limit_is_warned_about(self):
        from grakone.status import MAX_ITERATIONS

        for method in ('hsd', 'ori'):
            with self.subTest(method=method):
                with self.assertWarnsRegex(
                        UserWarning, '2/2 problems did not converge in 2'):
                    result = solve_batch(
                        *problem('cuda'), Settings(max_iter=2),
                        method=method, return_backward_info=False)
                self.assertEqual(
                    result[4].tolist(), [MAX_ITERATIONS, MAX_ITERATIONS])

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA required')
    def test_unknown_solver_argument_is_rejected(self):
        layer, value = layer_problem()
        for arguments in ({'max_iter': 5}, {'epss': 1e-9},
                          {'kkt_backend': 'cudss'}, {'warm_start_mode': 'none'},
                          {'eps': 1e-9, 'backward_muu': 1e-9}):
            with self.subTest(solver_args=arguments):
                with self.assertRaisesRegex(ValueError, 'unknown solver_args'):
                    layer(value, solver_args=arguments)
        # Every accepted key together still solves.
        solution, = layer(value, solver_args={
            'method': 'hsd', 'max_iters': 100, 'eps': 1e-8,
            'backward_mu': 1e-5, 'device': 'cuda', 'raise_on_error': True})
        torch.testing.assert_close(
            solution, torch.clamp(-value, min=0), rtol=0, atol=1e-6)

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA required')
    def test_backward_mu_is_per_call(self):
        for method in ('hsd', 'ori'):
            with self.subTest(method=method):
                layer, value = layer_problem()
                reference, _ = layer_problem()
                reference.settings.backward_mu = 1e-3
                q = (0.1 * value).requires_grad_()
                args = {'method': method, 'backward_mu': 1e-3}
                x, = layer(q, solver_args=args)
                # Leave the first graph pending while solving with the default.
                default, = layer(q, solver_args={'method': method})
                expected, = reference(q, solver_args={'method': method})
                self.assertEqual(layer.settings.backward_mu, 1e-7)
                self.assertEqual(args, {'method': method, 'backward_mu': 1e-3})
                torch.testing.assert_close(x, default, atol=1e-7, rtol=0)
                default_grad, = torch.autograd.grad(default.sum(), q)
                grad, = torch.autograd.grad(x.sum(), q)
                expected_grad, = torch.autograd.grad(expected.sum(), q)
                torch.testing.assert_close(grad, expected_grad, rtol=1e-6, atol=1e-8)
                self.assertGreater((grad - default_grad).abs().max().item(), 1e-3)

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA required')
    @torch.no_grad()
    def test_backward_mu_for_centered_inference(self):
        layer, q = layer_problem()
        layer.output_centered = True
        reference, _ = layer_problem()
        reference.output_centered = True
        reference.settings.backward_mu = 1e-3
        x, = layer(q, solver_args={'backward_mu': 1e-3})
        expected, = reference(q)
        default, = layer(q)
        torch.testing.assert_close(x, expected, atol=1e-8, rtol=1e-6)
        self.assertGreater((x - default).abs().max().item(), 1e-5)
        with self.assertRaisesRegex(ValueError, 'positive backward_mu'):
            layer(q, solver_args={'backward_mu': 0})

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA required')
    def test_terminal_adjoint_and_invalid_overrides(self):
        layer, value = layer_problem()
        value.requires_grad_()
        x, = layer(value, solver_args={'backward_mu': 0})
        x.sum().backward()
        self.assertEqual(layer.last_backward_stats['method'], 'hsd')
        self.assertEqual(layer.last_backward_stats['centering_iterations'], 0)
        self.assertIn('terminal_mu', layer.last_backward_stats)
        self.assertTrue(torch.isfinite(value.grad).all())
        with self.assertRaisesRegex(ValueError, 'method'):
            layer(value, solver_args={'method': 'auto'})
        with self.assertRaisesRegex(ValueError, 'backward_mu'):
            layer(value, solver_args={'method': 'ori', 'backward_mu': 0})
        for invalid in (-1, float('nan'), float('inf'), True, '0.1', None):
            with self.subTest(mu=invalid), self.assertRaisesRegex(ValueError, 'backward_mu'):
                layer(value, solver_args={'backward_mu': invalid})

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA required')
    def test_failed_centering_is_reported(self):
        from grakone import CenteringFailure, SolverError

        # One except clause catches every failure a solve reports.
        self.assertTrue(issubclass(CenteringFailure, SolverError))
        settings = Settings(backward_centering_max_iter=1,
                            backward_centering_tol=1e-30)
        for method in ('hsd', 'ori'):
            with self.subTest(method=method):
                with self.assertRaises(CenteringFailure) as caught:
                    solve_batch(*problem('cuda'), settings, method=method)
                self.assertEqual(caught.exception.rows, [0, 1])
                self.assertEqual(caught.exception.steps, 1)
                self.assertEqual(len(caught.exception.residuals), 2)

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA required')
    def test_failed_centering_names_the_unfinished_rows(self):
        from grakone import CenteringFailure

        p, q, a, b, cones = problem('cuda')
        # With q = 0 both x and z vanish at the solution and centering takes
        # several steps; the first row needs one.
        q = torch.tensor([[1.0, -2.0], [0.0, 0.0]],
                         dtype=q.dtype, device=q.device)
        settings = Settings(backward_centering_max_iter=1)
        with self.assertRaises(CenteringFailure) as caught:
            solve_batch(p, q, a, b, cones, settings)
        failure = caught.exception
        self.assertEqual(failure.rows, [1])
        self.assertEqual(failure.steps, 1)
        self.assertEqual(len(failure.residuals), 1)
        self.assertGreater(
            failure.residuals[0], settings.backward_centering_tol)
        self.assertIn('1 of 2 batch rows [1]', str(failure))
        # Without the failed row the rest of the batch goes through.
        x, *_ = solve_batch(p, q[:1], a, b[:1], cones, settings)
        torch.testing.assert_close(
            x, (-q[:1]).clamp(min=0), atol=1e-5, rtol=0)

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA required')
    def test_both_methods_solve_on_cuda(self):
        p, q, a, b, cones = problem('cuda')
        expected = (-q).clamp(min=0)
        for method in ('hsd', 'ori'):
            with self.subTest(method=method):
                x, *_ = solve_batch(p, q, a, b, cones, method=method,
                                    return_backward_info=False)
                torch.testing.assert_close(x, expected, atol=1e-5, rtol=0)


if __name__ == '__main__':
    unittest.main(verbosity=2)
