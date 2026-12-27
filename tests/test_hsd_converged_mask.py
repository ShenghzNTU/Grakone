"""Every row of an ``hsd`` batch ends on its own.

The SOCP fixture is analytic: min q'x subject to ||x|| <= radius, with
optimum -radius*q/||q||.
"""
import unittest

import torch


@unittest.skipUnless(torch.cuda.is_available(),'requires CUDA and sparse cuDSS')
class HSDCompletedMaskTests(unittest.TestCase):
    def test_mixed_batch_retains_infeasibility_certificate(self):
        """An infeasible row is reported as such; the other row is solved."""
        from grakone.core.ipm_augmented import solve_batch_augmented
        from grakone.settings import Settings
        from grakone.status import PRIMAL_INFEASIBLE, SOLVED

        dtype, device = torch.float64, 'cuda'
        p = torch.zeros(1, 1, dtype=dtype, device=device)
        q = torch.ones(2, 1, dtype=dtype, device=device)
        # -x <= -1 and x <= 0 is infeasible in row 0.  Replacing -1 by
        # +1 in row 1 gives -1 <= x <= 0 with optimum x=-1.
        a = torch.tensor([[-1.0], [1.0]], dtype=dtype, device=device)
        b = torch.tensor(
            [[-1.0, 0.0], [1.0, 0.0]], dtype=dtype, device=device)
        x, z, _objective, _iterations, status = solve_batch_augmented(
            p, q, a, b, [('l', 2)],
            Settings.with_numeric_focus(1, max_iter=300),
            return_backward_info=False, prepare_backward=False,
            p_is_zero=True)
        self.assertEqual(int(status[0]), PRIMAL_INFEASIBLE)
        self.assertEqual(int(status[1]), SOLVED)
        self.assertAlmostEqual(float(x[1, 0]), -1.0, places=7)
        self.assertTrue(bool(torch.isfinite(z).all()))

    def test_wide_cost_range_reaches_the_analytic_optimum(self):
        """Rows whose costs span four orders of magnitude finish at different
        iterations; each must still reach -radius*q/||q||."""
        from grakone.core.ipm_augmented import solve_batch_augmented
        from grakone.settings import Settings

        dtype, device = torch.float64, 'cuda'
        magnitudes = torch.logspace(-2, 2, 16, dtype=dtype, device=device)
        q = magnitudes[:, None] * torch.tensor(
            [[1.0, 0.2]], dtype=dtype, device=device)
        radius = torch.linspace(0.5, 2.0, len(q), dtype=dtype, device=device)
        p = torch.zeros(2, 2, dtype=dtype, device=device)
        a = torch.tensor(
            [[0., 0.], [-1., 0.], [0., -1.]], dtype=dtype, device=device)
        b = torch.zeros(len(q), 3, dtype=dtype, device=device)
        b[:, 0] = radius
        settings = Settings.with_numeric_focus(1, max_iter=80)
        x, _z, _objective, iterations, status, info = solve_batch_augmented(
            p, q, a, b, [('q', 3)], settings, return_backward_info=True,
            p_is_zero=True)
        self.assertTrue(bool((status == 0).all()))
        self.assertLess(iterations, settings.max_iter)
        self.assertTrue(bool(torch.isfinite(x).all()))
        self.assertTrue(bool((x.norm(dim=1) <= radius + 1e-5).all()))
        optimum = -radius * q.norm(dim=1)
        error = ((q * x).sum(1) - optimum).abs()
        # The 1e-7 gap tolerance applies to the equilibrated problem; allow
        # two orders of magnitude for the scaling back.
        self.assertTrue(bool(
            (error <= 1e-5 * optimum.abs().clamp(min=1.0)).all()))
        stats = info['hsd_backward']['stats']
        self.assertTrue(bool(torch.isfinite(stats['centering_residual']).all()))
        self.assertLessEqual(float(stats['centering_residual'].max()),
                             settings.backward_centering_tol)


if __name__=='__main__':
    unittest.main(verbosity=2)
