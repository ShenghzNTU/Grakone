"""SOC arithmetic must not depend on the absolute size of a cone's entries.

On the central path det(s) * det(z) = mu**2. With a small barrier parameter,
or a cone whose dual is small (a 1e-6 norm penalty gives z of order 1e-7), a
regular central point has a determinant far below 1e-14. Absolute thresholds
go wrong there: with a 1e-14 floor on the determinants the NT scaling is that
of a different point, and with a 1e-14 test in the step-length quadratic the
boundary is not found.
"""
import unittest

import torch

from grakone.core.batch_solver import (
    _batch_soc_scaling,
    _batch_soc_scaling_rescaled,
    _batch_soc_step_length,
)
from grakone.core.soc_grouped import SOCGroups

DEVICES = ['cpu'] + (['cuda'] if torch.cuda.is_available() else [])


def cone_det(value):
    tail = torch.linalg.vector_norm(value[:, 1:], dim=1)
    return (value[:, 0] - tail) * (value[:, 0] + tail)


def small_dual_pair(batch, dim, device):
    """s of order one in the interior; z of order 1e-7 with det(z) ~ 1e-17."""
    generator = torch.Generator().manual_seed(11)
    s = torch.randn(batch, dim, generator=generator, dtype=torch.float64)
    s[:, 0] = torch.linalg.vector_norm(s[:, 1:], dim=1) + 0.5
    z = torch.randn(batch, dim, generator=generator, dtype=torch.float64)
    z[:, 0] = torch.linalg.vector_norm(z[:, 1:], dim=1) * (1.0 + 1e-3)
    z = z * (1e-7 / z[:, :1])
    return s.to(device), z.to(device)


class SmallScaleSOCTests(unittest.TestCase):
    def check_scaling(self, s, z, eta, w, lam, hs):
        mapped = torch.bmm(hs, z.unsqueeze(2)).squeeze(2)
        error = (torch.linalg.vector_norm(mapped - s, dim=1)
                 / torch.linalg.vector_norm(s, dim=1))
        self.assertLess(float(error.max()), 1e-8)       # H z = s
        product = (s * z).sum(1)
        self.assertLess(
            float(((lam * lam).sum(1) / product - 1).abs().max()), 1e-8)
        self.assertLess(
            float((cone_det(lam).square() / (cone_det(s) * cone_det(z))
                   - 1).abs().max()), 1e-6)

    def test_scaling_is_exact_below_the_determinant_floor(self):
        batch, dim = 16, 9
        for device in DEVICES:
            with self.subTest(device=device, route='serial'):
                s, z = small_dual_pair(batch, dim, device)
                self.assertLess(float(cone_det(z).max()), 1e-14)
                self.check_scaling(s, z, *_batch_soc_scaling_rescaled(
                    s, z, batch, dim, s.device, s.dtype))
                # The routine with the floor gives another scaling here.
                _eta, _w, _lam, floored = _batch_soc_scaling(
                    s, z, batch, dim, s.device, s.dtype)
                mapped = torch.bmm(floored, z.unsqueeze(2)).squeeze(2)
                self.assertGreater(float(
                    (torch.linalg.vector_norm(mapped - s, dim=1)
                     / torch.linalg.vector_norm(s, dim=1)).min()), 1e-2)
            with self.subTest(device=device, route='grouped'):
                s, z = small_dual_pair(batch, dim, device)
                groups = SOCGroups([slice(0, dim)], device)
                (_group, eta, w, lam, hs), = groups.scaling(
                    s, z, common_rescale=True).grouped
                self.check_scaling(s, z, eta, w, lam, hs)

    def test_step_length_is_scale_invariant(self):
        batch, dim = 16, 9
        generator = torch.Generator().manual_seed(5)
        x = torch.randn(batch, dim, generator=generator, dtype=torch.float64)
        x[:, 0] = torch.linalg.vector_norm(x[:, 1:], dim=1) + 0.3
        # The head does not move, so only the quadratic sees the boundary.
        dx = torch.randn(batch, dim, generator=generator, dtype=torch.float64)
        dx[:, 0] = 0.0
        for device in DEVICES:
            xd, dxd = x.to(device), dx.to(device)
            reference = _batch_soc_step_length(xd, dxd)
            self.assertLess(float(reference.max()), 1e3)
            trial = xd + reference[:, None] * dxd
            self.assertLess(float((cone_det(trial) / cone_det(xd)).abs().max()),
                            1e-9)
            for scale in (1e-8, 1e-12):
                with self.subTest(device=device, scale=scale, route='serial'):
                    torch.testing.assert_close(
                        _batch_soc_step_length(scale * xd, scale * dxd),
                        reference, rtol=1e-10, atol=0)
                with self.subTest(device=device, scale=scale, route='grouped'):
                    groups = SOCGroups([slice(0, dim)], device)
                    interior = torch.ones_like(xd)
                    interior[:, 0] = 10.0
                    still = torch.zeros_like(xd)
                    for args in ((scale * xd, interior, scale * dxd, still),
                                 (interior, scale * xd, still, scale * dxd)):
                        torch.testing.assert_close(
                            groups.step_length(*args).clone(), reference,
                            rtol=1e-10, atol=0)

    @unittest.skipUnless(torch.cuda.is_available(),
                         'requires CUDA and sparse cuDSS')
    def test_tiny_norm_penalty_prepares_at_the_true_central_point(self):
        """min c'x + 1e-7 ||x||  on the simplex: an LP vertex whose SOC dual
        is small; at backward_mu=1e-9 det(z) of the prepared point is below
        1e-14."""
        from grakone.core.ipm_augmented import solve_batch_augmented
        from grakone.settings import Settings
        from grakone.status import SOLVED

        dtype, device = torch.float64, 'cuda'
        k, batch = 6, 32
        n, m = k + 1, 1 + k + (k + 1)
        a = torch.zeros(m, n, dtype=dtype, device=device)
        a[0, :k] = 1.0                                   # sum(x) = 1
        a[1:1 + k, :k] = -torch.eye(k, dtype=dtype, device=device)  # x >= 0
        a[1 + k, k] = -1.0                               # (t, x) in SOC
        a[2 + k:, :k] = -torch.eye(k, dtype=dtype, device=device)
        b = torch.zeros(batch, m, dtype=dtype, device=device)
        b[:, 0] = 1.0
        generator = torch.Generator().manual_seed(3)
        q = torch.empty(batch, n, dtype=dtype)
        q[:, :k] = 0.5 + torch.rand(batch, k, generator=generator, dtype=dtype)
        q[:, k] = 1e-7
        q = q.to(device)
        p = torch.zeros(n, n, dtype=dtype, device=device)
        specs = [('z', 1), ('l', k), ('q', k + 1)]
        for backward_mu in (1e-7, 1e-9):
            for mode in ('auto', 'spectral'):
                with self.subTest(backward_mu=backward_mu, mode=mode):
                    settings = Settings(max_iter=300)
                    settings.backward_mu = backward_mu
                    settings.hsd_soc_preparation = mode
                    *_solution, status, info = solve_batch_augmented(
                        p, q, a, b, specs, settings,
                        return_backward_info=True, prepare_backward=True,
                        p_is_zero=True)
                    self.assertTrue(bool((status == SOLVED).all()))
                    prepared = info['hsd_backward']
                    stats = prepared['stats']
                    self.assertLessEqual(int(stats['centering_iterations']), 40)
                    self.assertLessEqual(
                        float(stats['centering_residual'].max()),
                        float(settings.backward_centering_tol))


if __name__ == '__main__':
    unittest.main(verbosity=2)
