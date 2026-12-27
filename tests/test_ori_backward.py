"""Finite-difference correctness check for method='ori'."""

import unittest

import torch

from grakone.core.solve import solve_batch
from grakone.settings import Settings


def _risk_portfolio(assets=6):
    """One risk-constrained portfolio in conic form, on the GPU.

        minimize   -mu'w
        subject to sum(w) = 1,  w >= 0,  ||F w|| <= sigma

    sigma is 1.5 times the risk of the equal-weight portfolio, which leaves
    that portfolio strictly feasible and makes the risk bound bind at the
    solution.
    """
    device, dtype = 'cuda', torch.float64
    generator = torch.Generator().manual_seed(42)
    factor = 0.3 * torch.randn(
        assets, assets, generator=generator, dtype=dtype)
    returns = 1.0 + 0.5 * torch.randn(
        1, assets, generator=generator, dtype=dtype)
    sigma = 1.5 * float(torch.linalg.vector_norm(factor.mean(dim=1)))

    a_soc = torch.zeros(assets + 1, assets, dtype=dtype)
    a_soc[1:] = -factor
    a = torch.cat([
        torch.ones(1, assets, dtype=dtype),
        -torch.eye(assets, dtype=dtype),
        a_soc,
    ])
    b = torch.zeros(1, 2 * assets + 2, dtype=dtype)
    b[0, 0] = 1.0
    b[0, assets + 1] = sigma
    return {
        'P': torch.zeros(assets, assets, dtype=dtype, device=device),
        'q': (-returns).to(device),
        'A': a.to(device),
        'b': b.to(device),
        'cone_specs': [('z', 1), ('l', assets), ('q', assets + 1)],
        'factor': factor.to(device),
        'sigma': sigma,
    }


@unittest.skipUnless(torch.cuda.is_available(), 'CUDA unavailable')
class OriBackwardTests(unittest.TestCase):
    def test_ori_adjoint_matches_finite_mu_central_point_fd(self):
        """The gradient is that of the point at ``backward_mu``, not of the
        solution."""
        data = _risk_portfolio()
        settings = Settings.with_numeric_focus(1, max_iter=100)
        settings.backward_mu = 1e-4
        settings.backward_centering_tol = 1e-9
        settings.backward_centering_max_iter = 100
        torch.manual_seed(9)
        upstream = torch.randn(1, 6, device='cuda', dtype=torch.float64)

        def central_solution(q, differentiate=False):
            result = solve_batch(
                data['P'], q, data['A'], data['b'], data['cone_specs'],
                settings=settings, method='ori',
                return_backward_info=True)
            x_star, _z, _objective, _iters, statuses, backward_info = result
            self.assertTrue(bool((statuses == 0).all()))
            prep = backward_info['ori_backward']
            x_mu = prep['x'] * backward_info['prob'].d
            if differentiate:
                gradient = backward_info['backward_full_fn'](
                    upstream, backward_info)['dq']
                return x_star.detach(), x_mu.detach(), gradient.detach()
            backward_info.clear()
            return x_star.detach(), x_mu.detach(), None

        q0 = data['q'].clone()
        x_star, _x_mu, adjoint = central_solution(q0, differentiate=True)
        # The fixture is meant to exercise the cone: the risk bound binds.
        risk = torch.linalg.vector_norm(x_star[0] @ data['factor'].T)
        self.assertAlmostEqual(float(risk), data['sigma'], delta=1e-5)

        step = 2e-5
        finite_difference = torch.zeros_like(q0)
        for column in range(q0.shape[1]):
            q_plus = q0.clone()
            q_minus = q0.clone()
            q_plus[0, column] += step
            q_minus[0, column] -= step
            _, x_plus, _ = central_solution(q_plus)
            _, x_minus, _ = central_solution(q_minus)
            finite_difference[0, column] = (
                ((x_plus - x_minus) * upstream).sum() / (2.0 * step))

        relative = ((adjoint - finite_difference).norm()
                    / finite_difference.norm().clamp(min=1e-30))
        cosine = torch.nn.functional.cosine_similarity(
            adjoint, finite_difference, dim=1)
        self.assertLess(float(relative), 2e-5)
        self.assertGreater(float(cosine.min()), 0.999999)


if __name__ == '__main__':
    unittest.main(verbosity=2)
