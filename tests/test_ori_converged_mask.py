"""A converged row of an ``ori`` batch stays as it is while others go on."""

import inspect
import unittest
from unittest.mock import patch

import torch


@unittest.skipUnless(torch.cuda.is_available(), 'requires CUDA and sparse cuDSS')
class OriCompletedMaskTests(unittest.TestCase):
    def run_case(self, poison=False, prepare=False):
        import grakone.core.ori as ori
        from grakone.settings import Settings

        dtype, device = torch.float64, 'cuda'
        magnitudes = torch.logspace(-2, 2, 16, dtype=dtype, device=device)
        q = magnitudes[:, None] * torch.tensor(
            [[1.0, 0.2]], dtype=dtype, device=device)
        radius = torch.linspace(0.5, 2.0, len(q), dtype=dtype, device=device)
        p = torch.zeros(2, 2, dtype=dtype, device=device)
        a = torch.tensor(
            [[0.0, 0.0], [-1.0, 0.0], [0.0, -1.0]],
            dtype=dtype, device=device)
        b = torch.zeros(len(q), 3, dtype=dtype, device=device)
        b[:, 0] = radius
        settings = Settings.with_numeric_focus(1, max_iter=80)
        check_original = ori._check_convergence
        factory_original = ori.make_kkt_solver
        ever = torch.zeros(len(q), dtype=torch.bool, device=device)
        first = None
        first_checkpoint = None
        first_indices = torch.full(
            (len(q),), -1, dtype=torch.int64, device=device)
        first_ready_iteration = None
        acceptance_delay = torch.arange(len(q), device=device) % 3
        poison_calls = 0

        def observe(*args, **kwargs):
            nonlocal first, first_checkpoint, ever, first_indices
            nonlocal first_ready_iteration
            state = args[:3]
            frame = inspect.currentframe().f_back
            checkpoint = frame.f_locals['checkpoint']
            iteration = frame.f_locals['iteration']
            del frame
            if first is not None:
                for current, saved in zip(state, first):
                    self.assertTrue(torch.equal(current[ever], saved[ever]))
            if first_checkpoint is not None and checkpoint is not None:
                for current, saved in zip(checkpoint, first_checkpoint):
                    self.assertTrue(torch.equal(current[ever], saved[ever]))
            now = check_original(*args, **kwargs)
            if first_ready_iteration is None and bool(now.any()):
                first_ready_iteration = iteration
            if first_ready_iteration is not None:
                now = now & (
                    iteration >= first_ready_iteration + acceptance_delay)
            new = now & ~ever
            first_indices = torch.where(new, iteration, first_indices)

            def retain(values, saved):
                if saved is None:
                    saved = tuple(v.clone() for v in values)
                return tuple(torch.where(
                    new.reshape((-1,) + (1,) * (v.ndim - 1)), v, old).clone()
                    for v, old in zip(values, saved))

            first = retain(state, first)
            if checkpoint is not None:
                first_checkpoint = retain(checkpoint, first_checkpoint)
            ever |= now
            return now

        def factory(*args, **kwargs):
            kkt = factory_original(*args, **kwargs)
            self.assertEqual(type(kkt).__name__, 'CuDSSKKT')
            if poison:
                def wrap(real):
                    def solve(rhs):
                        nonlocal poison_calls
                        answer = real(rhs)
                        if bool(ever.any()) and not bool(ever.all()):
                            answer[ever] = float('nan')
                            poison_calls += 1
                        return answer
                    return solve
                kkt.solve = wrap(kkt.solve)
                kkt.solve_reuse = wrap(kkt.solve_reuse)
            return kkt

        with patch.object(ori, '_check_convergence', observe), \
             patch.object(ori, 'make_kkt_solver', factory), torch.no_grad():
            result = ori.solve_batch_ori(
                p, q, a, b, [('q', 3)], settings,
                return_backward_info=prepare, prepare_backward=prepare)
        x, _z, _objective, iterations, status = result[:5]
        self.assertTrue(bool((status == 0).all()))
        self.assertTrue(bool(torch.isfinite(x).all()))
        self.assertEqual(iterations, int(first_indices.max()) + 1)
        self.assertLess(iterations, settings.max_iter)
        self.assertTrue(bool((x.norm(dim=1) <= radius + 1e-5).all()))
        optimum = -radius * q.norm(dim=1)
        self.assertTrue(bool(((q * x).sum(1) - optimum < 1e-5).all()))
        if poison:
            self.assertGreater(poison_calls, 0)
        if prepare:
            self.assertIsNotNone(first_checkpoint)
            prep = result[5]['ori_backward']
            residual = prep['stats']['centering_residual']
            self.assertTrue(bool(torch.isfinite(residual).all()))
            self.assertLessEqual(
                float(residual.max()),
                settings.backward_centering_tol)

    def test_completed_states_are_frozen(self):
        self.run_case()

    def test_sticky_status_survives_nan_directions(self):
        self.run_case(poison=True)

    def test_completed_checkpoints_are_frozen(self):
        self.run_case(prepare=True)


if __name__ == '__main__':
    unittest.main(verbosity=2)
