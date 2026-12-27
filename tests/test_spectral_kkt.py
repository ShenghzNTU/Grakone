"""Spectral and ordinary SOC coordinates in the centering and the backward pass
of the ``hsd`` method."""
import unittest

import torch

from grakone.settings import Settings


class SpectralKKTTests(unittest.TestCase):
    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_one_risky_tail_row_switches_entire_batch(self):
        from grakone.core.ipm_augmented import solve_batch_augmented_native
        from grakone.core.hsd_centering import solve_hsd_backward

        # Only the last of the 67 rows, in a warp that is not full, has its
        # solution on the boundary of the ball.
        p = torch.eye(2, device="cuda", dtype=torch.double)
        a = p.new_zeros(3, 2)
        a[1:] = -p
        b = p.new_zeros(67, 3)
        b[:, 0] = 1
        q = p.new_tensor([[.1, .3]]).repeat(67, 1)
        q[-1] = p.new_tensor([2.6, 1.5])
        upstream = torch.arange(134, device="cuda", dtype=p.dtype).reshape_as(q)/134
        outputs = []
        for mode in ("auto", "spectral"):
            settings = Settings(hsd_soc_preparation=mode, backward_mu=1e-9,
                                tol_feas=1e-10, tol_gap_abs=1e-10, tol_gap_rel=1e-10)
            settings._return_centered = True
            x, *_, status, info = solve_batch_augmented_native(
                p, q, a, b, [("q", 3)], settings, return_backward_info=True,
                p_is_zero=False)
            stats = info["hsd_backward"]["stats"]
            kkt = stats["kkt_stats"]
            self.assertTrue(bool((status == 0).all()))
            if mode == "auto":
                mask = torch.arange(len(q), device="cuda") == len(q)-1
                torch.testing.assert_close(stats["soc_max_risk"] >= 1, mask)
                self.assertEqual(kkt["spectral_rows"], len(q))
                self.assertEqual(stats["final_factorizations"], 1)
            before = kkt["numeric_factorizations"]
            centered = info["centered_primal"]
            g = solve_hsd_backward(upstream, info, return_full=True)
            self.assertEqual(before, kkt["numeric_factorizations"])
            # The adjoint is fixed only up to a multiple of the homogeneous
            # ray. That multiple moves right1 and left2, cancels in dA, dq, db
            # and dP, and is set by rounding, which cuDSS does not repeat
            # from one run to the next. So compare dA, not its factors.
            f = g["a_factors"]
            da = -(f["left1"].unsqueeze(2) * f["right1"].unsqueeze(1)
                   + f["left2"].unsqueeze(2) * f["right2"].unsqueeze(1))
            outputs.append((x, centered, g["dq"], g["db"], g["dP"], da))
        torch.testing.assert_close(*outputs, atol=1e-6, rtol=1e-5)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_spectral_adjoint_across_streams(self):
        """One sparsity pattern, with alternating streams and solutions inside
        the ball and on its boundary."""
        from grakone.core.ipm_augmented import solve_batch_augmented_native
        from grakone.core.hsd_centering import solve_hsd_backward

        # Projection of -q onto the unit ball, with |q| well away from 1.
        n, batch = 41, 67
        p = torch.eye(n, device="cuda", dtype=torch.double)
        a = p.new_zeros(n + 1, n)
        a[1:] = -p
        b = p.new_zeros(batch, n + 1)
        b[:, 0] = 1
        generator = torch.Generator(device=p.device).manual_seed(42)
        unit = p.new_empty(batch, n).normal_(generator=generator)
        unit /= unit.norm(dim=1, keepdim=True)
        upstream = p.new_empty(batch, n).normal_(generator=generator)
        tangent = upstream - unit * (unit * upstream).sum(1, keepdim=True)
        program = {}
        streams = [torch.cuda.Stream(), torch.cuda.Stream()]
        for stream in streams:
            stream.wait_stream(torch.cuda.current_stream())
        for i in range(6):
            stream = streams[i % 2]
            with torch.cuda.stream(stream):
                radius = 0.5 if i % 2 == 0 else 2.0
                settings = Settings(hsd_soc_preparation="spectral", backward_mu=1e-9)
                x, *_, status, info = solve_batch_augmented_native(
                    p, unit * radius, a, b, [("q", n + 1)], settings,
                    return_backward_info=True, p_is_zero=False,
                    native_program_cache=program)
                prep = info["hsd_backward"]
                kkt = prep["stats"]["kkt_stats"]
                self.assertTrue(bool((status == 0).all()))
                self.assertEqual(kkt["spectral_rows"], batch)
                self.assertEqual(prep["native_tape"].stats["spectral_refinement_rounds"], 0)
                factors = kkt["numeric_factorizations"]
                dq, _ = solve_hsd_backward(upstream, info, return_dP=False)
                self.assertEqual(kkt["numeric_factorizations"], factors)
                self.assertLessEqual(kkt["spectral_refinement_rounds"],
                                     settings.hsd_spectral_refinement_steps)
                expected = -upstream if radius < 1 else -tangent / radius
                torch.testing.assert_close(x, -unit * min(radius, 1.), atol=1e-6, rtol=1e-6)
                torch.testing.assert_close(dq, expected, atol=2e-5, rtol=2e-5)
            stream.synchronize()

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_spectral_matches_ordinary_and_keeps_cached_factors(self):
        from grakone.core.hsd_centering import solve_hsd_backward
        from grakone.core.ipm_augmented import solve_batch_augmented

        # Project onto a product of balls. Interleave cone dimensions,
        # include empty rows in A, different radial signs and a zero tail.
        specs = [('l', 1), ('q', 3), ('q', 2), ('q', 3)]
        p = torch.eye(5, device='cuda', dtype=torch.double)
        a = p.new_zeros(9, 5)
        a[[2, 3, 5, 7, 8]] = -p
        a[0, 4] = 1
        q = p.new_tensor([[2., -1., 2., 0., 0.], [-2., 1., -3., 1., 3.]])
        b = p.new_zeros(2, 9)
        b[:, [0, 1, 4, 6]] = 1
        upstream = p.new_tensor([[1., 2., -1., 3., 4.], [1., 2., 3., 4., 5.]])
        outputs = []
        for mode in ("ordinary", "spectral"):
            settings = Settings(hsd_soc_preparation=mode, max_iter=300)
            x, *_, status, info = solve_batch_augmented(
                p, q, a, b, specs, settings, return_backward_info=True)
            stats = info['hsd_backward']['stats']
            kkt = stats['kkt_stats']
            self.assertTrue(bool((status == 0).all()))
            self.assertEqual(kkt['spectral_soc'], mode == "spectral")
            self.assertTrue(kkt['native_hsd_full_state_machine'])
            factors = kkt['numeric_factorizations']
            dq, db = solve_hsd_backward(upstream, info)
            self.assertEqual(factors, kkt['numeric_factorizations'])
            self.assertLess(float(stats['backward_relative_residual'].max()), 1e-7)
            outputs.append((x, dq, db))
        torch.testing.assert_close(*outputs, atol=1e-6, rtol=1e-5)
