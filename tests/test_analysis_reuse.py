"""The cuDSS symbolic analysis of an HSD layer is kept between calls."""
import unittest

import torch

from grakone.settings import Settings

def _solve(layer, p, q, a, b, cones, keep, upstream=None, **overrides):
    from grakone.core.hsd_centering import solve_hsd_backward
    from grakone.core.ipm_augmented import solve_batch_augmented_native

    settings = Settings(cudss_keep_analysis=keep, **overrides)
    x, *_, status, info = solve_batch_augmented_native(
        p, q, a, b, cones, settings, return_backward_info=True,
        p_is_zero=False, native_program_cache=layer)
    assert bool((status == 0).all())
    stats = info["hsd_backward"]["stats"]["kkt_stats"]
    if upstream is None:
        return stats, x, info
    g = solve_hsd_backward(upstream, info, return_full=True)
    return stats, (x, g["dq"], g["db"])


def _assert_same(test, expected, actual):
    # cuDSS does not repeat the last digits of a solve of one batch, and one
    # centering step more or less changes the gradient a little.
    torch.testing.assert_close(actual[0], expected[0], atol=1e-6, rtol=1e-6)
    for left, right in zip(actual[1:], expected[1:]):
        torch.testing.assert_close(left, right, atol=1e-5, rtol=1e-4)


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
class AnalysisReuseTests(unittest.TestCase):
    def setUp(self):
        # min 0.5 |x|^2 + q'x  subject to  sum(x) = 1,  x >= 0.
        generator = torch.Generator().manual_seed(0)
        opts = dict(device="cuda", dtype=torch.double)
        self.p = torch.eye(4, **opts)
        self.a = torch.cat([torch.ones(1, 4, **opts), -torch.eye(4, **opts)])
        self.cones = [("z", 1), ("l", 4)]
        self.q = torch.randn(48, 4, generator=generator).to(**opts)
        self.b = torch.zeros(48, 5, **opts)
        self.b[:, 0] = 1
        self.upstream = torch.randn(48, 4, generator=generator).to(**opts)

    def run_qp(self, layer, keep=True, rows=48):
        return _solve(layer, self.p, self.q[:rows], self.a, self.b[:rows],
                      self.cones, keep, self.upstream[:rows])

    def test_second_call_skips_the_analysis_and_gives_the_same_result(self):
        self.assertTrue(Settings().cudss_keep_analysis)
        layer = {}
        first, kept = self.run_qp(layer)
        self.assertEqual(first["symbolic_analyses"], 1)
        self.assertGreater(first["analysis_device_mib"], 0.)
        for _ in range(3):
            again, reused = self.run_qp(layer)
            self.assertEqual(again["symbolic_analyses"], 0)
            _assert_same(self, kept, reused)

        fresh = {}
        for _ in range(2):
            stats, freed = self.run_qp(fresh, keep=False)
            self.assertEqual(stats["symbolic_analyses"], 1)
        _assert_same(self, kept, freed)

    def test_only_the_last_batch_size_is_kept(self):
        layer = {}
        self.assertEqual(self.run_qp(layer)[0]["symbolic_analyses"], 1)
        self.assertEqual(
            self.run_qp(layer, rows=20)[0]["symbolic_analyses"], 1)
        self.assertEqual(
            self.run_qp(layer, rows=20)[0]["symbolic_analyses"], 0)
        self.assertEqual(self.run_qp(layer)[0]["symbolic_analyses"], 1)
        self.assertEqual(self.run_qp(layer)[0]["symbolic_analyses"], 0)

    def test_switching_it_off_frees_what_was_kept(self):
        layer = {}
        self.assertEqual(self.run_qp(layer)[0]["symbolic_analyses"], 1)
        # A call that keeps nothing does not use the kept analysis either.
        for _ in range(2):
            stats, _ = self.run_qp(layer, keep=False)
            self.assertEqual(stats["symbolic_analyses"], 1)
        self.assertEqual(self.run_qp(layer)[0]["symbolic_analyses"], 1)
        self.assertEqual(self.run_qp(layer)[0]["symbolic_analyses"], 0)

    def test_spectral_setup_oom_does_not_cache_an_unanalyzed_session(self):
        from torch.utils._python_dispatch import TorchDispatchMode

        class FailSpectralRHS(TorchDispatchMode):
            # Both KKT patterns allocate a (batch, 1, n+m) analysis RHS.
            # Fail only the second allocation, without exhausting the GPU.
            allocations = 0

            def __torch_dispatch__(self, func, types, args=(), kwargs=None):
                if func == torch.ops.aten.zeros.default and tuple(args[0]) == (48, 1, 5):
                    self.allocations += 1
                    if self.allocations == 2:
                        raise torch.OutOfMemoryError("spectral analysis RHS")
                return func(*args, **(kwargs or {}))

        layer = {}
        p = self.p[:2, :2].contiguous()
        a = torch.cat([p.new_zeros(1, 2), -p])

        def run():
            return _solve(layer, p, self.q[:, :2], a, self.b[:, :3],
                          [("q", 3)], True, self.upstream[:, :2],
                          hsd_soc_preparation="spectral")

        with self.assertRaisesRegex(torch.OutOfMemoryError, "spectral analysis RHS"):
            with FailSpectralRHS():
                run()
        # Only the ordinary analysis survived. The next call builds the
        # spectral analysis afresh; both can be reused by the one after it.
        self.assertEqual(run()[0]["symbolic_analyses"], 1)
        self.assertEqual(run()[0]["symbolic_analyses"], 0)

    def test_a_session_is_reused_only_on_the_stream_of_its_analysis(self):
        # cuDSS runs a data object on the stream its analysis was bound to.
        # A call on another stream drops the kept one and analyses anew.
        layer = {}
        _, kept = self.run_qp(layer)
        other = torch.cuda.Stream()
        other.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(other):
            stats, moved = self.run_qp(layer)
            self.assertEqual(stats["symbolic_analyses"], 1)
            stats, repeated = self.run_qp(layer)
            self.assertEqual(stats["symbolic_analyses"], 0)
        other.synchronize()
        _assert_same(self, kept, moved)
        _assert_same(self, kept, repeated)
        self.assertEqual(self.run_qp(layer)[0]["symbolic_analyses"], 1)

    def test_cross_stream_sync_error_propagates_and_discards_session(self):
        from grakone.core.hsd_centering import solve_hsd_backward

        layer = {}
        _, _, info = _solve(layer, self.p, self.q, self.a, self.b, self.cones, True)
        other = torch.cuda.Stream()
        other.wait_stream(torch.cuda.current_stream())
        # Have PyTorch reject the wait before cuDSS, without invalidating
        # the CUDA context for the rest of the suite.
        mode = torch.cuda.get_sync_debug_mode()
        try:
            with torch.cuda.stream(other):
                torch.cuda.set_sync_debug_mode("error")
                with self.assertRaisesRegex(RuntimeError, "synchroniz"):
                    solve_hsd_backward(self.upstream, info)
        finally:
            torch.cuda.set_sync_debug_mode(mode)
            other.synchronize()
        del info
        self.assertEqual(self.run_qp(layer)[0]["symbolic_analyses"], 1)
        self.assertEqual(self.run_qp(layer)[0]["symbolic_analyses"], 0)

    def test_two_graphs_alive_together_each_own_a_session(self):
        from grakone.core.hsd_centering import solve_hsd_backward

        layer = {}
        _, alone = self.run_qp(layer)
        # The first graph still holds the kept session when the second starts.
        one, x_one, info_one = _solve(
            layer, self.p, self.q, self.a, self.b, self.cones, True)
        two, x_two, info_two = _solve(
            layer, self.p, self.q, self.a, self.b, self.cones, True)
        self.assertEqual(one["symbolic_analyses"], 0)
        self.assertEqual(two["symbolic_analyses"], 1)
        for x, info in ((x_two, info_two), (x_one, info_one)):
            g = solve_hsd_backward(self.upstream, info, return_full=True)
            _assert_same(self, alone, (x, g["dq"], g["db"]))
        del info_one, info_two
        self.assertEqual(self.run_qp(layer)[0]["symbolic_analyses"], 0)

    def test_both_patterns_of_a_switching_soc_batch_are_kept(self):
        # The last row is a binding projection, so every full batch switches
        # to spectral coordinates for the backward preparation.
        p = torch.eye(2, device="cuda", dtype=torch.double)
        a = p.new_zeros(3, 2)
        a[1:] = -p
        b = p.new_zeros(67, 3)
        b[:, 0] = 1
        q = p.new_tensor([[.1, .3]]).repeat(67, 1)
        q[-1] = p.new_tensor([2.6, 1.5])
        upstream = torch.arange(
            134, device="cuda", dtype=p.dtype).reshape_as(q) / 134

        def run(layer, keep=True, rows=67):
            return _solve(
                layer, p, q[:rows], a, b[:rows], [("q", 3)], keep,
                upstream[:rows], hsd_soc_preparation="auto",
                backward_mu=1e-9, tol_feas=1e-10, tol_gap_abs=1e-10,
                tol_gap_rel=1e-10)

        layer = {}
        first, kept = run(layer)
        self.assertEqual(first["spectral_rows"], 67)
        self.assertEqual(first["symbolic_analyses"], 2)
        second, reused = run(layer)
        self.assertEqual(second["spectral_rows"], 67)
        self.assertEqual(second["symbolic_analyses"], 0)
        # Another batch size cannot use it. Without the risky row that batch
        # stays in ordinary coordinates, so the rotated analysis of the full
        # batch survives and only the ordinary one is redone on return.
        partial = run(layer, rows=40)[0]
        self.assertEqual(partial["spectral_rows"], 0)
        self.assertEqual(partial["symbolic_analyses"], 1)
        self.assertEqual(run(layer, rows=40)[0]["symbolic_analyses"], 0)
        self.assertEqual(run(layer)[0]["symbolic_analyses"], 1)
        fresh = {}
        for _ in range(2):
            stats, freed = run(fresh, keep=False)
            self.assertEqual(stats["symbolic_analyses"], 2)
        _assert_same(self, kept, reused)
        _assert_same(self, kept, freed)


if __name__ == "__main__":
    unittest.main()
