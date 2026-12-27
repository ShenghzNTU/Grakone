"""The grouped SOC arithmetic of the ``hsd`` method."""
import unittest

import torch

from grakone.core.batch_solver import (
    _batch_soc_scaling,
    _batch_shift_soc_to_interior,
)
from grakone.core.cones import ConeInfo
from grakone.core.extension import load_extension
from grakone.core.ori import _mul_h
from grakone.core.soc_grouped import SOCGroups
from grakone.settings import Settings


def _serial_clamp(s, z, cones):
    """Cone-by-cone reference: move every SOC head to at least norm + 1e-12."""
    for cone in cones:
        for value in (s, z):
            value[:, cone.start] = torch.maximum(
                value[:, cone.start],
                torch.linalg.norm(value[:, cone.start + 1:cone.stop], dim=1)
                + 1e-12)


def _reference_convergence(x, s, z, tau, px, rx, rz, q, b, settings):
    """Reference for the compiled convergence test: the homogeneous iterate
    divided by tau, residuals in the infinity norm."""
    inv_tau = 1.0 / tau.unsqueeze(1)
    x_bar = x * inv_tau
    quadratic = (x_bar * (px * inv_tau)).sum(1)
    obj_p = 0.5 * quadratic + (q * x_bar).sum(1)
    obj_d = -0.5 * quadratic - (b * (z * inv_tau)).sum(1)
    gap = (obj_p - obj_d).abs()
    gap_rel = gap / torch.maximum(
        torch.ones_like(gap), torch.minimum(obj_p.abs(), obj_d.abs()))
    norm_x = x_bar.abs().max(dim=1).values
    norm_s = (s * inv_tau).abs().max(dim=1).values
    norm_z = (z * inv_tau).abs().max(dim=1).values
    norm_b = b.abs().max(dim=1).values
    norm_q = q.abs().max(dim=1).values
    scale_p = torch.maximum(torch.ones_like(norm_b), norm_b + norm_x + norm_s)
    scale_d = torch.maximum(torch.ones_like(norm_q), norm_q + norm_x + norm_z)
    res_p = rz.abs().max(dim=1).values / (tau * scale_p)
    res_d = rx.abs().max(dim=1).values / (tau * scale_d)
    gap_ok = (gap < settings.tol_gap_abs) | (gap_rel < settings.tol_gap_rel)
    feas_ok = (res_p < settings.tol_feas) & (res_d < settings.tol_feas)
    return gap_ok & feas_ok


def _serial_mul_h(v, ci, hs_nn, blocks):
    """Cone-by-cone reference for H v with dense SOC blocks."""
    out = torch.zeros_like(v)
    out[:, ci.nonneg_slice] = hs_nn * v[:, ci.nonneg_slice]
    for cone, block in zip(ci.soc_slices, blocks):
        out[:, cone] = torch.bmm(block, v[:, cone].unsqueeze(2)).squeeze(2)
    return out


def compare_grouped_hsd(device, batch_size, margin):
    if device == 'cuda' and not torch.cuda.is_available():
        raise unittest.SkipTest('CUDA unavailable')
    torch.manual_seed(192)
    specs = [
        ('z', 2), ('l', 5), ('q', 3), ('q', 4), ('q', 3),
        ('q', 7), ('q', 2), ('q', 4),
    ]
    serial_ci = ConeInfo.from_specs(specs)
    grouped_ci = ConeInfo.from_specs(specs)
    grouped_ci.soc_groups = SOCGroups(grouped_ci.soc_slices, device)
    if device == 'cuda':
        assert grouped_ci.soc_groups.native is not None

    def rand(*shape):
        return torch.randn(
            *shape, dtype=torch.float64, device=device)

    s, z, ds = [
        rand(batch_size, serial_ci.m) for _ in range(3)]
    for value in (s, z):
        value[:, :serial_ci.nz] = 0
        value[:, serial_ci.nonneg_slice] = (
            value[:, serial_ci.nonneg_slice].abs() + 0.1)
        for cone_slice in serial_ci.soc_slices:
            value[:, cone_slice.start] = (
                value[:, cone_slice.start + 1:cone_slice.stop]
                .norm(dim=1) + margin)

    def close(actual, expected):
        # The kernel sums in another order than PyTorch. Within 1e-9 of the
        # cone boundary the determinant amplifies that rounding, so the bound
        # there is relative to the size of the whole result; elsewhere it is
        # 3e-12.
        stressed = device == 'cuda' and margin <= 1e-9
        if stressed:
            difference = actual - expected
            relative_l2 = (difference.norm()
                           / expected.norm().clamp_min(1e-300))
            relative_max_scale = (difference.abs().amax()
                                  / expected.abs().amax().clamp_min(1e-300))
            assert float(relative_l2) <= 1e-6
            assert float(relative_max_scale) <= 1e-6
            return
        torch.testing.assert_close(
            actual, expected,
            rtol=3e-12, atol=3e-12)

    grouped_scaling = grouped_ci.soc_groups.scaling(s, z)
    serial_scaling = []
    for cone_slice in serial_ci.soc_slices:
        dim = cone_slice.stop - cone_slice.start
        serial_scaling.append((
            cone_slice, dim,
            *_batch_soc_scaling(
                s[:, cone_slice], z[:, cone_slice], batch_size,
                dim, s.device, s.dtype)))
    for grouped_entry, serial_entry in zip(
            grouped_scaling, serial_scaling):
        assert grouped_entry[:2] == serial_entry[:2]
        for actual, expected in zip(
                grouped_entry[2:], serial_entry[2:]):
            close(actual, expected)

    hs_nn = (s[:, serial_ci.nonneg_slice] / z[:, serial_ci.nonneg_slice])
    close(
        _mul_h(ds, grouped_ci, hs_nn,
               grouped_scaling.unregularized_blocks(batch_size)),
        _serial_mul_h(ds, serial_ci, hs_nn,
                      [entry[-1] for entry in serial_scaling]))

    serial_s, serial_z = s.clone(), z.clone()
    grouped_s, grouped_z = s.clone(), z.clone()
    _serial_clamp(serial_s, serial_z, serial_ci.soc_slices)
    grouped_ci.soc_groups.clamp(grouped_s, grouped_z)
    close(grouped_s, serial_s)
    close(grouped_z, serial_z)


class HSDGroupedSOCTests(unittest.TestCase):
    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA unavailable')
    def test_native_hsd_convergence_matches_reference(self):
        native = load_extension()
        self.assertIsNotNone(native)
        torch.manual_seed(741)
        batch_size, n, m = 5, 7, 9
        ci = ConeInfo.from_specs([('z', 2), ('l', 7)])
        options = dict(dtype=torch.float64, device='cuda')
        x = torch.randn(batch_size, n, **options)
        s = torch.rand(batch_size, m, **options) + 0.5
        z = torch.rand(batch_size, m, **options) + 0.5
        tau = torch.rand(batch_size, **options) + 0.8
        kap = torch.rand(batch_size, **options) + 0.3
        px = torch.randn_like(x)
        rx = torch.randn_like(x)
        rz = torch.randn_like(s)
        # q and b with a stride, as the parameter map can return them.
        q_storage = torch.randn(batch_size, 2 * n, **options)
        b_storage = torch.randn(batch_size, 2 * m, **options)
        q = q_storage[:, ::2]
        b = b_storage[:, ::2]

        # Row 0 is solved exactly and row 4 is not finite. The other rows are
        # far from the tolerance, so rounding cannot change their result.
        x[0].zero_(); z[0].zero_(); px[0].zero_()
        rx[0].zero_(); rz[0].zero_()
        rx[4, 0] = float('nan')
        settings = Settings.with_numeric_focus(1)
        expected_mu = (
            (s[:, ci.nz:] * z[:, ci.nz:]).sum(1) + tau * kap
        ) / (ci.degree + 1)
        expected_converged = _reference_convergence(
            x, s, z, tau, px, rx, rz, q, b, settings)
        actual_mu = torch.empty_like(tau)
        actual_converged = torch.empty(
            batch_size, dtype=torch.bool, device='cuda')
        native.hsd_convergence_out(
            x, s, z, tau, kap, px, rx, rz, q, b,
            actual_mu, actual_converged, ci.nz, ci.degree,
            settings.tol_gap_abs, settings.tol_gap_rel,
            settings.tol_feas)
        torch.testing.assert_close(
            actual_mu, expected_mu, rtol=3e-15, atol=3e-15,
            equal_nan=True)
        torch.testing.assert_close(
            actual_converged, expected_converged, rtol=0, atol=0)

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA unavailable')
    def test_native_hsd_certificates_match_constructed_cases(self):
        native = load_extension()
        self.assertIsNotNone(native)
        batch_size, n, m = 4, 5, 7
        options = dict(dtype=torch.float64, device='cuda')
        x = torch.zeros(batch_size, n, **options)
        s = torch.ones(batch_size, m, **options)
        z = torch.ones(batch_size, m, **options)
        tau = torch.ones(batch_size, **options)
        px = torch.zeros_like(x)
        rx = torch.zeros_like(x)
        rz = torch.zeros_like(s)
        q = torch.zeros_like(x)
        b = torch.zeros_like(s)
        d = torch.ones_like(x)
        e = torch.ones_like(s)
        c = torch.ones(batch_size, **options)
        gate = torch.tensor([False, True, True, True], device='cuda')
        pinf = torch.tensor([True, False, False, False], device='cuda')
        dinf = torch.zeros(batch_size, dtype=torch.bool, device='cuda')

        # Row 1: b'z < 0 and A'z residual is zero -> primal infeasible.
        b[1].fill_(-1.0)
        rz[1].copy_(-b[1] * tau[1])
        # Row 2: q'x < 0, while Px and Ax+s certificate residuals are zero.
        x[2].fill_(1.0)
        q[2].fill_(-1.0)
        rx[2].copy_(-q[2] * tau[2])
        # Row 3 has neither negative certificate objective.
        native.hsd_update_certificates_(
            x, s, z, tau, px, rx, rz, q, b, d, e, c,
            gate, pinf, dinf, 1e-7, 1e-7)
        torch.testing.assert_close(
            pinf, torch.tensor(
                [True, True, False, False], device='cuda'),
            rtol=0, atol=0)
        torch.testing.assert_close(
            dinf, torch.tensor(
                [False, False, True, False], device='cuda'),
            rtol=0, atol=0)

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA unavailable')
    def test_native_hsd_rescale_matches_masked_reference(self):
        native = load_extension()
        self.assertIsNotNone(native)
        torch.manual_seed(318)
        state = [
            torch.randn(6, 11, dtype=torch.float64, device='cuda'),
            torch.randn(6, 17, dtype=torch.float64, device='cuda'),
            torch.randn(6, 17, dtype=torch.float64, device='cuda'),
        ]
        tau = torch.tensor(
            [1.0, 100.0, 100.0001, 0.5, 1000.0, 3.0],
            dtype=torch.float64, device='cuda')
        kap = torch.tensor(
            [2.0, 99.0, 0.2, 250.0, 2000.0, 4.0],
            dtype=torch.float64, device='cuda')
        expected = [value.clone() for value in (*state, tau, kap)]
        scale = torch.maximum(expected[3], expected[4])
        mask = scale > 1e2
        inverse = torch.where(mask, 1.0 / scale, torch.ones_like(scale))
        for index in range(3):
            expected[index].mul_(inverse.unsqueeze(1))
        expected[3].mul_(inverse)
        expected[4].mul_(inverse)

        actual = [value.clone() for value in (*state, tau, kap)]
        native.hsd_rescale_(*actual)
        for got, reference in zip(actual, expected):
            torch.testing.assert_close(got, reference, rtol=0, atol=0)

        finished = torch.tensor(
            [False, False, True, False, True, False],
            dtype=torch.bool, device='cuda')
        expected_active = [value.clone() for value in (*state, tau, kap)]
        active_mask = mask & ~finished
        inverse = torch.where(
            active_mask, 1.0 / scale, torch.ones_like(scale))
        for index in range(3):
            expected_active[index].mul_(inverse.unsqueeze(1))
        expected_active[3].mul_(inverse)
        expected_active[4].mul_(inverse)
        actual_active = [value.clone() for value in (*state, tau, kap)]
        native.hsd_rescale_active_(*actual_active, finished)
        for got, reference in zip(actual_active, expected_active):
            torch.testing.assert_close(got, reference, rtol=0, atol=0)

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA unavailable')
    def test_native_hsd_rescale_reaches_every_element_of_wide_rows(self):
        # Rows much wider than one CUDA block: every thread of a row must
        # see tau and kappa as they were before the rescale.
        native = load_extension()
        torch.manual_seed(77)
        batch_size, n, m = 8, 65536, 50000
        options = dict(dtype=torch.float64, device='cuda')
        state = [torch.rand(batch_size, n, **options) + 1.0,
                 torch.rand(batch_size, m, **options) + 1.0,
                 torch.rand(batch_size, m, **options) + 1.0]
        tau = torch.tensor(
            [1000.0, 3.0, 250.0, 101.0, 1.0, 5000.0, 100.0, 400.0],
            **options)
        kap = torch.tensor(
            [2.0, 700.0, 250.0, 0.5, 2.0, 9000.0, 99.0, 0.1], **options)
        finished = torch.tensor(
            [False, False, True, False, False, False, False, True],
            dtype=torch.bool, device='cuda')
        scale = torch.maximum(tau, kap)
        for mask, rescale in (
                (scale > 1e2, native.hsd_rescale_),
                ((scale > 1e2) & ~finished,
                 lambda *values: native.hsd_rescale_active_(
                     *values, finished))):
            inverse = torch.where(
                mask, 1.0 / scale, torch.ones_like(scale))
            for _ in range(3):
                actual = [value.clone() for value in (*state, tau, kap)]
                rescale(*actual)
                for got, original in zip(actual[:3], state):
                    self.assertTrue(bool(torch.equal(
                        got, original * inverse.unsqueeze(1))))
                self.assertTrue(bool(torch.equal(actual[3], tau * inverse)))
                self.assertTrue(bool(torch.equal(actual[4], kap * inverse)))

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA unavailable')
    def test_native_initial_shift_matches_serial_mixed_cones(self):
        slices = [slice(1, 3), slice(4, 7), slice(8, 12), slice(13, 20)]
        groups = SOCGroups(slices, 'cuda')
        torch.manual_seed(913)
        source = torch.randn(5, 20, dtype=torch.float64, device='cuda')
        # Margins to the boundary: negative, zero, small and large.
        for cone_index, cone_slice in enumerate(slices):
            tail = source[:, cone_slice.start + 1:cone_slice.stop]
            norm = torch.linalg.norm(tail, dim=1)
            margins = source.new_tensor([-2.0, 0.0, 0.25, 2.0, 20.0])
            source[:, cone_slice.start] = norm + margins + cone_index * 0.01
        expected = torch.full_like(source, -17.0)
        actual = expected.clone()
        for cone_slice in slices:
            _batch_shift_soc_to_interior(
                expected, cone_slice, source[:, cone_slice])
        groups.shift_to_interior_(actual, source)
        torch.testing.assert_close(actual, expected, rtol=3e-15, atol=3e-15)

        # Source and target may be the same tensor.
        in_place = source.clone()
        expected_in_place = source.clone()
        for cone_slice in slices:
            _batch_shift_soc_to_interior(
                expected_in_place, cone_slice,
                expected_in_place[:, cone_slice])
        groups.shift_to_interior_(in_place, in_place)
        torch.testing.assert_close(
            in_place, expected_in_place, rtol=3e-15, atol=3e-15)

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA unavailable')
    def test_native_workspace_reuses_storage_without_frozen_alias(self):
        groups = SOCGroups([slice(0, 3), slice(3, 6)], 'cuda')
        batch_size = 4
        s = torch.tensor(
            [[3.0, 0.2, 0.1, 4.0, 0.3, 0.2]],
            dtype=torch.float64, device='cuda').repeat(batch_size, 1)
        z = torch.tensor(
            [[2.5, 0.1, 0.2, 3.5, 0.2, 0.1]],
            dtype=torch.float64, device='cuda').repeat(batch_size, 1)

        first = groups.scaling(s, z)
        first_buffers = first.grouped[0][1:]
        first_pointers = tuple(value.data_ptr() for value in first_buffers)
        frozen = first.unregularized_blocks(batch_size).workspace_copy(
            'test_frozen_h')
        frozen_snapshot = frozen.grouped[0][1].clone()

        second = groups.scaling(1.1 * s, 0.9 * z)
        second_pointers = tuple(
            value.data_ptr() for value in second.grouped[0][1:])
        self.assertEqual(first_pointers, second_pointers)
        self.assertNotEqual(
            frozen.grouped[0][1].data_ptr(), second.grouped[0][-1].data_ptr())
        torch.testing.assert_close(
            frozen.grouped[0][1], frozen_snapshot, rtol=0, atol=0)

        regularized_first = second.regularized_blocks(batch_size, 1e-8)
        regularized_pointer = regularized_first.grouped[0][1].data_ptr()
        regularized_second = second.regularized_blocks(batch_size, 2e-8)
        self.assertEqual(
            regularized_pointer,
            regularized_second.grouped[0][1].data_ptr())

    def test_production_defaults_enable_stable_hsd_profile(self):
        settings = Settings()
        self.assertTrue(settings.hsd_guarded_refinement)

    def test_grouped_arithmetic_matches_serial(self):
        for device in ('cpu', 'cuda'):
            for batch_size in (1, 4, 128):
                for margin in (1.0, 1e-9):
                    with self.subTest(
                            device=device, batch_size=batch_size,
                            margin=margin):
                        compare_grouped_hsd(
                            device, batch_size, margin)


if __name__ == '__main__':
    unittest.main(verbosity=2)
