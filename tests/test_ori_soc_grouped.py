"""The grouped SOC arithmetic of the ``ori`` method."""
import unittest

import torch

from grakone.core.batch_solver import (
    _batch_soc_recover_slack_offset,
    _batch_soc_jordan_product,
    _batch_soc_mul_W,
    _batch_soc_mul_Winv,
    _batch_soc_scaling_rescaled,
    _batch_soc_step_length,
)
from grakone.core.cones import ConeInfo
from grakone.core.ori import (
    _nt_data_original,
    _recover_ds,
    _scaling_data,
    _step_length,
)
from grakone.core.soc_grouped import SOCGroups


# Cone-by-cone references for the grouped arithmetic of the ori method.

def _serial_clamp(s, z, cones):
    """Cone-by-cone reference: move every SOC head to at least norm + 1e-12."""
    for cone in cones:
        for value in (s, z):
            value[:, cone.start] = torch.maximum(
                value[:, cone.start],
                torch.linalg.norm(value[:, cone.start + 1:cone.stop], dim=1)
                + 1e-12)


def _serial_scaling(s, z, ci):
    hs_nn = s[:, ci.nonneg_slice] / z[:, ci.nonneg_slice].clamp(min=1e-30)
    entries = []
    for cone in ci.soc_slices:
        dim = cone.stop - cone.start
        entries.append((cone, dim, *_batch_soc_scaling_rescaled(
            s[:, cone], z[:, cone], s.shape[0], dim, s.device, s.dtype)))
    return hs_nn, entries


def _serial_nt_data(s, z, target, ci):
    offset = torch.zeros_like(s)
    offset[:, :ci.nz] = s[:, :ci.nz]
    nonneg = ci.nonneg_slice
    z_nn = z[:, nonneg].clamp(min=1e-30)
    hs_nn = s[:, nonneg] / z_nn
    offset[:, nonneg] = s[:, nonneg] - target.unsqueeze(1) / z_nn
    _, entries = _serial_scaling(s, z, ci)
    blocks = []
    for cone, _dim, eta, w, lam, hs in entries:
        rhs = _batch_soc_jordan_product(lam, lam)
        rhs[:, 0] -= target
        offset[:, cone] = _batch_soc_recover_slack_offset(
            rhs, eta, w, lam, z[:, cone])
        blocks.append(hs)
    return hs_nn, blocks, entries, offset


def _serial_recover_ds(offset, dz, ci, hs_nn, entries):
    ds = -offset.clone()
    ds[:, ci.nonneg_slice] -= hs_nn * dz[:, ci.nonneg_slice]
    for cone, _dim, eta, w, _lam, _hs in entries:
        dz_soc = dz[:, cone]
        wtdz = (w * dz_soc).sum(1, keepdim=True)
        jdz = dz_soc.clone()
        jdz[:, 1:] = -jdz[:, 1:]
        ds[:, cone] -= eta.square().unsqueeze(1) * (2.0 * wtdz * w - jdz)
    return ds


def _serial_step_length(s, z, ds, dz, ci, fraction):
    inf = torch.tensor(1e30, dtype=s.dtype, device=s.device)
    bound = torch.full_like(s[:, 0], 1e30)
    nonneg = ci.nonneg_slice
    s_bound = torch.where(
        ds[:, nonneg] < 0, -s[:, nonneg] / ds[:, nonneg], inf).amin(1)
    z_bound = torch.where(
        dz[:, nonneg] < 0, -z[:, nonneg] / dz[:, nonneg], inf).amin(1)
    bound = torch.minimum(bound, torch.minimum(s_bound, z_bound))
    for cone in ci.soc_slices:
        bound = torch.minimum(bound, torch.minimum(
            _batch_soc_step_length(s[:, cone], ds[:, cone]),
            _batch_soc_step_length(z[:, cone], dz[:, cone])))
    return torch.where(bound < 1.0, fraction * bound, torch.ones_like(bound))


def test_original_grouping_matches_serial(device, batch_size, margin):
    if device == 'cuda' and not torch.cuda.is_available():
        raise unittest.SkipTest('CUDA unavailable')
    torch.manual_seed(192)
    ci = ConeInfo.from_specs([
        ('z', 2), ('l', 5),
        ('q', 3), ('q', 4), ('q', 3),
        ('q', 7), ('q', 2), ('q', 4),
    ])

    def rand(*shape):
        return torch.randn(
            *shape, dtype=torch.float64, device=device)

    s, z, ds, dz = [rand(batch_size, ci.m) for _ in range(4)]
    for value in (s, z):
        value[:, :ci.nz] = 0
        value[:, ci.nonneg_slice] = (
            value[:, ci.nonneg_slice].abs() + 0.1)
        for cone_slice in ci.soc_slices:
            value[:, cone_slice.start] = (
                value[:, cone_slice.start + 1:cone_slice.stop].norm(dim=1)
                + margin)
    target = rand(batch_size).abs() + 1e-8

    serial_scaling = _serial_scaling(s, z, ci)
    serial_nt = _serial_nt_data(s, z, target, ci)
    serial_recovery = _serial_recover_ds(
        serial_nt[3], dz, ci, serial_nt[0], serial_nt[2])
    serial_step = _serial_step_length(s, z, ds, dz, ci, 0.99)

    grouped_ci = ConeInfo.from_specs([
        ('z', 2), ('l', 5),
        ('q', 3), ('q', 4), ('q', 3),
        ('q', 7), ('q', 2), ('q', 4),
    ])
    groups = SOCGroups(grouped_ci.soc_slices, device)
    if device == 'cuda':
        assert groups.native is not None
    grouped_ci.soc_groups = groups
    grouped_scaling = _scaling_data(s, z, grouped_ci)
    grouped_nt = _nt_data_original(s, z, target, grouped_ci)
    grouped_recovery = _recover_ds(
        grouped_nt[3], dz, grouped_ci, grouped_nt[0], grouped_nt[2])
    grouped_step = _step_length(s, z, ds, dz, grouped_ci, 0.99)

    def close(actual, expected):
        if isinstance(actual, (list, tuple)):
            assert len(actual) == len(expected)
            for actual_entry, expected_entry in zip(actual, expected):
                close(actual_entry, expected_entry)
            return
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

    close(grouped_scaling[0], serial_scaling[0])
    for grouped_entry, serial_entry in zip(
            grouped_scaling[1], serial_scaling[1]):
        assert grouped_entry[:2] == serial_entry[:2]
        for actual, expected in zip(grouped_entry[2:], serial_entry[2:]):
            close(actual, expected)
    for index in (0, 1, 3):
        close(grouped_nt[index], serial_nt[index])
    close(grouped_recovery, serial_recovery)
    close(grouped_step, serial_step)

    serial_combined = torch.zeros_like(s)
    for cone_slice, _dim, eta, w, lam, _hs in serial_scaling[1]:
        correction = _batch_soc_jordan_product(
            _batch_soc_mul_Winv(ds[:, cone_slice], eta, w),
            _batch_soc_mul_W(dz[:, cone_slice], eta, w),
        )
        correction[:, 0] -= target
        serial_combined[:, cone_slice] = _batch_soc_recover_slack_offset(
            _batch_soc_jordan_product(lam, lam) + correction,
            eta, w, lam, z[:, cone_slice])
    grouped_combined = torch.zeros_like(s)
    groups.combined_offset(
        grouped_combined, ds, dz, z, grouped_scaling[1],
        torch.ones_like(target), target)
    close(grouped_combined, serial_combined)

    serial_s, serial_z = s.clone(), z.clone()
    grouped_s, grouped_z = s.clone(), z.clone()
    _serial_clamp(serial_s, serial_z, ci.soc_slices)
    groups.clamp(grouped_s, grouped_z)
    close(grouped_s, serial_s)
    close(grouped_z, serial_z)


def check_grouped_rescaled_scaling_uses_two_calls_for_opf_layout():
    slices = []
    offset = 0
    for dim in [4] * 768 + [3] * 144:
        slices.append(slice(offset, offset + dim))
        offset += dim
    groups = SOCGroups(slices, 'cpu')
    calls = []

    def counted(s, z, batch_size, dim, device, dtype):
        calls.append((batch_size, dim))
        return _batch_soc_scaling_rescaled(
            s, z, batch_size, dim, device, dtype)

    s = torch.zeros(2, offset, dtype=torch.float64)
    z = torch.zeros_like(s)
    for cone_slice in slices:
        s[:, cone_slice.start] = 2.0
        z[:, cone_slice.start] = 3.0
    groups.scaling(s, z, scaling_fn=counted)
    assert calls == [(2 * 768, 4), (2 * 144, 3)]


class OriginalGroupedSOCTests(unittest.TestCase):
    def test_arithmetic(self):
        for device in ('cpu', 'cuda'):
            for batch_size in (1, 4, 128):
                for margin in (1.0, 1e-9):
                    with self.subTest(
                            device=device, batch_size=batch_size,
                            margin=margin):
                        test_original_grouping_matches_serial(
                            device, batch_size, margin)

    def test_opf_group_count(self):
        check_grouped_rescaled_scaling_uses_two_calls_for_opf_layout()


if __name__ == '__main__':
    unittest.main(verbosity=2)
