"""Refinement of cuDSS solves that keeps a correction only if the residual
falls."""
import unittest

import numpy as np
import torch

from grakone.core.cones import ConeInfo
from grakone.core.cudss_kkt import CuDSSKKT
from grakone.core.extension import load_extension
from grakone.core.soc_grouped import SOCBlocks, SOCGroups


class GuardedRefinementTests(unittest.TestCase):
    def fixture(self):
        kkt = object.__new__(CuDSSKKT)
        kkt.B, kkt.N, kkt.nnz = 2, 3, 5
        kkt._matvec_rows = torch.tensor([0, 0, 1, 1, 2])
        kkt._matvec_cols = torch.tensor([0, 1, 1, 2, 2])
        kkt._matvec_offdiag_pos = torch.tensor([1, 3])
        kkt._matvec_offdiag_rows = torch.tensor([0, 1])
        kkt._matvec_offdiag_cols = torch.tensor([1, 2])
        kkt._values_gpu = torch.tensor([
            [3.0, 0.2, -2.0, 0.3, 1.0],
            [4.0, 0.1, -3.0, 0.5, 2.0],
        ], dtype=torch.float64).ravel()
        dense = torch.zeros(2, 3, 3, dtype=torch.float64)
        dense[:, kkt._matvec_rows, kkt._matvec_cols] = (
            kkt._values_gpu.reshape(2, 5))
        dense[:, kkt._matvec_cols, kkt._matvec_rows] = (
            kkt._values_gpu.reshape(2, 5))
        kkt._guarded_ir = (3, 1e-12)
        kkt.stats = {}
        return kkt, dense

    def test_actual_sparse_multi_rhs_matvec(self):
        kkt, dense = self.fixture()
        torch.manual_seed(44)
        value = torch.randn(2, 3, 4, dtype=torch.float64)
        torch.testing.assert_close(
            kkt._sparse_matvec(value), dense @ value,
            rtol=1e-14, atol=1e-14)
        kkt._values_gpu.mul_(2)
        torch.testing.assert_close(
            kkt._sparse_matvec(value), 2 * dense @ value,
            rtol=1e-14, atol=1e-14)

    def test_accepts_improvement_and_rejects_bad_rhs(self):
        kkt, dense = self.fixture()
        rhs = torch.ones(2, 3, 2, dtype=torch.float64)
        initial = torch.zeros_like(rhs)

        def correction(residual):
            answer = torch.linalg.solve(dense, residual)
            answer[0, :, 1] = float('nan')
            answer[1, :, 0] *= 1e20
            return answer

        kkt._solve_impl = correction
        answer = kkt._guarded_refine(rhs, initial)
        reference = torch.linalg.solve(dense, rhs)
        torch.testing.assert_close(answer[0, :, 0], reference[0, :, 0])
        torch.testing.assert_close(answer[1, :, 1], reference[1, :, 1])
        self.assertTrue(torch.equal(answer[0, :, 1], initial[0, :, 1]))
        self.assertTrue(torch.equal(answer[1, :, 0], initial[1, :, 0]))
        self.assertTrue(bool(torch.isfinite(answer).all()))
        self.assertEqual(kkt.stats['guarded_rejected_rhs'], 2)

    def test_accurate_solution_does_not_refine(self):
        kkt, dense = self.fixture()
        rhs = torch.ones(2, 3, dtype=torch.float64)
        initial = torch.linalg.solve(
            dense, rhs.unsqueeze(-1)).squeeze(-1)

        def forbidden(_):
            raise AssertionError('Unnecessary correction solve')

        kkt._solve_impl = forbidden
        torch.testing.assert_close(
            kkt._guarded_refine(rhs, initial), initial)

    def test_multi_rhs_skips_globally_inactive_column(self):
        kkt, dense = self.fixture()
        rhs = torch.ones(2, 3, 2, dtype=torch.float64)
        exact_first = torch.linalg.solve(dense, rhs[:, :, :1])
        initial = torch.cat((exact_first, torch.zeros_like(exact_first)), 2)
        issued_shapes = []

        def correction(compact_rhs):
            issued_shapes.append(tuple(compact_rhs.shape))
            self.assertEqual(compact_rhs.dim(), 2)
            return torch.linalg.solve(
                dense, compact_rhs.unsqueeze(2)).squeeze(2)

        kkt._solve_impl = correction
        answer = kkt._guarded_refine(rhs, initial)
        expected = torch.linalg.solve(dense, rhs)
        torch.testing.assert_close(answer, expected)
        self.assertEqual(issued_shapes, [(2, 3)])
        self.assertEqual(kkt.stats['guarded_correction_rhs'], 1)
        self.assertEqual(kkt.stats['guarded_compacted_rhs'], 1)

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA unavailable')
    def test_native_residual_matches_symmetric_operator(self):
        module = load_extension()
        if module is None:
            self.skipTest('native guarded-residual extension unavailable')
        device = torch.device('cuda')
        values = torch.tensor([
            [3.0, 0.2, -2.0, 0.3, 1.0],
            [4.0, 0.1, -3.0, 0.5, 2.0],
        ], dtype=torch.float64, device=device)
        # Full-row adjacency for upper entries
        # (0,0),(0,1),(1,1),(1,2),(2,2).
        row_ptr = torch.tensor(
            [0, 2, 5, 7], dtype=torch.int32, device=device)
        col_idx = torch.tensor(
            [0, 1, 0, 1, 2, 1, 2], dtype=torch.int32, device=device)
        value_pos = torch.tensor(
            [0, 1, 1, 2, 3, 3, 4], dtype=torch.int32, device=device)
        generator = torch.Generator(device=device).manual_seed(91)
        solution = torch.randn(
            2, 3, 4, generator=generator, dtype=torch.float64,
            device=device)
        rhs = torch.randn(
            2, 3, 4, generator=generator, dtype=torch.float64,
            device=device)
        residual, error = module.guarded_residual(
            values, row_ptr, col_idx, value_pos, rhs, solution)
        dense = torch.zeros(2, 3, 3, dtype=torch.float64, device=device)
        rows = torch.tensor([0, 0, 1, 1, 2], device=device)
        cols = torch.tensor([0, 1, 1, 2, 2], device=device)
        dense[:, rows, cols] = values
        dense[:, cols, rows] = values
        expected = rhs - dense @ solution
        torch.testing.assert_close(
            residual, expected, rtol=2e-15, atol=2e-15)
        torch.testing.assert_close(
            error, expected.abs().amax(1), rtol=2e-15, atol=2e-15)

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA unavailable')
    def test_soc_assembly_fills_the_kkt_values_buffer(self):
        device = torch.device('cuda')
        dtype = torch.float64
        batch_size = 5
        cone_specs = [('z', 1), ('q', 3), ('q', 4), ('q', 3)]
        cone_info = ConeInfo.from_specs(cone_specs)
        groups = SOCGroups(cone_info.soc_slices, device)
        p_pattern = torch.eye(2, dtype=dtype, device=device)
        a_pattern = torch.ones(
            cone_info.m, 2, dtype=dtype, device=device)
        kkt = CuDSSKKT(
            p_pattern, a_pattern, cone_specs, batch_size)
        generator = torch.Generator(device=device).manual_seed(319)
        entries = [None] * len(cone_info.soc_slices)
        packed = []
        for group in groups.groups:
            blocks = torch.randn(
                batch_size, group.count, group.dim, group.dim,
                generator=generator, dtype=dtype, device=device)
            blocks = 0.5 * (blocks + blocks.transpose(-1, -2))
            packed.append((group, blocks.contiguous()))
            for local, original in enumerate(group.positions):
                entries[original] = blocks[:, local]
        soc_blocks = SOCBlocks(entries, packed)
        hs_diag = torch.randn(
            batch_size, cone_info.m, generator=generator,
            dtype=dtype, device=device)

        # Reference: -H copied entry by entry from the upper-CSR pattern,
        # with each SOC block in place of the diagonal of its rows.
        h_dense = torch.diag_embed(hs_diag)
        for cone, block in zip(cone_info.soc_slices, entries):
            h_dense[:, cone, cone] = block
        rows = np.repeat(np.arange(kkt.N), np.diff(kkt._row_ptr))
        columns = kkt._col_idx.astype(np.int64)
        in_h = rows >= kkt.n
        expected = torch.zeros(
            batch_size, kkt.nnz, dtype=dtype, device=device)
        expected[:, torch.as_tensor(np.flatnonzero(in_h), device=device)] = (
            -h_dense[:,
                     torch.as_tensor(rows[in_h] - kkt.n, device=device),
                     torch.as_tensor(columns[in_h] - kkt.n, device=device)])

        kkt._values_gpu.zero_()
        kkt._assemble_hs(hs_diag, soc_blocks)
        torch.testing.assert_close(
            kkt._values_gpu.view(batch_size, kkt.nnz), expected,
            rtol=0.0, atol=0.0)

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA unavailable')
    def test_implicit_soc_assembly_matches_materialized_blocks(self):
        device = torch.device('cuda')
        dtype = torch.float64
        batch_size = 5
        cone_specs = [('z', 1), ('q', 3), ('q', 4), ('q', 3)]
        cone_info = ConeInfo.from_specs(cone_specs)
        p_pattern = torch.eye(2, dtype=dtype, device=device)
        a_pattern = torch.ones(
            cone_info.m, 2, dtype=dtype, device=device)
        kkt = CuDSSKKT(
            p_pattern, a_pattern, cone_specs, batch_size)
        native = load_extension()

        generator = torch.Generator(device=device).manual_seed(431)
        s = torch.zeros(
            batch_size, cone_info.m, dtype=dtype, device=device)
        z = torch.zeros_like(s)
        for cone in cone_info.soc_slices:
            dim = cone.stop - cone.start
            for value in (s, z):
                tail = 0.1 * torch.randn(
                    batch_size, dim - 1, generator=generator,
                    dtype=dtype, device=device)
                value[:, cone.start + 1:cone.stop] = tail
                value[:, cone.start] = 1.0 + tail.norm(dim=1)

        for (dim, positions, csr_positions, cone_slots,
             local_rows, local_columns) in kkt._soc_hs_group_maps:
            starts = torch.tensor(
                [cone_info.soc_slices[index].start for index in positions],
                dtype=torch.long, device=device)
            count = len(positions)
            eta = torch.empty(
                batch_size, count, dtype=dtype, device=device)
            w = torch.empty(
                batch_size, count, dim, dtype=dtype, device=device)
            lam = torch.empty_like(w)
            blocks = torch.empty(
                batch_size, count, dim, dim, dtype=dtype, device=device)
            native.soc_nt_scaling_out(
                s, z, starts, eta, w, lam, blocks, False)
            expected = torch.zeros(
                batch_size, kkt.nnz, dtype=dtype, device=device)
            actual = torch.zeros_like(expected)
            native.scatter_soc_blocks_(
                expected, blocks, csr_positions, cone_slots,
                local_rows, local_columns)
            native.assemble_soc_scaling_implicit_(
                actual, eta, w, csr_positions, cone_slots,
                local_rows, local_columns, 0.0)
            torch.testing.assert_close(actual, expected, rtol=0.0, atol=0.0)

if __name__ == '__main__':
    unittest.main(verbosity=2)
