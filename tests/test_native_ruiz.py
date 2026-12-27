"""The Ruiz equilibration of the extension against a reference in PyTorch."""

import unittest

import torch

from grakone.core.extension import load_extension


@unittest.skipUnless(torch.cuda.is_available(), "CUDA is required")
class NativeRuizTests(unittest.TestCase):
    def setUp(self):
        self.native = load_extension()
        if self.native is None:
            self.skipTest("native CUDA extension unavailable")
        self.device = torch.device("cuda")
        self.dtype = torch.float64

    def test_mixed_soc_geometric_mean_matches_reference(self):
        dims = [2, 3, 4, 7, 17, 33]
        starts = []
        offset = 5
        for dim in dims:
            starts.append(offset)
            offset += dim
        generator = torch.Generator(device=self.device).manual_seed(1947)
        values = torch.exp(torch.empty(
            7, offset + 3, dtype=self.dtype, device=self.device).uniform_(
                -25, 25, generator=generator))
        nonzero = torch.rand(
            values.shape, generator=generator, device=self.device) > 0.23
        reference = values.clone()
        for start, dim in zip(starts, dims):
            block = reference[:, start:start + dim]
            mask = nonzero[:, start:start + dim]
            count = mask.float().sum(1, keepdim=True).clamp(min=1)
            mean = (torch.where(
                mask, block.log(), torch.zeros_like(block)).sum(
                    1, keepdim=True) / count).exp()
            reference[:, start:start + dim] = mean.expand_as(block)

        candidate = values.clone()
        self.native.soc_ruiz_geomean_(
            candidate, nonzero.contiguous(),
            torch.tensor(starts, dtype=torch.long, device=self.device),
            torch.tensor(dims, dtype=torch.long, device=self.device))
        torch.testing.assert_close(
            candidate, reference, rtol=3e-15, atol=3e-15)

    def test_native_sparse_zero_p_matches_ten_pass_reference(self):
        torch.manual_seed(4)
        batch, n, m, nnz = 19, 37, 61, 430
        rows = torch.randint(m, (nnz,), device=self.device)
        cols = torch.randint(n, (nnz,), device=self.device)
        values = torch.randn(
            nnz, device=self.device, dtype=self.dtype) * torch.exp(
                torch.empty(nnz, device=self.device,
                            dtype=self.dtype).uniform_(-4, 4))
        q = torch.randn(
            batch, n, device=self.device, dtype=self.dtype) * 3
        b = torch.randn(batch, m, device=self.device, dtype=self.dtype)
        starts = torch.tensor(
            [13, 16, 20, 27, 29], device=self.device)
        dims = torch.tensor([3, 4, 7, 2, 11], device=self.device)

        p = torch.zeros(n, n, dtype=self.dtype, device=self.device)
        candidate = self.native.ruiz_shared_sparse(
            p, values.contiguous(), rows.contiguous(), cols.contiguous(),
            q.contiguous(), b.contiguous(), starts, dims,
            m, n, 10, 1e-4, 1e4, True)

        d = torch.ones(n, device=self.device, dtype=self.dtype)
        e = torch.ones(m, device=self.device, dtype=self.dtype)
        c = torch.ones((), device=self.device, dtype=self.dtype)
        a_work, q_eq, b_eq = values.clone(), q.clone(), b.clone()
        for _ in range(10):
            col_norms = torch.zeros(
                n, device=self.device, dtype=self.dtype).scatter_reduce_(
                    0, cols, a_work.abs(), reduce="amax",
                    include_self=True).clamp(min=1e-12)
            d_step = (1 / col_norms.sqrt()).clamp(
                min=1e-4 / d, max=1e4 / d)
            row_norms = torch.zeros(
                m, device=self.device, dtype=self.dtype).scatter_reduce_(
                    0, rows, a_work.abs(), reduce="amax", include_self=True)
            nonzero = row_norms > 1e-12
            e_step = torch.ones_like(e)
            e_step[nonzero] = 1 / row_norms[nonzero].sqrt()
            e_step = e_step.clamp(min=1e-4 / e, max=1e4 / e)
            for start, dim in zip(starts.tolist(), dims.tolist()):
                block = e_step[start:start + dim]
                mask = nonzero[start:start + dim]
                count = mask.float().sum().clamp(min=1)
                e_step[start:start + dim] = (torch.where(
                    mask, block.log(), torch.zeros_like(block)).sum(
                        ) / count).exp()
            a_work = e_step[rows] * a_work * d_step[cols]
            q_eq *= d_step
            b_eq *= e_step
            d *= d_step
            e *= e_step
            denominator = q_eq.abs().amax(1).mean().clamp(min=1e-6)
            c_step = (1 / denominator).clamp(
                min=1e-4 / c, max=1e4 / c)
            q_eq *= c_step
            c *= c_step

        reference = (d, e, c.reshape(1), q_eq, b_eq)
        for actual, expected in zip(candidate, reference):
            torch.testing.assert_close(
                actual, expected, rtol=3e-15, atol=1e-13)


if __name__ == "__main__":
    unittest.main(verbosity=2)
