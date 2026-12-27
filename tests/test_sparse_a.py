"""A stored sparse against the same A stored dense."""

import unittest

import cvxpy as cp
import torch

from grakone import GrakoneLayer
from grakone.core.cones import ConeInfo
from grakone.core.equilibration import ruiz_equilibrate
from grakone.core.sparse_batched import SparseBatchedA, SparseSharedA
from grakone.settings import Settings


@unittest.skipUnless(torch.cuda.is_available(), "CUDA is required")
class SparseATests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(1947)
        self.device = torch.device("cuda")
        self.dtype = torch.float64
        self.B, self.m, self.n = 5, 9, 7
        dense = torch.randn(
            self.m, self.n, device=self.device, dtype=self.dtype)
        dense[torch.rand_like(dense) < 0.72] = 0
        rows, cols = torch.nonzero(dense, as_tuple=True)
        self.dense = dense
        self.sparse = SparseSharedA(
            dense[rows, cols], rows, cols, self.m, self.n)

    def test_shared_matvec_and_transpose(self):
        P = torch.zeros(
            self.n, self.n, device=self.device, dtype=self.dtype)
        q = torch.randn(
            self.B, self.n, device=self.device, dtype=self.dtype)
        b = torch.randn(
            self.B, self.m, device=self.device, dtype=self.dtype)
        ci = ConeInfo.from_specs([("z", self.m)])
        dense_prob = ruiz_equilibrate(P, q, self.dense, b, ci, 3, True)
        sparse_prob = ruiz_equilibrate(P, q, self.sparse, b, ci, 3, True)

        for name in ("d", "e", "c", "q", "b"):
            torch.testing.assert_close(
                getattr(sparse_prob, name), getattr(dense_prob, name),
                # The extension sums in another order, so the two agree to a
                # few ulps, not bit for bit.
                rtol=5e-15, atol=5e-15)
        x = torch.randn(
            self.B, self.n, device=self.device, dtype=self.dtype)
        z = torch.randn(
            self.B, self.m, device=self.device, dtype=self.dtype)
        torch.testing.assert_close(
            sparse_prob.Ax(x), dense_prob.Ax(x), rtol=2e-15, atol=2e-15)
        torch.testing.assert_close(
            sparse_prob.ATz(z), dense_prob.ATz(z), rtol=2e-15, atol=2e-15)

        # Ask in another order than the one A is stored in, as the KKT solver
        # does.
        order = torch.randperm(
            self.sparse.rows.numel(), device=self.device)
        r = self.sparse.rows[order]
        c = self.sparse.cols[order]
        torch.testing.assert_close(
            sparse_prob.kkt_A_values(r, c),
            dense_prob.kkt_A_values(r, c), rtol=2e-15, atol=2e-15)

    def test_per_sample_values_match_dense(self):
        values = self.sparse.values.unsqueeze(0).repeat(self.B, 1)
        values = values * torch.linspace(
            0.8, 1.2, self.B, device=self.device,
            dtype=self.dtype).unsqueeze(1)
        sparse = SparseBatchedA(
            values, self.sparse.rows, self.sparse.cols, self.m, self.n)
        dense = sparse.to_dense()
        P = torch.zeros(
            self.n, self.n, device=self.device, dtype=self.dtype)
        q = torch.randn(
            self.B, self.n, device=self.device, dtype=self.dtype)
        b = torch.randn(
            self.B, self.m, device=self.device, dtype=self.dtype)
        ci = ConeInfo.from_specs([("z", self.m)])
        dense_prob = ruiz_equilibrate(P, q, dense, b, ci, 3, True)
        sparse_prob = ruiz_equilibrate(P, q, sparse, b, ci, 3, True)
        for name in ("d", "e", "c", "q", "b"):
            torch.testing.assert_close(
                getattr(sparse_prob, name), getattr(dense_prob, name),
                rtol=0, atol=0)
        x = torch.randn(
            self.B, self.n, device=self.device, dtype=self.dtype)
        z = torch.randn(
            self.B, self.m, device=self.device, dtype=self.dtype)
        torch.testing.assert_close(
            sparse_prob.Ax(x), dense_prob.Ax(x), rtol=2e-15, atol=2e-15)
        torch.testing.assert_close(
            sparse_prob.ATz(z), dense_prob.ATz(z), rtol=2e-15, atol=2e-15)

    def test_shared_nonzero_p_native_ruiz_matches_dense(self):
        diagonal = torch.linspace(
            1e-3, 3.0, self.n, device=self.device, dtype=self.dtype)
        P = torch.diag(diagonal)
        q = torch.randn(
            self.B, self.n, device=self.device, dtype=self.dtype)
        b = torch.randn(
            self.B, self.m, device=self.device, dtype=self.dtype)
        ci = ConeInfo.from_specs([("z", 2), ("l", 2), ("q", 5)])
        dense_prob = ruiz_equilibrate(P, q, self.dense, b, ci, 10, False)
        sparse_prob = ruiz_equilibrate(P, q, self.sparse, b, ci, 10, False)
        for name in ("d", "e", "c", "q", "b"):
            torch.testing.assert_close(
                getattr(sparse_prob, name), getattr(dense_prob, name),
                rtol=8e-15, atol=2e-13)

    def test_parameterized_a_keeps_full_vjp(self):
        n, m, batch = 6, 3, 4
        x = cp.Variable(n)
        A_parameter = cp.Parameter((m, n))
        rhs_parameter = cp.Parameter(m)
        problem = cp.Problem(
            cp.Minimize(0.5 * cp.sum_squares(x) + cp.sum(x)),
            [A_parameter @ x >= rhs_parameter, x >= 0])
        layer = GrakoneLayer(
            problem, parameters=[A_parameter, rhs_parameter], variables=[x],
            settings=Settings.with_numeric_focus(1, max_iter=300))
        A = (0.2 + torch.rand(
            batch, m, n, device=self.device,
            dtype=self.dtype)).requires_grad_(True)
        rhs = (0.5 + torch.rand(
            batch, m, device=self.device,
            dtype=self.dtype)).requires_grad_(True)
        solution, = layer(
            A, rhs,
            solver_args={"method": "hsd"})
        solution.square().sum().backward()
        self.assertTrue(
            layer._parameter_map(self.device).a_depends_on_params)
        self.assertTrue(bool((layer.last_statuses == 0).all()))
        self.assertTrue(bool(torch.isfinite(A.grad).all()))
        self.assertTrue(bool(torch.isfinite(rhs.grad).all()))
        self.assertGreater(float(A.grad.norm()), 0.0)


if __name__ == "__main__":
    unittest.main()
