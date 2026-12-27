"""The parameter map and its gradient against CVXPY's own mapping."""

import unittest

import cvxpy as cp
import numpy as np
import torch

from grakone import GrakoneLayer
from grakone.core.sparse_quadratic import SparseSharedP
from grakone.settings import Settings


@unittest.skipUnless(torch.cuda.is_available(), "CUDA is required")
class SparseParameterMapTests(unittest.TestCase):
    def test_forward_and_vjp_match_dense_map(self):
        torch.manual_seed(729)
        batch, n, m = 5, 6, 3
        x = cp.Variable(n)
        q = cp.Parameter(n)
        A = cp.Parameter((m, n))
        rhs = cp.Parameter(m)
        problem = cp.Problem(
            cp.Minimize(0.5 * cp.sum_squares(x) + q @ x),
            [A @ x <= rhs, x >= 0])
        layer = GrakoneLayer(
            problem, parameters=[q, A, rhs], variables=[x])
        gpm = layer._parameter_map("cuda")
        values = [
            torch.randn(batch, n, device="cuda", dtype=torch.float64),
            torch.randn(batch, m, n, device="cuda", dtype=torch.float64),
            torch.randn(batch, m, device="cuda", dtype=torch.float64),
        ]
        c_batch, sparse_A, b_batch, _ = gpm.forward_batch(
            values, np.asarray([batch, batch, batch]), batch)

        for sample in range(batch):
            parameter_values = {
                parameter.id: value[sample].cpu().numpy()
                for parameter, value in zip((q, A, rhs), values)}
            c_ref, _, neg_A_ref, b_ref = \
                layer.compiler.apply_parameters(
                    parameter_values, keep_zeros=True)
            torch.testing.assert_close(
                c_batch[sample].cpu(), torch.from_numpy(c_ref),
                rtol=2e-15, atol=2e-15)
            torch.testing.assert_close(
                sparse_A.to_dense()[sample].cpu(),
                torch.from_numpy(neg_A_ref.toarray()),
                rtol=2e-15, atol=2e-15)
            torch.testing.assert_close(
                b_batch[sample].cpu(), torch.from_numpy(b_ref),
                rtol=2e-15, atol=2e-15)

        dc = torch.randn_like(c_batch)
        db = torch.randn_like(b_batch)
        dA = torch.randn(
            batch, int(gpm.nnz_is_A.sum()), device="cuda",
            dtype=torch.float64)
        sparse_grads = gpm.backward_batch(
            dc, dA, db, batch, np.asarray([batch, batch, batch]))

        q_dense = gpm.q_gpu.to_dense()
        reduced_dense = gpm.reduced_A_gpu.to_dense()
        del_ab = torch.zeros(
            batch, gpm.nnz_A, device="cuda", dtype=torch.float64)
        del_ab[:, gpm.nnz_is_A] = dA
        del_ab[:, gpm.nnz_is_b] = db[:, gpm.nnz_row[gpm.nnz_is_b]]
        reference = dc @ q_dense + del_ab @ reduced_dense
        for parameter, gradient in zip((q, A, rhs), sparse_grads):
            column, size, shape = gpm.param_layout[parameter.id]
            expected = reference[:, column:column + size]
            if parameter.ndim > 1:
                expected = expected.reshape(
                    batch, *shape[::-1]).permute(
                        0, *range(parameter.ndim, 0, -1))
            else:
                expected = expected.reshape((batch,) + tuple(shape))
            torch.testing.assert_close(
                gradient, expected, rtol=2e-15, atol=2e-15)

    def test_shared_matrix_with_batched_vector_parameters(self):
        torch.manual_seed(173)
        batch, n, m = 4, 5, 3
        x = cp.Variable(n)
        q = cp.Parameter(n)
        A = cp.Parameter((m, n))
        rhs = cp.Parameter(m)
        problem = cp.Problem(
            cp.Minimize(0.5 * cp.sum_squares(x) + q @ x),
            [A @ x <= rhs, x >= 0])
        layer = GrakoneLayer(
            problem, parameters=[q, A, rhs], variables=[x])
        gpm = layer._parameter_map("cuda")

        q_value = torch.randn(
            batch, n, device="cuda", dtype=torch.float64)
        A_value = torch.randn(m, n, device="cuda", dtype=torch.float64)
        rhs_value = torch.rand(
            batch, m, device="cuda", dtype=torch.float64) + 1.0
        values = [q_value, A_value, rhs_value]
        batch_sizes = np.asarray([batch, 0, batch])
        c_batch, sparse_A, b_batch, _ = gpm.forward_batch(
            values, batch_sizes, batch)

        dense_A = sparse_A.to_dense()
        for sample in range(batch):
            parameter_values = {
                q.id: q_value[sample].cpu().numpy(),
                A.id: A_value.cpu().numpy(),
                rhs.id: rhs_value[sample].cpu().numpy(),
            }
            c_ref, _, neg_A_ref, b_ref = \
                layer.compiler.apply_parameters(
                    parameter_values, keep_zeros=True)
            torch.testing.assert_close(
                c_batch[sample].cpu(), torch.from_numpy(c_ref),
                rtol=2e-15, atol=2e-15)
            torch.testing.assert_close(
                dense_A[sample].cpu(),
                torch.from_numpy(neg_A_ref.toarray()),
                rtol=2e-15, atol=2e-15)
            torch.testing.assert_close(
                b_batch[sample].cpu(), torch.from_numpy(b_ref),
                rtol=2e-15, atol=2e-15)

        dc = torch.randn_like(c_batch)
        db = torch.randn_like(b_batch)
        dA = torch.randn(
            batch, int(gpm.nnz_is_A.sum()), device="cuda",
            dtype=torch.float64)
        gradients = gpm.backward_batch(
            dc, dA, db, batch, batch_sizes)

        q_dense = gpm.q_gpu.to_dense()
        reduced_dense = gpm.reduced_A_gpu.to_dense()
        del_ab = torch.zeros(
            batch, gpm.nnz_A, device="cuda", dtype=torch.float64)
        del_ab[:, gpm.nnz_is_A] = dA
        del_ab[:, gpm.nnz_is_b] = db[:, gpm.nnz_row[gpm.nnz_is_b]]
        reference = dc @ q_dense + del_ab @ reduced_dense
        expected = []
        for parameter, is_shared in zip(
                (q, A, rhs), (False, True, False)):
            column, size, shape = gpm.param_layout[parameter.id]
            gradient = reference[:, column:column + size]
            if parameter.ndim > 1:
                gradient = gradient.reshape(
                    batch, *shape[::-1]).permute(
                        0, *range(parameter.ndim, 0, -1))
            else:
                gradient = gradient.reshape((batch,) + tuple(shape))
            expected.append(
                gradient.sum(dim=0) if is_shared else gradient)
        for actual, target in zip(gradients, expected):
            torch.testing.assert_close(
                actual, target, rtol=2e-15, atol=2e-15)

        # Through the layer, sharing the matrix equals repeating it in every
        # sample, and its gradient is the sum of the per-sample gradients.
        results = []
        for matrix in (A_value, A_value.expand(batch, m, n).contiguous()):
            inputs = [value.clone().requires_grad_(True)
                      for value in (q_value, matrix, rhs_value)]
            solution, = layer(*inputs, solver_args={"method": "hsd"})
            solution.square().sum().backward()
            results.append((solution.detach(), *[v.grad for v in inputs]))
        shared, repeated = results
        self.assertEqual(shared[2].shape, (m, n))
        torch.testing.assert_close(
            shared[0], repeated[0], rtol=1e-7, atol=1e-9)
        torch.testing.assert_close(
            shared[1], repeated[1], rtol=1e-5, atol=1e-7)
        torch.testing.assert_close(
            shared[2], repeated[2].sum(0), rtol=1e-5, atol=1e-7)
        torch.testing.assert_close(
            shared[3], repeated[3], rtol=1e-5, atol=1e-7)

    def test_sparse_quadratic_matches_dense_end_to_end(self):
        torch.manual_seed(412)
        batch, n, m = 8, 10, 4
        x = cp.Variable(n)
        q = cp.Parameter(n)
        rhs = cp.Parameter(m)
        A = torch.randn(m, n, dtype=torch.float64).numpy()
        problem = cp.Problem(
            cp.Minimize(0.5 * cp.sum_squares(x) + q @ x),
            [A @ x <= rhs, x >= -2, x <= 2])
        settings = Settings.with_numeric_focus(1, max_iter=300)
        settings.backward_centering_kkt_refinement_steps = 0
        settings.backward_centering_refinement_steps = 0
        sparse_layer = GrakoneLayer(
            problem, parameters=[q, rhs], variables=[x], settings=settings)
        dense_layer = GrakoneLayer(
            problem, parameters=[q, rhs], variables=[x], settings=settings)
        sparse_map = sparse_layer._parameter_map("cuda")
        dense_map = dense_layer._parameter_map("cuda")
        self.assertIsInstance(sparse_map.P_gpu, SparseSharedP)
        self.assertEqual(sparse_map.P_gpu.nnz, n)
        dense_map.P_gpu = dense_map.P_gpu.to_dense()

        q_value = torch.randn(
            batch, n, device="cuda", dtype=torch.float64)
        rhs_value = torch.full(
            (batch, m), 2.0, device="cuda", dtype=torch.float64)
        results = []
        for layer in (sparse_layer, dense_layer):
            q_input = q_value.clone().requires_grad_(True)
            rhs_input = rhs_value.clone().requires_grad_(True)
            solution, = layer(
                q_input, rhs_input,
                solver_args={"method": "hsd"})
            solution.square().sum().backward()
            results.append((solution.detach(), q_input.grad, rhs_input.grad))

        for sparse, dense in zip(results[0], results[1]):
            torch.testing.assert_close(
                sparse, dense, rtol=1e-9, atol=1e-10)


if __name__ == "__main__":
    unittest.main()
