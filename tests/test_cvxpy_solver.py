"""The single-problem CVXPY interface: prob.solve(solver='GRAKONE')."""
import unittest

import cvxpy as cp
import numpy as np
import scipy.sparse as sp
import torch

import grakone  # registers the solver with CVXPY
from grakone.core.sparse_batched import SparseSharedA
from grakone.core.sparse_quadratic import SparseSharedP


@unittest.skipUnless(torch.cuda.is_available(), 'CUDA unavailable')
class CvxpySolverTests(unittest.TestCase):
    def test_problems_with_known_solutions(self):
        rng = np.random.default_rng(5)

        # LP: the k cheapest entries are set to one.
        cost = rng.standard_normal(12)
        x = cp.Variable(12)
        problem = cp.Problem(
            cp.Minimize(cost @ x), [x >= 0, x <= 1, cp.sum(x) == 4])
        problem.solve(solver='GRAKONE')
        expected = np.zeros(12)
        expected[np.argsort(cost)[:4]] = 1.0
        self.assertEqual(problem.status, cp.OPTIMAL)
        np.testing.assert_allclose(x.value, expected, atol=1e-5)

        # QP: projection onto the nonnegative orthant.
        target = rng.standard_normal(9)
        y = cp.Variable(9)
        problem = cp.Problem(cp.Minimize(cp.sum_squares(y - target)), [y >= 0])
        problem.solve(solver='GRAKONE')
        self.assertEqual(problem.status, cp.OPTIMAL)
        np.testing.assert_allclose(y.value, np.maximum(target, 0), atol=1e-5)

        # SOCP: a linear objective over a ball.
        direction = rng.standard_normal(7)
        z = cp.Variable(7)
        problem = cp.Problem(
            cp.Minimize(direction @ z), [cp.norm(z, 2) <= 2.0])
        problem.solve(solver='GRAKONE')
        self.assertEqual(problem.status, cp.OPTIMAL)
        np.testing.assert_allclose(
            z.value, -2.0 * direction / np.linalg.norm(direction), atol=1e-5)

    def test_infeasible_and_unbounded_are_reported(self):
        x = cp.Variable(3)
        problem = cp.Problem(cp.Minimize(cp.sum(x)), [x >= 0, cp.sum(x) == -1])
        problem.solve(solver='GRAKONE')
        self.assertEqual(problem.status, cp.INFEASIBLE)
        problem = cp.Problem(cp.Minimize(cp.sum(x)), [x <= 1])
        problem.solve(solver='GRAKONE')
        self.assertEqual(problem.status, cp.UNBOUNDED)

    def test_large_sparse_problem_is_not_made_dense(self):
        # Dense copies of this problem's A and P would take 6.4 and 3.2 GB.
        size = 20000
        cost = np.random.default_rng(0).standard_normal(size)
        x = cp.Variable(size)
        problem = cp.Problem(
            cp.Minimize(cost @ x), [x >= 0, x <= 1, cp.sum(x) == 50])
        torch.cuda.reset_peak_memory_stats()
        before = torch.cuda.memory_allocated()
        problem.solve(solver='GRAKONE')
        used = torch.cuda.max_memory_allocated() - before
        self.assertEqual(problem.status, cp.OPTIMAL)
        self.assertAlmostEqual(
            problem.value, float(np.sort(cost)[:50].sum()), places=5)
        self.assertLess(used, 2 ** 30)


@unittest.skipUnless(torch.cuda.is_available(), 'CUDA unavailable')
class SparseContainerTests(unittest.TestCase):
    def test_shared_p_keeps_the_upper_triangle_and_every_diagonal(self):
        matrix = np.array([[2.0, 0.0, -1.0],
                           [0.0, 0.0, 0.5],
                           [-1.0, 0.5, 3.0]])
        for form in (matrix, sp.csc_matrix(matrix), sp.coo_matrix(matrix)):
            packed = SparseSharedP.from_scipy(
                form, 3, dtype=torch.float64, device='cuda')
            self.assertEqual(packed.rows.tolist(), [0, 0, 1, 1, 2])
            self.assertEqual(packed.cols.tolist(), [0, 2, 1, 2, 2])
            self.assertEqual(
                packed.values.tolist(), [2.0, -1.0, 0.0, 0.5, 3.0])
        with self.assertRaisesRegex(ValueError, 'symmetric'):
            SparseSharedP.from_scipy(
                np.array([[1.0, 2.0], [0.0, 1.0]]), 2,
                dtype=torch.float64, device='cuda')

    def test_shared_a_multiplies_like_its_dense_matrix(self):
        matrix = sp.random(7, 5, density=0.5, random_state=1, format='csc')
        shared = SparseSharedA.from_scipy(
            matrix, dtype=torch.float64, device='cuda')
        dense = torch.as_tensor(matrix.toarray(), device='cuda')
        generator = torch.Generator(device='cuda').manual_seed(2)
        vector = torch.randn(
            5, generator=generator, dtype=torch.float64, device='cuda')
        columns = torch.randn(
            5, 3, generator=generator, dtype=torch.float64, device='cuda')
        torch.testing.assert_close(shared @ vector, dense @ vector)
        torch.testing.assert_close(shared @ columns, dense @ columns)
        torch.testing.assert_close(shared.to_dense(), dense)


if __name__ == '__main__':
    unittest.main(verbosity=2)
