"""Variables and parameters declared with attributes solve like plain ones."""
import unittest

import cvxpy as cp
import torch

from grakone import GrakoneLayer


def solve(x, q, constraints, value):
    """min x'x - q'x  subject to  sum(x) <= 2 and ``constraints``."""
    problem = cp.Problem(
        cp.Minimize(cp.sum_squares(x) - q @ x), [cp.sum(x) <= 2] + constraints)
    layer = GrakoneLayer(problem, parameters=[q], variables=[x])
    solution, = layer(value)
    value.grad = None
    solution.sum().backward()
    return solution.detach(), value.grad.clone()


class AttributeTests(unittest.TestCase):
    def test_attributes_match_explicit_constraints(self):
        value = torch.tensor(
            [[1.0, 0.5, 2.2, 0.1]], dtype=torch.float64, device='cuda',
            requires_grad=True)
        x, q = cp.Variable(4), cp.Parameter(4)
        expected = solve(x, q, [x >= 0, x <= 1], value)

        cases = {}
        x = cp.Variable(4, nonneg=True)
        cases['nonneg variable'] = (x, cp.Parameter(4), [x <= 1])
        x = cp.Variable(4, bounds=[0, 1])
        cases['bounded variable'] = (x, cp.Parameter(4), [])
        x = cp.Variable(4)
        cases['nonneg parameter'] = (
            x, cp.Parameter(4, nonneg=True), [x >= 0, x <= 1])
        for name, (x, q, constraints) in cases.items():
            with self.subTest(name):
                solution, gradient = solve(x, q, constraints, value)
                torch.testing.assert_close(
                    solution, expected[0], rtol=0, atol=1e-6)
                torch.testing.assert_close(
                    gradient, expected[1], rtol=0, atol=1e-5)


if __name__ == '__main__':
    unittest.main()
