"""Solve a CVXPY Problem for a batch of parameter values on the GPU.

Usage:
    import cvxpy as cp
    import grakone

    x = cp.Variable(n)
    c = cp.Parameter(n)
    prob = cp.Problem(cp.Minimize(c @ x), [x >= 0, cp.sum(x) == 1])

    bp = grakone.batch_prob(prob, parameters=[c], variables=[x])

    # Batched: pass tensor with leading batch dim
    bp.set(c, torch.randn(128, n).cuda())
    bp.solve()
    print(bp.get(x))     # (128, n) tensor

    # Or use dict-style:
    bp.solve({c: torch.randn(128, n).cuda()})
    print(bp.get(x))
"""

import torch
import numpy as np


class BatchProblem:
    """CVXPY-like interface for batched GPU solving via GRAKONE."""

    def __init__(self, problem, parameters, variables, settings=None):
        from grakone.integrations.cvxpylayers_backend import GrakoneLayer

        self._problem = problem
        self._parameters = parameters
        self._variables = variables
        self._layer = GrakoneLayer(problem, parameters=parameters,
                                  variables=variables, settings=settings)
        self._param_values = {}
        self._var_values = {}
        self.value = None

    def set(self, param, value):
        """Set a parameter value (numpy, tensor, or list). Supports batched tensors."""
        self._param_values[id(param)] = value
        return self

    def get(self, variable):
        """Get a variable's solution after solve(). Returns tensor or numpy array."""
        return self._var_values.get(id(variable), None)

    def solve(self, param_dict=None, solver_args=None):
        """Solve the batched problem on GPU.

        Args:
            param_dict: optional {cp.Parameter: value} dict. If provided,
                        sets parameter values before solving.
            solver_args: optional dict passed to the layer, e.g.
                        {'eps': 1e-8}

        The layer picks the CUDA device, as for GrakoneLayer. Results are
        accessible via bp.get(variable) after solve, as CPU tensors.
        """
        if param_dict is not None:
            for p, v in param_dict.items():
                self.set(p, v)

        # Collect parameter tensors
        param_tensors = []
        for p in self._parameters:
            v = self._param_values.get(id(p), None)
            if v is None:
                v = p.value
            if v is None:
                raise ValueError(f"Parameter has no value set. Use bp.set(param, value) or bp.solve({{param: value}})")

            if isinstance(v, torch.Tensor):
                t = v
            elif isinstance(v, np.ndarray):
                t = torch.from_numpy(v)
            else:
                t = torch.tensor(v, dtype=torch.float64)

            if not t.is_floating_point():
                t = t.to(torch.float64)
            param_tensors.append(t)

        # Solve
        with torch.no_grad():
            results = self._layer(*param_tensors,
                                  solver_args=solver_args or {})

        # Store results
        for var, result in zip(self._variables, results):
            self._var_values[id(var)] = result.cpu()

        return self

    def __repr__(self):
        return f"BatchProblem({len(self._parameters)} params, {len(self._variables)} vars, GPU)"


def batch_prob(problem, parameters, variables, settings=None):
    """Wrap a CVXPY Problem for batched GPU solving.

    Args:
        problem: a cvxpy.Problem instance
        parameters: list of cp.Parameter to batch over
        variables: list of cp.Variable to extract solutions for
        settings: optional grakone.Settings

    Returns:
        BatchProblem with .solve() and .get() methods.

    Example:
        bp = grakone.batch_prob(prob, parameters=[c], variables=[x])
        bp.solve({c: cost_batch_tensor})
        x_solutions = bp.get(x)   # (B, n) tensor
    """
    return BatchProblem(problem, parameters, variables, settings)
