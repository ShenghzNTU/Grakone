"""Grakone: a GPU conic solver for PyTorch.

Usage:
    import grakone
    sol = grakone.solve(P, q, A, b, [('l', n)])  # single problem
    x, z, obj, iters, statuses, bw = grakone.solve_batch(P, q_batch, A, b_batch, [('l', n)])  # batch

Supported cones:
    ('z', dim)     — zero cone (equality constraints)
    ('l', dim)     — nonneg cone (x >= 0)
    ('q', dim)     — second-order cone (||x[1:]|| <= x[0])
"""

__version__ = "0.2.0"

from grakone.core.solve import solve, solve_batch
from grakone.settings import Settings
from grakone.solution import Solution
from grakone import status
from grakone.status import CenteringFailure, SolverError
# The differentiable layer needs cvxpy. It has the interface of cvxpylayers'
# CvxpyLayer and can be imported under that name too.
try:
    from grakone.integrations.cvxpylayers_backend import GrakoneLayer
    CvxpyLayer = GrakoneLayer
except ImportError:
    pass

# Batch problem wrapper
from grakone.integrations.batch_prob import batch_prob

# Auto-register as CVXPY solver if cvxpy is installed
try:
    from grakone.integrations.cvxpy_solver import register as _register_cvxpy
    _register_cvxpy()
except Exception:
    pass
