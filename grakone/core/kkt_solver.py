"""Construction of the KKT solver from the problem data.

The KKT system is factorized by cuDSS on a CUDA device, by the one solver
class ``CuDSSKKT``.
"""
import numpy as np
from scipy.sparse import csc_matrix

from grakone.core.cudss_kkt import CuDSSKKT
from grakone.core.sparse_batched import SparseBatchedA, SparseSharedA
from grakone.core.sparse_quadratic import SparseSharedP


def problem_patterns(P, A, p_is_zero, n):
    """Sparsity patterns of P and A that every problem of a batch shares.

    A batched dense matrix contributes the union of its nonzeros; a sparse
    one its stored coordinates, read on the CPU; a structurally zero P an
    empty pattern, without looking at the tensor.
    """
    def stored(matrix, shape):
        return csc_matrix(
            (np.ones(matrix.rows.numel(), dtype=np.float64),
             (matrix.rows.detach().cpu().numpy(),
              matrix.cols.detach().cpu().numpy())),
            shape=shape)

    if p_is_zero:
        P_pattern = csc_matrix((n, n))
    elif isinstance(P, SparseSharedP):
        P_pattern = stored(P, (n, n))
    else:
        P_pattern = P if P.dim() == 2 else \
            (P != 0).any(dim=0).to(P.dtype)
    if isinstance(A, (SparseSharedA, SparseBatchedA)):
        A_pattern = stored(A, (A.m, A.n))
    elif A.dim() == 2:
        A_pattern = A
    elif A.dim() == 3:
        A_pattern = (A != 0).any(dim=0).to(A.dtype)
    else:
        raise ValueError(f"unsupported A storage with dim={A.dim()}")
    return P_pattern, A_pattern


def make_kkt_solver(P, A, cone_specs, batch_size, p_is_zero=False):
    """Create the cuDSS KKT solver for the pattern of a batch of problems.

    Args:
        P: cost matrix, shared (n, n), batched (B, n, n) or a SparseSharedP;
            not read when p_is_zero
        A: constraint matrix, shared (m, n), batched (B, m, n), or a
            SparseSharedA or SparseBatchedA
        cone_specs: list of (type, dim)
        batch_size: B
        p_is_zero: whether P is structurally zero

    Returns:
        CuDSSKKT, on the device and with the dtype of P
    """
    P_pattern, A_pattern = problem_patterns(P, A, p_is_zero, A.shape[-1])
    return CuDSSKKT(
        P_pattern, A_pattern, cone_specs, batch_size,
        p_is_zero=bool(p_is_zero), device=P.device, dtype=P.dtype)
