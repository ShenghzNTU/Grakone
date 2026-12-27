"""The functions ``solve`` (one problem) and ``solve_batch``.

``solve_batch`` takes ``method``. ``hsd``, the default, runs the interior-point
method on the homogeneous self-dual embedding and reports infeasible or
unbounded problems. ``ori`` runs it on the original problem, which must be
feasible and bounded.
"""

import torch

from grakone.core.hsd_centering import solve_hsd_backward
from grakone.core.ipm_augmented import solve_batch_augmented
from grakone.core.ori import (
    solve_batch_ori,
    solve_ori_backward,
)
from grakone.settings import Settings
from grakone.solution import Solution
from grakone.status import STATUS_NAMES


def _dense_p_for_ori(P):
    from grakone.core.sparse_quadratic import SparseSharedP
    return P.to_dense() if isinstance(P, SparseSharedP) else P


def _hsd_backward_fn(dl_dx, bw_info):
    """dL/dq and dL/db for the ``hsd`` method."""
    return solve_hsd_backward(dl_dx, bw_info, return_full=False)


def _hsd_backward_full_fn(dl_dx, bw_info):
    """The same, with low-rank factors of the gradient in A."""
    # GPUParamMap treats P as constant, so a (B, n, n) gradient in P would
    # reach no parameter.
    return solve_hsd_backward(
        dl_dx, bw_info, return_full=True, return_dP=False)


def _ori_backward_fn(dl_dx, bw_info):
    """dL/dq and dL/db for the ``ori`` method."""
    return solve_ori_backward(dl_dx, bw_info, return_full=False)


def _ori_backward_full_fn(dl_dx, bw_info):
    return solve_ori_backward(
        dl_dx, bw_info, return_full=True, return_dP=False)


def solve(P, q, A, b, cone_specs, settings=None, *, p_is_zero=None):
    """Solve one conic problem with the ``hsd`` method.

    ``A`` is a dense tensor or a SparseSharedA, ``P`` a dense tensor or a
    SparseSharedP. ``p_is_zero=True`` states that there is no quadratic
    term; ``P`` may then be an empty tensor.
    """
    if q.dim() != 1 or b.dim() != 1:
        raise ValueError(
            f"grakone.solve expects 1-D q and b (got q.dim()={q.dim()}, "
            f"b.dim()={b.dim()}); use grakone.solve_batch for batched input")
    x_b, z_b, obj_b, iters, statuses = solve_batch(
        P, q.unsqueeze(0), A, b.unsqueeze(0), cone_specs, settings,
        return_backward_info=False, p_is_zero=p_is_zero)
    x, z = x_b[0], z_b[0]
    s = b - A @ x
    return Solution(x=x, s=s, z=z, obj_val=float(obj_b[0]),
                    status=STATUS_NAMES[int(statuses[0])],
                    iterations=int(iters))


def _validate_method(method):
    supported = ('hsd', 'ori')
    if method not in supported:
        raise ValueError(f"Unsupported method '{method}'. Choose one of {supported}.")


def solve_batch(
    P,
    q_batch: torch.Tensor,
    A: torch.Tensor,
    b_batch: torch.Tensor,
    cone_specs,
    settings=None,
    method: str = 'hsd',
    return_backward_info: bool = True,
    *,
    prepare_backward: bool = True,
    p_is_zero: bool = None,
    native_program_cache=None,
):
    """Solve a batch with ``hsd`` (the default) or ``ori``.

    Returns x, z, the objectives, the number of iterations and the statuses,
    and with ``return_backward_info`` also what the backward pass needs.
    ``prepare_backward=False`` skips the centering and the factorization for
    the backward pass, for calls that need no gradient.
    """
    if settings is None:
        settings = Settings()
    _validate_method(method)

    if method == 'ori':
        if bool(p_is_zero) and P.numel() == 0:
            n = q_batch.shape[-1]
            P = torch.zeros((n, n), dtype=q_batch.dtype,
                            device=q_batch.device)
        P = _dense_p_for_ori(P)
        result = solve_batch_ori(
            P, q_batch, A, b_batch, cone_specs, settings,
            return_backward_info=return_backward_info,
            prepare_backward=prepare_backward,
            p_is_zero=p_is_zero,
        )
        if return_backward_info:
            x, y, obj, iters, statuses, bw = result
            if prepare_backward:
                bw['backward_fn'] = _ori_backward_fn
                bw['backward_full_fn'] = _ori_backward_full_fn
            return x, y, obj, iters, statuses, bw
        return result

    result = solve_batch_augmented(
        P, q_batch, A, b_batch, cone_specs, settings,
        return_backward_info=return_backward_info,
        prepare_backward=prepare_backward,
        p_is_zero=p_is_zero,
        native_program_cache=native_program_cache,
    )
    if return_backward_info:
        x, y, obj, iters, statuses, bw = result
        bw['method'] = 'hsd'
        # Module-level functions: a closure over bw would form a reference
        # cycle and hold the factorization on the GPU until Python's garbage
        # collector runs.
        if prepare_backward:
            bw['hsd_backward']['stats']['method'] = 'hsd'
            bw['backward_fn'] = _hsd_backward_fn
            bw['backward_full_fn'] = _hsd_backward_full_fn
        return x, y, obj, iters, statuses, bw
    x, y, obj, iters, statuses = result
    return x, y, obj, iters, statuses
