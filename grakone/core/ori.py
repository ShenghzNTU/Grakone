"""The ``ori`` method: a primal-dual interior-point method on the original
problem, with the variables (x, s, z).

The main loop solves to the requested tolerance and returns that solution. For
the backward pass it also keeps the iterate whose barrier parameter is closest
to ``Settings.backward_mu``, centers it at ``backward_mu`` and factorizes

    K = [[P + eps I, A.T], [A, -(H + eps I)]],

where H is the Nesterov-Todd (NT) scaling at that point. The adjoint system is
solved with those factors.

The problem must be feasible and bounded.
"""

from __future__ import annotations

import warnings

import torch

from grakone.core.batch_solver import (
    _batch_soc_jordan_product,
    _batch_soc_scaling_rescaled,
)
from grakone.core.cones import ConeInfo
from grakone.core.kkt_solver import make_kkt_solver
from grakone.settings import Settings
from grakone.status import CenteringFailure


def _check_convergence(x, s, z, px, rx, rz, q, b, settings):
    """Which problems of the batch have converged: a (B,) bool tensor.

    The iterate, the residuals ``rx`` and ``rz`` and the data ``q`` and ``b``
    are those of the equilibrated problem; ``px`` is P x. Residuals are
    measured in the infinity norm, relative to the terms they are made of.
    """
    quadratic = (x * px).sum(1)
    obj_p = 0.5 * quadratic + (q * x).sum(1)
    obj_d = -0.5 * quadratic - (b * z).sum(1)
    gap = (obj_p - obj_d).abs()
    gap_rel = gap / torch.maximum(
        torch.ones_like(gap), torch.minimum(obj_p.abs(), obj_d.abs()))

    norm_x = x.abs().max(dim=1).values
    norm_s = s.abs().max(dim=1).values
    norm_z = z.abs().max(dim=1).values
    norm_b = b.abs().max(dim=1).values
    norm_q = q.abs().max(dim=1).values
    scale_p = torch.maximum(torch.ones_like(norm_b), norm_b + norm_x + norm_s)
    scale_d = torch.maximum(torch.ones_like(norm_q), norm_q + norm_x + norm_z)
    res_p = rz.abs().max(dim=1).values / scale_p
    res_d = rx.abs().max(dim=1).values / scale_d

    gap_ok = (gap < settings.tol_gap_abs) | (gap_rel < settings.tol_gap_rel)
    feas_ok = (res_p < settings.tol_feas) & (res_d < settings.tol_feas)
    return gap_ok & feas_ok


def _prepare_centering_hs(ci, B, m, epsilon, hs_nn, scalings,
                          device, dtype):
    """H + epsilon*I as the KKT solver takes it: the full diagonal and the
    regularized SOC blocks."""
    diag = torch.full((B, m), epsilon, dtype=dtype, device=device)
    if ci.nl > 0:
        diag[:, ci.nonneg_slice] = hs_nn + epsilon
    blocks = (scalings.regularized_blocks(B, epsilon)
              if ci.soc_slices else None)
    return diag, blocks


def _mul_h(v, ci, hs_nn, hs_blocks):
    """Apply the unregularized block-diagonal NT matrix H."""
    out = torch.zeros_like(v)
    if ci.nl > 0:
        out[:, ci.nonneg_slice] = hs_nn * v[:, ci.nonneg_slice]
    if ci.soc_slices:
        ci.soc_groups.mul_blocks(out, v, hs_blocks)
    return out


def _rhs_count(rhs):
    return int(rhs.shape[2]) if rhs.dim() == 3 else 1


def _record_factor(stats, phase):
    stats['numeric_factorizations'] += 1
    key = f'{phase}_factorizations'
    stats[key] = stats.get(key, 0) + 1


def _record_solve(stats, rhs, reuse, phase):
    count = _rhs_count(rhs)
    key = 'solve_reuse_rhs' if reuse else 'solve_rhs'
    stats[key] += count
    phase_key = f'{phase}_{key}'
    stats[phase_key] = stats.get(phase_key, 0) + count


_PROFILE_PHASES = {
    'mehrotra': 'main_ipm',
    'centering': 'preparation_centering',
    'final': 'final_refactor',
}


def _factor(kkt, hs_diag, hs_blocks, stats, phase):
    kkt.set_profile_phase(_PROFILE_PHASES.get(phase, phase))
    kkt.factor(hs_diag, hs_blocks)
    _record_factor(stats, phase)


def _solve(kkt, rhs, stats, phase, reuse=False):
    kkt.set_profile_phase(_PROFILE_PHASES.get(phase, phase))
    _record_solve(stats, rhs, reuse, phase)
    return kkt.solve_reuse(rhs) if reuse else kkt.solve(rhs)


def _solve_refined(kkt, rhs, prob, ci, hs_nn, hs_blocks, settings,
                   stats, phase, reuse=False, refinement_steps=None,
                   refinement_tolerance=None):
    """Solve with the factors of K, then correct the solution up to
    ``refinement_steps`` times against the KKT system without eps. A correction
    is kept only if it lowers the residual."""
    solution = _solve(kkt, rhs, stats, phase, reuse=reuse)
    squeeze = solution.dim() == 2
    solution3 = solution.unsqueeze(2) if squeeze else solution
    rhs3 = rhs.unsqueeze(2) if squeeze else rhs
    batch_size = solution3.shape[0]
    n = prob.n
    rhs_norm = torch.linalg.vector_norm(
        rhs3.reshape(batch_size, -1), dim=1).clamp(min=1e-30)
    max_steps = (int(settings.iterative_refinement_steps)
                 if refinement_steps is None else int(refinement_steps))
    tolerance = (float(settings.iterative_refinement_tol)
                 if refinement_tolerance is None
                 else float(refinement_tolerance))
    if max_steps < 0:
        raise ValueError('explicit KKT refinement steps must be nonnegative')
    for _ in range(max_steps):
        got = torch.empty_like(solution3)
        for column in range(solution3.shape[2]):
            vx = solution3[:, :n, column]
            vz = solution3[:, n:, column]
            got[:, :n, column] = prob.Px(vx) + prob.ATz(vz)
            got[:, n:, column] = (
                prob.Ax(vx) - _mul_h(vz, ci, hs_nn, hs_blocks))
        residual = rhs3 - got
        rel = torch.linalg.vector_norm(
            residual.reshape(batch_size, -1), dim=1) / rhs_norm
        active = torch.isfinite(rel) & (
            rel > tolerance)
        if not bool(active.any()):
            break
        correction = _solve(
            kkt, residual.squeeze(2) if squeeze else residual,
            stats, phase, reuse=True)
        correction3 = correction.unsqueeze(2) if squeeze else correction
        candidate = solution3 + correction3
        got_new = torch.empty_like(candidate)
        for column in range(candidate.shape[2]):
            vx = candidate[:, :n, column]
            vz = candidate[:, n:, column]
            got_new[:, :n, column] = prob.Px(vx) + prob.ATz(vz)
            got_new[:, n:, column] = (
                prob.Ax(vx) - _mul_h(vz, ci, hs_nn, hs_blocks))
        rel_new = torch.linalg.vector_norm(
            (rhs3 - got_new).reshape(batch_size, -1), dim=1) / rhs_norm
        improved = active & torch.isfinite(rel_new) & (rel_new < rel)
        solution3 = torch.where(
            improved.view(batch_size, 1, 1), candidate, solution3)
        if not bool(improved.any()):
            break
    return solution3.squeeze(2) if squeeze else solution3


def _scaling_data(s, z, ci):
    """NT scaling at (s, z) of the nonnegative cone and of the SOCs."""
    batch_size, _ = s.shape
    device, dtype = s.device, s.dtype
    if ci.nl > 0:
        sl = ci.nonneg_slice
        hs_nn = s[:, sl] / z[:, sl].clamp(min=1e-30)
    else:
        hs_nn = None

    soc_scaling = (
        ci.soc_groups.scaling(s, z, scaling_fn=_batch_soc_scaling_rescaled)
        if ci.soc_slices else [])
    return hs_nn, soc_scaling


def _nt_data_original(s, z, target, ci):
    """NT scaling at (s, z), and the offset of the linearized complementarity
    condition ds = -offset - H dz for s o z = target e."""
    batch_size, _m = s.shape
    offset = torch.zeros_like(s)
    hs_nn = None
    if ci.nz > 0:
        offset[:, :ci.nz] = s[:, :ci.nz]
    if ci.nl > 0:
        sl = ci.nonneg_slice
        z_nn = z[:, sl].clamp(min=1e-30)
        hs_nn = s[:, sl] / z_nn
        offset[:, sl] = s[:, sl] - target.unsqueeze(1) / z_nn

    scalings, hs_blocks = [], []
    if ci.soc_slices:
        scalings = ci.soc_groups.scaling(
            s, z, scaling_fn=_batch_soc_scaling_rescaled)
        hs_blocks = scalings.unregularized_blocks(batch_size)
        ci.soc_groups.central_offset(offset, z, scalings, target)
    return hs_nn, hs_blocks, scalings, offset


def _recover_ds(offset, dz, ci, hs_nn, soc_scaling):
    ds = -offset.clone()
    if ci.nl > 0:
        sl = ci.nonneg_slice
        ds[:, sl] -= hs_nn * dz[:, sl]
    if ci.soc_slices:
        ci.soc_groups.axpy_h_(ds, dz, soc_scaling, -1.0)
    return ds


def _step_length(s, z, ds, dz, ci, fraction):
    batch_size = s.shape[0]
    inf = torch.tensor(1e30, dtype=s.dtype, device=s.device)
    bound = torch.full_like(s[:, 0], 1e30)
    if ci.nl > 0:
        sl = ci.nonneg_slice
        s_bound = torch.where(ds[:, sl] < 0, -s[:, sl] / ds[:, sl], inf).amin(1)
        z_bound = torch.where(dz[:, sl] < 0, -z[:, sl] / dz[:, sl], inf).amin(1)
        bound = torch.minimum(bound, torch.minimum(s_bound, z_bound))
    if ci.soc_slices:
        bound = torch.minimum(
            bound, ci.soc_groups.step_length(s, z, ds, dz))
    one = torch.ones(batch_size, dtype=s.dtype, device=s.device)
    return torch.where(bound < 1.0, fraction * bound, one)


def _central_residuals(prob, x, s, z, target, ci):
    px = prob.Px(x)
    dual = px + prob.ATz(z) + prob.q
    primal = prob.Ax(x) + s - prob.b
    comp = torch.zeros_like(s)
    if ci.nz > 0:
        comp[:, :ci.nz] = s[:, :ci.nz]
    if ci.nl > 0:
        sl = ci.nonneg_slice
        comp[:, sl] = s[:, sl] * z[:, sl] - target.unsqueeze(1)
    if ci.soc_slices:
        ci.soc_groups.complementarity(
            comp, s, z, target, scaling_fn=_batch_soc_scaling_rescaled)

    dual_scale = (1.0 + px.abs().amax(1) + prob.ATz(z).abs().amax(1)
                  + prob.q.abs().amax(1))
    primal_scale = (1.0 + prob.Ax(x).abs().amax(1) + s.abs().amax(1)
                    + prob.b.abs().amax(1))
    dual_rel = dual.abs().amax(1) / dual_scale
    primal_rel = primal.abs().amax(1) / primal_scale
    cone_rel = comp.abs().amax(1) / target.clamp(min=1e-30)
    merit = torch.maximum(torch.maximum(dual_rel, primal_rel), cone_rel)
    return merit, (dual, primal, comp, dual_rel, primal_rel, cone_rel)


def _range_summary(value):
    """Minimum, median and maximum of the finite entries, as floats."""
    flat = value.detach().reshape(-1)
    finite = flat[torch.isfinite(flat)]
    if finite.numel() == 0:
        return {'min': float('nan'), 'median': float('nan'),
                'max': float('nan')}
    return {
        'min': float(finite.amin()),
        'median': float(finite.median()),
        'max': float(finite.amax()),
    }


def _soc_arrow(value):
    """Matrix of the Jordan product with ``value`` for one SOC, batched."""
    batch_size, dim = value.shape
    result = torch.zeros(
        batch_size, dim, dim, dtype=value.dtype, device=value.device)
    result[:, 0, 0] = value[:, 0]
    if dim > 1:
        result[:, 0, 1:] = value[:, 1:]
        result[:, 1:, 0] = value[:, 1:]
        identity = torch.eye(
            dim - 1, dtype=value.dtype, device=value.device)
        result[:, 1:, 1:] = value[:, 0].view(-1, 1, 1) * identity
    return result


def _original_state_diagnostics(prob, x, s, z, target, ci):
    """Residuals and centrality of an iterate, for ``profile_diagnostics``.

    For each SOC also the distance of the NT matrix H from L_z^-1 L_s, the
    exact Jacobian of the complementarity condition, and how far the latter is
    from symmetric.
    """
    merit, residuals = _central_residuals(prob, x, s, z, target, ci)
    _dual, _primal, _comp, dual_rel, primal_rel, cone_rel = residuals
    mu_internal = ((s[:, ci.nz:] * z[:, ci.nz:]).sum(1) / ci.degree)
    mu_original = mu_internal / prob.c

    raw_comp = torch.zeros_like(s)
    if ci.nl > 0:
        sl = ci.nonneg_slice
        raw_comp[:, sl] = s[:, sl] * z[:, sl] - target.unsqueeze(1)
    mismatch_by_soc = []
    _hs_nn, hs_blocks, _scalings, _offset = _nt_data_original(
        s, z, target, ci)
    for soc_index, (sl, hs_nt) in enumerate(zip(ci.soc_slices, hs_blocks)):
        product = _batch_soc_jordan_product(s[:, sl], z[:, sl])
        product[:, 0] -= target
        raw_comp[:, sl] = product
        lz = _soc_arrow(z[:, sl])
        ls = _soc_arrow(s[:, sl])
        try:
            hs_raw = torch.linalg.solve(lz, ls)
            denom = torch.linalg.matrix_norm(
                hs_nt, ord='fro', dim=(-2, -1)).clamp(min=1e-30)
            mismatch = torch.linalg.matrix_norm(
                hs_nt - hs_raw, ord='fro', dim=(-2, -1)) / denom
            raw_norm = torch.linalg.matrix_norm(
                hs_raw, ord='fro', dim=(-2, -1)).clamp(min=1e-30)
            raw_skew = torch.linalg.matrix_norm(
                hs_raw - hs_raw.transpose(1, 2), ord='fro', dim=(-2, -1)) \
                / raw_norm
        except RuntimeError:
            mismatch = torch.full_like(target, float('inf'))
            raw_skew = torch.full_like(target, float('inf'))
        mismatch_by_soc.append({
            'soc_index': soc_index,
            'dimension': sl.stop - sl.start,
            'relative_nt_raw': _range_summary(mismatch),
            'relative_raw_skew': _range_summary(raw_skew),
        })

    raw_barrier = raw_comp[:, ci.nz:]
    target_safe = target.clamp(min=1e-30)
    raw_l2 = torch.linalg.vector_norm(raw_barrier, dim=1) / target_safe
    raw_inf = raw_barrier.abs().amax(1) / target_safe
    mismatch_max = max(
        (entry['relative_nt_raw']['max'] for entry in mismatch_by_soc),
        default=0.0)
    return {
        'mu_original': _range_summary(mu_original),
        'target_mu_original': _range_summary(target / prob.c),
        'primal_residual': _range_summary(primal_rel),
        'dual_residual': _range_summary(dual_rel),
        'nt_centrality_inf': _range_summary(cone_rel),
        'raw_centrality_l2_over_mu': _range_summary(raw_l2),
        'raw_centrality_inf_over_mu': _range_summary(raw_inf),
        'merit': _range_summary(merit),
        'nt_raw_mismatch_max': mismatch_max,
        'soc_mismatch': mismatch_by_soc,
    }


def _pure_center(kkt, prob, ci, seed, settings, epsilon, stats, *, target,
                 centering_tolerance, centering_max_iter,
                 centering_step_fraction, frozen_k_steps,
                 kkt_refinement_steps, reuse_factor_solves):
    """Newton steps to the central point with barrier parameter ``target``.
    K is left factorized at that point."""
    x, s, z = (value.detach().clone() for value in seed)
    batch_size, m = s.shape
    n = x.shape[1]
    target = target.detach().clone()
    tol = float(centering_tolerance)
    max_iter = int(centering_max_iter)
    fraction = float(centering_step_fraction)
    frozen_k_steps = int(frozen_k_steps)
    explicit_kkt_ir = int(kkt_refinement_steps)
    if not bool((target > 0).all()):
        raise ValueError('Settings.backward_mu must be strictly positive')
    if max_iter < 0:
        raise ValueError('ori centering iteration limit must be nonnegative')
    if frozen_k_steps <= 0:
        raise ValueError('ori centering frozen-K steps must be positive')
    if explicit_kkt_ir < 0:
        raise ValueError('ori centering KKT refinement must be nonnegative')

    steps_per_sample = torch.full(
        (batch_size,), -1, dtype=torch.int64, device=x.device)
    profile = bool(settings.profile_diagnostics)
    centering_trace = []
    iterations = 0
    frozen_hs_nn = None
    frozen_hs_blocks = None
    frozen_scalings = None
    for iterations in range(max_iter + 1):
        merit, residuals = _central_residuals(prob, x, s, z, target, ci)
        if profile:
            centering_trace.append({
                'iteration': iterations,
                'stage': 'before',
                **_original_state_diagnostics(prob, x, s, z, target, ci),
            })
        active = torch.isfinite(merit) & (merit > tol)
        newly_done = (~active) & (steps_per_sample < 0)
        steps_per_sample = torch.where(
            newly_done, torch.full_like(steps_per_sample, iterations),
            steps_per_sample)
        if not bool(active.any()):
            break
        if iterations == max_iter:
            raise CenteringFailure(
                'original-space finite-mu centering did not converge: '
                f'max residual {float(merit.max()):.3e} after {max_iter} '
                'steps', active, iterations, merit)

        dual, primal, _comp, *_ = residuals
        hs_nn_current, hs_blocks_current, scalings_current, offset = \
            _nt_data_original(
            s, z, target, ci)
        refresh_k = (iterations % frozen_k_steps == 0)
        if refresh_k:
            frozen_hs_nn = hs_nn_current
            frozen_hs_blocks = (
                hs_blocks_current.workspace_copy('ori_frozen_h')
                if frozen_k_steps > 1 and ci.soc_slices
                else hs_blocks_current)
            frozen_scalings = scalings_current
            hs_diag, hs_blocks_reg = _prepare_centering_hs(
                ci, batch_size, m, epsilon, frozen_hs_nn,
                frozen_scalings, x.device, x.dtype)
            _factor(kkt, hs_diag, hs_blocks_reg, stats, 'centering')
        hs_nn = frozen_hs_nn
        hs_blocks = frozen_hs_blocks
        scalings = frozen_scalings

        mask = active.to(x.dtype).unsqueeze(1)
        rhs = torch.zeros(
            batch_size, n + m, dtype=x.dtype, device=x.device)
        rhs[:, :n] = -dual * mask
        rhs[:, n:] = (offset - primal) * mask
        solution = _solve_refined(
            kkt, rhs, prob, ci, hs_nn, hs_blocks, settings,
            stats, 'centering',
            reuse=(bool(reuse_factor_solves) or not refresh_k),
            refinement_steps=explicit_kkt_ir)
        dx, dz = solution[:, :n], solution[:, n:]
        ds = _recover_ds(offset * mask, dz, ci, hs_nn, scalings)
        dx = dx * mask
        dz = dz * mask
        ds = ds * mask

        alpha_full = _step_length(s, z, ds, dz, ci, fraction)
        alpha_full = torch.where(active, alpha_full, torch.zeros_like(alpha_full))
        accepted = ~active
        alpha = alpha_full
        full_trial_merit = None
        for line_search_iteration in range(30):
            ax = alpha.unsqueeze(1)
            trial_x = x + ax * dx
            trial_s = s + ax * ds
            trial_z = z + ax * dz
            trial_merit, _ = _central_residuals(
                prob, trial_x, trial_s, trial_z, target, ci)
            if line_search_iteration == 0:
                full_trial_merit = trial_merit
            sufficient = ((trial_merit <= tol)
                          | (trial_merit < merit * (1.0 - 1e-4 * alpha)))
            newly = active & ~accepted & torch.isfinite(trial_merit) & sufficient
            accepted = accepted | newly
            if bool(accepted.all()):
                break
            alpha = torch.where(accepted, alpha, alpha * 0.5)
        # Away from the central path the NT direction is not the exact Newton
        # direction, and ``merit`` is a maximum over components: close to
        # rounding error every step length can raise one of them. If the full
        # step at most doubles ``merit``, take it; the next iteration checks
        # the result.
        watchdog = (active & ~accepted & torch.isfinite(full_trial_merit)
                    & (full_trial_merit <= 2.0 * merit))
        alpha = torch.where(watchdog, alpha_full, alpha)
        accepted = accepted | watchdog
        if not bool(accepted.all()):
            failed = (~accepted).nonzero(as_tuple=False).flatten().tolist()
            raise CenteringFailure(
                'original-space finite-mu centering line search failed for '
                f'batch rows {failed} at residual '
                f'{float(merit[~accepted].max()):.3e}',
                ~accepted, iterations, merit)

        ax = alpha.unsqueeze(1)
        x = x + ax * dx
        s = s + ax * ds
        z = z + ax * dz
        if profile:
            positive_full = active & (alpha_full > 0)
            ratio = torch.where(
                positive_full,
                alpha / alpha_full.clamp(min=1e-300),
                torch.ones_like(alpha))
            estimated_backtracks = torch.where(
                positive_full,
                torch.round((-torch.log2(ratio.clamp(min=1e-300))).clamp(min=0)),
                torch.zeros_like(alpha))
            centering_trace.append({
                'iteration': iterations,
                'stage': 'after',
                'refreshed_k': bool(refresh_k),
                'alpha': _range_summary(alpha[active]),
                'estimated_backtracks': _range_summary(
                    estimated_backtracks[active]),
                'line_search_rounds': line_search_iteration + 1,
                'watchdog_rows': int(watchdog.sum()),
                **_original_state_diagnostics(prob, x, s, z, target, ci),
            })

    merit, residuals = _central_residuals(prob, x, s, z, target, ci)
    hs_nn, hs_blocks, scalings, _offset = _nt_data_original(
        s, z, target, ci)
    hs_diag, hs_blocks_reg = _prepare_centering_hs(
        ci, batch_size, m, epsilon, hs_nn, scalings,
        x.device, x.dtype)
    # The adjoint needs K at the final point; the last factorization was made
    # before the last step.
    _factor(kkt, hs_diag, hs_blocks_reg, stats, 'final')

    dual, primal, _comp, dual_rel, primal_rel, cone_rel = residuals
    stats.update({
        'centering_iterations': iterations,
        'centering_attempted_iterations': iterations,
        'centering_restarts': 0,
        'centering_steps_per_sample': steps_per_sample.detach(),
        'centering_residual': merit.detach(),
        'final_primal_residual': primal_rel.detach(),
        'final_dual_residual': dual_rel.detach(),
        'final_complementarity_residual': cone_rel.detach(),
        'mu_diff': (target / prob.c).detach(),
        'actual_mu_diff': (target / prob.c).detach(),
        'preparation_policy': 'ori',
        'centering_tolerance': tol,
        'centering_frozen_k_steps': frozen_k_steps,
        'centering_kkt_refinement_steps': explicit_kkt_ir,
        'centering_reuse_factor_solves': bool(reuse_factor_solves),
        'accepted_inexact': False,
        'centering_trace': centering_trace,
    })
    return {
        'kkt_bw': kkt,
        'x': x.detach(),
        's': s.detach(),
        'z': z.detach(),
        'target': target.detach(),
        'hs_nn': hs_nn.detach() if hs_nn is not None else None,
        'hs_blocks': hs_blocks.detached() if ci.soc_slices else [],
        'epsilon': epsilon,
        'stats': stats,
    }


def solve_batch_ori(
    P, q_batch, A, b_batch, cone_specs, settings=None,
    return_backward_info=False, *, prepare_backward=True, p_is_zero=None,
):
    """Solve a batch with the ``ori`` method; see the module docstring."""
    if settings is None:
        settings = Settings()
    for kind, _dim in cone_specs:
        if kind not in ('z', 'l', 'q'):
            raise ValueError(f'ori does not support cone {kind!r}')
    if P.device.type != 'cuda':
        raise ValueError('ori requires the problem data on a CUDA device')
    method_name = 'ori'

    device, input_dtype = P.device, P.dtype
    promoted = input_dtype == torch.float32
    if promoted:
        P = P.double()
        q_batch = q_batch.double()
        A = A.double()
        b_batch = b_batch.double()
    dtype = P.dtype
    batch_size = q_batch.shape[0]
    n = P.shape[-1]
    m = A.shape[-2]
    nm = n + m
    ci = ConeInfo.from_specs(cone_specs)
    if ci.m != m:
        raise ValueError(f'cone dimension {ci.m} does not match A rows {m}')
    if ci.degree <= 0:
        raise ValueError('ori requires at least one barrier cone')
    groups = None
    if ci.soc_slices:
        from grakone.core.soc_grouped import SOCGroups
        groups = SOCGroups(ci.soc_slices, device)
        # The cone arithmetic above finds the grouping in ci.
        ci.soc_groups = groups

    p_original, q_original = P, q_batch
    from grakone.core.equilibration import ruiz_equilibrate

    prob = ruiz_equilibrate(
        P, q_batch, A, b_batch, ci,
        max_iter=settings.equilibration_iter, p_is_zero=p_is_zero)
    kkt = make_kkt_solver(
        prob.P, prob.A, cone_specs, batch_size, p_is_zero=prob.p_is_zero)
    if groups is not None:
        kkt.stats['native_cone_workspace'] = bool(groups.native is not None)
    if settings.ori_guarded_refinement:
        kkt.set_guarded_refinement(
            settings.iterative_refinement_steps,
            settings.iterative_refinement_tol,
            use_native=settings.native_guarded_residual)
    kkt.set_profiling(settings.profile_diagnostics)
    kkt.set_profile_phase('initialization')
    epsilon = float(settings.static_reg)
    kkt.set_PA(prob, epsilon)
    stats = {
        'method': method_name,
        'numeric_factorizations': 0,
        'solve_rhs': 0,
        'solve_reuse_rhs': 0,
        'initialization_factorizations': 0,
        'mehrotra_factorizations': 0,
        'centering_factorizations': 0,
        'final_factorizations': 0,
        'kkt_stats': kkt.stats,
    }

    # The starting point: one numeric factorization with H = I and one
    # solve with one or two right-hand sides, depending on whether P is
    # structurally zero, then a shift of every cone into its interior.
    x, s, z, _tau, _kap = kkt.initialize_hsd(prob)
    _record_factor(stats, 'initialization')
    init_rhs = 2 if prob.p_is_zero else 1
    stats['solve_rhs'] += init_rhs
    stats['initialization_solve_rhs'] = init_rhs

    converged = torch.zeros(batch_size, dtype=torch.bool, device=device)
    target_mu = torch.full(
        (batch_size,), float(settings.backward_mu),
        dtype=dtype, device=device)
    checkpoint_score = torch.full_like(target_mu, float('inf'))
    checkpoint = None
    step_fraction = float(settings.max_step_fraction)
    iteration = -1
    checkpoint_centrality = torch.full_like(target_mu, float('inf'))
    checkpoint_mu_original = torch.full_like(target_mu, float('nan'))
    main_steps_per_sample = torch.full(
        (batch_size,), -1, dtype=torch.int64, device=device)
    main_explicit_ir = int(settings.ori_main_refinement_steps)
    if main_explicit_ir < 0:
        raise ValueError(
            'ori_main_refinement_steps must be nonnegative')
    stats['main_kkt_refinement_steps'] = main_explicit_ir

    for iteration in range(settings.max_iter):
        px = prob.Px(x)
        rx = -(px + prob.ATz(z) + prob.q)
        rz = prob.Ax(x) + s - prob.b
        sz = (s[:, ci.nz:] * z[:, ci.nz:]).sum(1)
        mu = sz / ci.degree

        if return_backward_info and prepare_backward:
            mu_original = mu / prob.c
            score = torch.abs(torch.log(
                (mu_original / target_mu).clamp(min=1e-30)))
            improve = (~converged & torch.isfinite(score)
                       & (score < checkpoint_score))
            if bool(improve.any()):
                if checkpoint is None:
                    checkpoint = tuple(v.detach().clone() for v in (x, s, z))
                else:
                    kept = []
                    for new, old in zip((x, s, z), checkpoint):
                        kept.append(torch.where(
                            improve.unsqueeze(1), new, old).detach())
                    checkpoint = tuple(kept)
                checkpoint_score = torch.where(improve, score, checkpoint_score)
                checkpoint_mu_original = torch.where(
                    improve, mu_original, checkpoint_mu_original)

        newly_converged = _check_convergence(
            x, s, z, px, rx, rz, prob.q, prob.b, settings)
        first_convergence = (~converged) & newly_converged
        main_steps_per_sample = torch.where(
            first_convergence,
            torch.full_like(main_steps_per_sample, iteration),
            main_steps_per_sample)
        # A converged row stays as it is while the rest of the batch goes on.
        converged = converged | newly_converged
        if bool(converged.all()):
            break

        hs_nn, soc_scaling = _scaling_data(s, z, ci)
        soc_blocks = (
            soc_scaling.unregularized_blocks(batch_size)
            if ci.soc_slices else [])
        hs_diag, hs_blocks = _prepare_centering_hs(
            ci, batch_size, m, epsilon, hs_nn, soc_scaling,
            device, dtype)
        _factor(kkt, hs_diag, hs_blocks, stats, 'mehrotra')

        affine_offset = s.clone()
        rhs_affine = torch.zeros(
            batch_size, nm, dtype=dtype, device=device)
        rhs_affine[:, :n] = rx
        rhs_affine[:, n:] = affine_offset - rz
        affine = _solve_refined(
            kkt, rhs_affine, prob, ci, hs_nn,
            soc_blocks, settings,
            stats, 'mehrotra', reuse=False,
            refinement_steps=main_explicit_ir)
        dx_affine, dz_affine = affine[:, :n], affine[:, n:]
        ds_affine = _recover_ds(
            affine_offset, dz_affine, ci, hs_nn, soc_scaling)
        alpha_affine = _step_length(
            s, z, ds_affine, dz_affine, ci, 1.0).clamp(max=1.0)
        s_affine = s + alpha_affine.unsqueeze(1) * ds_affine
        z_affine = z + alpha_affine.unsqueeze(1) * dz_affine
        mu_affine = ((s_affine[:, ci.nz:] * z_affine[:, ci.nz:]).sum(1)
                     / ci.degree)
        sigma = (mu_affine / mu.clamp(min=1e-30)).clamp(0.0, 1.0).pow(3)

        combined_offset = torch.zeros_like(s)
        if ci.nz > 0:
            combined_offset[:, :ci.nz] = s[:, :ci.nz]
        if ci.nl > 0:
            sl = ci.nonneg_slice
            correction = ds_affine[:, sl] * dz_affine[:, sl]
            combined_offset[:, sl] = (
                s[:, sl]
                + (correction - sigma.unsqueeze(1) * mu.unsqueeze(1))
                / z[:, sl].clamp(min=1e-30))
        if groups is not None:
            groups.combined_offset(
                combined_offset, ds_affine, dz_affine, z, soc_scaling,
                torch.ones_like(mu), sigma * mu)

        rhs_combined = torch.zeros_like(rhs_affine)
        rhs_combined[:, :n] = rx
        rhs_combined[:, n:] = combined_offset - rz
        combined = _solve_refined(
            kkt, rhs_combined, prob, ci, hs_nn,
            soc_blocks, settings,
            stats, 'mehrotra', reuse=True,
            refinement_steps=main_explicit_ir)
        dx, dz = combined[:, :n], combined[:, n:]
        ds = _recover_ds(combined_offset, dz, ci, hs_nn, soc_scaling)
        alpha = _step_length(
            s, z, ds, dz, ci, step_fraction)

        previous_state = (x, s, z)
        x = x + alpha.unsqueeze(1) * dx
        s = s + alpha.unsqueeze(1) * ds
        z = z + alpha.unsqueeze(1) * dz
        if ci.nl > 0:
            sl = ci.nonneg_slice
            s[:, sl] = s[:, sl].clamp(min=1e-14)
            z[:, sl] = z[:, sl].clamp(min=1e-14)
        if groups is not None:
            groups.clamp(s, z)

        active = ~converged
        x, s, z = tuple(
            torch.where(active.unsqueeze(1), new, old)
            for new, old in zip((x, s, z), previous_state))

    from grakone.status import MAX_ITERATIONS, SOLVED

    statuses = torch.full(
        (batch_size,), MAX_ITERATIONS, dtype=torch.int8, device=device)
    statuses[converged] = SOLVED
    stats['main_steps_per_sample'] = main_steps_per_sample.detach()
    if not bool(converged.all()):
        warnings.warn(
            f'{method_name}: {int((~converged).sum())}/{batch_size} '
            f'problems did not converge in {settings.max_iter} iterations',
            stacklevel=2)

    terminal_x, terminal_s, terminal_z = x, s, z
    ori_prep = None
    if return_backward_info and prepare_backward:
        checkpoint_seed = checkpoint if checkpoint is not None else (x, s, z)
        # Reported in the stats only, so it is computed once here and not at
        # every iteration.
        checkpoint_actual_target = (
            (checkpoint_seed[1][:, ci.nz:]
             * checkpoint_seed[2][:, ci.nz:]).sum(1) / ci.degree)
        _checkpoint_merit, checkpoint_residuals = _central_residuals(
            prob, *checkpoint_seed, checkpoint_actual_target, ci)
        checkpoint_centrality = checkpoint_residuals[-1]
        stats['checkpoint_mu_original'] = checkpoint_mu_original.detach()
        stats['checkpoint_mu_log_distance'] = checkpoint_score.detach()
        stats['checkpoint_centrality'] = checkpoint_centrality.detach()
        fixed_target = prob.c * float(settings.backward_mu)
        if settings.profile_diagnostics:
            terminal_actual_target = (
                (terminal_s[:, ci.nz:] * terminal_z[:, ci.nz:]).sum(1)
                / ci.degree)
            stats['checkpoint_fixed_diagnostics'] = \
                _original_state_diagnostics(
                    prob, *checkpoint_seed, fixed_target, ci)
            stats['checkpoint_actual_diagnostics'] = \
                _original_state_diagnostics(
                    prob, *checkpoint_seed, checkpoint_actual_target, ci)
            stats['terminal_actual_diagnostics'] = \
                _original_state_diagnostics(
                    prob, terminal_x, terminal_s, terminal_z,
                    terminal_actual_target, ci)
        ori_prep = _pure_center(
            kkt, prob, ci, checkpoint_seed, settings, epsilon, stats,
            target=fixed_target,
            centering_tolerance=settings.backward_centering_tol,
            centering_max_iter=settings.backward_centering_max_iter,
            centering_step_fraction=(
                settings.backward_centering_step_fraction),
            frozen_k_steps=settings.backward_centering_frozen_k_steps,
            kkt_refinement_steps=(
                settings.backward_centering_kkt_refinement_steps),
            reuse_factor_solves=True)
        ori_prep['stats']['backward_mu'] = float(settings.backward_mu)
        ori_prep['stats']['backward_refinement_steps'] = int(
            settings.backward_centering_refinement_steps)

    x_sol = terminal_x * prob.d
    s_sol = terminal_s / prob.e
    z_sol = terminal_z * prob.e / prob.c.unsqueeze(1)
    if p_original.dim() == 3:
        px_original = torch.bmm(
            p_original, x_sol.unsqueeze(2)).squeeze(2)
    else:
        px_original = (p_original @ x_sol.T).T
    objective = (0.5 * (x_sol * px_original).sum(1)
                 + (q_original * x_sol).sum(1))
    output_dtype = torch.float32 if promoted else dtype
    x_sol = x_sol.to(output_dtype)
    z_sol = z_sol.to(output_dtype)
    objective = objective.to(output_dtype)

    if return_backward_info:
        info = {
            'prob': prob,
            'ci': ci,
            'settings': settings,
            'n': n,
            'has_soc': bool(ci.soc_slices),
            'method': method_name,
        }
        if ori_prep is not None:
            info['ori_backward'] = ori_prep
        return (x_sol, z_sol, objective, iteration + 1,
                statuses, info)
    return x_sol, z_sol, objective, iteration + 1, statuses


def _kkt_mul(lam_x, lam_z, prep, prob, ci):
    top = prob.Px(lam_x) + prob.ATz(lam_z)
    bottom = prob.Ax(lam_x) - _mul_h(
        lam_z, ci, prep['hs_nn'], prep['hs_blocks'])
    return top, bottom


def solve_ori_backward(
    dl_dx, bw_info, return_full=False, return_dP=True,
):
    """Gradients of the loss, given ``dl_dx``, its gradient in x.

    Solves the adjoint system with the factors ``_pure_center`` left and
    clears ``bw_info``, so this works once. Returns what
    ``solve_hsd_backward`` returns.
    """
    prep = bw_info['ori_backward']
    prob = bw_info['prob']
    ci = bw_info['ci']
    settings = bw_info['settings']
    stats = prep['stats']
    batch_size, n = prep['x'].shape
    m = prob.m
    g = (dl_dx * prob.d).to(dtype=torch.float64)
    rhs = torch.zeros(
        batch_size, n + m, dtype=torch.float64, device=dl_dx.device)
    rhs[:, :n] = g

    kkt = prep['kkt_bw']
    kkt.set_profile_phase('backward')
    kkt.set_solve_refinement(
        int(settings.backward_cudss_refinement_steps),
        float(settings.backward_cudss_refinement_tol))
    solution = _solve(kkt, rhs, stats, 'backward', reuse=True)
    lam_x, lam_z = solution[:, :n], solution[:, n:]

    rhs_norm = torch.linalg.vector_norm(rhs, dim=1).clamp(min=1e-30)
    final_rel = torch.full(
        (batch_size,), float('inf'), dtype=g.dtype, device=g.device)
    max_ir = int(settings.backward_centering_refinement_steps)
    ir_used = 0
    for step in range(max_ir + 1):
        top, bottom = _kkt_mul(lam_x, lam_z, prep, prob, ci)
        residual = rhs - torch.cat([top, bottom], dim=1)
        rel = torch.linalg.vector_norm(residual, dim=1) / rhs_norm
        final_rel = rel
        active = torch.isfinite(rel) & (
            rel > float(settings.iterative_refinement_tol))
        if not bool(active.any()) or step == max_ir:
            break
        correction = _solve(
            kkt, residual, stats, 'backward', reuse=True)
        candidate_x = lam_x + correction[:, :n]
        candidate_z = lam_z + correction[:, n:]
        top_new, bottom_new = _kkt_mul(
            candidate_x, candidate_z, prep, prob, ci)
        rel_new = torch.linalg.vector_norm(
            rhs - torch.cat([top_new, bottom_new], dim=1), dim=1) / rhs_norm
        improved = active & torch.isfinite(rel_new) & (rel_new < rel)
        lam_x = torch.where(improved.unsqueeze(1), candidate_x, lam_x)
        lam_z = torch.where(improved.unsqueeze(1), candidate_z, lam_z)
        ir_used += 1
        if not bool(improved.any()):
            break

    stats['backward_ir_steps'] = ir_used
    stats['backward_refinement_steps_configured'] = max_ir
    stats['backward_relative_residual'] = final_rel.detach()
    dq, db = prob.unscale_grad(lam_x, lam_z, dl_dx.dtype)
    x, z = prep['x'], prep['z']
    a_factors = {
        'left1': prob.e * z,
        'right1': prob.d * lam_x,
        'left2': prob.e * lam_z,
        'right2': prob.d * x,
    }
    result = {'dq': dq, 'db': db, 'a_factors': a_factors}
    if return_full and return_dP:
        symmetric = 0.5 * (
            lam_x.unsqueeze(2) * x.unsqueeze(1)
            + x.unsqueeze(2) * lam_x.unsqueeze(1))
        result['dP'] = (-prob.c.view(batch_size, 1, 1)
                        * prob.d.unsqueeze(2) * symmetric
                        * prob.d.unsqueeze(1)).to(dl_dx.dtype)

    bw_info.clear()
    return result if return_full else (dq, db)
