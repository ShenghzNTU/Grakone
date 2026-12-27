"""Backward pass of the homogeneous self-dual (HSD) method.

For positive ``backward_mu``, the IPM saves a checkpoint v0 near that target.
For equilibrated variables v=(x,z,s,tau,kappa), define

    Gx   = P x + A' z + q tau
    Gz   = A x + s - b tau
    Gtau = q'x + b'z + kappa + x'P x / tau.

Centering solves G(v) = mu_h G0, s o z = mu_h e, tau*kappa = mu_h,
where G0 = G(v0)/mu(v0) uses the checkpoint's homogeneous complementarity.
The original-scale target mu_seed is chosen within the checkpoint band.
The Newton loop fixes mu_h = c * mu_seed * tau0**2, not mu_seed: tau can
change during centering.

At the accepted point, the effective original-scale parameter is
mu_g = mu_h / (c * tau_final**2). The adjoint holds this mu_g fixed, so
d(mu_h)/d(tau) = 2 * mu_h / tau_final enters the adjoint. It reuses the
KKT factorization at the accepted point, not the preceding Newton iterate.

With ``backward_mu=0``, centering is skipped and the adjoint is formed
at the final IPM iterate.
"""


def solve_hsd_backward(dl_dx, bw_info, return_full=False, return_dP=True):
    """Gradients of the loss, given ``dl_dx``, its gradient in x.

    The forward pass left the solve tape in ``bw_info``; the extension solves
    the adjoint system on it. ``bw_info`` is cleared, so this works once.
    Returns dL/dq and dL/db, or with ``return_full`` the whole result, which
    also has low-rank factors of -dL/dA and, with ``return_dP``, dL/dP.
    """
    prep = bw_info['hsd_backward']
    native_tape = prep['native_tape']
    settings = bw_info['settings']
    result = dict(native_tape.backward_hsd(
        dl_dx.contiguous(),
        int(settings.backward_cudss_refinement_steps),
        float(settings.backward_cudss_refinement_tol),
        int(settings.iterative_refinement_steps),
        float(settings.iterative_refinement_tol),
        bool(return_dP)))
    kkt_stats = prep.get('stats', {}).get('kkt_stats')
    if kkt_stats is not None:
        tape_stats = dict(native_tape.stats)
        nonreuse_rhs = int(kkt_stats.get('solve_rhs', 0))
        kkt_stats['numeric_factorizations'] = int(
            tape_stats['numeric_factorizations'])
        kkt_stats['solve_reuse_rhs'] = max(
            0, int(tape_stats['solve_rhs']) - nonreuse_rhs)
        kkt_stats['solve_reuse_api_calls'] = max(
            0, int(tape_stats['solve_api_calls'])
            - int(kkt_stats.get('solve_api_calls', 0)))
        kkt_stats['spectral_refinement_rounds'] = int(
            tape_stats['spectral_refinement_rounds'])
    if 'stats' in prep:
        prep['stats']['backward_ir_steps'] = result.get(
            'backward_refinement_steps', 0)
        prep['stats']['backward_relative_residual'] = result.get(
            'backward_relative_residual')
    bw_info.clear()
    if return_full:
        return result
    return result['dq'], result['db']
