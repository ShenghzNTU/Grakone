"""Interior-point solve on the homogeneous self-dual embedding.

Every step solves linear systems with the KKT matrix

    K = [[P + eps*I,  A^T         ],
         [A,         -(H + eps*I) ]].

The whole solve runs in the compiled extension, with cuDSS factorizing K.
This module builds the sparsity pattern, starts the solve and packages its
result.
"""
import warnings

import torch
from grakone.core.cones import ConeInfo
from grakone.settings import Settings
from grakone.core.kkt_solver import make_kkt_solver, problem_patterns
from grakone.status import MAX_ITERATIONS


def solve_batch_augmented_native(
        P, q_batch, A, b_batch, cone_specs, settings=None,
        return_backward_info=False, *, prepare_backward=True, p_is_zero=None,
        native_program_cache=None):
    """Build or reuse the sparsity pattern, run the solve in the extension, and
    collect its result and statistics.

    ``solve_batch_augmented`` checks the settings and calls this.
    """
    if settings is None:
        settings = Settings()
    if P.device.type != 'cuda':
        raise ValueError(
            "the HSD method requires the problem data on a CUDA device")
    for kind, _dimension in cone_specs:
        if kind not in ('z', 'l', 'q'):
            raise ValueError(
                f"unsupported cone type {kind!r}; expected z/l/q")

    input_dtype = P.dtype
    promoted = input_dtype == torch.float32
    if promoted:
        P = P.double()
        q_batch = q_batch.double()
        A = A.double()
        b_batch = b_batch.double()
    from grakone.core.sparse_quadratic import SparseSharedP
    if not isinstance(P, SparseSharedP):
        P = P.contiguous()
    q_batch = q_batch.contiguous()
    b_batch = b_batch.contiguous()
    if p_is_zero is None:
        p_is_zero = (False if isinstance(P, SparseSharedP) else
                     bool(torch.count_nonzero(P) == 0))

    B = q_batch.shape[0]
    n = q_batch.shape[-1]
    m = A.shape[-2]
    ci = ConeInfo.from_specs(cone_specs)
    if ci.m != m:
        raise ValueError(
            f"cone dimension {ci.m} does not match A row count {m}")
    cache_key = (str(P.device), str(P.dtype))
    kkt = (native_program_cache.get(cache_key)
           if native_program_cache is not None else None)
    if kkt is None:
        # Only the sparsity pattern of this object is used here, so it is
        # created for one sample whatever the batch size is.
        kkt = make_kkt_solver(P, A, cone_specs, 1, p_is_zero=p_is_zero)
        if native_program_cache is not None:
            native_program_cache[cache_key] = kkt

    retain_tape = bool(return_backward_info and prepare_backward)
    if (retain_tape and ci.soc_dims and settings.backward_mu > 0
            and settings.hsd_soc_preparation in ("auto", "spectral")
            and kkt._spectral_layout is None):
        from grakone.core.spectral_kkt import native_layout
        p_pattern, _ = problem_patterns(P, A, p_is_zero, n)
        kkt._spectral_layout = native_layout(kkt, p_pattern, bool(p_is_zero))
    result, tape = kkt.forward_hsd_native(
        P, q_batch, A, b_batch, settings,
        prepare_backward=retain_tape, p_is_zero=bool(p_is_zero))
    x_solution = result['x']
    z_solution = result['z']
    objective = result['objective']
    if promoted:
        x_solution = x_solution.float()
        z_solution = z_solution.float()
        objective = objective.float()

    statuses = result['status']
    iterations = int(result['iterations'])
    unconverged = int((statuses == MAX_ITERATIONS).sum())
    if unconverged:
        warnings.warn(
            f'hsd: {unconverged}/{statuses.numel()} problems did not '
            f'converge in {settings.max_iter} iterations', stacklevel=2)
    if not return_backward_info:
        return x_solution, z_solution, objective, iterations, statuses

    backward_info = {
        'settings': settings,
        'n': n,
        'has_soc': bool(ci.soc_dims),
    }
    if retain_tape:
        main = dict(result['main'])
        preparation = dict(result['preparation'])
        if 'centered_primal' in preparation:
            backward_info['centered_primal'] = preparation['centered_primal'].to(input_dtype)
        tape_stats = dict(tape.stats)
        initialization_rhs = 2 if p_is_zero else 1
        nonreuse_rhs = initialization_rhs + int(main['main_solve_rhs'])
        nonreuse_calls = 1 + int(main['main_factorizations'])
        kkt_stats = {
            'numeric_factorizations': int(
                tape_stats['numeric_factorizations']),
            'solve_rhs': nonreuse_rhs,
            'solve_reuse_rhs': max(
                0, int(tape_stats['solve_rhs']) - nonreuse_rhs),
            'solve_api_calls': nonreuse_calls,
            'solve_reuse_api_calls': max(
                0, int(tape_stats['solve_api_calls']) - nonreuse_calls),
            'guarded_correction_calls': int(
                main['guarded_correction_calls']),
            'guarded_correction_rhs': int(
                main['guarded_correction_rhs']),
            'native_cone_workspace': True,
            'native_hsd_full_state_machine': True,
            'native_hsd_main_loop': True,
            'spectral_soc': bool(tape_stats['spectral_soc']),
            'spectral_rows': int(tape_stats['spectral_rows']),
            'symbolic_analyses': int(tape_stats['symbolic_analyses']),
            'analysis_device_mib': float(
                tape_stats['analysis_device_mib']),
        }
        diagnostic_keys = (
            'centering_iterations', 'centering_steps_per_sample',
            'centering_factorizations', 'final_factorizations',
            'centering_residual', 'mu_g', 'final_primal_residual',
            'final_dual_residual', 'final_complementarity_residual',
            'final_hsd_scalar_residual')
        stats = {
            key: preparation[key] for key in diagnostic_keys
        }
        if 'soc_max_risk' in preparation:
            stats['soc_max_risk'] = preparation['soc_max_risk']
        if 'terminal_mu' in preparation:
            stats['terminal_mu'] = preparation['terminal_mu']
        stats.update({
            'centering_restarts': 0,
            'centering_attempted_iterations': int(
                preparation['centering_iterations']),
            'checkpoint_centrality': main['backward_seed_centrality'],
            'kkt_stats': kkt_stats,
        })
        backward_info['hsd_backward'] = {
            'native_tape': tape,
            'stats': stats,
        }
    return (x_solution, z_solution, objective, iterations, statuses,
            backward_info)


def solve_batch_augmented(P, q_batch, A, b_batch, cone_specs, settings=None,
                          return_backward_info=False, *,
                          prepare_backward=True, p_is_zero=None,
                          native_program_cache=None):
    """HSD entry point: check the settings, then solve."""
    settings = settings if settings is not None else Settings()
    mode = settings.hsd_soc_preparation
    if mode not in ("auto", "ordinary", "spectral"):
        raise ValueError(
            "hsd_soc_preparation must be auto, ordinary or spectral")
    if (mode == "spectral" and prepare_backward and return_backward_info
            and settings.backward_mu <= 0
            and any(kind == 'q' for kind, _ in cone_specs)):
        raise ValueError(
            "spectral SOC preparation requires a positive backward_mu")
    if (int(settings.backward_centering_kkt_refinement_steps) != 0
            or int(settings.backward_centering_refinement_steps) != 0):
        raise ValueError(
            "the HSD method requires backward_centering_kkt_refinement_steps "
            "and backward_centering_refinement_steps to be 0")
    return solve_batch_augmented_native(
        P, q_batch, A, b_batch, cone_specs, settings,
        return_backward_info=return_backward_info,
        prepare_backward=prepare_backward, p_is_zero=p_is_zero,
        native_program_cache=native_program_cache)
