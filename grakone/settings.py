from dataclasses import dataclass


# Presets indexed by numeric_focus level (0-3)
_PRESETS = {
    0: {  # Looser tolerances, more regularization, less refinement
        "tol_gap_abs": 1e-6,
        "tol_gap_rel": 1e-6,
        "tol_feas": 1e-6,
        "tol_infeas_abs": 1e-6,
        "tol_infeas_rel": 1e-6,
        "static_reg": 1e-7,
        "max_step_fraction": 0.99,
        "iterative_refinement_steps": 1,
        "iterative_refinement_tol": 1e-10,
        "equilibration_iter": 5,
    },
    1: {  # The default
        "tol_gap_abs": 1e-7,
        "tol_gap_rel": 1e-7,
        "tol_feas": 1e-7,
        "tol_infeas_abs": 1e-7,
        "tol_infeas_rel": 1e-7,
        "static_reg": 1e-8,
        "max_step_fraction": 0.99,
        "iterative_refinement_steps": 3,
        "iterative_refinement_tol": 1e-12,
        "equilibration_iter": 10,
    },
    2: {  # Tighter tolerances, less regularization, more refinement
        "tol_gap_abs": 1e-8,
        "tol_gap_rel": 1e-8,
        "tol_feas": 1e-8,
        "tol_infeas_abs": 1e-8,
        "tol_infeas_rel": 1e-8,
        "static_reg": 1e-9,
        "max_step_fraction": 0.995,
        "iterative_refinement_steps": 8,
        "iterative_refinement_tol": 1e-14,
        "equilibration_iter": 15,
    },
    3: {  # The tolerances of 2, still less regularization, more refinement
        "tol_gap_abs": 1e-8,
        "tol_gap_rel": 1e-8,
        "tol_feas": 1e-8,
        "tol_infeas_abs": 1e-8,
        "tol_infeas_rel": 1e-8,
        "static_reg": 1e-10,
        "max_step_fraction": 0.9995,
        "iterative_refinement_steps": 15,
        "iterative_refinement_tol": 1e-15,
        "equilibration_iter": 20,
    },
}


@dataclass
class Settings:
    max_iter: int = 200
    tol_gap_abs: float = 1e-7
    tol_gap_rel: float = 1e-7
    tol_feas: float = 1e-7
    tol_infeas_abs: float = 1e-7
    tol_infeas_rel: float = 1e-7
    tol_ktratio: float = 1e-6  # infeasibility checked when kappa/tau > 1000/tol_ktratio
    # eps in the KKT matrix K = [[P + eps I, A'], [A, -(H + eps I)]]. The main
    # loop of ``hsd`` has 1e-7 instead on the rows of the zero cone.
    static_reg: float = 1e-8
    max_step_fraction: float = 0.99
    # ``hsd``: corrections of each linear solve in the main loop and of the
    # adjoint solve. At most ``steps`` are made; they stop once the residual
    # is below ``tol`` relative to the right-hand side.
    iterative_refinement_steps: int = 3
    iterative_refinement_tol: float = 1e-12
    equilibration_iter: int = 10
    # Original-scale smoothing target. HSD fixes its homogeneous equivalent
    # at the checkpoint; changes in tau can shift the final per-sample mu_g.
    # Zero selects the terminal NT adjoint without centering (HSD only).
    backward_mu: float = 1e-7
    # HSD clips the checkpoint's original-scale mu to [backward_mu / band,
    # backward_mu * band] before converting it with the checkpoint's tau.
    backward_mu_checkpoint_band: float = 1.0
    # Centering stops when the residual of the central-path equations is at
    # most ``tol``. A batch that has not reached it after ``max_iter`` steps
    # raises CenteringFailure.
    backward_centering_tol: float = 1e-4
    backward_centering_max_iter: int = 500
    backward_centering_step_fraction: float = 0.99
    # Centering steps taken with one factorization of K. K is factorized once
    # more at the final point.
    backward_centering_frozen_k_steps: int = 1
    # ``ori``: refinement steps of the linear solves in the centering, and of
    # the adjoint solve. ``hsd`` requires both to be 0.
    backward_centering_kkt_refinement_steps: int = 0
    backward_centering_refinement_steps: int = 0
    # Refinement that cuDSS itself applies to the solves of the backward pass.
    backward_cudss_refinement_steps: int = 0
    backward_cudss_refinement_tol: float = 1e-12
    # ``ori``: refinement steps of the linear solves in the main loop.
    ori_main_refinement_steps: int = 0
    # ``hsd``: make the ``iterative_refinement_steps`` corrections in the main
    # loop. A correction is kept only if it lowers the residual.
    hsd_guarded_refinement: bool = True
    # With ``ori_guarded_refinement``: compute the residuals in the extension
    # instead of in PyTorch.
    native_guarded_residual: bool = True
    # ``ori``: correct every linear solve before the backward pass up to
    # ``iterative_refinement_steps`` times. A correction is kept only if it
    # lowers the residual.
    ori_guarded_refinement: bool = False
    # ``ori``: record the time of every factorization and solve, and the
    # residuals of every centering step. This waits for the GPU each time and
    # slows the solve down.
    profile_diagnostics: bool = False
    # ``hsd``: the coordinates in which K is factorized for the centering and
    # the backward pass. ``spectral`` rotates each SOC to the eigenvectors of
    # its block H, which keeps the smallest eigenvalue accurate when the
    # largest is many orders of magnitude greater. ``auto`` uses it for the
    # whole batch as soon as, in any cone, the rounding error of the largest
    # eigenvalue reaches the smallest one plus ``static_reg``.
    hsd_soc_preparation: str = "auto"  # auto | ordinary | spectral
    # Spectral coordinates: the first adjoint solve is corrected until every
    # row of K is satisfied to ``tol`` times the size of its own terms, for at
    # most ``steps`` rounds. Without that, the row of the smallest eigenvalue
    # can be far off.
    hsd_spectral_refinement_steps: int = 3
    hsd_spectral_refinement_tol: float = 1e-8
    # A finished HSD call leaves its cuDSS symbolic analysis and factor storage
    # with the layer, so the next call with the same batch size on the same
    # CUDA stream skips the analysis and the allocation. Only the analysis
    # and the storage carry over: the next call factorizes from its own
    # values. One is kept per sparsity pattern (ordinary, and spectral once a
    # batch has switched), for the last batch size only. It stays allocated
    # between calls; the solve statistics report its size as
    # analysis_device_mib. False frees everything after each call.
    cudss_keep_analysis: bool = True

    @staticmethod
    def with_numeric_focus(level: int = 1, **overrides):
        """Create Settings from a numeric focus preset (0=fast, 1=default, 2=careful, 3=max).

        Higher levels trade speed for precision.

        Args:
            level: 0-3, controls tolerance/refinement/regularization presets
            **overrides: any Setting field to override after applying the preset

        Example:
            settings = Settings.with_numeric_focus(2, max_iter=500)
        """
        if level not in _PRESETS:
            raise ValueError(f"numeric_focus must be 0-3, got {level}")
        preset = _PRESETS[level]
        s = Settings(**preset)
        for k, v in overrides.items():
            if not hasattr(s, k):
                raise ValueError(f"Unknown setting: {k}")
            setattr(s, k, v)
        return s
