"""Differentiable CVXPY layer solved on the GPU.

Usage:
    from grakone.integrations.cvxpylayers_backend import GrakoneLayer
    layer = GrakoneLayer(problem, parameters=[lambda_pred, pv_pred],
                                variables=[P_bid])
    P_bid, = layer(pred_price, pred_pv)  # differentiable, GPU forward + backward

Forward:  parameters -> GPUParamMap -> (q, A, b) -> solve_batch,
          an interior-point solve of the augmented KKT system, factorized by
          cuDSS.
Backward: solve the adjoint using the retained KKT factors and map the
          resulting gradients back to the parameters with GPUParamMap.
"""

import copy
import math
from numbers import Real

import numpy as np
import torch
import cvxpy as cp
from cvxpy.reductions.solvers.conic_solvers.scs_conif import dims_to_solver_dict

from grakone.core.solve import _validate_method, solve_batch
from grakone.settings import Settings


def _device_variable_maps(var_maps, device, dtype, cache):
    """Index and sign tensors of the variable maps, built once per device."""
    key = (torch.device(device), dtype)
    mapped = cache.get(key)
    if mapped is None:
        mapped = [
            (torch.as_tensor(indices, dtype=torch.long, device=device),
             torch.as_tensor(signs, dtype=dtype, device=device),
             shape)
            for indices, signs, shape in var_maps
        ]
        cache[key] = mapped
    return mapped


def _raise_on_failed(statuses, raise_on_error):
    """Raise SolverError if any sample is certified infeasible/unbounded.

    Reaching the iteration limit is not raised here: the solver warns about
    it and the iterate is still usable; infeasible/unbounded iterates are
    not.
    """
    if not raise_on_error:
        return
    from grakone.status import (
        PRIMAL_INFEASIBLE, DUAL_INFEASIBLE, STATUS_NAMES, SolverError)
    bad = (statuses == PRIMAL_INFEASIBLE) | (statuses == DUAL_INFEASIBLE)
    if bool(bad.any()):
        idx = bad.nonzero().flatten().tolist()
        names = sorted({STATUS_NAMES[int(statuses[i])] for i in idx})
        shown = idx[:10] if len(idx) > 10 else idx
        raise SolverError(
            f"solver failed for {len(idx)}/{statuses.numel()} batch samples "
            f"(indices {shown}{'...' if len(idx) > 10 else ''}: "
            f"{', '.join(names)}). Pass solver_args={{'raise_on_error': "
            f"False}} to get iterates anyway; per-sample statuses are then "
            f"available as layer.last_statuses")


def _compiled_ids(chain, compose, objects):
    """Ids of CVXPY variables or parameters in the compiled problem.

    CVXPY gives those declared with attributes, such as ``nonneg=True``, new
    ids there. ``compose`` names the method of ``chain`` that maps the ids.
    """
    mapping = getattr(chain, compose, dict)()
    return [mapping.get(obj.id, [obj.id])[0] for obj in objects]


def _cone_dims_to_specs(cone_dims):
    """Convert cvxpylayers cone_dims dict to grakone cone_specs list.

    Rejects cones the batched solver does not implement. This must happen
    at layer construction: the solver has no code path for these cones, so
    letting them through would produce silently wrong solutions, not errors.
    """
    unsupported = []
    if cone_dims.get('ep', 0):
        unsupported.append(f"exponential (ep={cone_dims['ep']})")
    if cone_dims.get('ed', 0):
        unsupported.append(f"dual exponential (ed={cone_dims['ed']})")
    if cone_dims.get('s', []):
        unsupported.append(f"PSD (s={cone_dims['s']})")
    if cone_dims.get('p', []):
        unsupported.append(f"power (p={cone_dims['p']})")
    if unsupported:
        raise ValueError(
            "GRAKONE supports zero/nonneg/SOC cones only; this problem "
            "requires: " + ", ".join(unsupported))
    specs = []
    nz = cone_dims.get('f', 0) or cone_dims.get('z', 0)
    if nz > 0:
        specs.append(('z', nz))
    if 'l' in cone_dims and cone_dims['l'] > 0:
        specs.append(('l', cone_dims['l']))
    if 'q' in cone_dims:
        for d in cone_dims['q']:
            specs.append(('q', d))
    return specs


class ConeProgBatchSolveWithParams(torch.autograd.Function):
    """Single autograd Function: params -> solver -> variable extraction -> sol.

    Forward: batched GPU solve
    Backward: adjoint solve on the factorization the forward pass kept
    """

    # Arguments of forward() that come before the parameter tensors.
    FIXED_ARGUMENTS = 8

    @staticmethod
    def forward(ctx, cone_specs, var_maps, batch_size, batch_sizes, settings,
                is_batched, layer_cache, method, *params):
        gpm = layer_cache['gpm']

        # GPU-batched forward via GPUParamMap
        q_batch, A_or_Ab, b_batch, P_t = gpm.forward_batch(
            list(params), batch_sizes, batch_size)

        # CVXPY stores -A. A_or_Ab is (m, n) if shared, (B, m, n) per sample.
        A_t = -A_or_Ab

        n = q_batch.shape[1]
        m = b_batch.shape[1]

        result = solve_batch(
            P_t, q_batch, A_t, b_batch, cone_specs, settings, method=method,
            return_backward_info=True, p_is_zero=gpm.p_is_zero,
            native_program_cache=layer_cache['native_program_cache'])
        x_batch, z_batch, obj_batch, iters, statuses, backward_info = result
        if getattr(settings, '_return_centered', False):
            centered = backward_info.pop('centered_primal')
            if settings._use_centered:
                x_batch = centered
            else:
                layer_cache['centered_primal'] = centered
        layer_cache['statuses'] = statuses
        prep = (backward_info.get('hsd_backward')
                or backward_info.get('ori_backward'))
        # Kept outside backward_info, which the backward pass clears:
        # layer.last_backward_stats then still shows the counters and the
        # adjoint residual.
        layer_cache['backward_stats'] = prep['stats']
        _raise_on_failed(statuses, layer_cache.get('raise_on_error', True))

        # Extract variables with the maps kept on the solve device.
        sol = []
        device_var_maps = _device_variable_maps(
            var_maps, x_batch.device, x_batch.dtype,
            layer_cache['variable_map_cache'])
        for idx_t, sgn_t, shape in device_var_maps:
            raw = x_batch[:, idx_t] * sgn_t.unsqueeze(0)
            if len(shape) > 1:
                raw = raw.reshape(batch_size, *shape)
            sol.append(raw)

        if not is_batched:
            sol = [s.squeeze(0) for s in sol]

        # Backward needs the layout of the solution, not its values.
        ctx.primal_shape = tuple(x_batch.shape)
        ctx.primal_device = x_batch.device
        ctx.primal_dtype = x_batch.dtype
        ctx._bw_info = backward_info
        ctx.device_var_maps = device_var_maps
        ctx.batch_sizes = batch_sizes
        ctx.is_batched = is_batched
        ctx.gpm = gpm
        ctx.parameter_devices = tuple(parameter.device for parameter in params)
        ctx.parameter_dtypes = tuple(parameter.dtype for parameter in params)

        return tuple(sol)

    @staticmethod
    def backward(ctx, *dsol):
        device, dtype = ctx.primal_device, ctx.primal_dtype
        B, n = ctx.primal_shape

        # Step 1: Map dsol (grad w.r.t. CVXPY variables) to dx_bar (grad w.r.t. x)
        dx_bar = torch.zeros(B, n, dtype=dtype, device=device)
        for j, (idx_t, sgn_t, _shape) in enumerate(ctx.device_var_maps):
            dv = dsol[j]
            if not ctx.is_batched:
                dv = dv.unsqueeze(0)
            dv = dv.reshape(B, -1).to(dtype)
            # index_add_, not advanced-indexing +=: idx_t can contain the
            # same x index twice (e.g. symmetric Variables map one conic
            # entry to two matrix positions), and with += only the last of the
            # two would count.
            dx_bar.index_add_(1, idx_t, dv * sgn_t.unsqueeze(0))

        # The solver's backward returns the q and b gradients and low-rank
        # factors of the A gradient. backward_info is consumed (cleared) by
        # the first backward pass.
        backward_full_fn = ctx._bw_info.get('backward_full_fn')
        if backward_full_fn is None:
            raise RuntimeError(
                "the factorization kept for the backward pass has already "
                "been used. The layer supports a single backward pass per "
                "forward; backward through the same graph twice (e.g. "
                "retain_graph with two losses) is not supported — re-run "
                "the forward instead.")
        full = backward_full_fn(dx_bar, ctx._bw_info)
        dc, db = full['dq'], full['db']
        gpm = ctx.gpm
        A_rows = gpm.nnz_row[gpm.nnz_is_A]
        A_cols = gpm.nnz_col[gpm.nnz_is_A]
        # The factors represent -dL/dA. CVXPY's compiler stores neg_A, so
        # this is directly the derivative it expects.
        af = full['a_factors']
        dA_sparse = (
            af['left1'][:, A_rows] * af['right1'][:, A_cols]
            + af['left2'][:, A_rows] * af['right2'][:, A_cols])
        gpm_dtype = gpm.dtype
        dc = dc.to(gpm_dtype); db = db.to(gpm_dtype); dA_sparse = dA_sparse.to(gpm_dtype)
        grad_tensors = gpm.backward_batch(dc, dA_sparse, db, B, ctx.batch_sizes)
        # Each gradient goes back to the device and dtype of its parameter;
        # autograd rejects a gradient on another device.
        grad_tensors = [
            g.to(device=param_device, dtype=param_dtype)
            for g, param_device, param_dtype in zip(
                grad_tensors, ctx.parameter_devices, ctx.parameter_dtypes)]
        return ((None,) * ConeProgBatchSolveWithParams.FIXED_ARGUMENTS
                + tuple(grad_tensors))


class GrakoneLayer(torch.nn.Module):
    """Differentiable CVXPY layer with the interface of cvxpylayers' CvxpyLayer.

        layer = GrakoneLayer(problem, parameters=[...], variables=[...])
        sol = layer(*param_values, solver_args={})

    The batch is solved on the GPU by an interior-point method whose KKT
    systems cuDSS factorizes. The solve runs in float64 whatever the dtype
    of the parameters; gradients come back in the dtype of each parameter.

    The backward pass reuses the factorization at the prepared point.
    A positive ``backward_mu`` targets a smoothed solution map. Pass
    ``solver_args={'backward_mu': 1e-5}`` to override the target for one
    call. A forward pass can be differentiated once.
    """

    def __init__(self, problem, parameters, variables, settings=None, *,
                 output_centered=False):
        super().__init__()
        # True: return x of the centered point the backward pass
        # differentiates, instead of the solution. ``hsd`` only.
        self.output_centered = output_centered
        self.capture_centered = False
        self.last_centered_primal = None
        self.phase_events = None

        if not problem.is_dcp(dpp=True):
            raise ValueError("Problem must be DPP compliant")
        if not set(problem.parameters()) == set(parameters):
            raise ValueError("parameters must exactly match problem.parameters()")
        if not set(variables).issubset(set(problem.variables())):
            raise ValueError("variables must be a subset of problem.variables()")

        self.param_order = parameters
        self.variables = variables

        # Compile problem (same as cvxpylayers)
        data, chain, _ = problem.get_problem_data(
            solver=cp.SCS, solver_opts={'use_quad_obj': True})
        self.compiler = data[cp.settings.PARAM_PROB]
        self._var_ids = _compiled_ids(
            chain, "compose_var_id_map", self.variables)
        self.var_dict = set(self._var_ids)
        self.param_ids = _compiled_ids(
            chain, "compose_param_id_map", self.param_order)
        self.cone_dims = dims_to_solver_dict(data["dims"])
        self.cone_specs = _cone_dims_to_specs(self.cone_dims)

        # Get problem dimensions
        dummy_params = {}
        for pid, p in zip(self.param_ids, self.param_order):
            dummy_params[pid] = np.zeros(p.shape) if p.ndim > 0 else np.array(0.0)
        c, _, neg_A, b_dummy = self.compiler.apply_parameters(
            dummy_params, keep_zeros=True)
        self._n = c.shape[0]
        self._m = neg_A.shape[0]

        # Build variable extraction maps
        self._var_maps = self._build_var_maps()

        # Solver settings
        if settings is None:
            self.settings = Settings.with_numeric_focus(1, max_iter=300)
        else:
            self.settings = settings

        # Per-sample statuses of the most recent forward (grakone.status codes)
        self.last_statuses = None
        self.last_backward_stats = None

        # What the layer keeps for each CUDA device, built at the first call
        # there: the parameter map, the variable maps and the sparsity patterns
        # with their index maps.
        self._parameter_map_cache = {}
        self._variable_map_cache = {}
        self._native_program_cache = {}

        # CVXPY's compiled P stays on the CPU. Nothing is put on a GPU here,
        # so the layer is not tied to the device that was current when it
        # was constructed.
        self._P_override = data.get("P")

    @staticmethod
    def _resolve_device(params, solver_args):
        """The CUDA device one call solves on, always with its index.

        solver_args['device'] if given; otherwise the device of the CUDA
        parameters, which must then agree; otherwise the current CUDA device.
        """
        requested = solver_args.get('device')
        input_devices = {
            p.device for p in params
            if isinstance(p, torch.Tensor) and p.device.type == 'cuda'}
        if requested is not None:
            device = torch.device(requested)
        elif len(input_devices) == 1:
            device = next(iter(input_devices))
        elif len(input_devices) > 1:
            names = ', '.join(sorted(map(str, input_devices)))
            raise ValueError(
                f"parameters are on several CUDA devices ({names}); pass "
                "solver_args={'device': 'cuda:N'} to choose one")
        else:
            device = torch.device('cuda')
        if device.type != 'cuda':
            raise ValueError(
                f"GrakoneLayer solves on a CUDA device, not on '{device}'")
        if not torch.cuda.is_available():
            raise RuntimeError("GrakoneLayer requires CUDA and cuDSS")
        if device.index is None:
            device = torch.device('cuda', torch.cuda.current_device())
        if device.index >= torch.cuda.device_count():
            raise ValueError(
                f"requested {device}, but only {torch.cuda.device_count()} "
                "CUDA device(s) are visible")
        return device

    def _parameter_map(self, device, dtype=torch.float64):
        """The parameter map on ``device``, built on first use."""
        device = torch.device(device)
        if device.type == 'cuda' and device.index is None:
            device = torch.device('cuda', torch.cuda.current_device())
        key = (device, dtype)
        mapped = self._parameter_map_cache.get(key)
        if mapped is None:
            from grakone.core.gpu_param_map import GPUParamMap
            mapped = GPUParamMap(
                self.compiler, self.param_ids, self.param_order,
                device=device, dtype=dtype, P_override=self._P_override)
            self._parameter_map_cache[key] = mapped
        return mapped

    def _build_var_maps(self):
        """Build linear mapping from conic x to each CVXPY variable."""
        n = self._n
        var_maps = []

        for var_id, v in zip(self._var_ids, self.variables):
            shape = v.shape
            size = int(np.prod(shape)) if len(shape) > 0 else 1

            indices = [None] * size
            signs = [None] * size

            for k in range(n):
                test_x = np.zeros(n)
                test_x[k] = 1.0
                sltn = self.compiler.split_solution(
                    test_x, active_vars=self.var_dict)
                val = sltn[var_id].ravel()
                nonzero_idx = np.nonzero(np.abs(val) > 1e-12)[0]
                for nz_idx in nonzero_idx:
                    if nz_idx < size:
                        indices[nz_idx] = k
                        signs[nz_idx] = float(val[nz_idx])

            unmapped = [i for i, idx in enumerate(indices) if idx is None]
            if unmapped:
                raise RuntimeError(
                    f"Could not find x-index mapping for variable {v.id}, "
                    f"unmapped positions: {unmapped}")

            var_maps.append((indices, signs, shape))

        return var_maps

    # Keys forward() accepts in solver_args.
    SOLVER_ARGS = frozenset({
        'method', 'max_iters', 'eps', 'backward_mu', 'device', 'raise_on_error'})

    def forward(self, *params, solver_args={}):
        """Solve the optimization problem.

        Args:
            params: torch Tensors for each CVXPY Parameter (can be batched)
            solver_args: dict of per-call options; an unknown key is an
                error. 'method' is 'hsd' (default) or 'ori'. 'max_iters',
                'eps' and 'backward_mu' override the iteration limit, solver
                tolerances and backward smoothing target for this call only.
                'backward_mu' must be positive, except that 'hsd' accepts
                zero for the terminal KKT adjoint without centering.
                'raise_on_error': False returns the
                iterates of infeasible or unbounded samples instead of
                raising. 'device' names the CUDA device to solve on;
                without it the solve runs on the device of the CUDA
                parameters, or on the current CUDA device when all
                parameters are on the CPU. Everything else is a field of
                grakone.Settings, given as settings= to the constructor.

        Returns:
            list of optimal variable values (torch Tensors), on the device
            the problem was solved on
        """
        if len(params) != len(self.param_ids):
            raise ValueError(
                f"Expected {len(self.param_ids)} params, got {len(params)}")

        # Detect batch dimension
        batch_sizes = []
        for i, (p, q) in enumerate(zip(params, self.param_order)):
            if p.ndimension() == q.ndim:
                batch_sizes.append(0)
            elif p.ndimension() == q.ndim + 1:
                batch_sizes.append(p.size(0))
            else:
                raise ValueError(
                    f"Parameter {i}: expected {q.ndim} or {q.ndim+1} dims, "
                    f"got {p.ndimension()}")

        batch_sizes_arr = np.array(batch_sizes)
        is_batched = bool(np.any(batch_sizes_arr > 0))
        if is_batched:
            nonzero = batch_sizes_arr[batch_sizes_arr > 0]
            batch_size = int(nonzero[0])
        else:
            batch_size = 1

        unknown = sorted(set(solver_args) - self.SOLVER_ARGS)
        if unknown:
            raise ValueError(
                f"unknown solver_args {unknown}; the layer accepts "
                f"{sorted(self.SOLVER_ARGS)}. Other controls are fields of "
                "grakone.Settings, passed as settings= to the constructor")

        # Apply solver_args overrides
        method = solver_args.get('method', 'hsd')
        _validate_method(method)
        settings = self.settings
        if solver_args:
            settings = copy.copy(self.settings)
            if 'max_iters' in solver_args:
                settings.max_iter = solver_args['max_iters']
            if 'eps' in solver_args:
                tol = solver_args['eps']
                settings.tol_gap_abs = tol
                settings.tol_gap_rel = tol
                settings.tol_feas = tol
            if 'backward_mu' in solver_args:
                mu = solver_args['backward_mu']
                if (isinstance(mu, bool) or not isinstance(mu, Real)
                        or not math.isfinite(mu) or mu < 0):
                    raise ValueError('backward_mu must be a finite nonnegative number')
                settings.backward_mu = float(mu)
        if method == 'ori' and settings.backward_mu == 0:
            raise ValueError("The ori method requires a positive backward_mu")
        self.last_centered_primal = None
        if self.output_centered and settings.backward_mu == 0:
            raise ValueError("Centered output requires a positive backward_mu")
        if self.output_centered or self.capture_centered or self.phase_events is not None:
            if method != 'hsd':
                raise ValueError('centered output and phase timing require HSD')
            settings = copy.copy(settings)
            settings._use_centered = self.output_centered
            settings._return_centered = self.output_centered or self.capture_centered
            settings._hsd_events = self.phase_events

        gpm = self._parameter_map(self._resolve_device(params, solver_args))

        # Inference mode: skip autograd overhead and backward_info computation
        # when no gradients are needed (torch.no_grad() or no param.requires_grad).
        need_grad = torch.is_grad_enabled() and any(
            isinstance(p, torch.Tensor) and p.requires_grad for p in params)

        if not need_grad:
            with torch.no_grad():
                q_batch, A_or_Ab, b_batch, P_t = gpm.forward_batch(
                    list(params), batch_sizes_arr, batch_size)
                A_t = -A_or_Ab
                result = solve_batch(
                    P_t, q_batch, A_t, b_batch, self.cone_specs, settings,
                    method=method, return_backward_info=True,
                    prepare_backward=self.output_centered or self.capture_centered,
                    p_is_zero=gpm.p_is_zero,
                    native_program_cache=self._native_program_cache)
                x_batch, z_batch, obj_batch, iters, statuses, bw_info = result
                self.last_statuses = statuses
                self.last_backward_stats = None
                if self.output_centered or self.capture_centered:
                    self.last_backward_stats = bw_info['hsd_backward']['stats']
                    centered = bw_info.pop('centered_primal')
                    if self.output_centered:
                        x_batch = centered
                    else:
                        self.last_centered_primal = centered
                # Inference never runs backward: release the KKT factorization
                # held by bw_info now instead of waiting for GC.
                bw_info.clear()
            _raise_on_failed(statuses,
                             solver_args.get('raise_on_error', True))
            sol = []
            for idx_t, sgn_t, shape in _device_variable_maps(
                    self._var_maps, x_batch.device, x_batch.dtype,
                    self._variable_map_cache):
                raw = x_batch[:, idx_t] * sgn_t.unsqueeze(0)
                if len(shape) > 1:
                    raw = raw.reshape(batch_size, *shape)
                if not is_batched:
                    raw = raw.squeeze(0)
                sol.append(raw)
            return sol

        # Training mode: full autograd Function with backward info
        layer_cache = {'gpm': gpm,
                       'native_program_cache': self._native_program_cache,
                       'variable_map_cache': self._variable_map_cache,
                       'raise_on_error': solver_args.get('raise_on_error', True)}
        # finally: last_statuses is set even when the solve raises SolverError.
        try:
            sol = ConeProgBatchSolveWithParams.apply(
                self.cone_specs, self._var_maps,
                batch_size, batch_sizes_arr, settings, is_batched,
                layer_cache, method,
                *params)
        finally:
            self.last_statuses = layer_cache.get('statuses', None)
            self.last_backward_stats = layer_cache.get(
                'backward_stats', None)
            self.last_centered_primal = layer_cache.get('centered_primal')

        return list(sol)
