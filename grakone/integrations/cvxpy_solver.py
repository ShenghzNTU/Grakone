"""CVXPY solver interface for Grakone.

Registers as "GRAKONE" in CVXPY's solver map.
Usage:
    import grakone  # auto-registers
    problem.solve(solver="GRAKONE")
"""
from grakone.settings import Settings


def _build_solver_class():
    """Build the ConicSolver subclass; cvxpy is imported only here."""
    from cvxpy.reductions.solvers.conic_solvers.conic_solver import ConicSolver
    from cvxpy.constraints import SOC
    import cvxpy.settings as s

    class _GrakoneConif(ConicSolver):
        SUPPORTED_CONSTRAINTS = ConicSolver.SUPPORTED_CONSTRAINTS + [SOC]
        MIP_CAPABLE = False
        REQUIRES_CONSTR = False

        def name(self):
            return "GRAKONE"

        def import_solver(self):
            import grakone  # noqa
            import torch  # noqa

        @staticmethod
        def extract_dual_value(result_vec, offset, constraint):
            from cvxpy.reductions.solvers import utilities
            return utilities.extract_dual_value(result_vec, offset, constraint)

        def supports_quad_obj(self):
            return True

        def solve_via_data(self, data, warm_start, verbose, solver_opts,
                           solver_cache=None):
            import torch
            import grakone
            from grakone.core.sparse_batched import SparseSharedA
            from grakone.core.sparse_quadratic import SparseSharedP

            # Extract problem data
            A_sp = data[s.A]  # scipy sparse CSC, negative convention
            b_np = data[s.B]
            c_np = data[s.C]
            dims = data[self.DIMS]

            # P (quadratic objective) — may be None
            P_sp = data.get(s.P, None)

            n = c_np.shape[0]
            m = A_sp.shape[0]

            # Device and dtype from solver_opts
            device = solver_opts.pop("device", "cuda")
            dtype_str = solver_opts.pop("dtype", "float64")
            dtype = getattr(torch, dtype_str)

            # CVXPY already provides A in standard form: Ax + s = b. Both
            # matrices go to the solver as sparse entries; a dense copy
            # would need m*n and n*n numbers.
            A_torch = SparseSharedA.from_scipy(
                A_sp, dtype=dtype, device=device)
            b_torch = torch.tensor(b_np, dtype=dtype, device=device)
            q_torch = torch.tensor(c_np, dtype=dtype, device=device)

            p_is_zero = P_sp is None or P_sp.count_nonzero() == 0
            if p_is_zero:
                P_torch = torch.empty(0, dtype=dtype, device=device)
            else:
                # P from CVXPY is the full matrix; ensure symmetric
                P_torch = SparseSharedP.from_scipy(
                    0.5 * (P_sp + P_sp.T), n, dtype=dtype, device=device)

            # Build cone specs
            cone_specs = []
            if dims.zero > 0:
                cone_specs.append(("z", dims.zero))
            if dims.nonneg > 0:
                cone_specs.append(("l", dims.nonneg))
            for soc_dim in dims.soc:
                cone_specs.append(("q", soc_dim))

            # Settings
            numeric_focus = solver_opts.pop("numeric_focus", 1)
            # The solver prints nothing; CVXPY's verbose flag only
            # controls CVXPY's own log.
            settings = Settings.with_numeric_focus(numeric_focus,
                                                    **solver_opts)

            # Solve
            sol = grakone.solve(P_torch, q_torch, A_torch, b_torch,
                               cone_specs, settings, p_is_zero=p_is_zero)

            # Package result
            result = {
                "x": sol.x.cpu().numpy(),
                "y": sol.z.cpu().numpy(),  # dual variables
                "s": sol.s.cpu().numpy(),
                "obj_val": sol.obj_val,
                "status": sol.status,
                "iterations": sol.iterations,
            }
            return result

        def invert(self, solution, inverse_data):
            import cvxpy.settings as s
            from cvxpy.reductions.solution import Solution, failure_solution
            from cvxpy.reductions.solvers import utilities
            from cvxpy.reductions.solvers.conic_solvers.conic_solver import ConicSolver

            status_map = {
                "solved": s.OPTIMAL,
                "primal_infeasible": s.INFEASIBLE,
                "dual_infeasible": s.UNBOUNDED,
                "max_iterations": s.OPTIMAL_INACCURATE,
                "numerical_error": s.SOLVER_ERROR,
            }

            raw_status = solution["status"]
            cvxpy_status = status_map.get(raw_status, s.SOLVER_ERROR)

            attr = {
                s.SOLVE_TIME: None,
                s.NUM_ITERS: solution.get("iterations"),
            }

            if cvxpy_status in s.SOLUTION_PRESENT:
                x = solution["x"]
                obj = solution["obj_val"] + inverse_data.get(s.OFFSET, 0)

                primal_vars = {inverse_data[self.VAR_ID]: x}

                # Dual variables
                y = solution["y"]
                dims = inverse_data[ConicSolver.DIMS]
                eq_dual_vars = utilities.get_dual_values(
                    y[:dims.zero],
                    self.extract_dual_value,
                    inverse_data[self.EQ_CONSTR],
                )
                ineq_dual_vars = utilities.get_dual_values(
                    y[dims.zero:],
                    self.extract_dual_value,
                    inverse_data[self.NEQ_CONSTR],
                )
                dual_vars = {}
                dual_vars.update(eq_dual_vars)
                dual_vars.update(ineq_dual_vars)

                return Solution(cvxpy_status, obj, primal_vars, dual_vars, attr)
            else:
                return failure_solution(cvxpy_status, attr)

        def cite(self, data):
            return "@software{grakone,\n  title={Grakone},\n}"

    return _GrakoneConif


def register():
    """Register Grakone as a CVXPY solver."""
    try:
        from cvxpy.reductions.solvers import defines
        solver_cls = _build_solver_class()
        solver_instance = solver_cls()
        name = solver_instance.name()
        defines.SOLVER_MAP_CONIC[name] = solver_instance
        # Also register in the lists CVXPY checks at solve time
        if name not in defines.INSTALLED_SOLVERS:
            defines.INSTALLED_SOLVERS.append(name)
        if name not in defines.CONIC_SOLVERS:
            defines.CONIC_SOLVERS.append(name)
    except ImportError:
        pass  # cvxpy not installed, skip
