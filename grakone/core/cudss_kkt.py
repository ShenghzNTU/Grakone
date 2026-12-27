"""Sparse LDL^T factorization of the KKT matrices of a batch with cuDSS.

The B matrices have the same sparsity pattern, so cuDSS analyses it once
(ordering and elimination tree), then factorizes them together and solves with
the factors.

The HSD method uses the object for its structure and runs the whole solve in
the extension (``forward_hsd_native``). The ori method drives it step by step:

    kkt = CuDSSKKT(P, A, cone_specs, B)
    kkt.set_PA(prob, epsilon)        # once per solve, after equilibration
    kkt.factor(Hs_diag, Hs_blocks)   # every iteration: new H, factorize again
    x = kkt.solve(rhs)
    x2 = kkt.solve_reuse(rhs2)       # another solve on the same factors
"""

import time

import numpy as np
import torch
from scipy.sparse import csc_matrix, lil_matrix, eye as speye, bmat, triu

from grakone.status import CenteringFailure


class CuDSSKKT:
    """Sparse LDL^T solver for the KKT matrices of a batch."""

    def __init__(self, P, A, cone_specs, batch_size, static_reg=1e-8,
                 p_is_zero=False, *, device=None, dtype=None):
        """Build the KKT pattern, the index maps and the extension's Program.

        Args:
            P: (n, n) cost matrix (torch tensor or scipy sparse)
            A: (m, n) constraint matrix (torch tensor or scipy sparse)
            cone_specs: list of (type, dim), e.g. [('z',10), ('l',20), ('q',5)]
            batch_size: B
            static_reg: regularization epsilon for primal block
            p_is_zero: whether P is structurally zero; P is then not read
            device: CUDA device of the numeric buffers; the default is the
                device of P or A when one is a tensor. Scipy patterns have
                no device, so it must be given with them: guessing the
                current GPU would be wrong for data on another one.
            dtype: dtype of the numeric buffers; the default is that of P
                when it is a tensor, and float64 otherwise.
        """
        from scipy.sparse import issparse

        if device is None:
            device = next(
                (matrix.device for matrix in (P, A)
                 if isinstance(matrix, torch.Tensor)), None)
            if device is None:
                raise ValueError(
                    "CuDSSKKT needs device= when P and A are scipy patterns")
        device = torch.device(device)
        if device.type != 'cuda':
            raise ValueError("CuDSSKKT requires a CUDA device")
        if device.index is None:
            device = torch.device('cuda', torch.cuda.current_device())
        if dtype is None:
            dtype = P.dtype if isinstance(P, torch.Tensor) else torch.float64

        n = P.shape[0] if isinstance(P, torch.Tensor) else P.shape[0]
        m = A.shape[0] if isinstance(A, torch.Tensor) else A.shape[0]

        self.n = n
        self.m = m
        self.N = n + m
        self.B = batch_size
        self.device = device
        self.dtype = dtype
        self.static_reg = static_reg

        # Parse cones
        from grakone.core.cones import ConeInfo
        ci = ConeInfo.from_specs(cone_specs)
        self._ci = ci
        self._soc_slices = ci.soc_slices

        # Convert to scipy sparse
        if p_is_zero:
            # No entry of P is read. The diagonal, which holds the
            # regularization, is added below.
            P_np = csc_matrix((n, n), dtype=np.float64)
        elif not issparse(P):
            P_np = csc_matrix(P.cpu().double().numpy()) if isinstance(P, torch.Tensor) else csc_matrix(P)
        else:
            P_np = P.tocsc()
        if not issparse(A):
            A_np = csc_matrix(A.cpu().double().numpy()) if isinstance(A, torch.Tensor) else csc_matrix(A)
        else:
            A_np = A.tocsc()

        # Build full KKT sparsity pattern with SOC dense blocks
        P_eps = P_np + static_reg * speye(n, format='csc')

        Hs_pattern = lil_matrix((m, m))
        for i in range(m):
            Hs_pattern[i, i] = -1.0
        for soc_sl in self._soc_slices:
            d = soc_sl.stop - soc_sl.start
            Hs_pattern[soc_sl, soc_sl] = -np.ones((d, d))

        K_full = bmat([
            [P_eps, A_np.T],
            [A_np, Hs_pattern.tocsc()]
        ], format='csc')

        # cuDSS uses upper triangular for symmetric matrices
        K_upper = triu(K_full, format='csr')
        self.nnz = K_upper.nnz

        # Store CSR structure (shared across batch)
        self._row_ptr = K_upper.indptr.astype(np.int32)
        self._col_idx = K_upper.indices.astype(np.int32)

        # Build assembly maps: for each non-zero in upper-tri KKT,
        # determine source (P, A, A^T, Hs_diag, Hs_block) and index
        self._build_assembly_maps(P_np, A_np, K_upper, ci)
        self._build_native_operator_maps(A_np)

        # Allocate GPU buffers
        self._values_gpu = torch.zeros(batch_size * self.nnz, dtype=dtype, device=device)
        self._rhs_gpu = None  # allocated on first solve
        self._sol_gpu = None

        # Layout of the KKT system in spectral SOC coordinates, built by the
        # first HSD solve that prepares a backward pass.
        self._spectral_layout = None

        self._factored = False
        # Updated in place: whoever keeps a reference also sees the solves of
        # the backward pass, after backward_info has been cleared.
        self.stats = {
            'numeric_factorizations': 0,
            'solve_rhs': 0,
            'solve_reuse_rhs': 0,
            'solve_api_calls': 0,
            'solve_reuse_api_calls': 0,
            'factor_events': [],
            'solve_events': [],
        }
        self._profile_enabled = False
        self._profile_phase = 'unclassified'
        self._setup_cudss(batch_size)

    def set_profiling(self, enabled=True):
        """Time every factorization and solve. The GPU is synchronized around
        each of them, which slows the solve down."""
        self._profile_enabled = bool(enabled)

    def set_profile_phase(self, phase):
        """Name the phase under which the next timed calls are recorded."""
        self._profile_phase = str(phase)

    def _profile_start(self):
        if not self._profile_enabled:
            return None
        torch.cuda.synchronize(self.device)
        return time.perf_counter()

    def _profile_finish(self, started):
        if started is None:
            return None
        torch.cuda.synchronize(self.device)
        return (time.perf_counter() - started) * 1000.0

    def _build_assembly_maps(self, P_np, A_np, K_upper, ci):
        """Index maps from the entries of P, A and H to the CSR values of K.

          - P: (csr_pos, row, col), and which of these are on the diagonal
          - A: (csr_pos, a_row, a_col); the upper triangle of K holds A^T
          - H: (csr_pos, hs_row, hs_col)
        """
        N, n, m = self.N, self.n, self.m

        # Work on the CPU copy of the CSR structure and upload a few packed
        # arrays: with hundreds of cones, separate tensors per cone would mean
        # thousands of small transfers.
        counts = np.diff(K_upper.indptr).astype(np.int64, copy=False)
        rows = np.repeat(np.arange(N, dtype=np.int64), counts)
        cols = K_upper.indices.astype(np.int64, copy=False)
        positions = np.arange(K_upper.nnz, dtype=np.int64)

        def upload_meta(*columns):
            if not columns or len(columns[0]) == 0:
                return None
            # One field per row, so that each field is a contiguous tensor.
            packed = np.stack(columns, axis=0).astype(np.int64, copy=False)
            return torch.as_tensor(
                np.ascontiguousarray(packed), dtype=torch.long,
                device=self.device)

        # P block. The diagonal is kept as positions: indexing with a boolean
        # mask on the GPU calls nonzero, which waits for the GPU.
        p_mask = (rows < n) & (cols < n)
        p_meta = upload_meta(
            positions[p_mask], rows[p_mask], cols[p_mask])
        self._p_csr_pos = p_meta[0]
        self._p_rows = p_meta[1]
        self._p_cols = p_meta[2]
        p_diag_local = np.flatnonzero(rows[p_mask] == cols[p_mask])
        self._p_diag_local = torch.as_tensor(
            np.ascontiguousarray(p_diag_local), dtype=torch.long,
            device=self.device)

        # A^T block in the stored upper triangle.
        a_mask = (rows < n) & (cols >= n)
        a_meta = upload_meta(
            positions[a_mask], cols[a_mask] - n, rows[a_mask])
        if a_meta is not None:
            self._a_csr_pos = a_meta[0]
            self._a_rows = a_meta[1]
            self._a_cols = a_meta[2]
        else:
            self._a_csr_pos = None

        # H entries consist of the diagonal plus upper triangles of the dense
        # SOC blocks.  Classify every entry once using a row-to-cone lookup.
        hs_mask = rows >= n
        hs_pos = positions[hs_mask]
        hs_rows = rows[hs_mask] - n
        hs_cols = cols[hs_mask] - n
        hs_meta = upload_meta(hs_pos, hs_rows, hs_cols)
        if hs_meta is None:
            self._hs_csr_pos = None
            self._hs_diag_csr_pos = None
            self._hs_diag_rows = None
            self._soc_hs_group_maps = []
            return

        self._hs_csr_pos = hs_meta[0]
        self._hs_rows = hs_meta[1]
        self._hs_cols = hs_meta[2]

        diag_mask = hs_rows == hs_cols
        diag_meta = upload_meta(hs_pos[diag_mask], hs_rows[diag_mask])
        self._hs_diag_csr_pos = diag_meta[0]
        self._hs_diag_rows = diag_meta[1]

        num_soc = len(self._soc_slices)
        row_to_cone = np.full(m, -1, dtype=np.int64)
        cone_starts = np.empty(num_soc, dtype=np.int64)
        cone_dims = np.empty(num_soc, dtype=np.int64)
        by_dim = {}
        for cone_index, soc_sl in enumerate(self._soc_slices):
            start = int(soc_sl.start)
            stop = int(soc_sl.stop)
            dim = stop - start
            cone_starts[cone_index] = start
            cone_dims[cone_index] = dim
            row_to_cone[start:stop] = cone_index
            by_dim.setdefault(dim, []).append(cone_index)

        hs_cone = row_to_cone[hs_rows]
        soc_mask = hs_cone >= 0
        soc_cones = hs_cone[soc_mask]
        soc_pos = hs_pos[soc_mask]
        soc_local_rows = hs_rows[soc_mask] - cone_starts[soc_cones]
        soc_local_cols = hs_cols[soc_mask] - cone_starts[soc_cones]
        if np.any(row_to_cone[hs_cols[soc_mask]] != soc_cones):
            raise RuntimeError('SOC KKT pattern contains cross-cone entries')

        # One map per SOC dimension: all cones of that dimension are copied
        # into the values buffer by a single kernel launch.
        self._soc_hs_group_maps = []
        for dim, members in by_dim.items():
            member_array = np.asarray(members, dtype=np.int64)
            slot_by_cone = np.full(num_soc, -1, dtype=np.int64)
            slot_by_cone[member_array] = np.arange(
                member_array.size, dtype=np.int64)
            group_mask = cone_dims[soc_cones] == dim
            group_meta = upload_meta(
                soc_pos[group_mask],
                slot_by_cone[soc_cones[group_mask]],
                soc_local_rows[group_mask],
                soc_local_cols[group_mask])
            self._soc_hs_group_maps.append((
                dim,
                tuple(int(value) for value in member_array),
                group_meta[0],
                group_meta[1],
                group_meta[2],
                group_meta[3],
            ))

    def _build_native_operator_maps(self, A_np):
        """Index maps for the products with P, A and A.T in the extension.

        Program takes the values of A in row-major order. The maps say which
        of them goes to each A entry of K and to each position of A and A.T in
        CSR form, and which stored value of P goes to each position of the
        full symmetric P in CSR form.
        """
        upper_rows = np.repeat(
            np.arange(self.N, dtype=np.int64), np.diff(self._row_ptr))
        upper_cols = self._col_idx.astype(np.int64, copy=False)

        p_mask = (upper_rows < self.n) & (upper_cols < self.n)
        p_rows = upper_rows[p_mask]
        p_cols = upper_cols[p_mask]
        p_source = np.arange(p_rows.size, dtype=np.int64)
        p_full_rows = np.concatenate((
            p_rows, p_cols[p_rows != p_cols]))
        p_full_cols = np.concatenate((
            p_cols, p_rows[p_rows != p_cols]))
        p_full_source = np.concatenate((
            p_source, p_source[p_rows != p_cols]))
        p_full_order = np.argsort(
            p_full_rows * self.n + p_full_cols, kind='stable')
        p_full_rows = p_full_rows[p_full_order]
        p_full_cols = p_full_cols[p_full_order]
        p_full_source = p_full_source[p_full_order]
        p_row_counts = np.bincount(p_full_rows, minlength=self.n)
        p_row_ptr = np.concatenate((
            np.zeros(1, dtype=np.int64), np.cumsum(p_row_counts)))

        coo = A_np.tocoo(copy=False)
        if coo.nnz:
            canonical_order = np.argsort(
                coo.row.astype(np.int64) * self.n
                + coo.col.astype(np.int64), kind='stable')
            rows = coo.row[canonical_order].astype(np.int64, copy=False)
            cols = coo.col[canonical_order].astype(np.int64, copy=False)
        else:
            rows = np.empty(0, dtype=np.int64)
            cols = np.empty(0, dtype=np.int64)

        keys = rows * self.n + cols
        if self._a_csr_pos is None:
            query_rows = np.empty(0, dtype=np.int64)
            query_cols = np.empty(0, dtype=np.int64)
        else:
            # The same positions as self._a_rows and self._a_cols, taken from
            # the CPU arrays again: reading the GPU tensors back would wait
            # for the GPU.
            mask = (upper_rows < self.n) & (upper_cols >= self.n)
            query_rows = upper_cols[mask] - self.n
            query_cols = upper_rows[mask]
        query_keys = query_rows * self.n + query_cols
        source = np.searchsorted(keys, query_keys)
        if query_keys.size and (
                np.any(source >= keys.size)
                or np.any(keys[source] != query_keys)):
            raise RuntimeError(
                'KKT A entries do not match the canonical A pattern')

        row_counts = np.bincount(rows, minlength=self.m)
        csr_row_ptr = np.concatenate((
            np.zeros(1, dtype=np.int64), np.cumsum(row_counts)))
        csr_source = np.arange(rows.size, dtype=np.int64)

        at_source = np.argsort(
            cols * self.m + rows, kind='stable').astype(
                np.int64, copy=False)
        at_counts = np.bincount(cols, minlength=self.n)
        at_row_ptr = np.concatenate((
            np.zeros(1, dtype=np.int64), np.cumsum(at_counts)))

        self._native_operator_cpu = {
            'p_csr_row_offsets': np.ascontiguousarray(
                p_row_ptr, dtype=np.int64),
            'p_csr_columns': np.ascontiguousarray(
                p_full_cols, dtype=np.int64),
            'p_csr_source': np.ascontiguousarray(
                p_full_source, dtype=np.int64),
            'a_source': np.ascontiguousarray(source, dtype=np.int64),
            'a_pattern_rows': np.ascontiguousarray(rows, dtype=np.int64),
            'a_pattern_columns': np.ascontiguousarray(cols, dtype=np.int64),
            'a_csr_row_offsets': np.ascontiguousarray(
                csr_row_ptr, dtype=np.int64),
            'a_csr_source': np.ascontiguousarray(
                csr_source, dtype=np.int64),
            'at_csr_row_offsets': np.ascontiguousarray(
                at_row_ptr, dtype=np.int64),
            'at_csr_source': np.ascontiguousarray(
                at_source, dtype=np.int64),
        }

    def _setup_cudss(self, B):
        """Upload the structure and create the extension's Program from it."""
        from grakone.core.extension import (
            load_extension,
        )

        native = load_extension()
        self._extension = native

        # cuDSS reads these arrays through raw pointers. The C++ object holds
        # the tensors, so the memory stays valid as long as it exists.
        self._row_ptr_gpu = torch.tensor(self._row_ptr, dtype=torch.int32, device=self.device)
        self._col_idx_gpu = torch.tensor(self._col_idx, dtype=torch.int32, device=self.device)
        soc_starts = torch.tensor(
            [cone.start for cone in self._soc_slices],
            dtype=torch.long, device=self.device).contiguous()
        soc_dims = torch.tensor(
            [cone.stop - cone.start for cone in self._soc_slices],
            dtype=torch.long, device=self.device).contiguous()

        # Program receives everything that depends only on the structure: the
        # cone layout, the index maps, and the full symmetric pattern of K,
        # which the residual checks multiply with.
        soc_group_starts = []
        soc_group_dims = []
        soc_csr_positions = []
        soc_cone_slots = []
        soc_local_rows = []
        soc_local_columns = []
        for (dim, positions, csr_pos, cone_slot,
             local_row, local_col) in self._soc_hs_group_maps:
            index = torch.tensor(
                positions, dtype=torch.long, device=self.device)
            soc_group_starts.append(
                soc_starts.index_select(0, index).contiguous())
            soc_group_dims.append(int(dim))
            soc_csr_positions.append(csr_pos)
            soc_cone_slots.append(cone_slot)
            soc_local_rows.append(local_row)
            soc_local_columns.append(local_col)

        upper_rows = np.repeat(
            np.arange(self.N, dtype=np.int32), np.diff(self._row_ptr))
        full_cols = [[] for _ in range(self.N)]
        full_pos = [[] for _ in range(self.N)]
        for pos, (row, col) in enumerate(zip(upper_rows, self._col_idx)):
            row = int(row)
            col = int(col)
            full_cols[row].append(col)
            full_pos[row].append(pos)
            if col != row:
                full_cols[col].append(row)
                full_pos[col].append(pos)
        full_row_ptr = [0]
        flat_cols = []
        flat_pos = []
        for row_cols, row_pos in zip(full_cols, full_pos):
            flat_cols.extend(row_cols)
            flat_pos.extend(row_pos)
            full_row_ptr.append(len(flat_cols))
        self._full_row_ptr = torch.tensor(
            full_row_ptr, dtype=torch.int32, device=self.device)
        self._full_col_idx = torch.tensor(
            flat_cols, dtype=torch.int32, device=self.device)
        self._full_value_pos = torch.tensor(
            flat_pos, dtype=torch.int32, device=self.device)

        operator_metadata = {
            'p_csr_positions': self._p_csr_pos,
            'p_rows': self._p_rows,
            'p_columns': self._p_cols,
            'a_csr_positions': (
                self._a_csr_pos if self._a_csr_pos is not None
                else torch.empty(
                    0, dtype=torch.long, device=self.device)),
            'a_rows': (
                self._a_rows if self._a_csr_pos is not None
                else torch.empty(
                    0, dtype=torch.long, device=self.device)),
            'a_columns': (
                self._a_cols if self._a_csr_pos is not None
                else torch.empty(
                    0, dtype=torch.long, device=self.device)),
        }
        operator_metadata.update({
            name: torch.as_tensor(
                value, dtype=torch.long, device=self.device).contiguous()
            for name, value in self._native_operator_cpu.items()
        })

        self._native_program = native.Program(
            self._row_ptr_gpu,
            self._col_idx_gpu,
            self.N,
            self.n,
            self.m,
            self._ci.nz,
            self._ci.nl,
            self._ci.degree,
            self._hs_csr_pos,
            self._hs_diag_csr_pos,
            self._hs_diag_rows,
            soc_starts,
            soc_dims,
            soc_group_starts,
            soc_group_dims,
            soc_csr_positions,
            soc_cone_slots,
            soc_local_rows,
            soc_local_columns,
            self._full_row_ptr,
            self._full_col_idx,
            self._full_value_pos,
            operator_metadata,
        )
        # The tape behind factor() and solve(), created on first use by
        # _ensure_native_tape. forward_hsd creates its own tape, so one made
        # here would add a symbolic analysis that nothing uses.
        self._native_cudss = None

        # Coordinates of A in row-major order, the order in which Program takes
        # the values. The problem may store A in CVXPY's column order or as a
        # dense tensor; canonical_a_values reorders it.
        self._native_a_pattern_rows = operator_metadata['a_pattern_rows']
        self._native_a_pattern_columns = operator_metadata[
            'a_pattern_columns']
        self._native_a_input_order = None
        self._native_p_input_order = None

    def _ensure_native_tape(self):
        """Create the tape behind factor() and solve() on first use."""
        if self._native_cudss is None:
            self._native_cudss = self._native_program.create_tape(
                self._values_gpu.view(self.B, self.nnz),
                self.B,
                3,
                1e-12,
            )
        return self._native_cudss

    def canonical_a_values(self, A):
        """The values of A in the row-major order Program takes."""
        from grakone.core.sparse_batched import (
            SparseBatchedA, SparseSharedA)

        rows = self._native_a_pattern_rows
        columns = self._native_a_pattern_columns
        if isinstance(A, (SparseSharedA, SparseBatchedA)):
            if self._native_a_input_order is None:
                self._native_a_input_order = torch.argsort(
                    A.rows * self.n + A.cols)
            values = A.values.index_select(
                -1, self._native_a_input_order)
        elif A.dim() == 2:
            values = A[rows, columns]
        elif A.dim() == 3:
            values = A[:, rows, columns]
        else:
            raise ValueError(
                f"unsupported A storage with logical dim {A.dim()}")
        return values.contiguous()

    def canonical_p_values(self, P):
        """The values of a sparse P in the order of the P entries of K; a dense
        P as it is."""
        from grakone.core.sparse_quadratic import SparseSharedP
        if not isinstance(P, SparseSharedP):
            return P.contiguous()
        if self._native_p_input_order is None:
            query = self._p_rows * self.n + self._p_cols
            keys = P.rows * self.n + P.cols
            order = torch.argsort(keys)
            sorted_keys = keys.index_select(0, order)
            locations = torch.searchsorted(sorted_keys, query)
            safe = locations.clamp(max=max(sorted_keys.numel() - 1, 0))
            if sorted_keys.numel() == 0 or not bool(
                    torch.equal(sorted_keys.index_select(0, safe), query)):
                raise ValueError(
                    "sparse P values do not match the KKT pattern")
            self._native_p_input_order = order.index_select(0, safe)
        return P.values.index_select(
            0, self._native_p_input_order).contiguous()

    def forward_hsd_native(self, P, q, A, b, settings,
                           prepare_backward=True, p_is_zero=False):
        """Solve a batch with the ``hsd`` method.

        The whole solve, including the centering for the backward pass, is one
        call into the extension.
        """
        guarded_steps = (int(settings.iterative_refinement_steps)
                         if settings.hsd_guarded_refinement else 0)
        options = {
            'equilibration_iterations': int(settings.equilibration_iter),
            'epsilon': float(settings.static_reg),
            'max_iterations': int(settings.max_iter),
            'tolerance_gap_abs': float(settings.tol_gap_abs),
            'tolerance_gap_rel': float(settings.tol_gap_rel),
            'tolerance_feas': float(settings.tol_feas),
            'tolerance_infeas_abs': float(settings.tol_infeas_abs),
            'tolerance_infeas_rel': float(settings.tol_infeas_rel),
            'tolerance_ktratio': float(settings.tol_ktratio),
            'step_fraction': float(settings.max_step_fraction),
            'backward_mu': float(settings.backward_mu),
            'guarded_steps': guarded_steps,
            'guarded_tolerance': float(settings.iterative_refinement_tol),
            'checkpoint_band': float(
                settings.backward_mu_checkpoint_band),
            'centering_tolerance': float(
                settings.backward_centering_tol),
            'centering_max_iterations': int(
                settings.backward_centering_max_iter),
            'centering_step_fraction': float(
                settings.backward_centering_step_fraction),
            'frozen_k_steps': int(
                settings.backward_centering_frozen_k_steps),
            'centering_kkt_refinement_steps': int(
                settings.backward_centering_kkt_refinement_steps),
            'centering_full_refinement_steps': int(
                settings.backward_centering_refinement_steps),
            'cudss_refinement_steps': 0,
            'pivot_epsilon': 1e-12,
            'keep_analysis': bool(settings.cudss_keep_analysis),
        }
        events = getattr(settings, '_hsd_events', None)
        if events is not None:
            options['ipm_end'], options['prep_end'] = events
        if getattr(settings, '_return_centered', False):
            options['return_centered'] = True
        if getattr(settings, '_soc_probe', None) is not None:
            options['soc_probe'] = settings._soc_probe
        if (prepare_backward and self._soc_slices and settings.backward_mu > 0
                and settings.hsd_soc_preparation in ("auto", "spectral")):
            options['spectral_layout'] = self._spectral_layout
            options['soc_maxrisk'] = settings.hsd_soc_preparation == "auto"
            options['spectral_refinement_steps'] = int(
                settings.hsd_spectral_refinement_steps)
            options['spectral_refinement_tolerance'] = float(
                settings.hsd_spectral_refinement_tol)
        if options['backward_mu'] == 0:
            # The adjoint is then taken at the final iterate. The main loop
            # still needs a positive target to pick an iterate by; the one it
            # picks is not used.
            options['backward_mu'] = 1e-7
            options['terminal_nt'] = True
        from grakone.core.extension import (
            load_extension,
        )
        try:
            result, tape = self._native_program.forward_hsd(
                self.canonical_p_values(P), self.canonical_a_values(A),
                q.contiguous(),
                b.contiguous(), bool(p_is_zero), options,
                bool(prepare_backward))
        except load_extension().CenteringFailure as error:
            message, failed, iterations, merit = error.args
            rows = failed.nonzero(as_tuple=False).flatten().tolist()
            listed = f"{rows[:10]}{'...' if len(rows) > 10 else ''}"
            raise CenteringFailure(
                f"{message}: {len(rows)} of {failed.numel()} batch rows "
                f"{listed}, largest residual "
                f"{float(merit[failed].max()):.3e} after {iterations} "
                "iterations", failed, iterations, merit) from None
        return dict(result), tape

    def initialize_hsd(self, prob):
        """The starting point (x, s, z, tau, kappa) of an interior-point solve.

        ``set_PA`` must have written P and A. K is factorized with H = I, one
        or two right-hand sides are solved, and every cone is shifted into its
        interior.
        """
        tape = self._ensure_native_tape()
        before = tape.stats
        result = tape.initialize_hsd(
            prob.q.contiguous(), prob.b.contiguous(), bool(prob.p_is_zero))
        after = tape.stats
        factor_delta = (
            int(after['numeric_factorizations'])
            - int(before['numeric_factorizations']))
        solve_delta = (
            int(after['solve_api_calls'])
            - int(before['solve_api_calls']))
        rhs_delta = int(after['solve_rhs']) - int(before['solve_rhs'])
        self.stats['numeric_factorizations'] += factor_delta
        self.stats['solve_api_calls'] += solve_delta
        self.stats['solve_rhs'] += rhs_delta
        self.stats['native_hsd_initialization'] = True
        self._factored = True
        return (result['x'], result['s'], result['z'],
                result['tau'], result['kappa'])


    def set_PA(self, prob, epsilon):
        """Write the P and A entries of K, which stay fixed during a solve.

        They are c · D · P · D + eps · I and E · A · D at the nonzero
        positions. The H entries are set to zero; factor() fills them at every
        iteration.

        Args:
            prob: EquilibratedConicProblem
            epsilon: regularization added to P diagonal entries
        """
        B, nnz = self.B, self.nnz
        vals = self._values_gpu.view(B, nnz)
        vals.zero_()

        # P block: c · D · P · D at its nonzero positions, plus eps on the
        # diagonal.
        p_vals = prob.kkt_P_values(self._p_rows, self._p_cols)  # (B, nnz_P)
        p_vals = p_vals.clone()
        p_vals[:, self._p_diag_local] += epsilon
        vals[:, self._p_csr_pos] = p_vals

        # A^T block: E · A · D at its nonzero positions.
        if self._a_csr_pos is not None:
            vals[:, self._a_csr_pos] = prob.kkt_A_values(self._a_rows, self._a_cols)

    def _assemble_hs(self, Hs_diag, Hs_blocks=None):
        """Fill only the H entries of K; set_PA has written the others."""
        B, nnz = self.B, self.nnz
        vals = self._values_gpu.view(B, nnz)

        if self._hs_csr_pos is not None:
            if Hs_blocks is not None:
                vals[:, self._hs_diag_csr_pos] = \
                    -Hs_diag[:, self._hs_diag_rows]

                grouped_blocks = Hs_blocks.grouped
                if len(grouped_blocks) != len(self._soc_hs_group_maps):
                    raise ValueError(
                        'SOC block groups do not match the KKT pattern')
                for packed, mapping in zip(
                        grouped_blocks, self._soc_hs_group_maps):
                    group, blocks = packed
                    (dim, positions, csr_pos, cone_slot,
                     local_r, local_c) = mapping
                    if (group.dim != dim
                            or tuple(group.positions) != positions):
                        raise ValueError(
                            'SOC block group order does not match KKT map')
                    self._extension.scatter_soc_blocks_(
                        vals, blocks, csr_pos, cone_slot,
                        local_r, local_c)
            else:
                csr_pos = self._hs_csr_pos
                hs_rows = self._hs_rows
                vals[:, csr_pos] = -Hs_diag[:, hs_rows]


    def factor(self, Hs_diag, Hs_blocks):
        """Write the H entries of K and factorize.

        ``set_PA`` must have written the P and A entries; they stay in place
        from one call to the next.

        Args:
            Hs_diag: (B, m) full diagonal of H
            Hs_blocks: SOCBlocks of the second-order cones, or None without any
        """
        started = self._profile_start()
        self._assemble_hs(Hs_diag, Hs_blocks)
        self._ensure_native_tape().factor()
        self._factored = True
        self.stats['numeric_factorizations'] += 1
        elapsed_ms = self._profile_finish(started)
        if elapsed_ms is not None:
            event = {
                'index': self.stats['numeric_factorizations'] - 1,
                'phase': self._profile_phase,
                'time_ms': elapsed_ms,
            }
            self.stats['factor_events'].append(event)
            key = f'{self._profile_phase}_factor_time_ms'
            self.stats[key] = self.stats.get(key, 0.0) + elapsed_ms

    def solve(self, rhs):
        """Solve K x = rhs on the current factors; rhs is (B, N) or
        (B, N, nrhs) and the solution has its shape. Counted as a solve of
        its own; ``solve_reuse`` counts a further solve on the same factors.
        """
        self.stats['solve_rhs'] += _logical_rhs_count(rhs)
        self.stats['solve_api_calls'] += 1
        return self._timed_solve(rhs, reuse=False)

    def _timed_solve(self, rhs, reuse):
        started = self._profile_start()
        result = self._solve_impl(rhs)
        if getattr(self, '_guarded_ir', None) is not None:
            result = self._guarded_refine(rhs, result)
        elapsed_ms = self._profile_finish(started)
        if elapsed_ms is not None:
            event = {
                'index': len(self.stats['solve_events']),
                'phase': self._profile_phase,
                'reuse': bool(reuse),
                'rhs': _logical_rhs_count(rhs),
                'time_ms': elapsed_ms,
            }
            self.stats['solve_events'].append(event)
            key = f'{self._profile_phase}_solve_time_ms'
            self.stats[key] = self.stats.get(key, 0.0) + elapsed_ms
        return result

    def _solve_impl(self, rhs):
        """Batched solve using current factorization.

        Args:
            rhs: (B, N) or (B, N, nrhs) right-hand side

        Returns:
            solution: same shape as rhs
        """
        B, N = self.B, self.N

        if rhs.dim() == 3:
            B_, N_, nrhs = rhs.shape
            if B_ != B or N_ != N:
                raise ValueError(
                    f'rhs must have shape ({B}, {N}, nrhs), got '
                    f'{tuple(rhs.shape)}')
            solution = self._ensure_native_tape().solve(
                rhs.transpose(1, 2).contiguous())
            return solution.transpose(1, 2).contiguous()

        if rhs.dim() != 2 or rhs.shape != (B, N):
            raise ValueError(
                f'rhs must have shape ({B}, {N}) or ({B}, {N}, nrhs), '
                f'got {tuple(rhs.shape)}')
        return self._ensure_native_tape().solve(
            rhs.contiguous().unsqueeze(1)).squeeze(1)

    def solve_reuse(self, rhs):
        """Another solve on the same factors, counted apart from ``solve``."""
        self.stats['solve_reuse_rhs'] += _logical_rhs_count(rhs)
        self.stats['solve_reuse_api_calls'] += 1
        return self._timed_solve(rhs, reuse=True)

    def set_solve_refinement(self, max_steps, tol):
        """Set the refinement steps and tolerance cuDSS applies in a solve."""
        # This replaces the refinement of set_guarded_refinement.
        self._guarded_ir = None
        if max_steps < 0:
            raise ValueError("cuDSS refinement max_steps must be nonnegative")
        if tol < 0:
            raise ValueError("cuDSS refinement tolerance must be nonnegative")
        self._ensure_native_tape().set_refinement(
            int(max_steps), float(tol))

    def set_guarded_refinement(self, max_steps=3, tol=1e-12,
                               use_native=True):
        """Refine every solve with up to ``max_steps`` corrections.

        A correction is kept only where it lowers the residual of K x = rhs,
        separately for each sample and right-hand side. K is the regularized
        matrix as assembled. ``use_native`` computes the residuals in the
        extension.
        """
        if max_steps < 0 or tol < 0:
            raise ValueError('Refinement limits must be nonnegative')
        self.set_solve_refinement(0, 0.0)
        self._guarded_ir = (int(max_steps), float(tol))
        rows = np.repeat(np.arange(self.N), np.diff(self._row_ptr))
        offdiag_pos = np.flatnonzero(rows != self._col_idx)
        self._matvec_rows = torch.as_tensor(
            rows, device=self.device, dtype=torch.long)
        self._matvec_cols = self._col_idx_gpu.long()
        # Positions instead of a boolean mask: indexing with a mask calls
        # nonzero, which would wait for the GPU at every residual.
        self._matvec_offdiag_pos = torch.as_tensor(
            offdiag_pos, device=self.device, dtype=torch.long)
        self._matvec_offdiag_rows = torch.as_tensor(
            rows[offdiag_pos], device=self.device, dtype=torch.long)
        self._matvec_offdiag_cols = torch.as_tensor(
            self._col_idx[offdiag_pos], device=self.device,
            dtype=torch.long)
        self._native_guarded_residual = None
        if use_native:
            from grakone.core.extension import (
                load_extension,
            )
            self._native_guarded_residual = load_extension()
        if self._native_guarded_residual is not None:
            # The full symmetric pattern in CSR form. Each entry stores the
            # position of its value in the upper triangle, so no values are
            # copied.
            full_cols = [[] for _ in range(self.N)]
            full_pos = [[] for _ in range(self.N)]
            for row in range(self.N):
                for pos in range(self._row_ptr[row], self._row_ptr[row + 1]):
                    col = int(self._col_idx[pos])
                    full_cols[row].append(col)
                    full_pos[row].append(pos)
                    if col != row:
                        full_cols[col].append(row)
                        full_pos[col].append(pos)
            row_ptr = [0]
            flat_cols = []
            flat_pos = []
            for row_cols, row_pos in zip(full_cols, full_pos):
                flat_cols.extend(row_cols)
                flat_pos.extend(row_pos)
                row_ptr.append(len(flat_cols))
            self._full_row_ptr = torch.tensor(
                row_ptr, dtype=torch.int32, device=self.device)
            self._full_col_idx = torch.tensor(
                flat_cols, dtype=torch.int32, device=self.device)
            self._full_value_pos = torch.tensor(
                flat_pos, dtype=torch.int32, device=self.device)
            # This count stays on the GPU: reading it after every correction
            # would wait for the GPU.
            self._guarded_rejected_rhs_device = torch.zeros(
                (), dtype=torch.int64, device=self.device)
            self.stats['guarded_rejected_rhs'] = \
                self._guarded_rejected_rhs_device
        self.stats['native_guarded_residual'] = bool(
            self._native_guarded_residual is not None)

    def _sparse_matvec(self, x):
        """K x for x of shape (B, N, nrhs), from the stored upper triangle."""
        values = self._values_gpu.view(self.B, self.nnz)
        rows, cols = self._matvec_rows, self._matvec_cols
        offdiag_pos = self._matvec_offdiag_pos
        out = torch.zeros_like(x)
        out.scatter_add_(
            1,
            rows[None, :, None].expand(self.B, -1, x.shape[2]),
            values[:, :, None] * x[:, cols, :],
        )
        out.scatter_add_(
            1,
            self._matvec_offdiag_cols[None, :, None].expand(
                self.B, -1, x.shape[2]),
            values[:, offdiag_pos, None]
            * x[:, self._matvec_offdiag_rows, :],
        )
        return out

    def _guarded_residual_and_error(self, rhs, solution):
        """Return ``rhs - K*solution`` and its per-RHS infinity norm."""
        native = getattr(self, '_native_guarded_residual', None)
        if native is not None:
            residual, error = native.guarded_residual(
                self._values_gpu.view(self.B, self.nnz),
                self._full_row_ptr, self._full_col_idx,
                self._full_value_pos, rhs.contiguous(),
                solution.contiguous())
            self.stats['native_guarded_residual_calls'] = (
                self.stats.get('native_guarded_residual_calls', 0) + 1)
            return residual, error
        residual = rhs - self._sparse_matvec(solution)
        return residual, residual.abs().amax(1)

    def _guarded_refine(self, rhs, initial):
        max_steps, tolerance = self._guarded_ir
        squeeze = rhs.ndim == 2
        right_hand_side = rhs.unsqueeze(2) if squeeze else rhs
        solution = initial.unsqueeze(2) if squeeze else initial
        residual, error = self._guarded_residual_and_error(
            right_hand_side, solution)
        threshold = (
            1e-12 + tolerance * right_hand_side.abs().amax(1))
        active = torch.isfinite(error) & (error > threshold)
        self.stats['guarded_solve_calls'] = (
            self.stats.get('guarded_solve_calls', 0) + 1)
        device_count = (
            right_hand_side.is_cuda
            and getattr(self, '_native_guarded_residual', None) is not None)
        for _ in range(max_steps):
            nrhs = solution.shape[2]
            active_column = None
            if nrhs == 1:
                if not bool(active.any()):
                    break
                active_rhs_count = 1
            else:
                # Whether any correction is needed has to be read from the GPU
                # anyway. Reading it per right-hand side lets a column that
                # needs none be left out of the solve.
                active_columns = active.any(dim=0).tolist()
                active_indices = [
                    index for index, value in enumerate(active_columns)
                    if value]
                if not active_indices:
                    break
                active_rhs_count = len(active_indices)
                if active_rhs_count == 1:
                    active_column = active_indices[0]

            if active_column is None:
                correction_rhs = torch.where(
                    active[:, None, :], residual, torch.zeros_like(residual))
                correction = self._solve_impl(correction_rhs)
                issued_rhs_count = nrhs
            else:
                selected_residual = residual[:, :, active_column]
                correction_rhs = torch.where(
                    active[:, active_column].unsqueeze(1),
                    selected_residual, torch.zeros_like(selected_residual))
                selected_correction = self._solve_impl(correction_rhs)
                correction = torch.zeros_like(residual)
                correction[:, :, active_column] = selected_correction
                self.stats['guarded_compacted_rhs'] = (
                    self.stats.get('guarded_compacted_rhs', 0)
                    + nrhs - active_rhs_count)
                issued_rhs_count = active_rhs_count
            self.stats['guarded_correction_calls'] = (
                self.stats.get('guarded_correction_calls', 0) + 1)
            self.stats['guarded_correction_rhs'] = (
                self.stats.get('guarded_correction_rhs', 0)
                + issued_rhs_count)
            candidate = solution + correction
            candidate_residual, candidate_error = \
                self._guarded_residual_and_error(
                    right_hand_side, candidate)
            improved = (
                active & torch.isfinite(candidate_error)
                & (candidate_error < error))
            rejected = (active & ~improved).sum()
            if device_count:
                self._guarded_rejected_rhs_device.add_(rejected)
            else:
                self.stats['guarded_rejected_rhs'] = (
                    self.stats.get('guarded_rejected_rhs', 0)
                    + int(rejected))
            solution = torch.where(
                improved[:, None, :], candidate, solution)
            residual = torch.where(
                improved[:, None, :], candidate_residual, residual)
            error = torch.where(improved, candidate_error, error)
            active = improved & (error > threshold)
        return solution.squeeze(2) if squeeze else solution

    def __del__(self):
        """Clean up cuDSS resources."""
        try:
            # Dropping the C++ tape releases its cuDSS objects.
            self._native_cudss = None
        except Exception:
            pass


def _logical_rhs_count(rhs):
    return int(rhs.shape[2]) if rhs.dim() == 3 else 1
