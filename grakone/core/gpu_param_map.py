"""The parameter map on the GPU: from CVXPY parameters to q, A and b, and from
the gradients in q, A and b back to the parameters.

It does what CVXPY's apply_parameters and apply_param_jac do on the CPU.
CVXPY's conic compiler stores two affine mappings:
  q:         (n+1, p+1) sparse — maps param_vec to objective c (+ offset d)
  reduced_A: (nnz_A, p+1) sparse — maps param_vec to nonzero entries of [A|b]

Then [A|b] is reconstructed from the nnz_A values via CSC index arrays (indices, indptr).

This module copies both maps to the GPU once and applies them there as sparse
products.

Usage:
    gpm = GPUParamMap(compiler, param_ids, param_order, device='cuda:0')
    c_batch, A, b_batch, P = gpm.forward_batch(params_list, batch_sizes, batch_size)
    grad_params = gpm.backward_batch(dc, dA, db, batch_size, batch_sizes)
"""

import numpy as np
import torch
from scipy import sparse as sp

from grakone.core.sparse_batched import SparseBatchedA, SparseSharedA
from grakone.core.sparse_quadratic import SparseSharedP


def _torch_csr(matrix, *, dtype, device):
    """Copy a scipy sparse matrix to the device in CSR form."""
    matrix = matrix.tocsr(copy=True)
    matrix.eliminate_zeros()
    return torch.sparse_csr_tensor(
        torch.as_tensor(matrix.indptr, dtype=torch.long, device=device),
        torch.as_tensor(matrix.indices, dtype=torch.long, device=device),
        torch.as_tensor(matrix.data, dtype=dtype, device=device),
        size=matrix.shape, dtype=dtype, device=device)


class GPUParamMap:
    """Pre-computed GPU tensors for parameter-to-conic mapping."""

    def __init__(self, compiler, param_ids, param_order, device='cuda',
                 dtype=torch.float64, P_override=None):
        self.param_ids = param_ids
        self.param_order = param_order
        # Keep the index. A bare 'cuda' names whichever GPU is current when
        # a tensor is created, which need not stay the one this map is on.
        device = torch.device(device)
        if device.type == 'cuda' and device.index is None:
            device = torch.device('cuda', torch.cuda.current_device())
        self.device = device
        self.dtype = dtype

        # The map to q: c = q[:-1] @ param_vec. It is very sparse, so it and
        # its transpose are stored in CSR form.
        q_map = compiler.q[:compiler.q.shape[0] - 1, :].tocsr()
        self.n = q_map.shape[0]
        self.p = q_map.shape[1]
        self.q_gpu = _torch_csr(q_map, dtype=dtype, device=device)
        self.q_gpu_t = _torch_csr(
            q_map.transpose(), dtype=dtype, device=device)
        self.q_map_nnz = int(q_map.count_nonzero())

        # Extract reduced_A: (nnz_A, p+1)
        compiler.reduced_A.cache(keep_zeros=True)
        rm = compiler.reduced_A.reduced_mat  # CSR (nnz_A, p+1)
        self.reduced_A_gpu = _torch_csr(rm, dtype=dtype, device=device)
        self.reduced_A_gpu_t = _torch_csr(
            rm.transpose(), dtype=dtype, device=device)
        self.reduced_A_map_nnz = int(rm.count_nonzero())
        self.nnz_A = rm.shape[0]

        # Index arrays for reconstructing [A|b] from flat values
        pdi = compiler.reduced_A.problem_data_index
        if pdi is not None:
            indices, indptr, shape = pdi
            self.recon_indices = torch.tensor(indices, dtype=torch.long, device=device)  # row indices
            self.recon_indptr = torch.tensor(indptr, dtype=torch.long, device=device)    # col pointers
            self.recon_shape = shape  # (n_constr, n_var+1)
        else:
            self.recon_indices = None
            self.recon_shape = None

        self.m = self.recon_shape[0] if self.recon_shape else rm.shape[0]  # n_constr
        self.var_len = compiler.reduced_A.var_len  # n_var (should == self.n)

        # Parameter layout: param_id → (col_start, size)
        self.param_layout = {}
        for pid, po in zip(param_ids, param_order):
            col = compiler.param_id_to_col[pid]
            size = compiler.param_id_to_size[pid]
            self.param_layout[pid] = (col, size, po.shape)

        self.const_col = compiler.param_id_to_col.get(-1, self.p - 1)

        # Extract P (quadratic cost) — shared, doesn't depend on params.
        # Prefer P_override when available: for CVXPY/SCS the compiled
        # ParamConeProg may drop P from apply_parameters even though
        # get_problem_data(..., use_quad_obj=True) still carries it in data['P'].
        P0 = P_override
        if P0 is None:
            dummy_params = {pid: np.zeros(po.shape) if po.ndim > 0 else np.array(0.0)
                            for pid, po in zip(param_ids, param_order)}
            _, P0, _, _ = compiler.apply_parameters(dummy_params, keep_zeros=True)
        if P0 is not None and sp.issparse(P0):
            self.p_is_zero = P0.count_nonzero() == 0
            self.P_gpu = (torch.empty(0, dtype=dtype, device=device)
                          if self.p_is_zero else
                          SparseSharedP.from_scipy(
                              P0, self.n, dtype=dtype, device=device))
        elif P0 is not None and hasattr(P0, 'shape') and len(P0.shape) == 2:
            P0_array = np.asarray(P0)
            self.p_is_zero = not np.count_nonzero(P0_array)
            self.P_gpu = (torch.empty(0, dtype=dtype, device=device)
                          if self.p_is_zero else
                          SparseSharedP.from_scipy(
                              P0_array, self.n, dtype=dtype, device=device))
        else:
            self.p_is_zero = True
            # P is zero: an empty tensor of the right dtype and device stands
            # for it, instead of n-by-n zeros.
            self.P_gpu = torch.empty(0, dtype=dtype, device=device)

        # A, kept after the first call if it does not depend on the parameters
        self._A_sparse_cached = None
        self._A_static_values = None
        self._A_static_rows = None
        self._A_static_cols = None

        # The backward pass computes
        #   dparam_vec = q.T @ dc + reduced_A.T @ delAb,
        # where delAb[k] is the gradient in the k-th stored entry of [A|b]:
        # dA[row_k, col_k], or db[row_k] when col_k is the last column.

        # Precompute: for each nonzero k in reduced_A, what (row, col) in [A|b]?
        if self.recon_indices is not None:
            # CSC format: indptr gives column boundaries
            # Column j contains indices[indptr[j]:indptr[j+1]]
            row_in_Ab = []  # row index in [A|b] for each nnz
            col_in_Ab = []  # col index in [A|b] for each nnz
            indptr_np = indptr
            indices_np = indices
            for j in range(len(indptr_np) - 1):
                start, end = indptr_np[j], indptr_np[j + 1]
                for k in range(start, end):
                    row_in_Ab.append(indices_np[k])
                    col_in_Ab.append(j)
            self.nnz_row = torch.tensor(row_in_Ab, dtype=torch.long, device=device)
            self.nnz_col = torch.tensor(col_in_Ab, dtype=torch.long, device=device)
            # Mask: which nnz entries are in A (col < n_var) vs b (col == n_var)
            self.nnz_is_A = self.nnz_col < self.var_len
            self.nnz_is_b = ~self.nnz_is_A

            # Whether A depends on the parameters decides if it is stored once
            # or per sample. Its gradient is computed either way.
            a_mask_cpu = np.asarray(col_in_Ab) < self.var_len
            parameter_columns = np.asarray([
                column for column in range(self.p)
                if column != self.const_col], dtype=np.int64)
            a_param_part = rm[a_mask_cpu, :][:, parameter_columns]
            self.a_depends_on_params = bool(
                a_param_part.nnz
                and np.any(np.abs(a_param_part.data) > 1e-12))

    def _build_param_vec_batch(self, params, batch_sizes, batch_size):
        """Build (B, p+1) param_vec tensor on GPU."""
        param_vec = torch.zeros(batch_size, self.p, dtype=self.dtype, device=self.device)
        # Set constant offset
        param_vec[:, self.const_col] = 1.0

        for k, (pid, po) in enumerate(zip(self.param_ids, self.param_order)):
            col, size, shape = self.param_layout[pid]
            p_tensor = params[k].to(dtype=self.dtype, device=self.device)
            # Multi-dimensional parameters are flattened in Fortran order;
            # for 1D parameters (most common) there is no difference.
            if batch_sizes[k] == 0:
                # One value shared by the whole batch: flatten it once, then
                # broadcast. It does not hold batch_size copies.
                if po.ndim > 1:
                    vals = p_tensor.reshape(*shape).permute(
                        *range(po.ndim - 1, -1, -1)).reshape(1, -1)
                else:
                    vals = p_tensor.reshape(1, -1)
                vals = vals.expand(batch_size, -1)
            elif po.ndim > 1:
                vals = p_tensor.reshape(batch_size, *shape).permute(
                    0, *range(po.ndim, 0, -1)).reshape(batch_size, -1)
            else:
                vals = p_tensor.reshape(batch_size, -1)
            param_vec[:, col:col + size] = vals

        return param_vec

    def forward_batch(self, params, batch_sizes, batch_size):
        """GPU-batched forward: params → (c_batch, A, b_batch, P).

        Args:
            params: list of torch tensors (one per CVXPY parameter)
            batch_sizes: array, 0 for non-batched params, B for batched
            batch_size: int

        Returns:
            c_batch: (B, n) objective coefficients
            A: (m, n) constraint matrix (shared across batch if A doesn't depend on params)
            b_batch: (B, m) constraint RHS
            P: (n, n) quadratic cost (shared)
        """
        param_vec = self._build_param_vec_batch(params, batch_sizes, batch_size)  # (B, p+1)

        # c_batch = param_vec @ q.T, evaluated as sparse(q) @ dense(params.T)
        c_batch = torch.sparse.mm(self.q_gpu, param_vec.T).T

        # The entries of A and b in the same way; both may differ per sample.
        flat_data = torch.sparse.mm(
            self.reduced_A_gpu, param_vec.T).T

        # Reconstruct A and b from flat_data using CSC indices
        if self.recon_indices is not None:
            # b: entries where col == n_var (last column of [A|b])
            # A: entries where col < n_var
            b_batch = torch.zeros(batch_size, self.m, dtype=self.dtype, device=self.device)
            b_batch.scatter_add_(1,
                                 self.nnz_row[self.nnz_is_b].unsqueeze(0).expand(batch_size, -1),
                                 flat_data[:, self.nnz_is_b])

            # A: kept after the first call if it does not depend on parameters.
            if self.a_depends_on_params:
                self._A_varies = True
            elif self._A_static_values is None:
                A_indices = self.nnz_row[self.nnz_is_A]
                A_cols = self.nnz_col[self.nnz_is_A]
                A_vals = flat_data[0, self.nnz_is_A]
                # Zero entries of a fixed A are left out of the KKT pattern.
                nonzero = A_vals != 0
                self._A_static_values = A_vals[nonzero].contiguous()
                self._A_static_rows = A_indices[nonzero].contiguous()
                self._A_static_cols = A_cols[nonzero].contiguous()
                self._A_varies = False

            if self._A_varies:
                a_values_sparse = flat_data[:, self.nnz_is_A].contiguous()  # (B, nnz_A)
                a_rows = self.nnz_row[self.nnz_is_A]                         # (nnz_A,)
                a_cols = self.nnz_col[self.nnz_is_A]                         # (nnz_A,)
                # One sparsity pattern, with values for every sample.
                A_out = SparseBatchedA(
                    values=a_values_sparse, rows=a_rows, cols=a_cols,
                    m=self.m, n=self.var_len,
                )
                return c_batch, A_out, b_batch, self.P_gpu
            else:
                if self._A_sparse_cached is None:
                    self._A_sparse_cached = SparseSharedA(
                        values=self._A_static_values,
                        rows=self._A_static_rows,
                        cols=self._A_static_cols,
                        m=self.m, n=self.var_len)
                return (c_batch, self._A_sparse_cached, b_batch,
                        self.P_gpu)
        else:
            raise NotImplementedError("No reconstruction index — not yet supported")

    def backward_batch(self, dc, dA_sparse_vals, db, batch_size, batch_sizes):
        """GPU-batched backward: (dc, dA_sparse, db) → parameter gradients.

        Args:
            dc: (B, n) gradient w.r.t. c
            dA_sparse_vals: (B, nnz_A_count) — only the nonzero dA entries at
                positions (nnz_row[nnz_is_A], nnz_col[nnz_is_A]). Pass None
                if A doesn't depend on params.
            db: (B, m) gradient w.r.t. b

        Returns:
            list of gradient tensors, one per parameter
        """
        dparam_vec = torch.sparse.mm(self.q_gpu_t, dc.T).T

        delAb = torch.zeros(batch_size, self.nnz_A, dtype=self.dtype, device=self.device)

        if dA_sparse_vals is not None:
            delAb[:, self.nnz_is_A] = dA_sparse_vals

        b_rows = self.nnz_row[self.nnz_is_b]
        delAb[:, self.nnz_is_b] = db[:, b_rows]

        # dparam_vec += delAb @ reduced_A, with the transpose in CSR form.
        dparam_vec += torch.sparse.mm(
            self.reduced_A_gpu_t, delAb.T).T

        # Split into one gradient per parameter.
        grads = []
        for k, (pid, po) in enumerate(zip(self.param_ids, self.param_order)):
            col, size, shape = self.param_layout[pid]
            g = dparam_vec[:, col:col + size]  # (B, param_size)

            # Handle Fortran order reshape for multi-dim params
            if po.ndim > 1:
                g = g.reshape(batch_size, *shape[::-1]).permute(
                    0, *range(po.ndim, 0, -1))

            # Handle batch aggregation for non-batched params
            if batch_sizes[k] == 0:
                g = g.sum(dim=0)
            else:
                g = g.reshape((batch_size,) + tuple(shape))

            grads.append(g)

        return grads
