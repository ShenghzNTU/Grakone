"""Ruiz equilibration for the conic program.

Iteratively balances row/column norms of [P; A]. For SOC cones, uses uniform
scaling within each cone. Always returns d (B, n) and e (B, m), one row per
sample.

The result is an EquilibratedConicProblem: the data (P, q, A, b) with the
diagonal scalings (d, e, c). Its methods compute matrix products and KKT
entries whether P and A are shared by the batch (2D) or given per sample (3D).

A shared dense matrix stays two-dimensional. The constraint matrix of a
compiled CVXPY problem stays sparse, as a ``SparseSharedA`` or
``SparseBatchedA``.
"""
import torch
from dataclasses import dataclass
from typing import Union
from grakone.core.sparse_batched import SparseBatchedA, SparseSharedA


def _native_ruiz_metadata(ci, device):
    """First row and dimension of every SOC, on ``device``; cached."""
    cache = getattr(ci, "_native_ruiz_metadata_cache", None)
    if cache is None:
        cache = {}
        setattr(ci, "_native_ruiz_metadata_cache", cache)
    key = str(torch.device(device))
    metadata = cache.get(key)
    if metadata is None:
        slices = ci.soc_slices
        starts = torch.tensor(
            [cone_slice.start for cone_slice in slices], dtype=torch.long,
            device=device).contiguous()
        dims = torch.tensor(
            [cone_slice.stop - cone_slice.start for cone_slice in slices],
            dtype=torch.long, device=device).contiguous()
        metadata = (starts, dims)
        cache[key] = metadata
    return metadata


def _native_ruiz_module(device):
    if torch.device(device).type != "cuda":
        return None
    from grakone.core.extension import (
        load_extension)
    return load_extension()


# ───────────────────────────────────────────────────────────────────────────
# EquilibratedConicProblem
# ───────────────────────────────────────────────────────────────────────────

@dataclass
class EquilibratedConicProblem:
    """Equilibrated conic program: (P, q, A, b) with diagonal scalings (d, e, c).

    Math (the equivalent equilibrated problem):
        min  (1/2) c · x^T (D P D) x + c · (D q)^T x
        s.t. (E A D) x + s = E b,  s in K
    where D = diag(d), E = diag(e), and c is the cost scaling.

    Back to the original problem:
        x_orig = D x_eq, s_orig = s_eq / e, z_orig = e * z_eq / c

    q and b are stored scaled, P and A as given; the methods below apply the
    scalings to them.
        P: (n, n) if the batch shares it, (B, n, n) if given per sample
        A: one of four storage modes:
            - (m, n) torch.Tensor, shared
            - SparseSharedA, shared
            - (B, m, n) torch.Tensor, per sample
            - SparseBatchedA, per sample with one sparsity pattern
        q: (B, n), scaled by c · D
        b: (B, m), scaled by E
        d: (B, n) column scaling
        e: (B, m) row scaling
        c: (B,)   cost scaling
    """
    P: torch.Tensor
    A: Union[torch.Tensor, SparseSharedA, SparseBatchedA]
    q: torch.Tensor
    b: torch.Tensor
    d: torch.Tensor
    e: torch.Tensor
    c: torch.Tensor
    p_is_zero: bool = False

    def __post_init__(self):
        # Cache of _get_sparse_a_lookup: (id(a_rows), id(a_cols)) → the index
        # into self.A.values of each requested (row, col). Empty for a dense A.
        self._sparse_lookup_cache: dict = {}

    @property
    def p_is_2d(self) -> bool:
        """True if P is 2D shared (use GEMM); False if 3D per-sample (use bmm)."""
        return self.P.dim() == 2

    @property
    def a_is_2d(self) -> bool:
        """True if A is a dense 2D shared tensor (use GEMM)."""
        return isinstance(self.A, torch.Tensor) and self.A.dim() == 2

    @property
    def a_is_sparse_shared(self) -> bool:
        """True if A is a shared sparse matrix (use CSR SpMM)."""
        return isinstance(self.A, SparseSharedA)

    @property
    def a_is_3d(self) -> bool:
        """True if A is dense 3D per-sample (use bmm)."""
        return isinstance(self.A, torch.Tensor) and self.A.dim() == 3

    @property
    def a_is_sparse_batched(self) -> bool:
        """True if A is stored as a SparseBatchedA wrapper (use scatter ops)."""
        return isinstance(self.A, SparseBatchedA)

    @property
    def a_is_sparse(self) -> bool:
        return isinstance(self.A, (SparseSharedA, SparseBatchedA))

    @property
    def is_shared(self) -> bool:
        """True if both P and A are shared by the batch."""
        return self.p_is_2d and (self.a_is_2d or self.a_is_sparse_shared)

    @property
    def n(self) -> int:
        return self.P.shape[-1]

    @property
    def m(self) -> int:
        return self.A.shape[-2]

    @property
    def B(self) -> int:
        return self.q.shape[0]

    # ───────────────────────────────────────────────────────────────────────
    # Products with the scaled P and A
    # ───────────────────────────────────────────────────────────────────────

    def Px(self, x: torch.Tensor) -> torch.Tensor:
        """Compute (c · D P D) @ x_b for each batch element b. Returns (B, n).

        Math: c · D P D · x = c · d · (P · (d · x))
        """
        if self.p_is_zero:
            return torch.zeros_like(x)
        Dx = self.d * x
        if self.p_is_2d:
            PDx = (self.P @ Dx.T).T  # (B, n) — single GEMM
        else:
            PDx = torch.bmm(self.P, Dx.unsqueeze(2)).squeeze(2)  # bmm
        return self.c.unsqueeze(1) * self.d * PDx

    def Ax(self, x: torch.Tensor) -> torch.Tensor:
        """Compute (E A D) @ x_b for each batch element b. Returns (B, m)."""
        Dx = self.d * x
        if self.a_is_2d:
            ADx = (self.A @ Dx.T).T
        elif self.a_is_sparse_shared:
            ADx = torch.sparse.mm(self.A.csr_tensor(), Dx.T).T
        elif self.a_is_3d:
            ADx = torch.bmm(self.A, Dx.unsqueeze(2)).squeeze(2)
        else:  # sparse batched
            sa: SparseBatchedA = self.A
            B = self.B
            # Per-nnz product: A.values[b, k] * Dx[b, cols[k]] → (B, nnz)
            prods = sa.values * Dx[:, sa.cols]
            ADx = torch.zeros(B, sa.m, dtype=Dx.dtype, device=Dx.device)
            ADx.scatter_add_(1, sa.rows.unsqueeze(0).expand(B, -1), prods)
        return self.e * ADx

    def ATz(self, z: torch.Tensor) -> torch.Tensor:
        """Compute (E A D)^T @ z_b = (D A^T E) @ z_b. Returns (B, n)."""
        Ez = self.e * z
        if self.a_is_2d:
            AtEz = (self.A.T @ Ez.T).T
        elif self.a_is_sparse_shared:
            AtEz = torch.sparse.mm(
                self.A.transpose_csr_tensor(), Ez.T).T
        elif self.a_is_3d:
            AtEz = torch.bmm(self.A.transpose(-1, -2), Ez.unsqueeze(2)).squeeze(2)
        else:  # sparse batched
            sa: SparseBatchedA = self.A
            B = self.B
            # Per-nnz product: A.values[b, k] * Ez[b, rows[k]] → (B, nnz)
            prods = sa.values * Ez[:, sa.rows]
            AtEz = torch.zeros(B, sa.n, dtype=Ez.dtype, device=Ez.device)
            AtEz.scatter_add_(1, sa.cols.unsqueeze(0).expand(B, -1), prods)
        return self.d * AtEz

    # ───────────────────────────────────────────────────────────────────────
    # KKT assembly helpers (for the cuDSS KKT solver)
    # ───────────────────────────────────────────────────────────────────────

    def kkt_P_values(self, p_rows: torch.Tensor, p_cols: torch.Tensor) -> torch.Tensor:
        """Compute (c · D P D)[p_rows[k], p_cols[k]] for k = 0..nnz_P-1.

        Returns (B, nnz_P). Used by KKT solvers to fill the P-block of K.
        eps regularization is added by caller (only on diagonal entries).
        """
        if self.p_is_zero:
            return torch.zeros(
                self.B, p_rows.numel(), dtype=self.q.dtype,
                device=self.q.device)
        if self.p_is_2d:
            P_at_pos = self.P[p_rows, p_cols]            # (nnz_P,) — 1D index
        else:
            P_at_pos = self.P[:, p_rows, p_cols]         # (B, nnz_P) — 2D index
        d_rows = self.d[:, p_rows]                       # (B, nnz_P)
        d_cols = self.d[:, p_cols]
        return self.c.unsqueeze(1) * d_rows * P_at_pos * d_cols

    def kkt_A_values(self, a_rows: torch.Tensor, a_cols: torch.Tensor) -> torch.Tensor:
        """Compute (E A D)[a_rows[k], a_cols[k]] for k = 0..nnz_A-1.

        Returns (B, nnz_A). Used by KKT solvers to fill the A-block of K.
        """
        if self.a_is_2d:
            A_at_pos = self.A[a_rows, a_cols]
        elif self.a_is_sparse_shared:
            sparse_idx = self._get_sparse_a_lookup(a_rows, a_cols)
            A_at_pos = self.A.values[sparse_idx]
        elif self.a_is_3d:
            A_at_pos = self.A[:, a_rows, a_cols]
        else:  # sparse batched
            sparse_idx = self._get_sparse_a_lookup(a_rows, a_cols)
            A_at_pos = self.A.values[:, sparse_idx]   # (B, nnz_A)
        e_rows = self.e[:, a_rows]
        d_cols = self.d[:, a_cols]
        return e_rows * A_at_pos * d_cols

    def _get_sparse_a_lookup(self, a_rows: torch.Tensor, a_cols: torch.Tensor) -> torch.Tensor:
        """For a sparse A: the index into self.A.values of each requested entry
        (a_rows[k], a_cols[k]).

        The KKT solver asks in the CSR order of K, which is generally a
        permutation of the order of self.A. The answer is cached by the
        identity of the two index tensors.
        """
        sa = self.A
        cache_key = (id(a_rows), id(a_cols))
        cached = self._sparse_lookup_cache.get(cache_key)
        if cached is not None:
            return cached

        # Search among the stored entries: a dense table of positions takes
        # m*n entries, which can be 25 million for 15 thousand nonzeros.
        n = sa.n
        device = sa.values.device
        sa_flat = sa.rows * n + sa.cols                              # (sa.nnz,)
        sorted_flat, order = torch.sort(sa_flat)
        query_flat = a_rows * n + a_cols                              # (nnz_query,)
        if sorted_flat.numel() == 0:
            if query_flat.numel() == 0:
                sparse_idx = torch.empty_like(query_flat)
                self._sparse_lookup_cache[cache_key] = sparse_idx
                return sparse_idx
            raise RuntimeError(
                "kkt_A_values requested entries from an empty sparse A")
        positions = torch.searchsorted(sorted_flat, query_flat)
        in_range = positions < sorted_flat.numel()
        safe_positions = positions.clamp(max=max(sorted_flat.numel() - 1, 0))
        found = in_range & (sorted_flat[safe_positions] == query_flat)
        if not bool(found.all()):
            n_missing = int((~found).sum().item())
            raise RuntimeError(
                f"kkt_A_values: {n_missing}/{query_flat.numel()} requested "
                f"(row, col) positions are not in the sparse A pattern. "
                f"This means the K-matrix structure was built from a different "
                f"sparsity pattern than the one in self.A."
            )
        sparse_idx = order[safe_positions]
        self._sparse_lookup_cache[cache_key] = sparse_idx
        return sparse_idx

    # ───────────────────────────────────────────────────────────────────────
    # Backward unscaling
    # ───────────────────────────────────────────────────────────────────────

    def unscale_grad(self, lam_x: torch.Tensor, lam_z: torch.Tensor,
                     out_dtype: torch.dtype):
        """Gradients in the original q and b from the adjoint solution
        (lam_x, lam_z) of the equilibrated problem.

        Returns (dl_dq, dl_db), of shapes (B, n) and (B, m).

        Math:
            dl/dq_orig = -lam_x · d · c
            dl/db_orig = lam_z · e
        """
        dl_dq = (-lam_x * self.d.double() * self.c.double().unsqueeze(1)).to(out_dtype)
        dl_db = (lam_z * self.e.double()).to(out_dtype)
        return dl_dq, dl_db


# ───────────────────────────────────────────────────────────────────────────
# Ruiz equilibration
# ───────────────────────────────────────────────────────────────────────────

def ruiz_equilibrate(P, q_batch, A, b_batch, ci, max_iter=10,
                     p_is_zero=None) -> EquilibratedConicProblem:
    """Apply Ruiz equilibration to (P, q_batch, A, b_batch).

    When the whole batch shares P and A (both 2D), one d, e and c are used for
    all samples (see ``_ruiz_shared``). When P or A is given per sample (3D),
    every sample gets its own. Either way they are returned as (B, n), (B, m)
    and (B,).

    Args:
        P: (n, n) shared or (B, n, n) per-sample
        q_batch: (B, n)
        A: (m, n) shared or (B, m, n) per-sample
        b_batch: (B, m)
        ci: ConeInfo
        max_iter: Ruiz iterations
    """
    if p_is_zero is None:
        # The CVXPY layer knows whether P is zero and passes it. For other
        # callers it is checked here, once per solve.
        p_is_zero = not bool(torch.count_nonzero(P))
    else:
        p_is_zero = bool(p_is_zero)
    if P.dim() == 2 and A.dim() == 2:
        return _ruiz_shared(
            P, q_batch, A, b_batch, ci, max_iter, p_is_zero)
    return _ruiz_per_sample(
        P, q_batch, A, b_batch, ci, max_iter, p_is_zero)


def _ruiz_shared(P, q_batch, A, b_batch, ci, max_iter, p_is_zero):
    """Ruiz equilibration when the whole batch shares P and A.

    d, e and c are the same for every sample, so all matrix operations are 2D.
    Each iteration divides the columns of [P; A] and the rows of A by the
    square root of their largest absolute value.

    c divides the cost by the larger of the mean column norm of P and the norm
    of q. For q it takes the mean over the batch of the largest |q|, which one
    unusual sample moves less than it would a maximum. c affects the
    conditioning and the number of iterations, not the solution.

    d, e and c are expanded to (B, n), (B, m) and (B,) for the result.
    """
    n = P.shape[0]
    m = A.shape[0]
    device, dtype = P.device, P.dtype
    B = q_batch.shape[0]

    MIN_SCALE = 1e-4
    MAX_SCALE = 1e+4
    EPS_DENOM = torch.tensor(1e-6, device=device, dtype=dtype)

    d = torch.ones(n, device=device, dtype=dtype)
    e = torch.ones(m, device=device, dtype=dtype)
    c_scale = torch.tensor(1.0, device=device, dtype=dtype)

    P_work = None if p_is_zero else P.clone()  # (n, n)
    sparse_shared = isinstance(A, SparseSharedA)
    native = _native_ruiz_module(device)
    if sparse_shared and native is not None:
        # The extension runs all iterations of the loop below in one call.
        starts, dims = _native_ruiz_metadata(ci, device)
        d, e, c_native, q_eq, b_eq = native.ruiz_shared_sparse(
            P.contiguous(), A.values.contiguous(), A.rows.contiguous(),
            A.cols.contiguous(), q_batch.contiguous(), b_batch.contiguous(),
            starts, dims, m, n, max_iter, MIN_SCALE, MAX_SCALE, p_is_zero)
        return EquilibratedConicProblem(
            P=P, A=A, q=q_eq, b=b_eq,
            d=d.unsqueeze(0).expand(B, -1).contiguous(),
            e=e.unsqueeze(0).expand(B, -1).contiguous(),
            c=c_native.expand(B).contiguous(), p_is_zero=p_is_zero)
    # For a sparse A only the values of its nonzeros are scaled.
    A_work = A.values.clone() if sparse_shared else A.clone()
    q_eq = q_batch.clone()   # (B, n)
    b_eq = b_batch.clone()   # (B, m)

    for _ in range(max_iter):
        # Largest absolute value in each column of [P; A].
        if sparse_shared:
            a_col_norms = torch.zeros(
                n, dtype=dtype, device=device).scatter_reduce_(
                    0, A.cols, A_work.abs(), reduce='amax',
                    include_self=True)
        else:
            a_col_norms = A_work.abs().amax(dim=0)
        col_norms = (a_col_norms if p_is_zero else
                     torch.maximum(P_work.abs().amax(dim=0), a_col_norms))
        col_norms = col_norms.clamp(min=1e-12)
        d_step = 1.0 / col_norms.sqrt()
        d_step = d_step.clamp(min=MIN_SCALE / d, max=MAX_SCALE / d)

        # Largest absolute value in each row of A.
        if sparse_shared:
            row_norms = torch.zeros(
                m, dtype=dtype, device=device).scatter_reduce_(
                    0, A.rows, A_work.abs(), reduce='amax',
                    include_self=True)
        else:
            row_norms = A_work.abs().amax(dim=1)
        e_step = torch.ones(m, device=device, dtype=dtype)
        nonzero = row_norms > 1e-12
        e_step[nonzero] = 1.0 / row_norms[nonzero].sqrt()
        e_step = e_step.clamp(min=MIN_SCALE / e, max=MAX_SCALE / e)

        # One scale per SOC: the geometric mean over its nonzero rows, or 1
        # when it has none.
        if native is not None and ci.soc_dims:
            starts, dims = _native_ruiz_metadata(ci, device)
            native.soc_ruiz_geomean_(
                e_step.contiguous(), nonzero.contiguous(), starts, dims)
        else:
            for sl in ci.soc_slices:
                vals = e_step[sl]
                nz_bool = nonzero[sl]
                nz_count = nz_bool.float().sum().clamp(min=1)
                log_vals = torch.where(nz_bool, vals.log(),
                                        torch.zeros_like(vals))
                mean_val = (log_vals.sum() / nz_count).exp()
                e_step[sl] = mean_val

        # Apply the step to P_work and A_work, and to every row of q and b.
        if not p_is_zero:
            P_work = d_step.unsqueeze(1) * P_work * d_step.unsqueeze(0)
        if sparse_shared:
            A_work = e_step[A.rows] * A_work * d_step[A.cols]
        else:
            A_work = e_step.unsqueeze(1) * A_work * d_step.unsqueeze(0)
        q_eq = q_eq * d_step       # (B, n) * (n,)
        b_eq = b_eq * e_step

        d = d * d_step
        e = e * e_step

        # Cost scaling; the docstring explains the mean over the batch.
        q_norm = q_eq.abs().amax(dim=1).mean()         # 0d tensor
        P_col_mean = (torch.zeros((), device=device, dtype=dtype)
                      if p_is_zero else
                      P_work.abs().amax(dim=0).mean())
        denom = torch.maximum(torch.maximum(q_norm, P_col_mean), EPS_DENOM)
        c_step = (1.0 / denom).clamp(min=MIN_SCALE / c_scale,
                                      max=MAX_SCALE / c_scale)
        q_eq = q_eq * c_step
        if not p_is_zero:
            P_work = P_work * c_step
        c_scale = c_scale * c_step

    # The result holds P and A as given, and one row of d, e and c per sample.
    del P_work, A_work

    d_per_batch = d.unsqueeze(0).expand(B, -1).contiguous()  # (B, n) — shared values
    e_per_batch = e.unsqueeze(0).expand(B, -1).contiguous()  # (B, m)
    c_per_batch = c_scale.expand(B).contiguous()             # (B,)

    return EquilibratedConicProblem(
        P=P, A=A, q=q_eq, b=b_eq,
        d=d_per_batch, e=e_per_batch, c=c_per_batch,
        p_is_zero=p_is_zero,
    )


def _A_col_inner_max(A, e, B):
    """``max_i (e[b,i] · |A[b,i,j]|)`` per (b, j), of shape (B, n), for the
    column norms.

    A sparse A reduces over its nonzeros; a dense one forms a temporary
    (B, m, n) tensor.
    """
    if isinstance(A, SparseSharedA):
        contributions = e[:, A.rows] * A.values.abs().unsqueeze(0)
        out = torch.zeros(B, A.n, dtype=A.dtype, device=A.device)
        out.scatter_reduce_(
            1, A.cols.unsqueeze(0).expand(B, -1), contributions,
            reduce='amax', include_self=True)
        return out
    if isinstance(A, SparseBatchedA):
        # contributions[b, k] = e[b, rows[k]] * |values[b, k]|
        contributions = e[:, A.rows] * A.values.abs()                # (B, nnz)
        out = torch.zeros(B, A.n, dtype=A.dtype, device=A.device)
        out.scatter_reduce_(
            1, A.cols.unsqueeze(0).expand(B, -1), contributions,
            reduce='amax', include_self=True,
        )
        return out
    return (e.unsqueeze(-1) * A.abs()).amax(dim=-2)


def _A_row_inner_max(A, d, B):
    """``max_j (d[b,j] · |A[b,i,j]|)`` per (b, i), of shape (B, m), for the row
    norms; computed as in ``_A_col_inner_max``.
    """
    if isinstance(A, SparseSharedA):
        contributions = d[:, A.cols] * A.values.abs().unsqueeze(0)
        out = torch.zeros(B, A.m, dtype=A.dtype, device=A.device)
        out.scatter_reduce_(
            1, A.rows.unsqueeze(0).expand(B, -1), contributions,
            reduce='amax', include_self=True)
        return out
    if isinstance(A, SparseBatchedA):
        contributions = d[:, A.cols] * A.values.abs()                # (B, nnz)
        out = torch.zeros(B, A.m, dtype=A.dtype, device=A.device)
        out.scatter_reduce_(
            1, A.rows.unsqueeze(0).expand(B, -1), contributions,
            reduce='amax', include_self=True,
        )
        return out
    return (d.unsqueeze(1) * A.abs()).amax(dim=-1)


def _ruiz_per_sample(P, q_batch, A, b_batch, ci, max_iter, p_is_zero):
    """Ruiz equilibration with its own d, e and c for every sample.

    P and A are not copied. Each iteration computes the norms of the scaled
    matrices from P, A and the d, e and c accumulated so far:

        P_eff[b,i,j] = c[b] · d[b,i] · P[b,i,j] · d[b,j]
        A_eff[b,i,j] = e[b,i] · A[b,i,j] · d[b,j]

        col_norm_A[b,j] = d[b,j] · max_i (e[b,i] · |A[b,i,j]|)
        col_norm_P[b,j] = c[b] · d[b,j] · max_i (d[b,i] · |P[b,i,j]|)
        row_norm_A[b,i] = e[b,i] · max_j (d[b,j] · |A[b,i,j]|)

    Scaled copies of P and A would take B·(n² + m·n)·8 bytes in float64, about
    3 GB for B=128, n=1000 and m=2200. This way a dense P or A needs one
    temporary (B, n, n) or (B, m, n) tensor at a time, and a sparse A one of
    shape (B, nnz).
    """
    n = P.shape[-1]
    m = A.shape[-2]
    device, dtype = P.device, P.dtype
    B = q_batch.shape[0]

    MIN_SCALE = 1e-4
    MAX_SCALE = 1e+4

    d = torch.ones(B, n, device=device, dtype=dtype)
    e = torch.ones(B, m, device=device, dtype=dtype)
    c_scale = torch.ones(B, device=device, dtype=dtype)

    q_eq = q_batch.clone()
    b_eq = b_batch.clone()
    native = _native_ruiz_module(device)

    for _ in range(max_iter):
        # col_norm_A[b,j] = d[b,j] · max_i (e[b,i] · |A[b,i,j]|)
        A_inner = _A_col_inner_max(A, e, B)                       # (B, n)
        col_norm_A = d * A_inner

        # col_norm_P[b,j] = c[b] · d[b,j] · max_i (d[b,i] · |P[b,i,j]|)
        if p_is_zero:
            col_norms = col_norm_A.clamp(min=1e-12)
        else:
            P_inner = (d.unsqueeze(-1) * P.abs()).amax(dim=-2)    # (B, n)
            col_norm_P = c_scale.unsqueeze(-1) * d * P_inner
            col_norms = torch.max(
                col_norm_A, col_norm_P).clamp(min=1e-12)
        d_step = 1.0 / col_norms.sqrt()
        d_step = d_step.clamp(min=MIN_SCALE / d, max=MAX_SCALE / d)

        # row_norm_A[b,i] = e[b,i] · max_j (d[b,j] · |A[b,i,j]|)
        A_row_inner = _A_row_inner_max(A, d, B)                   # (B, m)
        row_norms = e * A_row_inner

        e_step = torch.ones(B, m, device=device, dtype=dtype)
        nonzero = row_norms > 1e-12
        e_step[nonzero] = 1.0 / row_norms[nonzero].sqrt()
        e_step = e_step.clamp(min=MIN_SCALE / e, max=MAX_SCALE / e)

        # One scale per SOC: the geometric mean over its nonzero rows.
        if native is not None and ci.soc_dims:
            starts, dims = _native_ruiz_metadata(ci, device)
            native.soc_ruiz_geomean_(
                e_step.contiguous(), nonzero.contiguous(), starts, dims)
        else:
            for sl in ci.soc_slices:
                vals = e_step[:, sl]
                nz = nonzero[:, sl]
                nz_count = nz.float().sum(dim=1, keepdim=True).clamp(min=1)
                log_vals = torch.where(nz, vals.log(), torch.zeros_like(vals))
                mean_val = (log_vals.sum(dim=1, keepdim=True) / nz_count).exp()
                e_step[:, sl] = mean_val.expand_as(vals)

        # ── apply step to accumulated d, e and to q_eq, b_eq ─────────
        d = d * d_step
        e = e * e_step
        q_eq = q_eq * d_step
        b_eq = b_eq * e_step

        # ── cost scaling (uses NEW d, OLD c_scale) ───────────────────
        #   P_col_means[b] = mean_j (c_old · d_new[b,j] · max_i (d_new[b,i] · |P[b,i,j]|))
        if p_is_zero:
            P_col_means = torch.zeros(B, device=device, dtype=dtype)
        else:
            P_inner_new = (d.unsqueeze(-1) * P.abs()).amax(dim=-2)
            col_norm_P_new = c_scale.unsqueeze(-1) * d * P_inner_new
            P_col_means = col_norm_P_new.mean(dim=1)

        q_norms = q_eq.abs().amax(dim=1)
        denom = torch.max(q_norms, P_col_means).clamp(min=1e-6)
        c_step = 1.0 / denom
        c_step = c_step.clamp(min=MIN_SCALE / c_scale, max=MAX_SCALE / c_scale)

        q_eq = q_eq * c_step.unsqueeze(1)
        c_scale = c_scale * c_step

    return EquilibratedConicProblem(
        P=P, A=A, q=q_eq, b=b_eq, d=d, e=e, c=c_scale,
        p_is_zero=p_is_zero,
    )
