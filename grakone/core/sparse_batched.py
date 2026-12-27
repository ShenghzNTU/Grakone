"""Sparse constraint matrices with one sparsity pattern for the whole batch.

When A depends on CVXPY parameters (e.g. ``y == cp.multiply(p, x)``), every
sample has its own (m, n) matrix, but the nonzeros are in the same places and
only their values differ. ``SparseBatchedA`` stores them as
``values: (B, nnz)`` with one set of ``rows: (nnz,)`` and ``cols: (nnz,)``.

``SparseSharedA`` stores a single matrix that all samples use.
"""
from dataclasses import dataclass, field
import torch


@dataclass
class SparseSharedA:
    """One sparse matrix A for the whole batch.

    ``rows`` and ``cols`` can be in any order; CVXPY gives them column by
    column. ``csr_order`` and ``t_csr_order`` put the values in the order of
    the CSR form of A and of A.T.
    """

    values: torch.Tensor
    rows: torch.Tensor
    cols: torch.Tensor
    m: int
    n: int
    csr_order: torch.Tensor | None = None
    csr_row_ptr: torch.Tensor | None = None
    csr_col_idx: torch.Tensor | None = None
    t_csr_order: torch.Tensor | None = None
    t_csr_row_ptr: torch.Tensor | None = None
    t_csr_col_idx: torch.Tensor | None = None
    _csr_cache: torch.Tensor | None = field(
        default=None, init=False, repr=False)
    _t_csr_cache: torch.Tensor | None = field(
        default=None, init=False, repr=False)

    @classmethod
    def from_scipy(cls, matrix, *, dtype, device):
        """Copy a scipy sparse matrix to the device, entry by entry."""
        matrix = matrix.tocoo(copy=True)
        matrix.sum_duplicates()
        matrix.eliminate_zeros()
        return cls(
            values=torch.as_tensor(matrix.data, dtype=dtype, device=device),
            rows=torch.as_tensor(matrix.row, dtype=torch.long, device=device),
            cols=torch.as_tensor(matrix.col, dtype=torch.long, device=device),
            m=matrix.shape[0], n=matrix.shape[1])

    def __post_init__(self):
        if self.values.dim() != 1:
            raise ValueError(
                "SparseSharedA.values must be 1D (nnz,), got shape "
                f"{tuple(self.values.shape)}")
        if self.rows.dim() != 1 or self.cols.dim() != 1:
            raise ValueError("SparseSharedA rows/cols must be one-dimensional")
        if not (self.values.numel() == self.rows.numel() == self.cols.numel()):
            raise ValueError("SparseSharedA values/rows/cols lengths differ")
        if self.rows.device != self.values.device or self.cols.device != self.values.device:
            raise ValueError("values, rows and cols must use the same device")
        if self.rows.dtype != torch.long or self.cols.dtype != torch.long:
            raise ValueError("SparseSharedA rows/cols must use torch.long")
        if self.csr_order is None:
            self._build_metadata()

    def _build_metadata(self):
        # Row-major keys produce CSR ordering.  The transpose uses the same
        # entries ordered by (original column, original row).
        self.csr_order = torch.argsort(self.rows * self.n + self.cols)
        csr_rows = self.rows[self.csr_order]
        self.csr_col_idx = self.cols[self.csr_order]
        counts = torch.bincount(csr_rows, minlength=self.m)
        self.csr_row_ptr = torch.cat((
            torch.zeros(1, dtype=torch.long, device=self.device),
            counts.cumsum(0)))

        self.t_csr_order = torch.argsort(self.cols * self.m + self.rows)
        t_rows = self.cols[self.t_csr_order]
        self.t_csr_col_idx = self.rows[self.t_csr_order]
        t_counts = torch.bincount(t_rows, minlength=self.n)
        self.t_csr_row_ptr = torch.cat((
            torch.zeros(1, dtype=torch.long, device=self.device),
            t_counts.cumsum(0)))

    @property
    def nnz(self) -> int:
        return self.values.numel()

    @property
    def shape(self):
        return (self.m, self.n)

    def dim(self) -> int:
        return 2

    @property
    def dtype(self):
        return self.values.dtype

    @property
    def device(self):
        return self.values.device

    def _with_values(self, values: torch.Tensor) -> "SparseSharedA":
        return SparseSharedA(
            values=values, rows=self.rows, cols=self.cols, m=self.m, n=self.n,
            csr_order=self.csr_order, csr_row_ptr=self.csr_row_ptr,
            csr_col_idx=self.csr_col_idx, t_csr_order=self.t_csr_order,
            t_csr_row_ptr=self.t_csr_row_ptr,
            t_csr_col_idx=self.t_csr_col_idx)

    def __neg__(self) -> "SparseSharedA":
        return self._with_values(-self.values)

    def double(self) -> "SparseSharedA":
        return self if self.values.dtype == torch.float64 else self._with_values(
            self.values.double())

    def float(self) -> "SparseSharedA":
        return self if self.values.dtype == torch.float32 else self._with_values(
            self.values.float())

    def csr_tensor(self) -> torch.Tensor:
        """``A`` as a torch CSR tensor, cached."""
        if self._csr_cache is None:
            self._csr_cache = torch.sparse_csr_tensor(
                self.csr_row_ptr, self.csr_col_idx,
                self.values[self.csr_order], size=(self.m, self.n),
                dtype=self.dtype, device=self.device)
        return self._csr_cache

    def transpose_csr_tensor(self) -> torch.Tensor:
        """``A.T`` as a torch CSR tensor, cached."""
        if self._t_csr_cache is None:
            self._t_csr_cache = torch.sparse_csr_tensor(
                self.t_csr_row_ptr, self.t_csr_col_idx,
                self.values[self.t_csr_order], size=(self.n, self.m),
                dtype=self.dtype, device=self.device)
        return self._t_csr_cache

    def __matmul__(self, value: torch.Tensor) -> torch.Tensor:
        """``A @ x`` for a vector, or ``A @ X`` for a matrix of columns."""
        if value.dim() == 1:
            return torch.sparse.mm(
                self.csr_tensor(), value.unsqueeze(1)).squeeze(1)
        return torch.sparse.mm(self.csr_tensor(), value)

    def to_dense(self) -> torch.Tensor:
        out = torch.zeros(
            self.m, self.n, dtype=self.dtype, device=self.device)
        out.view(-1).scatter_add_(
            0, self.rows * self.n + self.cols, self.values)
        return out


@dataclass
class SparseBatchedA:
    """One matrix A per sample, all with the same sparsity pattern.

    Storage:
        values: (B, nnz) — per-sample nonzero values
        rows:   (nnz,)   — row index of each nonzero (shared across batch)
        cols:   (nnz,)   — col index of each nonzero (shared across batch)
        m:      number of rows in the (logical) (m, n) matrix
        n:      number of cols in the (logical) (m, n) matrix

    Duck-typed for ``Tensor``-like access:
        .shape  → (B, m, n)
        .dim()  → 3
        .dtype, .device  → from values
    """
    values: torch.Tensor
    rows: torch.Tensor
    cols: torch.Tensor
    m: int
    n: int

    def __post_init__(self):
        if self.values.dim() != 2:
            raise ValueError(
                f"SparseBatchedA.values must be 2D (B, nnz), got shape {tuple(self.values.shape)}"
            )
        if self.rows.dim() != 1 or self.cols.dim() != 1:
            raise ValueError(
                f"rows/cols must be 1D, got rows.dim={self.rows.dim()} cols.dim={self.cols.dim()}"
            )
        if self.rows.shape[0] != self.cols.shape[0]:
            raise ValueError(
                f"rows ({self.rows.shape[0]}) and cols ({self.cols.shape[0]}) must have same length"
            )
        if self.values.shape[1] != self.rows.shape[0]:
            raise ValueError(
                f"values nnz dim ({self.values.shape[1]}) must match rows length ({self.rows.shape[0]})"
            )
        if self.rows.device != self.values.device or self.cols.device != self.values.device:
            raise ValueError("values, rows, cols must be on the same device")
        if self.rows.dtype != torch.long or self.cols.dtype != torch.long:
            raise ValueError(
                f"rows/cols must be torch.long, got rows={self.rows.dtype} cols={self.cols.dtype}"
            )

    @property
    def B(self) -> int:
        return self.values.shape[0]

    @property
    def nnz(self) -> int:
        return self.rows.shape[0]

    @property
    def shape(self):
        """Logical shape (B, m, n) — duck-typed to mimic ``Tensor.shape``."""
        return (self.B, self.m, self.n)

    def dim(self) -> int:
        """Logical dim — duck-typed to mimic ``Tensor.dim()``. Always 3."""
        return 3

    @property
    def dtype(self):
        return self.values.dtype

    @property
    def device(self):
        return self.values.device

    def __neg__(self) -> "SparseBatchedA":
        """The negated matrix. CVXPY stores -A; the layer negates it back."""
        return SparseBatchedA(
            values=-self.values,
            rows=self.rows, cols=self.cols, m=self.m, n=self.n,
        )

    def double(self) -> "SparseBatchedA":
        """The same matrix with float64 values."""
        if self.values.dtype == torch.float64:
            return self
        return SparseBatchedA(
            values=self.values.double(),
            rows=self.rows, cols=self.cols, m=self.m, n=self.n,
        )

    def float(self) -> "SparseBatchedA":
        """The same matrix with float32 values."""
        if self.values.dtype == torch.float32:
            return self
        return SparseBatchedA(
            values=self.values.float(),
            rows=self.rows, cols=self.cols, m=self.m, n=self.n,
        )

    def to_dense(self) -> torch.Tensor:
        """Materialize as dense (B, m, n) tensor. For testing only."""
        out = torch.zeros(
            self.B, self.m, self.n,
            dtype=self.values.dtype, device=self.values.device,
        )
        flat_idx = self.rows * self.n + self.cols  # (nnz,)
        out.view(self.B, -1).scatter_add_(
            1, flat_idx.unsqueeze(0).expand(self.B, -1), self.values,
        )
        return out
