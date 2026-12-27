"""Sparse storage of a symmetric P that the whole batch shares."""

from dataclasses import dataclass

import numpy as np
import torch
from scipy import sparse as sp


@dataclass
class SparseSharedP:
    """Upper-triangular values of a shared symmetric ``P`` matrix.

    The coordinates include every diagonal entry, even when its value is zero.
    The values then line up with the P block of the KKT matrix, whose diagonal
    is always present because of the regularization.
    """

    values: torch.Tensor
    rows: torch.Tensor
    cols: torch.Tensor
    n: int

    @classmethod
    def from_scipy(cls, matrix, n, *, dtype, device):
        """Pack a symmetric scipy or dense matrix: its upper triangle in
        row-major order, with every diagonal entry present."""
        matrix = sp.csr_matrix(matrix, shape=(n, n), dtype=np.float64)
        matrix.sum_duplicates()
        matrix.eliminate_zeros()
        difference = matrix - matrix.transpose()
        if difference.nnz and np.max(np.abs(difference.data)) > 1e-12:
            raise ValueError("quadratic objective matrix must be symmetric")

        upper = sp.triu(matrix, format="coo")
        upper.sum_duplicates()
        upper.eliminate_zeros()
        entry_keys = upper.row.astype(np.int64) * n + upper.col
        keys = np.union1d(entry_keys, np.arange(n, dtype=np.int64) * (n + 1))
        values = np.zeros(keys.size, dtype=np.float64)
        values[np.searchsorted(keys, entry_keys)] = upper.data
        rows = keys // n
        return cls(
            values=torch.as_tensor(values, dtype=dtype, device=device),
            rows=torch.as_tensor(rows, dtype=torch.long, device=device),
            cols=torch.as_tensor(
                keys - rows * n, dtype=torch.long, device=device),
            n=n)

    def __post_init__(self):
        if self.values.dim() != 1:
            raise ValueError("SparseSharedP.values must be one-dimensional")
        if self.rows.dim() != 1 or self.cols.dim() != 1:
            raise ValueError("SparseSharedP rows/cols must be one-dimensional")
        if not (self.values.numel() == self.rows.numel() == self.cols.numel()):
            raise ValueError("SparseSharedP values/rows/cols lengths differ")
        if self.rows.dtype != torch.long or self.cols.dtype != torch.long:
            raise ValueError("SparseSharedP rows/cols must use torch.long")
        if not (self.values.device == self.rows.device == self.cols.device):
            raise ValueError("SparseSharedP values/rows/cols devices differ")
        if bool((self.rows > self.cols).any()):
            raise ValueError("SparseSharedP stores only the upper triangle")

    @property
    def shape(self):
        return (self.n, self.n)

    @property
    def dtype(self):
        return self.values.dtype

    @property
    def device(self):
        return self.values.device

    @property
    def nnz(self):
        return self.values.numel()

    def numel(self):
        return self.values.numel()

    def dim(self):
        return 2

    def double(self):
        if self.dtype == torch.float64:
            return self
        return SparseSharedP(
            self.values.double(), self.rows, self.cols, self.n)

    def float(self):
        if self.dtype == torch.float32:
            return self
        return SparseSharedP(
            self.values.float(), self.rows, self.cols, self.n)

    def to_dense(self):
        result = torch.zeros(
            self.n, self.n, dtype=self.dtype, device=self.device)
        result[self.rows, self.cols] = self.values
        off_diagonal = self.rows != self.cols
        result[self.cols[off_diagonal], self.rows[off_diagonal]] = \
            self.values[off_diagonal]
        return result
