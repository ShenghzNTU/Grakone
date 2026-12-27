"""Sparsity pattern of the KKT matrix in spectral SOC coordinates.

The extension then factorizes diag(I,R) K diag(I,R.T) instead of K. The rows of
R are the eigenvectors of the H block of a cone: first those of its largest and
its smallest eigenvalue, then an orthonormal basis of the rest, which share one
eigenvalue. This module works out which entries of the rotated matrix can be
nonzero, so that cuDSS can analyse it once.
"""
import numpy as np
import torch
from scipy.sparse import csc_matrix

from .cudss_kkt import CuDSSKKT


def _rotated_pattern(source, ci):
    """Pattern of A after the rotation. It mixes the rows of a cone: a column
    with an entry in the cone becomes full there.

    For each SOC dimension, ``panels`` holds one line per pair of a cone and a
    column with an entry in it: the cone, and ``gather[line, row]`` with 1 +
    the index of the entry among those of A, or 0 where A has none.
    """
    rows = source._a_rows.cpu().numpy()
    cols = source._a_cols.cpu().numpy()
    n = source.n
    fixed = np.flatnonzero(rows < ci.nz + ci.nl)
    keys = [rows[fixed] * n + cols[fixed]]
    panels = []
    cone_start = np.zeros(ci.m, dtype=np.int64)
    for sl in ci.soc_slices:
        cone_start[sl] = sl.start
    for group in ci.soc_groups.groups:
        starts = group.starts.cpu().numpy()
        idx = np.flatnonzero(np.isin(cone_start[rows], starts)
                             & (rows >= ci.nz + ci.nl))
        first = cone_start[rows[idx]]
        unique, inv = np.unique(first * n + cols[idx], return_inverse=True)
        gather = np.zeros((len(unique), group.dim), dtype=np.int64)
        gather[inv, rows[idx] - first] = idx + 1
        panels.append((np.searchsorted(starts, unique // n), gather))
        keys.append((unique[:, None] + n * np.arange(group.dim)).ravel())
    flat = np.concatenate(keys)
    pattern = csc_matrix((np.ones(flat.size), (flat // n, flat % n)),
                         shape=(source.m, n))
    return pattern, fixed, keys, panels


def native_layout(source, p_pattern, p_is_zero):
    """The pattern of the rotated K and the maps from K to it, for the
    extension."""
    from .soc_grouped import SOCGroups
    ci = source._ci
    ci.soc_groups = SOCGroups(ci.soc_slices, source.device)
    if source._a_csr_pos is None:
        raise ValueError("Spectral SOC requires a nonempty A")
    pattern, fixed, keys, panels = _rotated_pattern(source, ci)
    rotated = CuDSSKKT(p_pattern, pattern, [('z', ci.nz), ('l', ci.m-ci.nz)],
                       1, p_is_zero=p_is_zero, device=source.device,
                       dtype=source.dtype)
    key = (rotated._a_rows * source.n + rotated._a_cols).cpu().numpy()
    order = key.argsort()
    lookup = key[order]
    positions = rotated._a_csr_pos.cpu().numpy()[order]
    src = source._a_csr_pos.cpu().numpy()
    zero_padded = np.r_[-1, src]

    def index(x):
        return torch.as_tensor(np.ascontiguousarray(x), device=source.device,
                               dtype=torch.long)

    def dest(q):
        ix = np.searchsorted(lookup, q)
        if not np.array_equal(lookup[ix], q):
            raise ValueError("Mismatched rotated SOC pattern")
        return index(positions[ix])

    # Positions in the CSR values of K and of the rotated K; -1 where A has no
    # entry. The rotation leaves P and the rows of A outside the SOCs as they
    # are.
    return dict(program=rotated._native_program,
                fixed_src=torch.cat((source._p_csr_pos, index(src[fixed]))),
                fixed_dst=torch.cat((rotated._p_csr_pos, dest(keys[0]))),
                panels=[(index(slots), index(zero_padded[gather]), dest(q))
                        for (slots, gather), q in zip(panels, keys[1:])])
