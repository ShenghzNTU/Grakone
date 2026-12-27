"""Operations on all second-order cones of a problem, grouped by dimension.

Cones of one dimension are handled together: their entries are taken as
``(sample, cone, coordinate)`` and computed in one call.
"""
from dataclasses import dataclass, field

import torch

from .batch_solver import (
    _batch_soc_scaling, _batch_soc_scaling_rescaled,
    _batch_soc_step_length, _batch_soc_jordan_product,
    _batch_soc_mul_W, _batch_soc_mul_Winv, _batch_soc_recover_slack_offset,
    _batch_shift_soc_to_interior,
)


@dataclass
class SOCGroup:
    dim: int
    positions: list
    indices: torch.Tensor
    starts: torch.Tensor
    workspace: dict = field(default_factory=dict)

    @property
    def count(self):
        return len(self.positions)

    def pack(self, value):
        return value[:, self.indices].reshape(-1, self.dim)

    def put(self, target, value):
        target[:, self.indices] = value.reshape(
            target.shape[0], self.count, self.dim)

    def repeat(self, value):
        return value[:, None].expand(-1, self.count).reshape(-1)


class SOCScaling(list):
    """NT scaling of every SOC. ``grouped`` holds it by dimension; as a list it
    gives one entry per cone, in the order of the problem."""

    def __init__(self, entries, grouped, slices=None, batch_size=None):
        # The solver reads ``grouped``. The list is built when it is first
        # read, because with many cones it takes hundreds of tensor views.
        super().__init__(entries or [])
        self._entries = entries
        self.grouped = grouped
        self._slices = slices
        self._batch_size = batch_size

    def _ordered_entries(self):
        if self._entries is None:
            entries = [None] * len(self._slices)
            for group, eta, w, lam, hs in self.grouped:
                batch_size = self._batch_size
                eta_view = eta.reshape(batch_size, group.count)
                w_view = w.reshape(batch_size, group.count, group.dim)
                lam_view = lam.reshape(batch_size, group.count, group.dim)
                hs_view = hs.reshape(
                    batch_size, group.count, group.dim, group.dim)
                for local, original in enumerate(group.positions):
                    entries[original] = (
                        self._slices[original], group.dim,
                        eta_view[:, local], w_view[:, local],
                        lam_view[:, local], hs_view[:, local])
            self._entries = entries
        return self._entries

    def __iter__(self):
        return iter(self._ordered_entries())

    def __getitem__(self, index):
        return self._ordered_entries()[index]

    def __len__(self):
        if self._entries is not None:
            return len(self._entries)
        return len(self._slices)

    def regularized_blocks(self, batch_size, epsilon):
        """The blocks H + epsilon*I of the SOCs.

        ``grouped`` holds those of one dimension as one
        ``(sample, cone, row, column)`` tensor.
        """
        grouped = []
        for group, _eta, _w, _lam, hs in self.grouped:
            source = hs.reshape(
                batch_size, group.count, group.dim, group.dim)
            key = ('regularized_h', batch_size, source.dtype)
            blocks = group.workspace.get(key)
            if blocks is None:
                blocks = torch.empty_like(source)
                group.workspace[key] = blocks
            blocks.copy_(source)
            blocks.diagonal(dim1=-2, dim2=-1).add_(epsilon)
            grouped.append((group, blocks))
        return SOCBlocks(None, grouped, count=len(self))

    def unregularized_blocks(self, batch_size):
        """The blocks H of the SOCs, as views of the scaling."""
        grouped = [
            (group, hs.reshape(
                batch_size, group.count, group.dim, group.dim))
            for group, _eta, _w, _lam, hs in self.grouped
        ]
        return SOCBlocks(None, grouped, count=len(self))


class SOCBlocks(list):
    """One dense block per SOC. ``grouped`` holds them by dimension; as a list
    it gives them in the order of the problem."""

    def __init__(self, entries, grouped, count=None):
        super().__init__(entries or [])
        self._entries = entries
        self.grouped = grouped
        self._count = (len(entries) if entries is not None else
                       int(count if count is not None else
                           sum(group.count for group, _blocks in grouped)))

    def _ordered_entries(self):
        if self._entries is None:
            entries = [None] * self._count
            for group, blocks in self.grouped:
                for local, original in enumerate(group.positions):
                    entries[original] = blocks[:, local]
            self._entries = entries
        return self._entries

    def __iter__(self):
        return iter(self._ordered_entries())

    def __getitem__(self, index):
        return self._ordered_entries()[index]

    def __len__(self):
        return self._count

    def detached(self):
        grouped = [(group, blocks.detach())
                   for group, blocks in self.grouped]
        return SOCBlocks(None, grouped, count=len(self))

    def workspace_copy(self, tag):
        """Copy the blocks to storage that is reused under the name ``tag``.

        The scaling is recomputed in place. Centering that keeps a
        factorization for several steps needs the H it was made from.
        """
        grouped = []
        for group, blocks in self.grouped:
            key = (str(tag), tuple(blocks.shape), blocks.dtype)
            saved = group.workspace.get(key)
            if saved is None:
                saved = torch.empty_like(blocks)
                group.workspace[key] = saved
            saved.copy_(blocks)
            grouped.append((group, saved))
        return SOCBlocks(None, grouped, count=len(self))


class SOCGroups:
    def __init__(self, slices, device):
        self.slices = slices
        self.device = torch.device(device)
        by_dim = {}
        for index, cone_slice in enumerate(slices):
            by_dim.setdefault(
                cone_slice.stop - cone_slice.start, []).append(index)
        self.groups = []
        for dim, positions in by_dim.items():
            starts = torch.tensor(
                [slices[index].start for index in positions],
                dtype=torch.long, device=device)
            indices = starts[:, None] + torch.arange(
                dim, dtype=torch.long, device=device)[None, :]
            self.groups.append(SOCGroup(
                dim, positions, indices, starts.contiguous()))
        self.starts = torch.tensor(
            [cone_slice.start for cone_slice in slices],
            dtype=torch.long, device=device).contiguous()
        self.dims = torch.tensor(
            [cone_slice.stop - cone_slice.start for cone_slice in slices],
            dtype=torch.long, device=device).contiguous()
        self._step_workspace = {}
        self.native = None
        if self.device.type == 'cuda':
            from .extension import load_extension
            self.native = load_extension()
            required = (
                'soc_nt_scaling_out', 'soc_apply_h_',
                'soc_block_matvec_', 'soc_step_length_out',
                'soc_combined_offset_', 'soc_centering_offsets_',
                'soc_complementarity_', 'soc_clamp_',
                'soc_shift_to_interior_',
            )
            missing = [name for name in required
                       if self.native is None or not hasattr(self.native, name)]
            if missing:
                raise RuntimeError(
                    'native CUDA cone workspace is required on GPU; missing '
                    + ', '.join(missing))

    @staticmethod
    def _scaling_workspace(group, value):
        batch_size = value.shape[0]
        key = ('scaling', batch_size, value.dtype)
        workspace = group.workspace.get(key)
        if workspace is None:
            shape = (batch_size, group.count)
            workspace = {
                'eta': torch.empty(*shape, dtype=value.dtype,
                                   device=value.device),
                'w': torch.empty(*shape, group.dim, dtype=value.dtype,
                                 device=value.device),
                'lam': torch.empty(*shape, group.dim, dtype=value.dtype,
                                   device=value.device),
                'hs': torch.empty(*shape, group.dim, group.dim,
                                  dtype=value.dtype, device=value.device),
            }
            group.workspace[key] = workspace
        return workspace

    def scaling(self, s, z, scaling_fn=None, common_rescale=False):
        """NT scaling of every SOC at (s, z).

        ``common_rescale`` first scales s and z of each cone, as
        ``_batch_soc_scaling_rescaled`` does.
        """
        if scaling_fn is None:
            scaling_fn = _batch_soc_scaling
        batch_size = s.shape[0]
        grouped = []
        for group in self.groups:
            dim, count = group.dim, group.count
            if self.native is not None and (
                    scaling_fn is _batch_soc_scaling or common_rescale):
                workspace = self._scaling_workspace(group, s)
                self.native.soc_nt_scaling_out(
                    s, z, group.starts, workspace['eta'], workspace['w'],
                    workspace['lam'], workspace['hs'], common_rescale)
                values = (
                    workspace['eta'].reshape(-1),
                    workspace['w'].reshape(-1, dim),
                    workspace['lam'].reshape(-1, dim),
                    workspace['hs'].reshape(-1, dim, dim),
                )
            else:
                fallback = (_batch_soc_scaling_rescaled
                            if common_rescale
                            and scaling_fn is _batch_soc_scaling
                            else scaling_fn)
                values = fallback(
                    group.pack(s), group.pack(z), batch_size * count, dim,
                    s.device, s.dtype)
            eta, w, lam, hs = values
            grouped.append((group, *values))
        return SOCScaling(
            None, grouped, slices=self.slices, batch_size=batch_size)


    def axpy_h_(self, target, value, scalings, alpha):
        """``target += alpha * H * value``, with H the NT scaling."""
        for group, eta, w, _lam, _hs in scalings.grouped:
            if self.native is not None:
                self.native.soc_apply_h_(
                    target, value, group.starts,
                    eta.reshape(value.shape[0], group.count),
                    w.reshape(value.shape[0], group.count, group.dim),
                    float(alpha))
            else:
                packed = group.pack(value)
                jordan = packed.clone()
                jordan[:, 1:] = -jordan[:, 1:]
                result = eta.square()[:, None] * (
                    2.0 * (w * packed).sum(1, keepdim=True) * w - jordan)
                current = group.pack(target)
                group.put(target, current + alpha * result)
        return target

    def mul_blocks(self, out, value, blocks):
        batch_size = value.shape[0]
        packed_groups = getattr(blocks, 'grouped', None)
        if packed_groups is None:
            packed_groups = []
            for group in self.groups:
                packed_groups.append((group, torch.stack(
                    [blocks[index] for index in group.positions], dim=1)))
        for group, hs in packed_groups:
            if self.native is not None:
                self.native.soc_block_matvec_(
                    out, value, group.starts, hs.contiguous())
            else:
                result = torch.bmm(
                    hs.reshape(
                        batch_size * group.count, group.dim, group.dim),
                    group.pack(value).unsqueeze(2),
                ).squeeze(2)
                group.put(out, result)

    def step_length(self, s, z, ds, dz):
        batch_size = s.shape[0]
        if self.native is not None:
            key = (batch_size, s.dtype)
            bound = self._step_workspace.get(key)
            if bound is None:
                bound = torch.empty(
                    batch_size, dtype=s.dtype, device=s.device)
                self._step_workspace[key] = bound
            self.native.soc_step_length_out(
                s, z, ds, dz, self.starts, self.dims, bound)
            return bound
        bound = s.new_full((batch_size,), 1e30)
        for group in self.groups:
            alpha = torch.minimum(
                _batch_soc_step_length(group.pack(s), group.pack(ds)),
                _batch_soc_step_length(group.pack(z), group.pack(dz)),
            )
            bound = torch.minimum(
                bound, alpha.reshape(batch_size, group.count).amin(1))
        return bound

    def combined_offset(self, out, ds_affine, dz_affine, z, scalings,
                        multiplier, sigma_mu):
        for group, eta, w, lam, _hs in scalings.grouped:
            if self.native is not None:
                self.native.soc_combined_offset_(
                    out, ds_affine, dz_affine, z, group.starts,
                    eta.reshape(out.shape[0], group.count),
                    w.reshape(out.shape[0], group.count, group.dim),
                    lam.reshape(out.shape[0], group.count, group.dim),
                    multiplier, sigma_mu)
            else:
                winv_ds = _batch_soc_mul_Winv(
                    group.pack(ds_affine), eta, w)
                w_dz = _batch_soc_mul_W(
                    group.pack(dz_affine)
                    * group.repeat(multiplier)[:, None], eta, w)
                correction = _batch_soc_jordan_product(winv_ds, w_dz)
                correction[:, 0] -= group.repeat(sigma_mu)
                rhs = _batch_soc_jordan_product(lam, lam) + correction
                group.put(out, _batch_soc_recover_slack_offset(
                    rhs, eta, w, lam, group.pack(z)))

    def central_offset(self, out, z, scalings, target):
        """Write the SOC rows of the centering offset for s o z = target."""
        for group, eta, w, lam, _hs in scalings.grouped:
            if self.native is not None:
                self.native.soc_centering_offsets_(
                    out, out, z, group.starts,
                    eta.reshape(out.shape[0], group.count),
                    w.reshape(out.shape[0], group.count, group.dim),
                    lam.reshape(out.shape[0], group.count, group.dim),
                    target, target, False)
            else:
                rhs = _batch_soc_jordan_product(lam, lam)
                rhs[:, 0] -= group.repeat(target)
                group.put(out, _batch_soc_recover_slack_offset(
                    rhs, eta, w, lam, group.pack(z)))


    def clamp(self, s, z):
        if self.native is not None:
            self.native.soc_clamp_(s, z, self.starts, self.dims)
            return
        for group in self.groups:
            for value in (s, z):
                packed = group.pack(value)
                head = torch.maximum(
                    packed[:, 0],
                    torch.linalg.norm(packed[:, 1:], dim=1) + 1e-12,
                )
                value[:, group.indices[:, 0]] = head.reshape(
                    value.shape[0], group.count)

    def shift_to_interior_(self, target, source):
        """Copy the SOC rows of ``source``, shifted into the interior."""
        if self.native is not None:
            self.native.soc_shift_to_interior_(
                target, source, self.starts, self.dims)
            return
        for cone_slice in self.slices:
            _batch_shift_soc_to_interior(
                target, cone_slice, source[:, cone_slice])

    def complementarity(self, out, s, z, target, scaling_fn=None,
                        common_rescale=False):
        scalings = self.scaling(
            s, z, scaling_fn=scaling_fn,
            common_rescale=common_rescale)
        self.complementarity_from_scalings(out, target, scalings)

    def complementarity_from_scalings(self, out, target, scalings):
        """Write lambda o lambda - target e, the complementarity residual, for
        every SOC."""
        for group, _eta, _w, lam, _hs in scalings.grouped:
            if self.native is not None:
                self.native.soc_complementarity_(
                    out, group.starts,
                    lam.reshape(out.shape[0], group.count, group.dim),
                    target)
            else:
                product = _batch_soc_jordan_product(lam, lam)
                product[:, 0] -= group.repeat(target)
                group.put(out, product)
