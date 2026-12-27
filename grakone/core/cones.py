"""Layout of the zero, nonnegative and second-order cones."""
from dataclasses import dataclass, field


@dataclass
class ConeInfo:
    """Rows are ordered by cone: zero, nonnegative, then SOCs."""
    nz: int = 0
    nl: int = 0
    soc_dims: tuple = ()
    # SOCGroups of the second-order cones on the solve device. The solver
    # attaches it when the layout has such cones; the cone arithmetic of the
    # ori method goes through it.
    soc_groups: object = field(default=None, compare=False, repr=False)

    @staticmethod
    def from_specs(specs):
        nz, nl, soc = 0, 0, []
        for ct, dim in specs:
            if ct == "z":
                nz += dim
            elif ct == "l":
                nl += dim
            elif ct == "q":
                assert dim >= 2, f"SOC dim must be >= 2, got {dim}"
                soc.append(dim)
            else:
                raise ValueError(f"Unsupported cone type {ct!r}; expected z/l/q")
        return ConeInfo(nz=nz, nl=nl, soc_dims=tuple(soc))

    @property
    def m(self):
        return self.nz + self.nl + sum(self.soc_dims)

    @property
    def degree(self):
        """One per nonnegative coordinate and one per SOC."""
        return self.nl + len(self.soc_dims)

    @property
    def nonneg_slice(self):
        return slice(self.nz, self.nz + self.nl)

    @property
    def soc_slices(self):
        result = []
        offset = self.nz + self.nl
        for d in self.soc_dims:
            result.append(slice(offset, offset + d))
            offset += d
        return result
