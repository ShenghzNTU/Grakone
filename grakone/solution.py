"""Result of a single-problem solve."""

from dataclasses import dataclass

import torch


@dataclass
class Solution:
    """What ``grakone.solve`` returns for one problem."""

    x: torch.Tensor
    s: torch.Tensor
    z: torch.Tensor
    obj_val: float
    status: str  # an entry of grakone.status.STATUS_NAMES
    iterations: int
