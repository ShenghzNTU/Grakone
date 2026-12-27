# Acknowledgments

Grakone implements standard ideas from primal-dual interior-point methods,
homogeneous self-dual embedding, Nesterov--Todd scaling, and Ruiz
equilibration. The following projects and publications informed the
mathematical formulation, software integration, or evaluation of Grakone.

## Mathematical and implementation references

- [Clarabel](https://github.com/oxfordcontrol/Clarabel.rs), including its
  homogeneous primal-dual formulation and conic linear algebra. Adapted code
  is identified in [NOTICE](NOTICE).
- [ECOS](https://github.com/embotech/ecos) and its published second-order-cone
  interior-point formulation. Grakone does not incorporate ECOS source code.
- Daniel Ruiz's iterative matrix equilibration method.

## Integration and numerical dependencies

- [CVXPY](https://www.cvxpy.org/) for disciplined parametrized programming and
  conic canonicalization.
- [cvxpylayers](https://github.com/cvxpy/cvxpylayers) for the differentiable
  CVXPY-layer interface. Adapted code is identified in [NOTICE](NOTICE).
- [diffcp](https://github.com/cvxgrp/diffcp) for prior work on differentiating
  cone programs.
- [NVIDIA cuDSS](https://developer.nvidia.com/cudss) for sparse GPU
  factorization and triangular solves.
