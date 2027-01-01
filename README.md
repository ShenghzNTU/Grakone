# Grakone: A GPU-native differentiable conic solver for decision-focused learning

[![arXiv](https://img.shields.io/badge/arXiv-2612.50094-b31b1b)](https://arxiv.org/abs/2612.50094)
[![PyPI](https://img.shields.io/pypi/v/grakone)](https://pypi.org/project/grakone/)
[![License](https://img.shields.io/badge/License-Apache%202.0-blue)](https://github.com/ShenghzNTU/Grakone/blob/main/LICENSE)

<div align="justify">

Grakone is a GPU-native differentiable optimization solver for decision-focused
learning (DFL). It solves batched conic optimization problems on the GPU and
provides gradients for end-to-end training in PyTorch.

- **GPU-native**: Both forward optimization and backward differentiation are
  performed on the GPU for a batch of problems in parallel.
- **Smoothed gradients**: A perturbation is introduced into the KKT conditions
  to compute gradients at a nearby interior point. This mitigates numerical
  instability at near-degenerate solutions.
- **Factorization reuse**: The matrix factorization is reused between the
  forward and backward computations, which accelerates the training process.

Grakone currently supports linear programming (LP), quadratic programming (QP),
and second-order cone programming (SOCP) problems.

</div>

## Installation

With Python 3.10+:

```bash
pip install grakone
```

Grakone needs Linux or WSL2, an NVIDIA GPU with driver 580 or later, and a
C++ compiler such as `g++`. pip installs the CUDA 13 libraries, cuDSS and the
CUDA compiler.

The first solve with Grakone compiles the CUDA extension, which can take
several minutes.

## Quick Start

```python
import cvxpy as cp
import numpy as np
import torch
from grakone import GrakoneLayer

# minimize 0.5 * ||x||^2 + c'x  subject to  A x <= b
n, m = 10, 20
A, b = np.random.randn(m, n), np.ones(m)
x = cp.Variable(n)
c = cp.Parameter(n)
problem = cp.Problem(cp.Minimize(0.5 * cp.sum_squares(x) + c @ x), [A @ x <= b])
layer = GrakoneLayer(problem, parameters=[c], variables=[x])

c_batch = torch.randn(128, n, device="cuda", requires_grad=True)
x_opt, = layer(c_batch)       # forward optimization, shape (128, n)
x_opt.sum().backward()        # backward differentiation, gradient in c_batch.grad
```

For forward optimization only:

```python
with torch.no_grad():
    x_opt, = layer(c_batch)
```

## Options

Solver options can be adjusted with `solver_args` when calling the layer:

```python
x_opt, = layer(c_batch, solver_args={"eps": 1e-6, "max_iters": 200})
```

| Key | Description | Default |
|---|---|---|
| `eps` | Tolerance for the duality gap and feasibility | `1e-7` |
| `max_iters` | Maximum number of interior-point iterations | `300` |
| `method` | `hsd` (homogeneous self-dual) or `ori` (original space, for strictly feasible and well-conditioned problems) | `hsd` |
| `backward_mu` | Positive perturbation for the backward pass. With `hsd`, set it to `0` to differentiate at the terminal iterate without centering. | `1e-7` |
| `device` | CUDA device to solve on, such as `"cuda:1"` | CUDA input device, or the current CUDA device for CPU inputs |
| `raise_on_error` | Raise an error when a sample is infeasible or unbounded | `True` |

## Benchmarks

The benchmarks cover three power system operation problems:

| Problem | Type | Forecasted parameter |
|---|---|---|
| [Energy storage arbitrage](https://github.com/ShenghzNTU/Grakone/blob/main/benchmarks/energy_arbitrage.py) | QP | electricity price |
| [Multi-period optimal power flow](https://github.com/ShenghzNTU/Grakone/blob/main/benchmarks/opf33.py) | SOCP | PV generation |
| [EV charging station energy management](https://github.com/ShenghzNTU/Grakone/blob/main/benchmarks/charging_station.py) | LP | charging load |

See [benchmarks/README.md](https://github.com/ShenghzNTU/Grakone/blob/main/benchmarks/README.md) for the usage and data
sources.

## Citation

```bibtex
@misc{sheng2026grakone,
  title         = {Grakone: A GPU-Native Differentiable Conic Solver for
                   Decision-Focused Learning in Power Systems},
  author        = {Sheng, Hongzhang and Cao, Tingwei and Xie, Dunjian and Xu, Yan},
  year          = {2026},
  eprint        = {2612.50094},
  archivePrefix = {arXiv},
  primaryClass  = {eess.SY}
}
```

## License

This project is licensed under the Apache License 2.0. Please see the
[LICENSE](https://github.com/ShenghzNTU/Grakone/blob/main/LICENSE) file for details.

## Acknowledgments

- [Clarabel](https://github.com/oxfordcontrol/Clarabel.rs)
- [cvxpylayers](https://github.com/cvxpy/cvxpylayers)
- [CVXPY](https://www.cvxpy.org/)
- [NVIDIA cuDSS](https://developer.nvidia.com/cudss)
- [ECOS](https://github.com/embotech/ecos)
- [diffcp](https://github.com/cvxgrp/diffcp)
- [Moreau](https://moreau.so)
