// Centering before the backward pass.

#include "kernels.hpp"
#include "kernel_helpers.hpp"

#include <torch/extension.h>

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>

#include <cuda.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

namespace {

template <typename scalar_t>
__global__ void row_divide_kernel(
    scalar_t* __restrict__ output,
    const scalar_t* __restrict__ input,
    const scalar_t* __restrict__ denominator,
    int64_t total,
    int64_t width) {
  for (int64_t index =
           static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       index < total;
       index += static_cast<int64_t>(blockDim.x) * gridDim.x) {
    output[index] = input[index] / denominator[index / width];
  }
}

template <typename scalar_t>
__global__ void hsd_centering_ray_kernel(
    const scalar_t* __restrict__ x,
    const scalar_t* __restrict__ s,
    const scalar_t* __restrict__ z,
    const scalar_t* __restrict__ tau,
    const scalar_t* __restrict__ kap,
    const scalar_t* __restrict__ px,
    const scalar_t* __restrict__ ax,
    const scalar_t* __restrict__ atz,
    const scalar_t* __restrict__ q,
    const scalar_t* __restrict__ b,
    const scalar_t* __restrict__ cost_scale,
    const scalar_t* __restrict__ checkpoint_mu,
    scalar_t* __restrict__ ray_gx0,
    scalar_t* __restrict__ ray_gz0,
    scalar_t* __restrict__ ray_gt0,
    scalar_t* __restrict__ target,
    int64_t batch_size,
    int64_t n,
    int64_t m,
    int64_t zero_dim,
    int64_t cone_degree,
    int64_t q_stride0,
    int64_t q_stride1,
    int64_t b_stride0,
    int64_t b_stride1,
    scalar_t backward_mu,
    scalar_t checkpoint_band) {
  const int64_t batch = blockIdx.x;
  if (batch >= batch_size) return;
  scalar_t qx = scalar_t(0);
  scalar_t bz = scalar_t(0);
  scalar_t xpx = scalar_t(0);
  scalar_t sz = scalar_t(0);
  for (int64_t column = threadIdx.x; column < n;
       column += blockDim.x) {
    const scalar_t qv = q[batch * q_stride0 + column * q_stride1];
    const scalar_t xv = x[batch * n + column];
    const scalar_t pxv = px[batch * n + column];
    ray_gx0[batch * n + column] = pxv + atz[batch * n + column]
        + qv * tau[batch];
    qx += qv * xv;
    xpx += xv * pxv;
  }
  for (int64_t row = threadIdx.x; row < m; row += blockDim.x) {
    const scalar_t bv = b[batch * b_stride0 + row * b_stride1];
    ray_gz0[batch * m + row] = ax[batch * m + row]
        + s[batch * m + row] - bv * tau[batch];
    bz += bv * z[batch * m + row];
    if (row >= zero_dim) {
      sz += s[batch * m + row] * z[batch * m + row];
    }
  }
  __shared__ scalar_t reduction[4][kThreads];
  reduction[0][threadIdx.x] = qx;
  reduction[1][threadIdx.x] = bz;
  reduction[2][threadIdx.x] = xpx;
  reduction[3][threadIdx.x] = sz;
  __syncthreads();
  for (int offset = blockDim.x / 2; offset > 0; offset >>= 1) {
    if (threadIdx.x < offset) {
#pragma unroll
      for (int item = 0; item < 4; ++item) {
        reduction[item][threadIdx.x] +=
            reduction[item][threadIdx.x + offset];
      }
    }
    __syncthreads();
  }
  __shared__ scalar_t inv_mu;
  if (threadIdx.x == 0) {
    scalar_t ray_mu = (reduction[3][0] + tau[batch] * kap[batch])
        / static_cast<scalar_t>(cone_degree + 1);
    ray_mu = ray_mu > scalar_t(1e-30) ? ray_mu : scalar_t(1e-30);
    inv_mu = scalar_t(1) / ray_mu;
    ray_gt0[batch] = (reduction[0][0] + reduction[1][0] + kap[batch]
        + reduction[2][0] / tau[batch]) * inv_mu;
    scalar_t selected = checkpoint_mu[batch];
    const scalar_t lower = backward_mu / checkpoint_band;
    const scalar_t upper = backward_mu * checkpoint_band;
    selected = selected < lower ? lower : (selected > upper ? upper : selected);
    target[batch] = cost_scale[batch] * selected
        * tau[batch] * tau[batch];
  }
  __syncthreads();
  for (int64_t column = threadIdx.x; column < n;
       column += blockDim.x) {
    ray_gx0[batch * n + column] *= inv_mu;
  }
  for (int64_t row = threadIdx.x; row < m; row += blockDim.x) {
    ray_gz0[batch * m + row] *= inv_mu;
  }
}

template <typename scalar_t>
__global__ void hsd_centering_complementarity_base_kernel(
    scalar_t* __restrict__ complementarity,
    const scalar_t* __restrict__ s,
    const scalar_t* __restrict__ z,
    const scalar_t* __restrict__ target,
    int64_t total,
    int64_t m,
    int64_t zero_dim,
    int64_t nonnegative_dim) {
  for (int64_t index =
           static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       index < total;
       index += static_cast<int64_t>(blockDim.x) * gridDim.x) {
    const int64_t batch = index / m;
    const int64_t coordinate = index - batch * m;
    scalar_t value = scalar_t(0);
    if (coordinate < zero_dim) {
      value = s[index];
    } else if (coordinate < zero_dim + nonnegative_dim) {
      value = s[index] * z[index] - target[batch];
    }
    complementarity[index] = value;
  }
}

template <typename scalar_t>
__global__ void hsd_centering_residual_kernel(
    const scalar_t* __restrict__ x,
    const scalar_t* __restrict__ s,
    const scalar_t* __restrict__ z,
    const scalar_t* __restrict__ tau,
    const scalar_t* __restrict__ kap,
    const scalar_t* __restrict__ px,
    const scalar_t* __restrict__ ax,
    const scalar_t* __restrict__ atz,
    const scalar_t* __restrict__ q,
    const scalar_t* __restrict__ b,
    const scalar_t* __restrict__ target,
    const scalar_t* __restrict__ ray_gx0,
    const scalar_t* __restrict__ ray_gz0,
    const scalar_t* __restrict__ ray_gt0,
    const scalar_t* __restrict__ complementarity,
    scalar_t* __restrict__ gx,
    scalar_t* __restrict__ gz,
    scalar_t* __restrict__ gt,
    scalar_t* __restrict__ kt,
    scalar_t* __restrict__ merit,
    scalar_t* __restrict__ phi,
    scalar_t* __restrict__ dual_residual,
    scalar_t* __restrict__ primal_residual,
    scalar_t* __restrict__ complementarity_residual,
    scalar_t* __restrict__ scalar_residual,
    int64_t batch_size,
    int64_t n,
    int64_t m,
    int64_t q_stride0,
    int64_t q_stride1,
    int64_t b_stride0,
    int64_t b_stride1) {
  const int64_t batch = blockIdx.x;
  if (batch >= batch_size) return;
  scalar_t local[16] = {};
  const scalar_t tau_value = tau[batch];
  const scalar_t target_value = target[batch];
  for (int64_t column = threadIdx.x; column < n;
       column += blockDim.x) {
    const int64_t index = batch * n + column;
    const scalar_t qv = q[batch * q_stride0 + column * q_stride1];
    const scalar_t q_tau = qv * tau_value;
    const scalar_t target_ray = target_value * ray_gx0[index];
    const scalar_t residual = px[index] + atz[index] + q_tau - target_ray;
    gx[index] = residual;
    local[0] = fmax(local[0], fabs(px[index]));
    local[1] = fmax(local[1], fabs(atz[index]));
    local[2] = fmax(local[2], fabs(q_tau));
    local[3] = fmax(local[3], fabs(target_ray));
    local[8] += fabs(qv * x[index]);
    local[10] += qv * x[index];
    local[12] += x[index] * px[index];
    local[13] = fmax(local[13], fabs(residual));
  }
  for (int64_t row = threadIdx.x; row < m; row += blockDim.x) {
    const int64_t index = batch * m + row;
    const scalar_t bv = b[batch * b_stride0 + row * b_stride1];
    const scalar_t b_tau = bv * tau_value;
    const scalar_t target_ray = target_value * ray_gz0[index];
    const scalar_t residual = ax[index] + s[index] - b_tau - target_ray;
    gz[index] = residual;
    local[4] = fmax(local[4], fabs(ax[index]));
    local[5] = fmax(local[5], fabs(s[index]));
    local[6] = fmax(local[6], fabs(b_tau));
    local[7] = fmax(local[7], fabs(target_ray));
    local[9] += fabs(bv * z[index]);
    local[11] += bv * z[index];
    local[14] = fmax(local[14], fabs(residual));
    local[15] = fmax(local[15], fabs(complementarity[index]));
  }
  __shared__ scalar_t reduction[16][kThreads];
#pragma unroll
  for (int item = 0; item < 16; ++item) {
    reduction[item][threadIdx.x] = local[item];
  }
  __syncthreads();
  for (int offset = blockDim.x / 2; offset > 0; offset >>= 1) {
    if (threadIdx.x < offset) {
#pragma unroll
      for (int item = 0; item < 16; ++item) {
        if (item < 8 || item >= 13) {
          reduction[item][threadIdx.x] = fmax(
              reduction[item][threadIdx.x],
              reduction[item][threadIdx.x + offset]);
        } else {
          reduction[item][threadIdx.x] +=
              reduction[item][threadIdx.x + offset];
        }
      }
    }
    __syncthreads();
  }
  __shared__ scalar_t gx_scale;
  __shared__ scalar_t gz_scale;
  __shared__ scalar_t gt_scale;
  __shared__ scalar_t target_safe;
  __shared__ scalar_t gt_value;
  __shared__ scalar_t kt_value;
  if (threadIdx.x == 0) {
    gx_scale = scalar_t(1) + reduction[0][0] + reduction[1][0]
        + reduction[2][0] + reduction[3][0];
    gz_scale = scalar_t(1) + reduction[4][0] + reduction[5][0]
        + reduction[6][0] + reduction[7][0];
    gt_scale = scalar_t(1) + reduction[8][0] + reduction[9][0]
        + fabs(kap[batch]) + fabs(reduction[12][0] / tau_value)
        + fabs(target_value * ray_gt0[batch]);
    target_safe = target_value > scalar_t(1e-30)
        ? target_value : scalar_t(1e-30);
    gt_value = reduction[10][0] + reduction[11][0] + kap[batch]
        + reduction[12][0] / tau_value
        - target_value * ray_gt0[batch];
    kt_value = tau_value * kap[batch] - target_value;
    gt[batch] = gt_value;
    kt[batch] = kt_value;
  }
  __syncthreads();
  scalar_t phi_sum = scalar_t(0);
  for (int64_t column = threadIdx.x; column < n;
       column += blockDim.x) {
    const scalar_t value = gx[batch * n + column] / gx_scale;
    phi_sum += value * value;
  }
  for (int64_t row = threadIdx.x; row < m; row += blockDim.x) {
    scalar_t value = gz[batch * m + row] / gz_scale;
    phi_sum += value * value;
    value = complementarity[batch * m + row] / target_safe;
    phi_sum += value * value;
  }
  reduction[0][threadIdx.x] = phi_sum;
  __syncthreads();
  for (int offset = blockDim.x / 2; offset > 0; offset >>= 1) {
    if (threadIdx.x < offset) {
      reduction[0][threadIdx.x] += reduction[0][threadIdx.x + offset];
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    const scalar_t r_gt = fabs(gt_value) / gt_scale;
    const scalar_t r_kt = fabs(kt_value) / target_safe;
    const scalar_t r_dual = reduction[13][0] / gx_scale;
    const scalar_t r_primal = reduction[14][0] / gz_scale;
    const scalar_t r_complementarity =
        fmax(reduction[15][0] / target_safe, r_kt);
    scalar_t maximum = fmax(r_dual, r_primal);
    maximum = fmax(maximum, r_gt);
    maximum = fmax(maximum, r_complementarity);
    merit[batch] = maximum;
    dual_residual[batch] = r_dual;
    primal_residual[batch] = r_primal;
    complementarity_residual[batch] = r_complementarity;
    scalar_residual[batch] = r_gt;
    const scalar_t squared = reduction[0][0] + r_gt * r_gt + r_kt * r_kt;
    phi[batch] = sqrt(squared / static_cast<scalar_t>(n + 2 * m + 2));
  }
}

template <typename scalar_t>
__global__ void hsd_centering_offsets_kernel(
    scalar_t* __restrict__ hs_nn,
    scalar_t* __restrict__ offset,
    scalar_t* __restrict__ h_tau,
    const scalar_t* __restrict__ s,
    const scalar_t* __restrict__ z,
    const scalar_t* __restrict__ target,
    const scalar_t* __restrict__ beta,
    int64_t total,
    int64_t m,
    int64_t zero_dim,
    int64_t nonnegative_dim) {
  for (int64_t index =
           static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       index < total;
       index += static_cast<int64_t>(blockDim.x) * gridDim.x) {
    const int64_t batch = index / m;
    const int64_t coordinate = index - batch * m;
    scalar_t offset_value = scalar_t(0);
    scalar_t h_tau_value = scalar_t(0);
    if (coordinate < zero_dim) {
      offset_value = s[index];
    } else if (coordinate < zero_dim + nonnegative_dim) {
      scalar_t denominator = z[index] > scalar_t(1e-30)
          ? z[index] : scalar_t(1e-30);
      const int64_t local = batch * nonnegative_dim
          + coordinate - zero_dim;
      hs_nn[local] = s[index] / denominator;
      offset_value = s[index] - target[batch] / denominator;
      h_tau_value = beta[batch] / denominator;
    }
    offset[index] = offset_value;
    h_tau[index] = h_tau_value;
  }
}

template <typename scalar_t>
__global__ void hsd_centering_pack_rhs_kernel(
    scalar_t* __restrict__ rhs,
    scalar_t* __restrict__ r3,
    scalar_t* __restrict__ r5,
    const scalar_t* __restrict__ gx,
    const scalar_t* __restrict__ gz,
    const scalar_t* __restrict__ gt,
    const scalar_t* __restrict__ kt,
    const scalar_t* __restrict__ offset,
    const scalar_t* __restrict__ h_tau,
    const scalar_t* __restrict__ q,
    const scalar_t* __restrict__ b,
    const bool* __restrict__ active,
    int64_t batch_size,
    int64_t n,
    int64_t m,
    int64_t q_stride0,
    int64_t q_stride1,
    int64_t b_stride0,
    int64_t b_stride1) {
  const int64_t width = n > m ? n : m;
  const int64_t total = batch_size * width;
  const int64_t dimension = n + m;
  for (int64_t index =
           static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       index < total;
       index += static_cast<int64_t>(blockDim.x) * gridDim.x) {
    const int64_t batch = index / width;
    const int64_t coordinate = index - batch * width;
    const scalar_t mask = active[batch] ? scalar_t(1) : scalar_t(0);
    scalar_t* first = rhs + (batch * 2) * dimension;
    scalar_t* second = first + dimension;
    if (coordinate < n) {
      first[coordinate] = -gx[batch * n + coordinate] * mask;
      second[coordinate] =
          -q[batch * q_stride0 + coordinate * q_stride1];
    }
    if (coordinate < m) {
      const int64_t row = batch * m + coordinate;
      first[n + coordinate] =
          (-gz[row] + offset[row]) * mask;
      second[n + coordinate] =
          b[batch * b_stride0 + coordinate * b_stride1] - h_tau[row];
    }
    if (coordinate == 0) {
      r3[batch] = -gt[batch] * mask;
      r5[batch] = -kt[batch] * mask;
    }
  }
}

template <typename scalar_t>
__global__ void hsd_centering_recover_direction_kernel(
    const scalar_t* __restrict__ solution,
    const scalar_t* __restrict__ q,
    const scalar_t* __restrict__ b,
    const scalar_t* __restrict__ xi,
    const scalar_t* __restrict__ pxi,
    const scalar_t* __restrict__ tau,
    const scalar_t* __restrict__ kap,
    const scalar_t* __restrict__ r3,
    const scalar_t* __restrict__ r5,
    const scalar_t* __restrict__ offset,
    const scalar_t* __restrict__ h_tau,
    const scalar_t* __restrict__ hs_nn,
    const bool* __restrict__ active,
    scalar_t* __restrict__ dx,
    scalar_t* __restrict__ ds,
    scalar_t* __restrict__ dz,
    scalar_t* __restrict__ d_tau,
    scalar_t* __restrict__ d_kap,
    int64_t batch_size,
    int64_t n,
    int64_t m,
    int64_t zero_dim,
    int64_t nonnegative_dim,
    int64_t q_stride0,
    int64_t q_stride1,
    int64_t b_stride0,
    int64_t b_stride1,
    scalar_t tiny) {
  const int64_t batch = blockIdx.x;
  if (batch >= batch_size) return;
  const int64_t dimension = n + m;
  const scalar_t* first = solution + (batch * 2) * dimension;
  const scalar_t* second = first + dimension;
  scalar_t scalar0 = scalar_t(0);
  scalar_t denominator = scalar_t(0);
  scalar_t t_border = scalar_t(0);
  for (int64_t column = threadIdx.x; column < n;
       column += blockDim.x) {
    const scalar_t border =
        q[batch * q_stride0 + column * q_stride1]
        + scalar_t(2) * pxi[batch * n + column];
    scalar0 += border * first[column];
    denominator += border * second[column];
    t_border -= xi[batch * n + column] * pxi[batch * n + column];
  }
  for (int64_t row = threadIdx.x; row < m; row += blockDim.x) {
    const scalar_t bv = b[batch * b_stride0 + row * b_stride1];
    scalar0 += bv * first[n + row];
    denominator += bv * second[n + row];
  }
  __shared__ scalar_t reduction[3][kThreads];
  reduction[0][threadIdx.x] = scalar0;
  reduction[1][threadIdx.x] = denominator;
  reduction[2][threadIdx.x] = t_border;
  __syncthreads();
  for (int offset_reduce = blockDim.x / 2; offset_reduce > 0;
       offset_reduce >>= 1) {
    if (threadIdx.x < offset_reduce) {
#pragma unroll
      for (int item = 0; item < 3; ++item) {
        reduction[item][threadIdx.x] +=
            reduction[item][threadIdx.x + offset_reduce];
      }
    }
    __syncthreads();
  }
  __shared__ scalar_t dt;
  if (threadIdx.x == 0) {
    scalar_t denominator_value = reduction[1][0] + reduction[2][0]
        - kap[batch] / tau[batch];
    if (fabs(denominator_value) < tiny) {
      denominator_value = denominator_value >= scalar_t(0) ? tiny : -tiny;
    }
    const scalar_t scalar0_value = reduction[0][0] + r5[batch] / tau[batch];
    const scalar_t raw = (r3[batch] - scalar0_value) / denominator_value;
    dt = active[batch] && isfinite(static_cast<double>(raw))
        && fabs(raw) <= scalar_t(0.5) * tau[batch] ? raw : scalar_t(0);
    d_tau[batch] = dt;
    d_kap[batch] = r5[batch] / tau[batch]
        - (kap[batch] / tau[batch]) * dt;
  }
  __syncthreads();
  for (int64_t column = threadIdx.x; column < n;
       column += blockDim.x) {
    dx[batch * n + column] = first[column] + dt * second[column];
  }
  for (int64_t row = threadIdx.x; row < m; row += blockDim.x) {
    const int64_t index = batch * m + row;
    const scalar_t dz_value = first[n + row] + dt * second[n + row];
    dz[index] = dz_value;
    scalar_t ds_value = (active[batch] ? -offset[index] : scalar_t(0))
        + h_tau[index] * dt;
    if (row >= zero_dim && row < zero_dim + nonnegative_dim) {
      ds_value -= hs_nn[batch * nonnegative_dim + row - zero_dim]
          * dz_value;
    }
    ds[index] = ds_value;
  }
}

template <typename scalar_t>
__global__ void hsd_centering_step_kernel(
    scalar_t* __restrict__ alpha,
    const scalar_t* __restrict__ s,
    const scalar_t* __restrict__ z,
    const scalar_t* __restrict__ ds,
    const scalar_t* __restrict__ dz,
    const scalar_t* __restrict__ tau,
    const scalar_t* __restrict__ kap,
    const scalar_t* __restrict__ d_tau,
    const scalar_t* __restrict__ d_kap,
    const scalar_t* __restrict__ soc_bound,
    const bool* __restrict__ active,
    int64_t m,
    int64_t zero_dim,
    int64_t nonnegative_dim,
    scalar_t step_fraction) {
  const int64_t batch = blockIdx.x;
  scalar_t local = scalar_t(1e30);
  for (int64_t item = threadIdx.x; item < nonnegative_dim;
       item += blockDim.x) {
    const int64_t index = batch * m + zero_dim + item;
    if (ds[index] < scalar_t(0)) local = fmin(local, -s[index] / ds[index]);
    if (dz[index] < scalar_t(0)) local = fmin(local, -z[index] / dz[index]);
  }
  __shared__ scalar_t reduction[kThreads];
  reduction[threadIdx.x] = local;
  __syncthreads();
  for (int offset = blockDim.x / 2; offset > 0; offset >>= 1) {
    if (threadIdx.x < offset) {
      reduction[threadIdx.x] = fmin(
          reduction[threadIdx.x], reduction[threadIdx.x + offset]);
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    scalar_t value = fmin(reduction[0], soc_bound[batch]);
    if (d_tau[batch] < scalar_t(0)) {
      value = fmin(value, -tau[batch] / d_tau[batch]);
    }
    if (d_kap[batch] < scalar_t(0)) {
      value = fmin(value, -kap[batch] / d_kap[batch]);
    }
    alpha[batch] = !active[batch] ? scalar_t(0)
        : (value < scalar_t(1) ? step_fraction * value : scalar_t(1));
  }
}

template <typename scalar_t>
__global__ void hsd_centering_final_data_kernel(
    const scalar_t* __restrict__ target,
    const scalar_t* __restrict__ cost_scale,
    const scalar_t* __restrict__ tau,
    const scalar_t* __restrict__ q,
    const scalar_t* __restrict__ b,
    const scalar_t* __restrict__ xi,
    const scalar_t* __restrict__ pxi,
    const scalar_t* __restrict__ ray_gx0,
    const scalar_t* __restrict__ ray_gz0,
    const scalar_t* __restrict__ ray_gt0,
    scalar_t* __restrict__ beta,
    scalar_t* __restrict__ mu_g,
    scalar_t* __restrict__ adjoint_p,
    scalar_t* __restrict__ adjoint_a,
    scalar_t* __restrict__ adjoint_d,
    scalar_t* __restrict__ adjoint_t,
    int64_t batch_size,
    int64_t n,
    int64_t m,
    int64_t q_stride0,
    int64_t q_stride1,
    int64_t b_stride0,
    int64_t b_stride1) {
  const int64_t batch = blockIdx.x;
  if (batch >= batch_size) return;
  __shared__ scalar_t beta_value;
  if (threadIdx.x == 0) {
    beta_value = scalar_t(2) * target[batch] / tau[batch];
    beta[batch] = beta_value;
    scalar_t denominator = cost_scale[batch] * tau[batch] * tau[batch];
    denominator = denominator > scalar_t(1e-30)
        ? denominator : scalar_t(1e-30);
    mu_g[batch] = target[batch] / denominator;
  }
  __syncthreads();
  scalar_t local = scalar_t(0);
  for (int64_t column = threadIdx.x; column < n;
       column += blockDim.x) {
    const int64_t index = batch * n + column;
    const scalar_t qv = q[batch * q_stride0 + column * q_stride1];
    adjoint_p[index] = qv + scalar_t(2) * pxi[index];
    adjoint_a[index] = qv - beta_value * ray_gx0[index];
    local += xi[index] * pxi[index];
  }
  for (int64_t row = threadIdx.x; row < m; row += blockDim.x) {
    const int64_t index = batch * m + row;
    adjoint_d[index] =
        -b[batch * b_stride0 + row * b_stride1]
        - beta_value * ray_gz0[index];
  }
  __shared__ scalar_t reduction[kThreads];
  reduction[threadIdx.x] = local;
  __syncthreads();
  for (int offset = blockDim.x / 2; offset > 0; offset >>= 1) {
    if (threadIdx.x < offset) {
      reduction[threadIdx.x] += reduction[threadIdx.x + offset];
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    adjoint_t[batch] = -reduction[0] - beta_value * ray_gt0[batch];
  }
}

template <typename scalar_t>
__global__ void hsd_centering_trial_state_kernel(
    scalar_t* __restrict__ trial_x,
    scalar_t* __restrict__ trial_s,
    scalar_t* __restrict__ trial_z,
    scalar_t* __restrict__ trial_tau,
    scalar_t* __restrict__ trial_kap,
    const scalar_t* __restrict__ x,
    const scalar_t* __restrict__ s,
    const scalar_t* __restrict__ z,
    const scalar_t* __restrict__ tau,
    const scalar_t* __restrict__ kap,
    const scalar_t* __restrict__ dx,
    const scalar_t* __restrict__ ds,
    const scalar_t* __restrict__ dz,
    const scalar_t* __restrict__ d_tau,
    const scalar_t* __restrict__ d_kap,
    const scalar_t* __restrict__ alpha,
    int64_t batch_size,
    int64_t n,
    int64_t m) {
  const int64_t width = n > m ? n : m;
  const int64_t total = batch_size * width;
  for (int64_t index =
           static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       index < total;
       index += static_cast<int64_t>(blockDim.x) * gridDim.x) {
    const int64_t batch = index / width;
    const int64_t coordinate = index - batch * width;
    const scalar_t step = alpha[batch];
    if (coordinate < n) {
      const int64_t item = batch * n + coordinate;
      trial_x[item] = x[item] + step * dx[item];
    }
    if (coordinate < m) {
      const int64_t item = batch * m + coordinate;
      trial_s[item] = s[item] + step * ds[item];
      trial_z[item] = z[item] + step * dz[item];
    }
    if (coordinate == 0) {
      trial_tau[batch] = tau[batch] + step * d_tau[batch];
      trial_kap[batch] = kap[batch] + step * d_kap[batch];
    }
  }
}

template <typename scalar_t>
__global__ void hsd_centering_active_kernel(
    const scalar_t* __restrict__ merit,
    const scalar_t* __restrict__ risk,
    bool* __restrict__ active,
    bool* __restrict__ accepted,
    int64_t* __restrict__ steps,
    int* __restrict__ flags,
    int64_t batch_size,
    int64_t iteration,
    scalar_t tolerance) {
  const int64_t batch =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (batch >= batch_size) return;
  const bool value = merit[batch] > tolerance;
  active[batch] = value;
  accepted[batch] = !value;
  if (!value && steps[batch] < 0) steps[batch] = iteration;
  // At the first check the flags also say whether a cone's risk reaches 1.
  const int bits = (value ? 1 : 0) | (risk && risk[batch] >= scalar_t(1) ? 2 : 0);
  if (bits) atomicOr(flags, bits);
}

template <typename scalar_t>
__global__ void hsd_centering_accept_kernel(
    const bool* __restrict__ active,
    bool* __restrict__ accepted,
    scalar_t* __restrict__ trial_alpha,
    scalar_t* __restrict__ full_merit,
    const scalar_t* __restrict__ current_merit,
    const scalar_t* __restrict__ current_phi,
    const scalar_t* __restrict__ trial_merit,
    const scalar_t* __restrict__ trial_phi,
    int* __restrict__ all_accepted,
    int64_t batch_size,
    int64_t line_search_iteration,
    bool refresh_k,
    scalar_t tolerance) {
  const int64_t batch =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (batch >= batch_size) return;
  if (line_search_iteration == 0) full_merit[batch] = trial_merit[batch];
  const scalar_t armijo = scalar_t(1) - scalar_t(1e-4) * trial_alpha[batch];
  bool sufficient = trial_phi[batch] < current_phi[batch] * armijo
      || trial_merit[batch] < current_merit[batch] * armijo
      || trial_merit[batch] <= tolerance;
  if (!refresh_k) {
    sufficient = sufficient && (trial_merit[batch]
        <= scalar_t(0.8) * current_merit[batch]
        || trial_merit[batch] <= tolerance);
  }
  const bool newly = active[batch] && !accepted[batch]
      && isfinite(static_cast<double>(trial_merit[batch])) && sufficient;
  if (newly) accepted[batch] = true;
  if (!accepted[batch]) {
    trial_alpha[batch] *= scalar_t(0.5);
    atomicExch(all_accepted, 0);
  }
}

template <typename scalar_t>
__global__ void hsd_centering_watchdog_kernel(
    bool* __restrict__ accepted,
    scalar_t* __restrict__ trial_alpha,
    const scalar_t* __restrict__ full_alpha,
    const scalar_t* __restrict__ full_merit,
    const scalar_t* __restrict__ current_merit,
    int* __restrict__ all_accepted,
    int64_t batch_size,
    bool refresh_k,
    scalar_t watchdog_ratio) {
  const int64_t batch =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (batch >= batch_size || accepted[batch]) return;
  if (!refresh_k) {
    trial_alpha[batch] = scalar_t(0);
    accepted[batch] = true;
    return;
  }
  const bool watchdog = isfinite(static_cast<double>(full_merit[batch]))
      && full_merit[batch] <= watchdog_ratio * current_merit[batch];
  if (watchdog) {
    trial_alpha[batch] = full_alpha[batch];
    accepted[batch] = true;
  } else {
    atomicExch(all_accepted, 0);
  }
}

template <typename scalar_t>
__global__ void hsd_centering_update_kernel(
    scalar_t* __restrict__ x,
    scalar_t* __restrict__ s,
    scalar_t* __restrict__ z,
    scalar_t* __restrict__ tau,
    scalar_t* __restrict__ kap,
    const scalar_t* __restrict__ dx,
    const scalar_t* __restrict__ ds,
    const scalar_t* __restrict__ dz,
    const scalar_t* __restrict__ d_tau,
    const scalar_t* __restrict__ d_kap,
    const scalar_t* __restrict__ alpha,
    int64_t batch_size,
    int64_t n,
    int64_t m) {
  const int64_t width = n > m ? n : m;
  const int64_t total = batch_size * width;
  for (int64_t index =
           static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       index < total;
       index += static_cast<int64_t>(blockDim.x) * gridDim.x) {
    const int64_t batch = index / width;
    const int64_t coordinate = index - batch * width;
    const scalar_t step = alpha[batch];
    if (coordinate < n) {
      const int64_t item = batch * n + coordinate;
      x[item] += step * dx[item];
    }
    if (coordinate < m) {
      const int64_t item = batch * m + coordinate;
      s[item] += step * ds[item];
      z[item] += step * dz[item];
    }
    if (coordinate == 0) {
      tau[batch] += step * d_tau[batch];
      kap[batch] += step * d_kap[batch];
    }
  }
}

}  // namespace

void row_divide(
    torch::Tensor output,
    const torch::Tensor& input,
    const torch::Tensor& denominator) {
  c10::cuda::CUDAGuard guard(input.device());
  const int64_t total = input.numel();
  const int blocks = static_cast<int>(std::min<int64_t>(
      (total + kThreads - 1) / kThreads, 65535));
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  AT_DISPATCH_FLOATING_TYPES(
      input.scalar_type(), "grakone_row_divide", [&] {
        row_divide_kernel<scalar_t><<<blocks, kThreads, 0, stream>>>(
            output.data_ptr<scalar_t>(), input.data_ptr<scalar_t>(),
            denominator.data_ptr<scalar_t>(), total, input.size(1));
      });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void hsd_centering_ray(
    const torch::Tensor& x, const torch::Tensor& s,
    const torch::Tensor& z, const torch::Tensor& tau,
    const torch::Tensor& kap, const torch::Tensor& px,
    const torch::Tensor& ax, const torch::Tensor& atz,
    const torch::Tensor& q, const torch::Tensor& b,
    const torch::Tensor& cost_scale,
    const torch::Tensor& checkpoint_mu,
    torch::Tensor ray_gx0, torch::Tensor ray_gz0,
    torch::Tensor ray_gt0, torch::Tensor target,
    int64_t zero_dim, int64_t cone_degree,
    double backward_mu, double checkpoint_band) {
  c10::cuda::CUDAGuard guard(x.device());
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  AT_DISPATCH_FLOATING_TYPES(
      x.scalar_type(), "grakone_hsd_centering_ray", [&] {
        hsd_centering_ray_kernel<scalar_t>
            <<<x.size(0), kThreads, 0, stream>>>(
                x.data_ptr<scalar_t>(), s.data_ptr<scalar_t>(),
                z.data_ptr<scalar_t>(), tau.data_ptr<scalar_t>(),
                kap.data_ptr<scalar_t>(), px.data_ptr<scalar_t>(),
                ax.data_ptr<scalar_t>(), atz.data_ptr<scalar_t>(),
                q.data_ptr<scalar_t>(), b.data_ptr<scalar_t>(),
                cost_scale.data_ptr<scalar_t>(),
                checkpoint_mu.data_ptr<scalar_t>(),
                ray_gx0.data_ptr<scalar_t>(), ray_gz0.data_ptr<scalar_t>(),
                ray_gt0.data_ptr<scalar_t>(), target.data_ptr<scalar_t>(),
                x.size(0), x.size(1), s.size(1), zero_dim, cone_degree,
                q.stride(0), q.stride(1), b.stride(0), b.stride(1),
                static_cast<scalar_t>(backward_mu),
                static_cast<scalar_t>(checkpoint_band));
      });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void hsd_centering_complementarity_base(
    torch::Tensor complementarity,
    const torch::Tensor& s, const torch::Tensor& z,
    const torch::Tensor& target,
    int64_t zero_dim, int64_t nonnegative_dim) {
  c10::cuda::CUDAGuard guard(s.device());
  const int64_t total = s.numel();
  const int blocks = static_cast<int>(std::min<int64_t>(
      (total + kThreads - 1) / kThreads, 65535));
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  AT_DISPATCH_FLOATING_TYPES(
      s.scalar_type(), "grakone_hsd_centering_comp", [&] {
        hsd_centering_complementarity_base_kernel<scalar_t>
            <<<blocks, kThreads, 0, stream>>>(
                complementarity.data_ptr<scalar_t>(), s.data_ptr<scalar_t>(),
                z.data_ptr<scalar_t>(), target.data_ptr<scalar_t>(), total,
                s.size(1), zero_dim, nonnegative_dim);
      });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void hsd_centering_residual(
    const torch::Tensor& x, const torch::Tensor& s,
    const torch::Tensor& z, const torch::Tensor& tau,
    const torch::Tensor& kap, const torch::Tensor& px,
    const torch::Tensor& ax, const torch::Tensor& atz,
    const torch::Tensor& q, const torch::Tensor& b,
    const torch::Tensor& target, const torch::Tensor& ray_gx0,
    const torch::Tensor& ray_gz0, const torch::Tensor& ray_gt0,
    const torch::Tensor& complementarity,
    torch::Tensor gx, torch::Tensor gz, torch::Tensor gt,
    torch::Tensor kt, torch::Tensor merit, torch::Tensor phi,
    torch::Tensor dual_residual, torch::Tensor primal_residual,
    torch::Tensor complementarity_residual,
    torch::Tensor scalar_residual) {
  c10::cuda::CUDAGuard guard(x.device());
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  AT_DISPATCH_FLOATING_TYPES(
      x.scalar_type(), "grakone_hsd_centering_residual", [&] {
        hsd_centering_residual_kernel<scalar_t>
            <<<x.size(0), kThreads, 0, stream>>>(
                x.data_ptr<scalar_t>(), s.data_ptr<scalar_t>(),
                z.data_ptr<scalar_t>(), tau.data_ptr<scalar_t>(),
                kap.data_ptr<scalar_t>(), px.data_ptr<scalar_t>(),
                ax.data_ptr<scalar_t>(), atz.data_ptr<scalar_t>(),
                q.data_ptr<scalar_t>(), b.data_ptr<scalar_t>(),
                target.data_ptr<scalar_t>(), ray_gx0.data_ptr<scalar_t>(),
                ray_gz0.data_ptr<scalar_t>(), ray_gt0.data_ptr<scalar_t>(),
                complementarity.data_ptr<scalar_t>(), gx.data_ptr<scalar_t>(),
                gz.data_ptr<scalar_t>(), gt.data_ptr<scalar_t>(),
                kt.data_ptr<scalar_t>(), merit.data_ptr<scalar_t>(),
                phi.data_ptr<scalar_t>(),
                dual_residual.data_ptr<scalar_t>(),
                primal_residual.data_ptr<scalar_t>(),
                complementarity_residual.data_ptr<scalar_t>(),
                scalar_residual.data_ptr<scalar_t>(),
                x.size(0), x.size(1), s.size(1),
                q.stride(0), q.stride(1), b.stride(0), b.stride(1));
      });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void hsd_centering_offsets(
    torch::Tensor hs_nn, torch::Tensor offset, torch::Tensor h_tau,
    const torch::Tensor& s, const torch::Tensor& z,
    const torch::Tensor& target, const torch::Tensor& beta,
    int64_t zero_dim, int64_t nonnegative_dim) {
  c10::cuda::CUDAGuard guard(s.device());
  const int64_t total = s.numel();
  const int blocks = static_cast<int>(std::min<int64_t>(
      (total + kThreads - 1) / kThreads, 65535));
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  AT_DISPATCH_FLOATING_TYPES(
      s.scalar_type(), "grakone_hsd_centering_offsets", [&] {
        hsd_centering_offsets_kernel<scalar_t>
            <<<blocks, kThreads, 0, stream>>>(
                hs_nn.data_ptr<scalar_t>(), offset.data_ptr<scalar_t>(),
                h_tau.data_ptr<scalar_t>(), s.data_ptr<scalar_t>(),
                z.data_ptr<scalar_t>(), target.data_ptr<scalar_t>(),
                beta.data_ptr<scalar_t>(), total, s.size(1), zero_dim,
                nonnegative_dim);
      });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void hsd_centering_pack_rhs(
    torch::Tensor rhs, torch::Tensor r3, torch::Tensor r5,
    const torch::Tensor& gx, const torch::Tensor& gz,
    const torch::Tensor& gt, const torch::Tensor& kt,
    const torch::Tensor& offset, const torch::Tensor& h_tau,
    const torch::Tensor& q, const torch::Tensor& b,
    const torch::Tensor& active) {
  c10::cuda::CUDAGuard guard(rhs.device());
  const int64_t width = std::max(gx.size(1), gz.size(1));
  const int64_t total = gx.size(0) * width;
  const int blocks = static_cast<int>(std::min<int64_t>(
      (total + kThreads - 1) / kThreads, 65535));
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  AT_DISPATCH_FLOATING_TYPES(
      rhs.scalar_type(), "grakone_hsd_centering_pack_rhs", [&] {
        hsd_centering_pack_rhs_kernel<scalar_t>
            <<<blocks, kThreads, 0, stream>>>(
                rhs.data_ptr<scalar_t>(), r3.data_ptr<scalar_t>(),
                r5.data_ptr<scalar_t>(), gx.data_ptr<scalar_t>(),
                gz.data_ptr<scalar_t>(), gt.data_ptr<scalar_t>(),
                kt.data_ptr<scalar_t>(), offset.data_ptr<scalar_t>(),
                h_tau.data_ptr<scalar_t>(), q.data_ptr<scalar_t>(),
                b.data_ptr<scalar_t>(), active.data_ptr<bool>(), gx.size(0),
                gx.size(1), gz.size(1), q.stride(0), q.stride(1),
                b.stride(0), b.stride(1));
      });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void hsd_centering_recover_direction(
    const torch::Tensor& solution, const torch::Tensor& q,
    const torch::Tensor& b, const torch::Tensor& xi,
    const torch::Tensor& pxi, const torch::Tensor& tau,
    const torch::Tensor& kap, const torch::Tensor& r3,
    const torch::Tensor& r5, const torch::Tensor& offset,
    const torch::Tensor& h_tau, const torch::Tensor& hs_nn,
    const torch::Tensor& active, torch::Tensor dx, torch::Tensor ds,
    torch::Tensor dz, torch::Tensor d_tau, torch::Tensor d_kap,
    int64_t zero_dim, int64_t nonnegative_dim, double tiny) {
  c10::cuda::CUDAGuard guard(solution.device());
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  AT_DISPATCH_FLOATING_TYPES(
      solution.scalar_type(), "grakone_hsd_centering_recover", [&] {
        hsd_centering_recover_direction_kernel<scalar_t>
            <<<solution.size(0), kThreads, 0, stream>>>(
                solution.data_ptr<scalar_t>(), q.data_ptr<scalar_t>(),
                b.data_ptr<scalar_t>(), xi.data_ptr<scalar_t>(),
                pxi.data_ptr<scalar_t>(), tau.data_ptr<scalar_t>(),
                kap.data_ptr<scalar_t>(), r3.data_ptr<scalar_t>(),
                r5.data_ptr<scalar_t>(), offset.data_ptr<scalar_t>(),
                h_tau.data_ptr<scalar_t>(), hs_nn.data_ptr<scalar_t>(),
                active.data_ptr<bool>(), dx.data_ptr<scalar_t>(),
                ds.data_ptr<scalar_t>(), dz.data_ptr<scalar_t>(),
                d_tau.data_ptr<scalar_t>(), d_kap.data_ptr<scalar_t>(),
                solution.size(0), xi.size(1), offset.size(1), zero_dim,
                nonnegative_dim, q.stride(0), q.stride(1), b.stride(0),
                b.stride(1), static_cast<scalar_t>(tiny));
      });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void hsd_centering_step(
    torch::Tensor alpha, const torch::Tensor& s,
    const torch::Tensor& z, const torch::Tensor& ds,
    const torch::Tensor& dz, const torch::Tensor& tau,
    const torch::Tensor& kap, const torch::Tensor& d_tau,
    const torch::Tensor& d_kap, const torch::Tensor& soc_bound,
    const torch::Tensor& active, int64_t zero_dim,
    int64_t nonnegative_dim, double step_fraction) {
  c10::cuda::CUDAGuard guard(s.device());
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  AT_DISPATCH_FLOATING_TYPES(
      s.scalar_type(), "grakone_hsd_centering_step", [&] {
        hsd_centering_step_kernel<scalar_t>
            <<<s.size(0), kThreads, 0, stream>>>(
                alpha.data_ptr<scalar_t>(), s.data_ptr<scalar_t>(),
                z.data_ptr<scalar_t>(), ds.data_ptr<scalar_t>(),
                dz.data_ptr<scalar_t>(), tau.data_ptr<scalar_t>(),
                kap.data_ptr<scalar_t>(), d_tau.data_ptr<scalar_t>(),
                d_kap.data_ptr<scalar_t>(), soc_bound.data_ptr<scalar_t>(),
                active.data_ptr<bool>(), s.size(1), zero_dim,
                nonnegative_dim, static_cast<scalar_t>(step_fraction));
      });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void hsd_centering_final_data(
    const torch::Tensor& target, const torch::Tensor& cost_scale,
    const torch::Tensor& tau, const torch::Tensor& q,
    const torch::Tensor& b, const torch::Tensor& xi,
    const torch::Tensor& pxi, const torch::Tensor& ray_gx0,
    const torch::Tensor& ray_gz0, const torch::Tensor& ray_gt0,
    torch::Tensor beta, torch::Tensor mu_g,
    torch::Tensor adjoint_p, torch::Tensor adjoint_a,
    torch::Tensor adjoint_d, torch::Tensor adjoint_t) {
  c10::cuda::CUDAGuard guard(target.device());
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  AT_DISPATCH_FLOATING_TYPES(
      target.scalar_type(), "grakone_hsd_centering_final", [&] {
        hsd_centering_final_data_kernel<scalar_t>
            <<<target.size(0), kThreads, 0, stream>>>(
                target.data_ptr<scalar_t>(), cost_scale.data_ptr<scalar_t>(),
                tau.data_ptr<scalar_t>(), q.data_ptr<scalar_t>(),
                b.data_ptr<scalar_t>(), xi.data_ptr<scalar_t>(),
                pxi.data_ptr<scalar_t>(), ray_gx0.data_ptr<scalar_t>(),
                ray_gz0.data_ptr<scalar_t>(), ray_gt0.data_ptr<scalar_t>(),
                beta.data_ptr<scalar_t>(), mu_g.data_ptr<scalar_t>(),
                adjoint_p.data_ptr<scalar_t>(), adjoint_a.data_ptr<scalar_t>(),
                adjoint_d.data_ptr<scalar_t>(), adjoint_t.data_ptr<scalar_t>(),
                target.size(0), xi.size(1), ray_gz0.size(1), q.stride(0),
                q.stride(1), b.stride(0), b.stride(1));
      });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void hsd_centering_trial_state(
    torch::Tensor trial_x, torch::Tensor trial_s, torch::Tensor trial_z,
    torch::Tensor trial_tau, torch::Tensor trial_kap,
    const torch::Tensor& x, const torch::Tensor& s,
    const torch::Tensor& z, const torch::Tensor& tau,
    const torch::Tensor& kap, const torch::Tensor& dx,
    const torch::Tensor& ds, const torch::Tensor& dz,
    const torch::Tensor& d_tau, const torch::Tensor& d_kap,
    const torch::Tensor& alpha) {
  c10::cuda::CUDAGuard guard(x.device());
  const int64_t width = std::max(x.size(1), s.size(1));
  const int64_t total = x.size(0) * width;
  const int blocks = static_cast<int>(std::min<int64_t>(
      (total + kThreads - 1) / kThreads, 65535));
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  AT_DISPATCH_FLOATING_TYPES(
      x.scalar_type(), "grakone_hsd_centering_trial", [&] {
        hsd_centering_trial_state_kernel<scalar_t>
            <<<blocks, kThreads, 0, stream>>>(
                trial_x.data_ptr<scalar_t>(), trial_s.data_ptr<scalar_t>(),
                trial_z.data_ptr<scalar_t>(), trial_tau.data_ptr<scalar_t>(),
                trial_kap.data_ptr<scalar_t>(), x.data_ptr<scalar_t>(),
                s.data_ptr<scalar_t>(), z.data_ptr<scalar_t>(),
                tau.data_ptr<scalar_t>(), kap.data_ptr<scalar_t>(),
                dx.data_ptr<scalar_t>(), ds.data_ptr<scalar_t>(),
                dz.data_ptr<scalar_t>(), d_tau.data_ptr<scalar_t>(),
                d_kap.data_ptr<scalar_t>(), alpha.data_ptr<scalar_t>(),
                x.size(0), x.size(1), s.size(1));
      });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

int hsd_centering_active(
    const torch::Tensor& merit, const torch::Tensor& risk, torch::Tensor active,
    torch::Tensor accepted, torch::Tensor steps,
    torch::Tensor control, int64_t iteration, double tolerance) {
  c10::cuda::CUDAGuard guard(merit.device());
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  C10_CUDA_CHECK(cudaMemsetAsync(control.data_ptr<int>(), 0, sizeof(int),
                                 stream));
  const int blocks = static_cast<int>(
      (merit.numel() + kThreads - 1) / kThreads);
  AT_DISPATCH_FLOATING_TYPES(
      merit.scalar_type(), "grakone_hsd_centering_active", [&] {
        hsd_centering_active_kernel<scalar_t><<<blocks, kThreads, 0, stream>>>(
            merit.data_ptr<scalar_t>(),
            risk.defined() ? risk.data_ptr<scalar_t>() : nullptr, active.data_ptr<bool>(),
            accepted.data_ptr<bool>(), steps.data_ptr<int64_t>(),
            control.data_ptr<int>(), merit.numel(), iteration,
            static_cast<scalar_t>(tolerance));
      });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  int host_control = 0;
  C10_CUDA_CHECK(cudaMemcpyAsync(&host_control, control.data_ptr<int>(),
      sizeof(int), cudaMemcpyDeviceToHost, stream));
  C10_CUDA_CHECK(cudaStreamSynchronize(stream));
  return host_control;
}

bool hsd_centering_accept(
    const torch::Tensor& active, torch::Tensor accepted,
    torch::Tensor trial_alpha, torch::Tensor full_merit,
    const torch::Tensor& current_merit, const torch::Tensor& current_phi,
    const torch::Tensor& trial_merit, const torch::Tensor& trial_phi,
    torch::Tensor control, int64_t line_search_iteration,
    bool refresh_k, double tolerance) {
  c10::cuda::CUDAGuard guard(trial_alpha.device());
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  const int one = 1;
  C10_CUDA_CHECK(cudaMemcpyAsync(control.data_ptr<int>(), &one, sizeof(int),
                                 cudaMemcpyHostToDevice, stream));
  const int blocks = static_cast<int>(
      (trial_alpha.numel() + kThreads - 1) / kThreads);
  AT_DISPATCH_FLOATING_TYPES(
      trial_alpha.scalar_type(), "grakone_hsd_centering_accept", [&] {
        hsd_centering_accept_kernel<scalar_t>
            <<<blocks, kThreads, 0, stream>>>(
                active.data_ptr<bool>(), accepted.data_ptr<bool>(),
                trial_alpha.data_ptr<scalar_t>(),
                full_merit.data_ptr<scalar_t>(),
                current_merit.data_ptr<scalar_t>(),
                current_phi.data_ptr<scalar_t>(),
                trial_merit.data_ptr<scalar_t>(),
                trial_phi.data_ptr<scalar_t>(), control.data_ptr<int>(),
                trial_alpha.numel(), line_search_iteration, refresh_k,
                static_cast<scalar_t>(tolerance));
      });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  int host_control = 0;
  C10_CUDA_CHECK(cudaMemcpyAsync(&host_control, control.data_ptr<int>(),
      sizeof(int), cudaMemcpyDeviceToHost, stream));
  C10_CUDA_CHECK(cudaStreamSynchronize(stream));
  return host_control != 0;
}

bool hsd_centering_watchdog(
    torch::Tensor accepted, torch::Tensor trial_alpha,
    const torch::Tensor& full_alpha, const torch::Tensor& full_merit,
    const torch::Tensor& current_merit, torch::Tensor control,
    bool refresh_k, double watchdog_ratio) {
  c10::cuda::CUDAGuard guard(trial_alpha.device());
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  const int one = 1;
  C10_CUDA_CHECK(cudaMemcpyAsync(control.data_ptr<int>(), &one, sizeof(int),
                                 cudaMemcpyHostToDevice, stream));
  const int blocks = static_cast<int>(
      (trial_alpha.numel() + kThreads - 1) / kThreads);
  AT_DISPATCH_FLOATING_TYPES(
      trial_alpha.scalar_type(), "grakone_hsd_centering_watchdog", [&] {
        hsd_centering_watchdog_kernel<scalar_t>
            <<<blocks, kThreads, 0, stream>>>(
                accepted.data_ptr<bool>(), trial_alpha.data_ptr<scalar_t>(),
                full_alpha.data_ptr<scalar_t>(),
                full_merit.data_ptr<scalar_t>(),
                current_merit.data_ptr<scalar_t>(), control.data_ptr<int>(),
                trial_alpha.numel(), refresh_k,
                static_cast<scalar_t>(watchdog_ratio));
      });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  int host_control = 0;
  C10_CUDA_CHECK(cudaMemcpyAsync(&host_control, control.data_ptr<int>(),
      sizeof(int), cudaMemcpyDeviceToHost, stream));
  C10_CUDA_CHECK(cudaStreamSynchronize(stream));
  return host_control != 0;
}

void hsd_centering_update(
    torch::Tensor x, torch::Tensor s, torch::Tensor z,
    torch::Tensor tau, torch::Tensor kap,
    const torch::Tensor& dx, const torch::Tensor& ds,
    const torch::Tensor& dz, const torch::Tensor& d_tau,
    const torch::Tensor& d_kap, const torch::Tensor& alpha) {
  c10::cuda::CUDAGuard guard(x.device());
  const int64_t width = std::max(x.size(1), s.size(1));
  const int64_t total = x.size(0) * width;
  const int blocks = static_cast<int>(std::min<int64_t>(
      (total + kThreads - 1) / kThreads, 65535));
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  AT_DISPATCH_FLOATING_TYPES(
      x.scalar_type(), "grakone_hsd_centering_update", [&] {
        hsd_centering_update_kernel<scalar_t>
            <<<blocks, kThreads, 0, stream>>>(
                x.data_ptr<scalar_t>(), s.data_ptr<scalar_t>(),
                z.data_ptr<scalar_t>(), tau.data_ptr<scalar_t>(),
                kap.data_ptr<scalar_t>(), dx.data_ptr<scalar_t>(),
                ds.data_ptr<scalar_t>(), dz.data_ptr<scalar_t>(),
                d_tau.data_ptr<scalar_t>(), d_kap.data_ptr<scalar_t>(),
                alpha.data_ptr<scalar_t>(), x.size(0), x.size(1), s.size(1));
      });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
