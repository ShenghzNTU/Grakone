// Interior-point iterate: start, residuals, convergence, certificates, update.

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

// Rescaling a row divides x, s, z, tau and kappa by max(tau, kappa). Every
// thread of the two kernels below reads tau and kappa of its row, so neither
// kernel writes them: hsd_rescale_scalars_kernel does, launched afterwards on
// the same stream.
template <typename scalar_t>
__global__ void hsd_rescale_kernel(
    scalar_t* __restrict__ x,
    scalar_t* __restrict__ s,
    scalar_t* __restrict__ z,
    const scalar_t* __restrict__ tau,
    const scalar_t* __restrict__ kap,
    int64_t batch_size,
    int64_t n,
    int64_t m,
    int64_t width) {
  const int64_t linear =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (linear >= batch_size * width) {
    return;
  }
  const int64_t batch = linear / width;
  const int64_t coordinate = linear - batch * width;
  const scalar_t scale = tau[batch] > kap[batch]
      ? tau[batch] : kap[batch];
  if (!(scale > scalar_t(1e2))) {
    return;
  }
  const scalar_t inverse = scalar_t(1) / scale;
  if (coordinate < n) {
    x[batch * n + coordinate] *= inverse;
  }
  if (coordinate < m) {
    s[batch * m + coordinate] *= inverse;
    z[batch * m + coordinate] *= inverse;
  }
}

template <typename scalar_t>
__global__ void hsd_rescale_active_kernel(
    scalar_t* __restrict__ x,
    scalar_t* __restrict__ s,
    scalar_t* __restrict__ z,
    const scalar_t* __restrict__ tau,
    const scalar_t* __restrict__ kap,
    const bool* __restrict__ finished,
    int64_t batch_size,
    int64_t n,
    int64_t m,
    int64_t width) {
  const int64_t linear =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (linear >= batch_size * width) {
    return;
  }
  const int64_t batch = linear / width;
  if (finished[batch]) {
    return;
  }
  const int64_t coordinate = linear - batch * width;
  const scalar_t scale = tau[batch] > kap[batch]
      ? tau[batch] : kap[batch];
  if (!(scale > scalar_t(1e2))) {
    return;
  }
  const scalar_t inverse = scalar_t(1) / scale;
  if (coordinate < n) {
    x[batch * n + coordinate] *= inverse;
  }
  if (coordinate < m) {
    s[batch * m + coordinate] *= inverse;
    z[batch * m + coordinate] *= inverse;
  }
}

template <typename scalar_t>
__global__ void hsd_rescale_scalars_kernel(
    scalar_t* __restrict__ tau,
    scalar_t* __restrict__ kap,
    const bool* __restrict__ finished,
    int64_t batch_size) {
  const int64_t batch =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (batch >= batch_size || (finished && finished[batch])) {
    return;
  }
  const scalar_t scale = tau[batch] > kap[batch]
      ? tau[batch] : kap[batch];
  if (!(scale > scalar_t(1e2))) {
    return;
  }
  const scalar_t inverse = scalar_t(1) / scale;
  tau[batch] *= inverse;
  kap[batch] *= inverse;
}

template <typename scalar_t>
__global__ void hsd_update_certificates_kernel(
    const scalar_t* __restrict__ x,
    const scalar_t* __restrict__ s,
    const scalar_t* __restrict__ z,
    const scalar_t* __restrict__ tau,
    const scalar_t* __restrict__ px,
    const scalar_t* __restrict__ rx,
    const scalar_t* __restrict__ rz,
    const scalar_t* __restrict__ q,
    const scalar_t* __restrict__ b,
    const scalar_t* __restrict__ d,
    const scalar_t* __restrict__ e,
    const scalar_t* __restrict__ c,
    const bool* __restrict__ gate,
    bool* __restrict__ pinf,
    bool* __restrict__ dinf,
    int64_t n,
    int64_t m,
    int64_t q_stride0,
    int64_t q_stride1,
    int64_t b_stride0,
    int64_t b_stride1,
    int64_t d_stride0,
    int64_t d_stride1,
    int64_t e_stride0,
    int64_t e_stride1,
    int64_t c_stride0,
    scalar_t tolerance_abs,
    scalar_t tolerance_rel) {
  const int64_t batch = blockIdx.x;
  if (!gate[batch]) {
    return;
  }
  const int64_t x_base = batch * n;
  const int64_t cone_base = batch * m;
  scalar_t local[8] = {scalar_t(0), scalar_t(0), scalar_t(0), scalar_t(0),
                       scalar_t(0), scalar_t(0), scalar_t(0), scalar_t(0)};
  for (int64_t i = threadIdx.x; i < n; i += blockDim.x) {
    const scalar_t xv = x[x_base + i];
    const scalar_t dv = d[batch * d_stride0 + i * d_stride1];
    const scalar_t pxv = px[x_base + i];
    const scalar_t qv = q[batch * q_stride0 + i * q_stride1];
    const scalar_t scaled_x = dv * xv;
    const scalar_t atz = -(rx[x_base + i] + pxv + qv * tau[batch]) / dv;
    const scalar_t scaled_px = pxv / dv;
    local[0] += qv * xv;
    local[2] += scaled_x * scaled_x;
    local[5] += atz * atz;
    local[6] += scaled_px * scaled_px;
  }
  for (int64_t i = threadIdx.x; i < m; i += blockDim.x) {
    const scalar_t sv = s[cone_base + i];
    const scalar_t zv = z[cone_base + i];
    const scalar_t bv = b[batch * b_stride0 + i * b_stride1];
    const scalar_t ev = e[batch * e_stride0 + i * e_stride1];
    const scalar_t scaled_s = sv / ev;
    const scalar_t scaled_z = ev * zv;
    const scalar_t axs = (rz[cone_base + i] + bv * tau[batch]) / ev;
    local[1] += bv * zv;
    local[3] += scaled_s * scaled_s;
    local[4] += scaled_z * scaled_z;
    local[7] += axs * axs;
  }

  __shared__ scalar_t reduction[8][kThreads];
  for (int quantity = 0; quantity < 8; ++quantity) {
    reduction[quantity][threadIdx.x] = local[quantity];
  }
  __syncthreads();
  for (int offset = blockDim.x / 2; offset > 0; offset >>= 1) {
    if (threadIdx.x < offset) {
      for (int quantity = 0; quantity < 8; ++quantity) {
        reduction[quantity][threadIdx.x] +=
            reduction[quantity][threadIdx.x + offset];
      }
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    const scalar_t cinv = scalar_t(1) / c[batch * c_stride0];
    const scalar_t dot_qx = reduction[0][0] * cinv;
    const scalar_t dot_bz = reduction[1][0] * cinv;
    const scalar_t norm_x = sqrt(reduction[2][0]);
    const scalar_t norm_s = sqrt(reduction[3][0]);
    const scalar_t norm_z = sqrt(reduction[4][0]) * cinv;
    const scalar_t res_pinf = sqrt(reduction[5][0]) * cinv
        / (norm_z > scalar_t(1) ? norm_z : scalar_t(1));
    const scalar_t px_denominator = norm_x > scalar_t(1)
        ? norm_x : scalar_t(1);
    const scalar_t axs_scale = norm_x + norm_s;
    const scalar_t axs_denominator = axs_scale > scalar_t(1)
        ? axs_scale : scalar_t(1);
    const scalar_t res_dinf_px = sqrt(reduction[6][0]) * cinv
        / px_denominator;
    const scalar_t res_dinf_axs = sqrt(reduction[7][0])
        / axs_denominator;
    const scalar_t res_dinf = res_dinf_px > res_dinf_axs
        ? res_dinf_px : res_dinf_axs;
    const bool new_p = dot_bz < -tolerance_abs
        && res_pinf < -tolerance_rel * dot_bz;
    const bool new_d = !new_p && dot_qx < -tolerance_abs
        && res_dinf < -tolerance_rel * dot_qx;
    pinf[batch] = pinf[batch] || new_p;
    dinf[batch] = dinf[batch] || new_d;
  }
}

template <typename scalar_t>
__global__ void hsd_convergence_kernel(
    const scalar_t* __restrict__ x,
    const scalar_t* __restrict__ s,
    const scalar_t* __restrict__ z,
    const scalar_t* __restrict__ tau,
    const scalar_t* __restrict__ kap,
    const scalar_t* __restrict__ px,
    const scalar_t* __restrict__ rx,
    const scalar_t* __restrict__ rz,
    const scalar_t* __restrict__ q,
    const scalar_t* __restrict__ b,
    scalar_t* __restrict__ mu,
    bool* __restrict__ converged,
    int64_t n,
    int64_t m,
    int64_t q_stride0,
    int64_t q_stride1,
    int64_t b_stride0,
    int64_t b_stride1,
    int64_t zero_dim,
    int64_t cone_degree,
    scalar_t tolerance_gap_abs,
    scalar_t tolerance_gap_rel,
    scalar_t tolerance_feas) {
  const int64_t batch = blockIdx.x;
  const scalar_t tau_value = tau[batch];
  const scalar_t inverse_tau = scalar_t(1) / tau_value;
  // Sums: xPx, qx, bz, sz.  Maxima: x, q, rx, s, z, b, rz.
  scalar_t local[11] = {
      scalar_t(0), scalar_t(0), scalar_t(0), scalar_t(0),
      scalar_t(0), scalar_t(0), scalar_t(0), scalar_t(0),
      scalar_t(0), scalar_t(0), scalar_t(0)};
  int local_nonfinite =
      (!isfinite(static_cast<double>(tau_value))
       || !isfinite(static_cast<double>(kap[batch]))
       || tau_value == scalar_t(0));
  const int64_t x_base = batch * n;
  const int64_t cone_base = batch * m;
  for (int64_t i = threadIdx.x; i < n; i += blockDim.x) {
    const scalar_t xv = x[x_base + i];
    const scalar_t pxv = px[x_base + i];
    const scalar_t rxv = rx[x_base + i];
    const scalar_t qv = q[batch * q_stride0 + i * q_stride1];
    const scalar_t xbar = xv * inverse_tau;
    const scalar_t pxbar = pxv * inverse_tau;
    local[0] += xbar * pxbar;
    local[1] += qv * xbar;
    const scalar_t abs_x = xbar < scalar_t(0) ? -xbar : xbar;
    const scalar_t abs_q = qv < scalar_t(0) ? -qv : qv;
    const scalar_t abs_rx = rxv < scalar_t(0) ? -rxv : rxv;
    local[4] = abs_x > local[4] ? abs_x : local[4];
    local[5] = abs_q > local[5] ? abs_q : local[5];
    local[6] = abs_rx > local[6] ? abs_rx : local[6];
    local_nonfinite |= (!isfinite(static_cast<double>(xv))
                        || !isfinite(static_cast<double>(pxv))
                        || !isfinite(static_cast<double>(rxv))
                        || !isfinite(static_cast<double>(qv)));
  }
  for (int64_t i = threadIdx.x; i < m; i += blockDim.x) {
    const scalar_t sv = s[cone_base + i];
    const scalar_t zv = z[cone_base + i];
    const scalar_t rzv = rz[cone_base + i];
    const scalar_t bv = b[batch * b_stride0 + i * b_stride1];
    const scalar_t sbar = sv * inverse_tau;
    const scalar_t zbar = zv * inverse_tau;
    local[2] += bv * zbar;
    if (i >= zero_dim) {
      local[3] += sv * zv;
    }
    const scalar_t abs_s = sbar < scalar_t(0) ? -sbar : sbar;
    const scalar_t abs_z = zbar < scalar_t(0) ? -zbar : zbar;
    const scalar_t abs_b = bv < scalar_t(0) ? -bv : bv;
    const scalar_t abs_rz = rzv < scalar_t(0) ? -rzv : rzv;
    local[7] = abs_s > local[7] ? abs_s : local[7];
    local[8] = abs_z > local[8] ? abs_z : local[8];
    local[9] = abs_b > local[9] ? abs_b : local[9];
    local[10] = abs_rz > local[10] ? abs_rz : local[10];
    local_nonfinite |= (!isfinite(static_cast<double>(sv))
                        || !isfinite(static_cast<double>(zv))
                        || !isfinite(static_cast<double>(rzv))
                        || !isfinite(static_cast<double>(bv)));
  }

  __shared__ scalar_t reduction[11][kThreads];
  __shared__ int nonfinite[kThreads];
  for (int quantity = 0; quantity < 11; ++quantity) {
    reduction[quantity][threadIdx.x] = local[quantity];
  }
  nonfinite[threadIdx.x] = local_nonfinite;
  __syncthreads();
  for (int offset = blockDim.x / 2; offset > 0; offset >>= 1) {
    if (threadIdx.x < offset) {
      reduction[0][threadIdx.x] += reduction[0][threadIdx.x + offset];
      reduction[1][threadIdx.x] += reduction[1][threadIdx.x + offset];
      reduction[2][threadIdx.x] += reduction[2][threadIdx.x + offset];
      reduction[3][threadIdx.x] += reduction[3][threadIdx.x + offset];
      for (int quantity = 4; quantity < 11; ++quantity) {
        const scalar_t other = reduction[quantity][threadIdx.x + offset];
        reduction[quantity][threadIdx.x] =
            other > reduction[quantity][threadIdx.x]
            ? other : reduction[quantity][threadIdx.x];
      }
      nonfinite[threadIdx.x] |= nonfinite[threadIdx.x + offset];
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    const scalar_t mu_value =
        (reduction[3][0] + tau_value * kap[batch])
        / static_cast<scalar_t>(cone_degree + 1);
    mu[batch] = mu_value;
    const scalar_t objective_p =
        scalar_t(0.5) * reduction[0][0] + reduction[1][0];
    const scalar_t objective_d =
        -scalar_t(0.5) * reduction[0][0] - reduction[2][0];
    scalar_t gap = objective_p - objective_d;
    gap = gap < scalar_t(0) ? -gap : gap;
    const scalar_t abs_p = objective_p < scalar_t(0)
        ? -objective_p : objective_p;
    const scalar_t abs_d = objective_d < scalar_t(0)
        ? -objective_d : objective_d;
    const scalar_t min_objective = abs_p < abs_d ? abs_p : abs_d;
    const scalar_t gap_scale = min_objective > scalar_t(1)
        ? min_objective : scalar_t(1);
    const scalar_t scale_p_raw =
        reduction[9][0] + reduction[4][0] + reduction[7][0];
    const scalar_t scale_d_raw =
        reduction[5][0] + reduction[4][0] + reduction[8][0];
    const scalar_t scale_p = scale_p_raw > scalar_t(1)
        ? scale_p_raw : scalar_t(1);
    const scalar_t scale_d = scale_d_raw > scalar_t(1)
        ? scale_d_raw : scalar_t(1);
    const scalar_t residual_p = reduction[10][0] / (tau_value * scale_p);
    const scalar_t residual_d = reduction[6][0] / (tau_value * scale_d);
    const bool gap_ok = gap < tolerance_gap_abs
        || gap / gap_scale < tolerance_gap_rel;
    const bool feasibility_ok = residual_p < tolerance_feas
        && residual_d < tolerance_feas;
    converged[batch] = !nonfinite[0]
        && isfinite(static_cast<double>(mu_value))
        && gap_ok && feasibility_ok;
  }
}

template <typename scalar_t>
__global__ void hsd_update_state_kernel(
    scalar_t* __restrict__ x,
    scalar_t* __restrict__ s,
    scalar_t* __restrict__ z,
    scalar_t* __restrict__ tau,
    scalar_t* __restrict__ kap,
    const scalar_t* __restrict__ dx,
    const scalar_t* __restrict__ ds,
    const scalar_t* __restrict__ dz,
    const scalar_t* __restrict__ dtau,
    const scalar_t* __restrict__ dkap,
    const scalar_t* __restrict__ alpha,
    const bool* __restrict__ finished,
    int64_t batch_size, int64_t n, int64_t m,
    int64_t zero_dim, int64_t nonnegative_dim) {
  const int64_t width = n > m ? n : m;
  const int64_t linear = static_cast<int64_t>(blockIdx.x) * blockDim.x
      + threadIdx.x;
  if (linear >= batch_size * width) return;
  const int64_t batch = linear / width;
  if (finished[batch]) return;
  const int64_t coordinate = linear - batch * width;
  const scalar_t step = alpha[batch];
  if (coordinate < n) {
    const int64_t index = batch * n + coordinate;
    x[index] = rounded_add(x[index], rounded_multiply(step, dx[index]));
  }
  if (coordinate < m) {
    const int64_t index = batch * m + coordinate;
    scalar_t s_value = rounded_add(
        s[index], rounded_multiply(step, ds[index]));
    scalar_t z_value = rounded_add(
        z[index], rounded_multiply(step, dz[index]));
    if (coordinate >= zero_dim
        && coordinate < zero_dim + nonnegative_dim) {
      s_value = s_value > scalar_t(1e-14) ? s_value : scalar_t(1e-14);
      z_value = z_value > scalar_t(1e-14) ? z_value : scalar_t(1e-14);
    }
    s[index] = s_value;
    z[index] = z_value;
  }
  if (coordinate == 0) {
    scalar_t tau_value = rounded_add(
        tau[batch], rounded_multiply(step, dtau[batch]));
    scalar_t kap_value = rounded_add(
        kap[batch], rounded_multiply(step, dkap[batch]));
    tau[batch] = tau_value > scalar_t(1e-14)
        ? tau_value : scalar_t(1e-14);
    kap[batch] = kap_value > scalar_t(1e-14)
        ? kap_value : scalar_t(1e-14);
  }
}

template <typename scalar_t>
__global__ void initial_kkt_cone_kernel(
    scalar_t* __restrict__ values,
    const int64_t* __restrict__ hs_positions,
    int64_t batch_size,
    int64_t nnz,
    int64_t hs_count) {
  const int64_t total_hs = batch_size * hs_count;
  for (int64_t index =
           static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       index < total_hs;
       index += static_cast<int64_t>(blockDim.x) * gridDim.x) {
    const int64_t batch = index / hs_count;
    const int64_t item = index - batch * hs_count;
    values[batch * nnz + hs_positions[item]] = scalar_t(0);
  }
}

template <typename scalar_t>
__global__ void initial_kkt_diagonal_kernel(
    scalar_t* __restrict__ values,
    const int64_t* __restrict__ diagonal_positions,
    int64_t batch_size,
    int64_t nnz,
    int64_t diagonal_count) {
  const int64_t total_diagonal = batch_size * diagonal_count;
  for (int64_t index =
           static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       index < total_diagonal;
       index += static_cast<int64_t>(blockDim.x) * gridDim.x) {
    const int64_t batch = index / diagonal_count;
    const int64_t item = index - batch * diagonal_count;
    values[batch * nnz + diagonal_positions[item]] = scalar_t(-1);
  }
}

template <typename scalar_t>
__global__ void initial_rhs_kernel(
    scalar_t* __restrict__ rhs,
    const scalar_t* __restrict__ q,
    const scalar_t* __restrict__ b,
    int64_t batch_size,
    int64_t n,
    int64_t m,
    int64_t nrhs,
    bool linear_program) {
  const int64_t dimension = n + m;
  const int64_t total = batch_size * nrhs * dimension;
  for (int64_t index =
           static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       index < total;
       index += static_cast<int64_t>(blockDim.x) * gridDim.x) {
    const int64_t column = index % dimension;
    const int64_t packed = index / dimension;
    const int64_t right_hand_side = packed % nrhs;
    const int64_t batch = packed / nrhs;
    scalar_t value = scalar_t(0);
    if (linear_program) {
      if (right_hand_side == 0 && column >= n) {
        value = b[batch * m + column - n];
      } else if (right_hand_side == 1 && column < n) {
        value = -q[batch * n + column];
      }
    } else {
      value = column < n
          ? -q[batch * n + column]
          : b[batch * m + column - n];
    }
    rhs[index] = value;
  }
}

template <typename scalar_t>
__global__ void recover_initial_base_kernel(
    const scalar_t* __restrict__ solution,
    scalar_t* __restrict__ x,
    scalar_t* __restrict__ s,
    scalar_t* __restrict__ z,
    scalar_t* __restrict__ tau,
    scalar_t* __restrict__ kappa,
    int64_t batch_size,
    int64_t n,
    int64_t m,
    int64_t zero_dim,
    int64_t nonnegative_dim,
    int64_t nrhs,
    bool linear_program) {
  const int64_t batch = blockIdx.x;
  if (batch >= batch_size) return;
  const int64_t dimension = n + m;
  const scalar_t* first = solution + batch * nrhs * dimension;
  const scalar_t* dual = linear_program ? first + dimension : first;

  for (int64_t column = threadIdx.x; column < n;
       column += blockDim.x) {
    x[batch * n + column] = first[column];
  }
  for (int64_t row = threadIdx.x; row < m; row += blockDim.x) {
    s[batch * m + row] = scalar_t(0);
    z[batch * m + row] = row < zero_dim
        ? dual[n + row] : scalar_t(0);
  }

  scalar_t minimum_s = std::numeric_limits<scalar_t>::infinity();
  scalar_t minimum_z = std::numeric_limits<scalar_t>::infinity();
  for (int64_t local = threadIdx.x; local < nonnegative_dim;
       local += blockDim.x) {
    const int64_t row = zero_dim + local;
    const scalar_t s_value = -first[n + row];
    const scalar_t z_value = dual[n + row];
    minimum_s = s_value < minimum_s ? s_value : minimum_s;
    minimum_z = z_value < minimum_z ? z_value : minimum_z;
  }
  __shared__ scalar_t reduction_s[kThreads];
  __shared__ scalar_t reduction_z[kThreads];
  reduction_s[threadIdx.x] = minimum_s;
  reduction_z[threadIdx.x] = minimum_z;
  __syncthreads();
  for (int offset = blockDim.x / 2; offset > 0; offset >>= 1) {
    if (threadIdx.x < offset) {
      const scalar_t other_s = reduction_s[threadIdx.x + offset];
      const scalar_t other_z = reduction_z[threadIdx.x + offset];
      reduction_s[threadIdx.x] = other_s < reduction_s[threadIdx.x]
          ? other_s : reduction_s[threadIdx.x];
      reduction_z[threadIdx.x] = other_z < reduction_z[threadIdx.x]
          ? other_z : reduction_z[threadIdx.x];
    }
    __syncthreads();
  }
  if (nonnegative_dim > 0) {
    const scalar_t s_shift = fmax(-reduction_s[0] + scalar_t(1), scalar_t(1));
    const scalar_t z_shift = fmax(-reduction_z[0] + scalar_t(1), scalar_t(1));
    for (int64_t local = threadIdx.x; local < nonnegative_dim;
         local += blockDim.x) {
      const int64_t row = zero_dim + local;
      s[batch * m + row] = -first[n + row] + s_shift;
      z[batch * m + row] = dual[n + row] + z_shift;
    }
  }
  if (threadIdx.x == 0) {
    tau[batch] = scalar_t(1);
    kappa[batch] = scalar_t(1);
  }
}

template <typename scalar_t>
__global__ void recover_initial_soc_kernel(
    const scalar_t* __restrict__ solution,
    scalar_t* __restrict__ s,
    scalar_t* __restrict__ z,
    const int64_t* __restrict__ starts,
    const int64_t* __restrict__ dims,
    int64_t batch_size,
    int64_t n,
    int64_t m,
    int64_t nrhs,
    int64_t cone_count,
    bool linear_program) {
  const int64_t index =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index >= batch_size * cone_count) return;
  const int64_t batch = index / cone_count;
  const int64_t cone = index - batch * cone_count;
  const int64_t start = starts[cone];
  const int64_t dim = dims[cone];
  const int64_t dimension = n + m;
  const scalar_t* first = solution + batch * nrhs * dimension;
  const scalar_t* dual = linear_program ? first + dimension : first;

  scalar_t s_tail_square = scalar_t(0);
  scalar_t z_tail_square = scalar_t(0);
  for (int64_t local = 1; local < dim; ++local) {
    const scalar_t sv = -first[n + start + local];
    const scalar_t zv = dual[n + start + local];
    s_tail_square += sv * sv;
    z_tail_square += zv * zv;
    s[batch * m + start + local] = sv;
    z[batch * m + start + local] = zv;
  }
  const scalar_t s_head = -first[n + start];
  const scalar_t z_head = dual[n + start];
  const scalar_t s_norm = sqrt(s_tail_square);
  const scalar_t z_norm = sqrt(z_tail_square);
  const scalar_t s_margin = s_head - s_norm;
  const scalar_t z_margin = z_head - z_norm;
  const scalar_t s_target = fmax(
      fmax(s_margin, scalar_t(0)) * scalar_t(0.1), scalar_t(1));
  const scalar_t z_target = fmax(
      fmax(z_margin, scalar_t(0)) * scalar_t(0.1), scalar_t(1));
  scalar_t shifted_s = s_head;
  scalar_t shifted_z = z_head;
  if (s_margin <= scalar_t(0)) {
    shifted_s = s_norm - s_margin + s_target;
  } else if (s_margin < s_target) {
    shifted_s = s_head + s_target - s_margin;
  }
  if (z_margin <= scalar_t(0)) {
    shifted_z = z_norm - z_margin + z_target;
  } else if (z_margin < z_target) {
    shifted_z = z_head + z_target - z_margin;
  }
  s[batch * m + start] = shifted_s;
  z[batch * m + start] = shifted_z;
}

template <typename scalar_t>
__global__ void hsd_recover_output_kernel(
    scalar_t* __restrict__ x_solution,
    scalar_t* __restrict__ s_solution,
    scalar_t* __restrict__ z_solution,
    int8_t* __restrict__ status,
    const scalar_t* __restrict__ x,
    const scalar_t* __restrict__ s,
    const scalar_t* __restrict__ z,
    const scalar_t* __restrict__ tau,
    const scalar_t* __restrict__ kap,
    const bool* __restrict__ converged,
    const bool* __restrict__ primal_infeasible,
    const bool* __restrict__ dual_infeasible,
    const scalar_t* __restrict__ d,
    const scalar_t* __restrict__ e,
    const scalar_t* __restrict__ c,
    int64_t batch_size,
    int64_t n,
    int64_t m) {
  const int64_t width = n > m ? n : m;
  const int64_t total = batch_size * width;
  for (int64_t linear =
           static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       linear < total;
       linear += static_cast<int64_t>(blockDim.x) * gridDim.x) {
    const int64_t batch = linear / width;
    const int64_t coordinate = linear - batch * width;
    const bool solved = converged[batch];
    const bool primal = primal_infeasible[batch];
    const bool dual = dual_infeasible[batch];
    const bool certificate = (primal || dual) && !solved;
    const scalar_t denominator = certificate ? kap[batch] : tau[batch];
    if (coordinate < n) {
      const int64_t item = batch * n + coordinate;
      x_solution[item] = x[item] / denominator * d[item];
    }
    if (coordinate < m) {
      const int64_t item = batch * m + coordinate;
      s_solution[item] = s[item] / denominator / e[item];
      z_solution[item] = z[item] / denominator * e[item] / c[batch];
    }
    if (coordinate == 0) {
      // The first of these that holds: solved, primal infeasible, dual
      // infeasible; otherwise max iterations.
      status[batch] = solved ? int8_t(0)
          : (primal ? int8_t(2) : (dual ? int8_t(3) : int8_t(1)));
    }
  }
}

template <typename scalar_t>
__global__ void hsd_original_objective_kernel(
    scalar_t* __restrict__ objective,
    const scalar_t* __restrict__ x,
    const scalar_t* __restrict__ p,
    const scalar_t* __restrict__ q,
    int64_t batch_size,
    int64_t n,
    int64_t p_stride0,
    int64_t p_stride1,
    int64_t p_stride2,
    int64_t q_stride0,
    int64_t q_stride1,
    bool p_batched,
    bool p_is_zero) {
  const int64_t batch = blockIdx.x;
  if (batch >= batch_size) return;
  scalar_t partial = scalar_t(0);
  for (int64_t row = threadIdx.x; row < n; row += blockDim.x) {
    const scalar_t x_row = x[batch * n + row];
    scalar_t px = scalar_t(0);
    if (!p_is_zero) {
      for (int64_t column = 0; column < n; ++column) {
        const int64_t p_index = p_batched
            ? batch * p_stride0 + row * p_stride1 + column * p_stride2
            : row * p_stride1 + column * p_stride2;
        px += p[p_index] * x[batch * n + column];
      }
    }
    partial += scalar_t(0.5) * x_row * px
        + q[batch * q_stride0 + row * q_stride1] * x_row;
  }
  __shared__ scalar_t reduction[kThreads];
  reduction[threadIdx.x] = partial;
  __syncthreads();
  for (int offset = blockDim.x / 2; offset > 0; offset >>= 1) {
    if (threadIdx.x < offset) {
      reduction[threadIdx.x] += reduction[threadIdx.x + offset];
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) objective[batch] = reduction[0];
}

template <typename scalar_t>
__global__ void hsd_sparse_original_objective_kernel(
    scalar_t* __restrict__ objective,
    const scalar_t* __restrict__ x,
    const scalar_t* __restrict__ p,
    const scalar_t* __restrict__ q,
    const int64_t* __restrict__ row_offsets,
    const int64_t* __restrict__ columns,
    const int64_t* __restrict__ source,
    int64_t batch_size,
    int64_t n,
    int64_t q_stride0,
    int64_t q_stride1) {
  const int64_t batch = blockIdx.x;
  if (batch >= batch_size) return;
  scalar_t partial = scalar_t(0);
  for (int64_t row = threadIdx.x; row < n; row += blockDim.x) {
    scalar_t px = scalar_t(0);
    for (int64_t entry = row_offsets[row];
         entry < row_offsets[row + 1]; ++entry) {
      px += p[source[entry]] * x[batch * n + columns[entry]];
    }
    const scalar_t x_row = x[batch * n + row];
    partial += scalar_t(0.5) * x_row * px
        + q[batch * q_stride0 + row * q_stride1] * x_row;
  }
  __shared__ scalar_t reduction[kThreads];
  reduction[threadIdx.x] = partial;
  __syncthreads();
  for (int offset = blockDim.x / 2; offset > 0; offset >>= 1) {
    if (threadIdx.x < offset) {
      reduction[threadIdx.x] += reduction[threadIdx.x + offset];
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) objective[batch] = reduction[0];
}

template <typename scalar_t>
__global__ void hsd_residual_kernel(
    scalar_t* __restrict__ rx,
    scalar_t* __restrict__ rz,
    const scalar_t* __restrict__ px,
    const scalar_t* __restrict__ atz,
    const scalar_t* __restrict__ ax,
    const scalar_t* __restrict__ s,
    const scalar_t* __restrict__ q,
    const scalar_t* __restrict__ b,
    const scalar_t* __restrict__ tau,
    int64_t batch_size,
    int64_t n,
    int64_t m) {
  const int64_t width = n > m ? n : m;
  const int64_t total = batch_size * width;
  for (int64_t linear =
           static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       linear < total;
       linear += static_cast<int64_t>(blockDim.x) * gridDim.x) {
    const int64_t batch = linear / width;
    const int64_t coordinate = linear - batch * width;
    if (coordinate < n) {
      const int64_t index = batch * n + coordinate;
      rx[index] = -(px[index] + atz[index]
                    + q[index] * tau[batch]);
    }
    if (coordinate < m) {
      const int64_t index = batch * m + coordinate;
      rz[index] = ax[index] + s[index] - b[index] * tau[batch];
    }
  }
}

template <typename scalar_t>
__global__ void checkpoint_complementarity_base_kernel(
    scalar_t* __restrict__ complementarity,
    const scalar_t* __restrict__ s,
    const scalar_t* __restrict__ z,
    const scalar_t* __restrict__ mu,
    int64_t batch_size,
    int64_t m,
    int64_t zero_dim,
    int64_t nonnegative_dim) {
  const int64_t total = batch_size * m;
  for (int64_t index =
           static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       index < total;
       index += static_cast<int64_t>(blockDim.x) * gridDim.x) {
    const int64_t batch = index / m;
    const int64_t coordinate = index - batch * m;
    scalar_t value = scalar_t(0);
    if (coordinate >= zero_dim
        && coordinate < zero_dim + nonnegative_dim) {
      value = s[index] * z[index] - mu[batch];
    }
    complementarity[index] = value;
  }
}

template <typename scalar_t>
__global__ void checkpoint_finalize_kernel(
    const scalar_t* __restrict__ x,
    const scalar_t* __restrict__ s,
    const scalar_t* __restrict__ z,
    const scalar_t* __restrict__ tau,
    const scalar_t* __restrict__ kap,
    const scalar_t* __restrict__ mu,
    const scalar_t* __restrict__ cost_scale,
    const scalar_t* __restrict__ complementarity,
    const bool* __restrict__ finished,
    scalar_t* __restrict__ seed_x,
    scalar_t* __restrict__ seed_s,
    scalar_t* __restrict__ seed_z,
    scalar_t* __restrict__ seed_tau,
    scalar_t* __restrict__ seed_kap,
    scalar_t* __restrict__ seed_score,
    scalar_t* __restrict__ seed_centrality,
    scalar_t* __restrict__ seed_mu_original,
    int64_t batch_size,
    int64_t n,
    int64_t m,
    scalar_t target_mu) {
  const int64_t batch = blockIdx.x;
  scalar_t local = scalar_t(0);
  for (int64_t coordinate = threadIdx.x; coordinate < m;
       coordinate += blockDim.x) {
    const scalar_t value = fabs(complementarity[batch * m + coordinate]);
    local = value > local ? value : local;
  }
  __shared__ scalar_t reduction[kThreads];
  __shared__ bool improve;
  reduction[threadIdx.x] = local;
  __syncthreads();
  for (int offset = blockDim.x / 2; offset > 0; offset >>= 1) {
    if (threadIdx.x < offset) {
      const scalar_t other = reduction[threadIdx.x + offset];
      reduction[threadIdx.x] = other > reduction[threadIdx.x]
          ? other : reduction[threadIdx.x];
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    const scalar_t denominator = mu[batch] > scalar_t(1e-30)
        ? mu[batch] : scalar_t(1e-30);
    scalar_t centrality = reduction[0] / denominator;
    const scalar_t scalar_residual =
        fabs(tau[batch] * kap[batch] - mu[batch]) / denominator;
    centrality = scalar_residual > centrality
        ? scalar_residual : centrality;
    scalar_t mu_denominator = cost_scale[batch]
        * tau[batch] * tau[batch];
    mu_denominator = mu_denominator > scalar_t(1e-30)
        ? mu_denominator : scalar_t(1e-30);
    const scalar_t mu_original = mu[batch] / mu_denominator;
    const scalar_t ratio = mu_original / target_mu;
    const scalar_t distance = fabs(log(
        ratio > scalar_t(1e-30) ? ratio : scalar_t(1e-30)));
    improve = !finished[batch]
        && isfinite(static_cast<double>(distance))
        && distance < seed_score[batch];
    if (improve) {
      seed_tau[batch] = tau[batch];
      seed_kap[batch] = kap[batch];
      seed_score[batch] = distance;
      seed_centrality[batch] = centrality;
      seed_mu_original[batch] = mu_original;
    }
  }
  __syncthreads();
  if (improve) {
    for (int64_t coordinate = threadIdx.x; coordinate < n;
         coordinate += blockDim.x) {
      seed_x[batch * n + coordinate] = x[batch * n + coordinate];
    }
    for (int64_t coordinate = threadIdx.x; coordinate < m;
         coordinate += blockDim.x) {
      seed_s[batch * m + coordinate] = s[batch * m + coordinate];
      seed_z[batch * m + coordinate] = z[batch * m + coordinate];
    }
  }
}

template <typename scalar_t>
__global__ void convergence_gate_kernel(
    bool* __restrict__ converged,
    bool* __restrict__ gate,
    const bool* __restrict__ newly_converged,
    const bool* __restrict__ finished,
    const scalar_t* __restrict__ tau,
    const scalar_t* __restrict__ kap,
    int64_t batch_size,
    scalar_t ktratio_threshold) {
  const int64_t batch =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (batch >= batch_size) return;
  const bool was_finished = finished[batch];
  const bool accepted = converged[batch]
      || (newly_converged[batch] && !was_finished);
  converged[batch] = accepted;
  gate[batch] = !was_finished && !accepted
      && kap[batch] / tau[batch] > ktratio_threshold;
}

__global__ void finish_status_kernel(
    const bool* __restrict__ converged,
    const bool* __restrict__ primal_infeasible,
    const bool* __restrict__ dual_infeasible,
    bool* __restrict__ finished,
    int* __restrict__ all_finished,
    int64_t batch_size) {
  const int64_t batch =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (batch >= batch_size) return;
  const bool value = converged[batch] || primal_infeasible[batch]
      || dual_infeasible[batch];
  finished[batch] = value;
  if (!value) atomicExch(all_finished, 0);
}

}  // namespace

void hsd_rescale(
    torch::Tensor x,
    torch::Tensor s,
    torch::Tensor z,
    torch::Tensor tau,
    torch::Tensor kap) {
  c10::cuda::CUDAGuard device_guard(x.device());
  const int64_t width = std::max(x.size(1), s.size(1));
  const int64_t total = x.size(0) * width;
  if (total == 0) {
    return;
  }
  const int blocks = static_cast<int>((total + kThreads - 1) / kThreads);
  const int row_blocks =
      static_cast<int>((x.size(0) + kThreads - 1) / kThreads);
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  AT_DISPATCH_FLOATING_TYPES(
      x.scalar_type(), "grakone_hsd_rescale", [&] {
        hsd_rescale_kernel<scalar_t><<<blocks, kThreads, 0, stream>>>(
            x.data_ptr<scalar_t>(), s.data_ptr<scalar_t>(),
            z.data_ptr<scalar_t>(), tau.data_ptr<scalar_t>(),
            kap.data_ptr<scalar_t>(), x.size(0), x.size(1), s.size(1),
            width);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        hsd_rescale_scalars_kernel<scalar_t>
            <<<row_blocks, kThreads, 0, stream>>>(
                tau.data_ptr<scalar_t>(), kap.data_ptr<scalar_t>(), nullptr,
                x.size(0));
      });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void hsd_rescale_active(
    torch::Tensor x,
    torch::Tensor s,
    torch::Tensor z,
    torch::Tensor tau,
    torch::Tensor kap,
    const torch::Tensor& finished) {
  c10::cuda::CUDAGuard device_guard(x.device());
  const int64_t width = std::max(x.size(1), s.size(1));
  const int64_t total = x.size(0) * width;
  if (total == 0) {
    return;
  }
  const int blocks = static_cast<int>((total + kThreads - 1) / kThreads);
  const int row_blocks =
      static_cast<int>((x.size(0) + kThreads - 1) / kThreads);
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  AT_DISPATCH_FLOATING_TYPES(
      x.scalar_type(), "grakone_hsd_rescale_active", [&] {
        hsd_rescale_active_kernel<scalar_t>
            <<<blocks, kThreads, 0, stream>>>(
                x.data_ptr<scalar_t>(), s.data_ptr<scalar_t>(),
                z.data_ptr<scalar_t>(), tau.data_ptr<scalar_t>(),
                kap.data_ptr<scalar_t>(), finished.data_ptr<bool>(),
                x.size(0), x.size(1), s.size(1), width);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        hsd_rescale_scalars_kernel<scalar_t>
            <<<row_blocks, kThreads, 0, stream>>>(
                tau.data_ptr<scalar_t>(), kap.data_ptr<scalar_t>(),
                finished.data_ptr<bool>(), x.size(0));
      });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void hsd_update_certificates(
    const torch::Tensor& x,
    const torch::Tensor& s,
    const torch::Tensor& z,
    const torch::Tensor& tau,
    const torch::Tensor& px,
    const torch::Tensor& rx,
    const torch::Tensor& rz,
    const torch::Tensor& q,
    const torch::Tensor& b,
    const torch::Tensor& d,
    const torch::Tensor& e,
    const torch::Tensor& c,
    const torch::Tensor& gate,
    torch::Tensor pinf,
    torch::Tensor dinf,
    double tolerance_abs,
    double tolerance_rel) {
  c10::cuda::CUDAGuard device_guard(x.device());
  if (x.size(0) == 0) {
    return;
  }
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  AT_DISPATCH_FLOATING_TYPES(
      x.scalar_type(), "grakone_hsd_update_certificates", [&] {
        hsd_update_certificates_kernel<scalar_t>
            <<<x.size(0), kThreads, 0, stream>>>(
                x.data_ptr<scalar_t>(), s.data_ptr<scalar_t>(),
                z.data_ptr<scalar_t>(), tau.data_ptr<scalar_t>(),
                px.data_ptr<scalar_t>(), rx.data_ptr<scalar_t>(),
                rz.data_ptr<scalar_t>(), q.data_ptr<scalar_t>(),
                b.data_ptr<scalar_t>(), d.data_ptr<scalar_t>(),
                e.data_ptr<scalar_t>(), c.data_ptr<scalar_t>(),
                gate.data_ptr<bool>(), pinf.data_ptr<bool>(),
                dinf.data_ptr<bool>(), x.size(1), s.size(1),
                q.stride(0), q.stride(1), b.stride(0), b.stride(1),
                d.stride(0), d.stride(1), e.stride(0), e.stride(1),
                c.stride(0),
                static_cast<scalar_t>(tolerance_abs),
                static_cast<scalar_t>(tolerance_rel));
      });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void hsd_convergence(
    const torch::Tensor& x,
    const torch::Tensor& s,
    const torch::Tensor& z,
    const torch::Tensor& tau,
    const torch::Tensor& kap,
    const torch::Tensor& px,
    const torch::Tensor& rx,
    const torch::Tensor& rz,
    const torch::Tensor& q,
    const torch::Tensor& b,
    torch::Tensor mu,
    torch::Tensor converged,
    int64_t zero_dim,
    int64_t cone_degree,
    double tolerance_gap_abs,
    double tolerance_gap_rel,
    double tolerance_feas) {
  c10::cuda::CUDAGuard device_guard(x.device());
  if (x.size(0) == 0) {
    return;
  }
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  AT_DISPATCH_FLOATING_TYPES(
      x.scalar_type(), "grakone_hsd_convergence", [&] {
        hsd_convergence_kernel<scalar_t>
            <<<x.size(0), kThreads, 0, stream>>>(
                x.data_ptr<scalar_t>(), s.data_ptr<scalar_t>(),
                z.data_ptr<scalar_t>(), tau.data_ptr<scalar_t>(),
                kap.data_ptr<scalar_t>(), px.data_ptr<scalar_t>(),
                rx.data_ptr<scalar_t>(), rz.data_ptr<scalar_t>(),
                q.data_ptr<scalar_t>(), b.data_ptr<scalar_t>(),
                mu.data_ptr<scalar_t>(), converged.data_ptr<bool>(),
                x.size(1), s.size(1), q.stride(0), q.stride(1),
                b.stride(0), b.stride(1), zero_dim, cone_degree,
                static_cast<scalar_t>(tolerance_gap_abs),
                static_cast<scalar_t>(tolerance_gap_rel),
                static_cast<scalar_t>(tolerance_feas));
      });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void hsd_update_state(
    torch::Tensor x, torch::Tensor s, torch::Tensor z,
    torch::Tensor tau, torch::Tensor kap,
    const torch::Tensor& dx, const torch::Tensor& ds,
    const torch::Tensor& dz, const torch::Tensor& dtau,
    const torch::Tensor& dkap, const torch::Tensor& alpha,
    const torch::Tensor& finished, int64_t zero_dim,
    int64_t nonnegative_dim) {
  c10::cuda::CUDAGuard device_guard(x.device());
  const int64_t width = std::max(x.size(1), s.size(1));
  const int64_t total = x.size(0) * width;
  const int blocks = static_cast<int>((total + kThreads - 1) / kThreads);
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  AT_DISPATCH_FLOATING_TYPES(x.scalar_type(),
      "grakone_hsd_update_state", [&] {
        hsd_update_state_kernel<scalar_t><<<blocks, kThreads, 0, stream>>>(
            x.data_ptr<scalar_t>(), s.data_ptr<scalar_t>(),
            z.data_ptr<scalar_t>(), tau.data_ptr<scalar_t>(),
            kap.data_ptr<scalar_t>(), dx.data_ptr<scalar_t>(),
            ds.data_ptr<scalar_t>(), dz.data_ptr<scalar_t>(),
            dtau.data_ptr<scalar_t>(), dkap.data_ptr<scalar_t>(),
            alpha.data_ptr<scalar_t>(), finished.data_ptr<bool>(),
            x.size(0), x.size(1), s.size(1), zero_dim,
            nonnegative_dim);
      });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void initial_kkt(
    torch::Tensor values,
    const torch::Tensor& hs_positions,
    const torch::Tensor& diagonal_positions) {
  c10::cuda::CUDAGuard guard(values.device());
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  AT_DISPATCH_FLOATING_TYPES(
      values.scalar_type(), "grakone_initial_kkt", [&] {
        const int64_t hs_total = values.size(0) * hs_positions.numel();
        if (hs_total > 0) {
          const int hs_blocks = static_cast<int>(std::min<int64_t>(
              (hs_total + kThreads - 1) / kThreads, 65535));
          initial_kkt_cone_kernel<scalar_t>
              <<<hs_blocks, kThreads, 0, stream>>>(
                  values.data_ptr<scalar_t>(),
                  hs_positions.data_ptr<int64_t>(), values.size(0),
                  values.size(1), hs_positions.numel());
        }
        // The diagonal positions are also in hs_positions, so -I is written by
        // a second kernel after the first has written the zeros; in one kernel
        // the two writes would race.
        const int64_t diagonal_total =
            values.size(0) * diagonal_positions.numel();
        if (diagonal_total > 0) {
          const int diagonal_blocks = static_cast<int>(std::min<int64_t>(
              (diagonal_total + kThreads - 1) / kThreads, 65535));
          initial_kkt_diagonal_kernel<scalar_t>
              <<<diagonal_blocks, kThreads, 0, stream>>>(
                  values.data_ptr<scalar_t>(),
                  diagonal_positions.data_ptr<int64_t>(), values.size(0),
                  values.size(1), diagonal_positions.numel());
        }
      });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void pack_initial_rhs(
    torch::Tensor rhs,
    const torch::Tensor& q,
    const torch::Tensor& b,
    bool linear_program) {
  c10::cuda::CUDAGuard guard(rhs.device());
  const int64_t total = rhs.numel();
  if (total == 0) return;
  const int blocks = static_cast<int>(
      std::min<int64_t>((total + kThreads - 1) / kThreads, 65535));
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  AT_DISPATCH_FLOATING_TYPES(
      rhs.scalar_type(), "grakone_initial_rhs", [&] {
        initial_rhs_kernel<scalar_t><<<blocks, kThreads, 0, stream>>>(
            rhs.data_ptr<scalar_t>(), q.data_ptr<scalar_t>(),
            b.data_ptr<scalar_t>(), rhs.size(0), q.size(1), b.size(1),
            rhs.size(1), linear_program);
      });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void recover_initial(
    const torch::Tensor& solution,
    torch::Tensor x,
    torch::Tensor s,
    torch::Tensor z,
    torch::Tensor tau,
    torch::Tensor kappa,
    const torch::Tensor& soc_starts,
    const torch::Tensor& soc_dims,
    int64_t zero_dim,
    int64_t nonnegative_dim,
    bool linear_program) {
  c10::cuda::CUDAGuard guard(solution.device());
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  AT_DISPATCH_FLOATING_TYPES(
      solution.scalar_type(), "grakone_recover_initial", [&] {
        recover_initial_base_kernel<scalar_t>
            <<<solution.size(0), kThreads, 0, stream>>>(
                solution.data_ptr<scalar_t>(), x.data_ptr<scalar_t>(),
                s.data_ptr<scalar_t>(), z.data_ptr<scalar_t>(),
                tau.data_ptr<scalar_t>(), kappa.data_ptr<scalar_t>(),
                solution.size(0), x.size(1), s.size(1), zero_dim,
                nonnegative_dim, solution.size(1), linear_program);
        const int64_t total = solution.size(0) * soc_starts.numel();
        if (total > 0) {
          const int blocks = static_cast<int>(
              (total + kThreads - 1) / kThreads);
          recover_initial_soc_kernel<scalar_t>
              <<<blocks, kThreads, 0, stream>>>(
                  solution.data_ptr<scalar_t>(), s.data_ptr<scalar_t>(),
                  z.data_ptr<scalar_t>(), soc_starts.data_ptr<int64_t>(),
                  soc_dims.data_ptr<int64_t>(), solution.size(0), x.size(1),
                  s.size(1), solution.size(1), soc_starts.numel(),
                  linear_program);
        }
      });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void hsd_recover_output(
    torch::Tensor x_solution,
    torch::Tensor s_solution,
    torch::Tensor z_solution,
    torch::Tensor objective,
    torch::Tensor status,
    const torch::Tensor& x,
    const torch::Tensor& s,
    const torch::Tensor& z,
    const torch::Tensor& tau,
    const torch::Tensor& kap,
    const torch::Tensor& converged,
    const torch::Tensor& primal_infeasible,
    const torch::Tensor& dual_infeasible,
    const torch::Tensor& d,
    const torch::Tensor& e,
    const torch::Tensor& c,
    const torch::Tensor& p,
    const torch::Tensor& q,
    const torch::Tensor& p_row_offsets,
    const torch::Tensor& p_columns,
    const torch::Tensor& p_source,
    bool p_is_zero) {
  TORCH_CHECK(x_solution.is_contiguous() && s_solution.is_contiguous() &&
                  z_solution.is_contiguous() && objective.is_contiguous() &&
                  status.is_contiguous(),
              "HSD output buffers must be contiguous");
  TORCH_CHECK(status.scalar_type() == torch::kInt8,
              "HSD status must use int8 storage");
  c10::cuda::CUDAGuard guard(x.device());
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  const int64_t batch_size = x.size(0);
  const int64_t n = x.size(1);
  const int64_t m = s.size(1);
  const int64_t total = batch_size * std::max(n, m);
  const int blocks = static_cast<int>(std::min<int64_t>(
      (total + kThreads - 1) / kThreads, 65535));
  AT_DISPATCH_FLOATING_TYPES(
      x.scalar_type(), "grakone_hsd_recover_output", [&] {
        hsd_recover_output_kernel<scalar_t>
            <<<blocks, kThreads, 0, stream>>>(
                x_solution.data_ptr<scalar_t>(),
                s_solution.data_ptr<scalar_t>(),
                z_solution.data_ptr<scalar_t>(), status.data_ptr<int8_t>(),
                x.data_ptr<scalar_t>(), s.data_ptr<scalar_t>(),
                z.data_ptr<scalar_t>(), tau.data_ptr<scalar_t>(),
                kap.data_ptr<scalar_t>(), converged.data_ptr<bool>(),
                primal_infeasible.data_ptr<bool>(),
                dual_infeasible.data_ptr<bool>(), d.data_ptr<scalar_t>(),
                e.data_ptr<scalar_t>(), c.data_ptr<scalar_t>(),
                batch_size, n, m);
        if (!p_is_zero && p.dim() == 1) {
          hsd_sparse_original_objective_kernel<scalar_t>
              <<<batch_size, kThreads, 0, stream>>>(
                  objective.data_ptr<scalar_t>(),
                  x_solution.data_ptr<scalar_t>(), p.data_ptr<scalar_t>(),
                  q.data_ptr<scalar_t>(),
                  p_row_offsets.data_ptr<int64_t>(),
                  p_columns.data_ptr<int64_t>(),
                  p_source.data_ptr<int64_t>(), batch_size, n,
                  q.stride(0), q.stride(1));
        } else {
          const int64_t p_stride0 = p_is_zero ? 0 :
              (p.dim() == 3 ? p.stride(0) : 0);
          const int64_t p_stride1 = p_is_zero ? 0 : p.stride(-2);
          const int64_t p_stride2 = p_is_zero ? 0 : p.stride(-1);
          hsd_original_objective_kernel<scalar_t>
              <<<batch_size, kThreads, 0, stream>>>(
                  objective.data_ptr<scalar_t>(),
                  x_solution.data_ptr<scalar_t>(), p.data_ptr<scalar_t>(),
                  q.data_ptr<scalar_t>(), batch_size, n,
                  p_stride0, p_stride1, p_stride2,
                  q.stride(0), q.stride(1),
                  p.dim() == 3, p_is_zero);
        }
      });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void hsd_residual(
    torch::Tensor rx,
    torch::Tensor rz,
    const torch::Tensor& px,
    const torch::Tensor& atz,
    const torch::Tensor& ax,
    const torch::Tensor& s,
    const torch::Tensor& q,
    const torch::Tensor& b,
    const torch::Tensor& tau) {
  c10::cuda::CUDAGuard guard(rx.device());
  const int64_t total = rx.size(0) * std::max(rx.size(1), rz.size(1));
  const int blocks = static_cast<int>(std::min<int64_t>(
      (total + kThreads - 1) / kThreads, 65535));
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  AT_DISPATCH_FLOATING_TYPES(
      rx.scalar_type(), "grakone_hsd_residual", [&] {
        hsd_residual_kernel<scalar_t><<<blocks, kThreads, 0, stream>>>(
            rx.data_ptr<scalar_t>(), rz.data_ptr<scalar_t>(),
            px.data_ptr<scalar_t>(), atz.data_ptr<scalar_t>(),
            ax.data_ptr<scalar_t>(), s.data_ptr<scalar_t>(),
            q.data_ptr<scalar_t>(), b.data_ptr<scalar_t>(),
            tau.data_ptr<scalar_t>(), rx.size(0), rx.size(1), rz.size(1));
      });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void checkpoint_complementarity_base(
    torch::Tensor complementarity,
    const torch::Tensor& s,
    const torch::Tensor& z,
    const torch::Tensor& mu,
    int64_t zero_dim,
    int64_t nonnegative_dim) {
  c10::cuda::CUDAGuard guard(s.device());
  const int64_t total = s.numel();
  const int blocks = static_cast<int>(std::min<int64_t>(
      (total + kThreads - 1) / kThreads, 65535));
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  AT_DISPATCH_FLOATING_TYPES(
      s.scalar_type(), "grakone_checkpoint_base", [&] {
        checkpoint_complementarity_base_kernel<scalar_t>
            <<<blocks, kThreads, 0, stream>>>(
                complementarity.data_ptr<scalar_t>(), s.data_ptr<scalar_t>(),
                z.data_ptr<scalar_t>(), mu.data_ptr<scalar_t>(), s.size(0),
                s.size(1), zero_dim, nonnegative_dim);
      });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void checkpoint_finalize(
    const torch::Tensor& x,
    const torch::Tensor& s,
    const torch::Tensor& z,
    const torch::Tensor& tau,
    const torch::Tensor& kap,
    const torch::Tensor& mu,
    const torch::Tensor& cost_scale,
    const torch::Tensor& complementarity,
    const torch::Tensor& finished,
    torch::Tensor seed_x,
    torch::Tensor seed_s,
    torch::Tensor seed_z,
    torch::Tensor seed_tau,
    torch::Tensor seed_kap,
    torch::Tensor seed_score,
    torch::Tensor seed_centrality,
    torch::Tensor seed_mu_original,
    double target_mu) {
  c10::cuda::CUDAGuard guard(x.device());
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  AT_DISPATCH_FLOATING_TYPES(
      x.scalar_type(), "grakone_checkpoint_finalize", [&] {
        checkpoint_finalize_kernel<scalar_t>
            <<<x.size(0), kThreads, 0, stream>>>(
                x.data_ptr<scalar_t>(), s.data_ptr<scalar_t>(),
                z.data_ptr<scalar_t>(), tau.data_ptr<scalar_t>(),
                kap.data_ptr<scalar_t>(), mu.data_ptr<scalar_t>(),
                cost_scale.data_ptr<scalar_t>(),
                complementarity.data_ptr<scalar_t>(),
                finished.data_ptr<bool>(), seed_x.data_ptr<scalar_t>(),
                seed_s.data_ptr<scalar_t>(), seed_z.data_ptr<scalar_t>(),
                seed_tau.data_ptr<scalar_t>(), seed_kap.data_ptr<scalar_t>(),
                seed_score.data_ptr<scalar_t>(),
                seed_centrality.data_ptr<scalar_t>(),
                seed_mu_original.data_ptr<scalar_t>(), x.size(0), x.size(1),
                s.size(1), static_cast<scalar_t>(target_mu));
      });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void convergence_gate(
    torch::Tensor converged,
    torch::Tensor gate,
    const torch::Tensor& newly_converged,
    const torch::Tensor& finished,
    const torch::Tensor& tau,
    const torch::Tensor& kap,
    double tolerance_ktratio) {
  c10::cuda::CUDAGuard guard(converged.device());
  const int blocks = static_cast<int>(
      (converged.numel() + kThreads - 1) / kThreads);
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  AT_DISPATCH_FLOATING_TYPES(
      tau.scalar_type(), "grakone_convergence_gate", [&] {
        convergence_gate_kernel<scalar_t><<<blocks, kThreads, 0, stream>>>(
            converged.data_ptr<bool>(), gate.data_ptr<bool>(),
            newly_converged.data_ptr<bool>(), finished.data_ptr<bool>(),
            tau.data_ptr<scalar_t>(), kap.data_ptr<scalar_t>(),
            converged.numel(),
            static_cast<scalar_t>(1000.0 / tolerance_ktratio));
      });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

bool finish_status(
    const torch::Tensor& converged,
    const torch::Tensor& primal_infeasible,
    const torch::Tensor& dual_infeasible,
    torch::Tensor finished,
    torch::Tensor control) {
  c10::cuda::CUDAGuard guard(converged.device());
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  const int one = 1;
  C10_CUDA_CHECK(cudaMemcpyAsync(
      control.data_ptr<int>(), &one, sizeof(int), cudaMemcpyHostToDevice,
      stream));
  const int blocks = static_cast<int>(
      (converged.numel() + kThreads - 1) / kThreads);
  finish_status_kernel<<<blocks, kThreads, 0, stream>>>(
      converged.data_ptr<bool>(), primal_infeasible.data_ptr<bool>(),
      dual_infeasible.data_ptr<bool>(), finished.data_ptr<bool>(),
      control.data_ptr<int>(), converged.numel());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  int host_control = 0;
  C10_CUDA_CHECK(cudaMemcpyAsync(
      &host_control, control.data_ptr<int>(), sizeof(int),
      cudaMemcpyDeviceToHost, stream));
  C10_CUDA_CHECK(cudaStreamSynchronize(stream));
  return host_control != 0;
}
