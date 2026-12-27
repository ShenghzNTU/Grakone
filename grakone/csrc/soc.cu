// Second-order cones: scaling, products with H, step lengths, offsets.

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
__global__ void scatter_soc_blocks_kernel(
    scalar_t* __restrict__ values,
    const scalar_t* __restrict__ blocks,
    const int64_t* __restrict__ csr_pos,
    const int64_t* __restrict__ cone_slot,
    const int64_t* __restrict__ local_row,
    const int64_t* __restrict__ local_col,
    int64_t batch_size,
    int64_t values_stride,
    int64_t cone_count,
    int64_t cone_dim,
    int64_t entry_count) {
  const int64_t linear =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t total = batch_size * entry_count;
  if (linear >= total) {
    return;
  }
  const int64_t batch = linear / entry_count;
  const int64_t entry = linear - batch * entry_count;
  const int64_t block_offset =
      ((batch * cone_count + cone_slot[entry]) * cone_dim
       + local_row[entry]) * cone_dim + local_col[entry];
  values[batch * values_stride + csr_pos[entry]] = -blocks[block_offset];
}

template <typename scalar_t>
__device__ __forceinline__ scalar_t clamp_min(
    scalar_t value, scalar_t lower) {
  return value < lower ? lower : value;
}

// Up to four elements are summed in the order of PyTorch's CUDA reduction,
// more than four from first to last. Near the cone boundary one ulp in ||u||^2
// is amplified by the determinant, so the order matters when the results are
// compared with the PyTorch formulas in batch_solver.py.
template <typename scalar_t>
__device__ scalar_t torch_like_dot(
    const scalar_t* left,
    const scalar_t* right,
    int64_t begin,
    int64_t end) {
  const int64_t count = end - begin;
  if (count <= 0) {
    return scalar_t(0);
  }
  const scalar_t p0 = rounded_multiply(left[begin], right[begin]);
  if (count == 1) {
    return p0;
  }
  const scalar_t p1 = rounded_multiply(left[begin + 1], right[begin + 1]);
  if (count == 2) {
    return rounded_add(p0, p1);
  }
  const scalar_t p2 = rounded_multiply(left[begin + 2], right[begin + 2]);
  if (count == 3) {
    return rounded_add(rounded_add(p0, p2), p1);
  }
  const scalar_t p3 = rounded_multiply(left[begin + 3], right[begin + 3]);
  if (count == 4) {
    return rounded_add(rounded_add(p0, p2), rounded_add(p1, p3));
  }
  scalar_t result = scalar_t(0);
  for (int64_t i = begin; i < end; ++i) {
    result = rounded_add(
        result, rounded_multiply(left[i], right[i]));
  }
  return result;
}

template <typename scalar_t>
__device__ scalar_t torch_like_square_sum(
    const scalar_t* value,
    int64_t begin,
    int64_t end) {
  return torch_like_dot(value, value, begin, end);
}

template <typename scalar_t>
__device__ scalar_t torch_like_dot_strided(
    const scalar_t* left,
    int64_t left_stride,
    const scalar_t* right,
    int64_t right_stride,
    int64_t begin,
    int64_t end) {
  const int64_t count = end - begin;
  if (count <= 0) {
    return scalar_t(0);
  }
  const scalar_t p0 = rounded_multiply(
      left[begin * left_stride], right[begin * right_stride]);
  if (count == 1) {
    return p0;
  }
  const scalar_t p1 = rounded_multiply(
      left[(begin + 1) * left_stride],
      right[(begin + 1) * right_stride]);
  if (count == 2) {
    return rounded_add(p0, p1);
  }
  const scalar_t p2 = rounded_multiply(
      left[(begin + 2) * left_stride],
      right[(begin + 2) * right_stride]);
  if (count == 3) {
    return rounded_add(rounded_add(p0, p2), p1);
  }
  const scalar_t p3 = rounded_multiply(
      left[(begin + 3) * left_stride],
      right[(begin + 3) * right_stride]);
  if (count == 4) {
    return rounded_add(rounded_add(p0, p2), rounded_add(p1, p3));
  }
  scalar_t result = scalar_t(0);
  for (int64_t i = begin; i < end; ++i) {
    result = rounded_add(result, rounded_multiply(
        left[i * left_stride], right[i * right_stride]));
  }
  return result;
}

template <typename scalar_t>
__global__ void soc_nt_scaling_kernel(
    const scalar_t* __restrict__ s,
    const scalar_t* __restrict__ z,
    const int64_t* __restrict__ starts,
    scalar_t* __restrict__ eta,
    scalar_t* __restrict__ w,
    scalar_t* __restrict__ lam,
    int64_t batch_size,
    int64_t vector_size,
    int64_t cone_count,
    int64_t cone_dim,
    bool common_rescale) {
  const int64_t row =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t total = batch_size * cone_count;
  if (row >= total) {
    return;
  }
  const int64_t batch = row / cone_count;
  const int64_t cone = row - batch * cone_count;
  const int64_t input = batch * vector_size + starts[cone];
  const int64_t output = row * cone_dim;

  const scalar_t s_tail_sq = torch_like_square_sum(
      s + input, 1, cone_dim);
  const scalar_t z_tail_sq = torch_like_square_sum(
      z + input, 1, cone_dim);
  const scalar_t s_tail_norm = sqrt(s_tail_sq);
  const scalar_t z_tail_norm = sqrt(z_tail_sq);
  scalar_t scale = scalar_t(1);
  if (common_rescale) {
    const scalar_t raw_det_s = rounded_multiply(
        rounded_add(s[input], -s_tail_norm),
        rounded_add(s[input], s_tail_norm));
    const scalar_t raw_det_z = rounded_multiply(
        rounded_add(z[input], -z_tail_norm),
        rounded_add(z[input], z_tail_norm));
    const scalar_t min_det = clamp_min(
        raw_det_s < raw_det_z ? raw_det_s : raw_det_z,
        scalar_t(1e-300));
    scale = sqrt(clamp_range(
        scalar_t(1e-8) / min_det, scalar_t(1), scalar_t(1e200)));
  }

  const scalar_t s0 = s[input] * scale;
  const scalar_t z0 = z[input] * scale;
  const scalar_t snorm = s_tail_norm * scale;
  const scalar_t znorm = z_tail_norm * scale;
  const scalar_t gamma_s = clamp_min(rounded_multiply(
      rounded_add(s0, -snorm), rounded_add(s0, snorm)), scalar_t(1e-14));
  const scalar_t gamma_z = clamp_min(rounded_multiply(
      rounded_add(z0, -znorm), rounded_add(z0, znorm)), scalar_t(1e-14));
  const scalar_t sscale = sqrt(gamma_s);
  const scalar_t zscale = sqrt(gamma_z);
  const scalar_t eta_value = sqrt(sscale / zscale);
  eta[row] = eta_value;

  w[output] = rounded_add(s0 / sscale, z0 / zscale);
  for (int64_t i = 1; i < cone_dim; ++i) {
    const scalar_t wi =
        rounded_add(s[input + i] * scale / sscale,
                    -(z[input + i] * scale / zscale));
    w[output + i] = wi;
  }
  const scalar_t w_tail_sq = torch_like_square_sum(
      w + output, 1, cone_dim);
  const scalar_t w_tail_norm = sqrt(w_tail_sq);
  const scalar_t w_res = clamp_min(rounded_multiply(
      rounded_add(w[output], -w_tail_norm),
      rounded_add(w[output], w_tail_norm)), scalar_t(1e-14));
  const scalar_t inv_w_norm = scalar_t(1) / sqrt(w_res);
  for (int64_t i = 1; i < cone_dim; ++i) {
    const scalar_t wi = w[output + i] * inv_w_norm;
    w[output + i] = wi;
  }
  const scalar_t normalized_tail_sq = torch_like_square_sum(
      w + output, 1, cone_dim);
  w[output] = sqrt(rounded_add(scalar_t(1), normalized_tail_sq));

  const scalar_t gamma = scalar_t(0.5) * sqrt(w_res);
  const scalar_t lambda_scale = sqrt(sscale * zscale) / scale;
  lam[output] = gamma * lambda_scale;
  const scalar_t denominator = rounded_add(
      rounded_add(s0 / sscale, z0 / zscale), scalar_t(2) * gamma);
  for (int64_t i = 1; i < cone_dim; ++i) {
    const scalar_t value = rounded_add(
        rounded_multiply(
            rounded_add(gamma, z0 / zscale) / sscale,
            s[input + i] * scale),
        rounded_multiply(
            rounded_add(gamma, s0 / sscale) / zscale,
            z[input + i] * scale));
    lam[output + i] = value / denominator * lambda_scale;
  }

}

template <typename scalar_t>
__global__ void soc_nt_hs_kernel(
    const scalar_t* __restrict__ eta,
    const scalar_t* __restrict__ w,
    scalar_t* __restrict__ hs,
    int64_t cone_rows,
    int64_t cone_dim) {
  const int64_t matrix_size = cone_dim * cone_dim;
  const int64_t total = cone_rows * matrix_size;
  for (int64_t index =
           static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       index < total;
       index += static_cast<int64_t>(blockDim.x) * gridDim.x) {
    const int64_t row = index / matrix_size;
    const int64_t local = index - row * matrix_size;
    const int64_t i = local / cone_dim;
    const int64_t j = local - i * cone_dim;
    const int64_t vector = row * cone_dim;
    scalar_t value = rounded_multiply(
        scalar_t(2), rounded_multiply(w[vector + i], w[vector + j]));
    if (i == j) {
      value = rounded_add(
          value, -(i == 0 ? scalar_t(1) : scalar_t(-1)));
    }
    const scalar_t eta_squared = eta[row] * eta[row];
    hs[index] = rounded_multiply(eta_squared, value);
  }
}

template <typename scalar_t>
__global__ void soc_apply_h_kernel(
    scalar_t* __restrict__ target,
    const scalar_t* __restrict__ value,
    const int64_t* __restrict__ starts,
    const scalar_t* __restrict__ eta,
    const scalar_t* __restrict__ w,
    scalar_t alpha,
    int64_t batch_size,
    int64_t vector_size,
    int64_t value_stride_batch,
    int64_t value_stride_coordinate,
    int64_t cone_count,
    int64_t cone_dim) {
  const int64_t row =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (row >= batch_size * cone_count) {
    return;
  }
  const int64_t batch = row / cone_count;
  const int64_t cone = row - batch * cone_count;
  const int64_t base = batch * vector_size + starts[cone];
  const int64_t value_base =
      batch * value_stride_batch + starts[cone] * value_stride_coordinate;
  const int64_t scale_base = row * cone_dim;
  const scalar_t dot = torch_like_dot_strided(
      w + scale_base, 1, value + value_base, value_stride_coordinate,
      0, cone_dim);
  const scalar_t eta_squared = eta[row] * eta[row];
  for (int64_t i = 0; i < cone_dim; ++i) {
    const scalar_t jordan_value =
        (i == 0 ? value[value_base + i * value_stride_coordinate]
                : -value[value_base + i * value_stride_coordinate]);
    const scalar_t product = eta_squared * (
        scalar_t(2) * dot * w[scale_base + i] - jordan_value);
    target[base + i] += alpha * product;
  }
}

template <typename scalar_t>
__global__ void soc_block_matvec_kernel(
    scalar_t* __restrict__ target,
    const scalar_t* __restrict__ value,
    const int64_t* __restrict__ starts,
    const scalar_t* __restrict__ blocks,
    int64_t batch_size,
    int64_t vector_size,
    int64_t value_stride_batch,
    int64_t value_stride_coordinate,
    int64_t cone_count,
    int64_t cone_dim) {
  const int64_t row =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (row >= batch_size * cone_count) {
    return;
  }
  const int64_t batch = row / cone_count;
  const int64_t cone = row - batch * cone_count;
  const int64_t base = batch * vector_size + starts[cone];
  const int64_t value_base =
      batch * value_stride_batch + starts[cone] * value_stride_coordinate;
  const int64_t matrix = row * cone_dim * cone_dim;
  for (int64_t i = 0; i < cone_dim; ++i) {
    scalar_t sum = scalar_t(0);
    for (int64_t j = 0; j < cone_dim; ++j) {
      sum += blocks[matrix + i * cone_dim + j]
             * value[value_base + j * value_stride_coordinate];
    }
    target[base + i] = sum;
  }
}

template <typename scalar_t>
__device__ scalar_t one_soc_step_length(
    const scalar_t* x,
    const scalar_t* dx,
    int64_t x_stride,
    int64_t dx_stride,
    int64_t cone_dim) {
  const scalar_t dx_tail_sq = torch_like_dot_strided(
      dx, dx_stride, dx, dx_stride, 1, cone_dim);
  const scalar_t x_tail_dx = torch_like_dot_strided(
      x, x_stride, dx, dx_stride, 1, cone_dim);
  const scalar_t x_tail_sq = torch_like_dot_strided(
      x, x_stride, x, x_stride, 1, cone_dim);
  const scalar_t x0 = x[0];
  const scalar_t dx0 = dx[0];
  const scalar_t a = rounded_add(
      rounded_multiply(dx0, dx0), -dx_tail_sq);
  const scalar_t b_inner = rounded_add(
      rounded_multiply(x0, dx0), -x_tail_dx);
  const scalar_t b = scalar_t(2) * b_inner;
  const scalar_t c = clamp_min(rounded_add(
      rounded_multiply(x0, x0), -x_tail_sq), scalar_t(0));
  const scalar_t discriminant = b * b - scalar_t(4) * a * c;
  const scalar_t infinity = scalar_t(1e30);
  const scalar_t sqrt_disc = sqrt(clamp_min(discriminant, scalar_t(0)));
  const scalar_t q = -scalar_t(0.5) * (
      b + (b >= scalar_t(0) ? sqrt_disc : -sqrt_disc));
  // Negligible relative to the operands, not in absolute terms. For a cone
  // with small entries (a dual of order 1e-7 gives a and q of order 1e-14) an
  // absolute floor would report "no boundary" and let the step leave the cone.
  const scalar_t dx_sq = rounded_add(rounded_multiply(dx0, dx0), dx_tail_sq);
  const scalar_t x_sq = rounded_add(rounded_multiply(x0, x0), x_tail_sq);
  scalar_t root1 = fabs(a) > scalar_t(1e-14) * dx_sq ? q / a : infinity;
  scalar_t root2 = fabs(q) > scalar_t(1e-14) * sqrt(x_sq * dx_sq)
      ? c / q : infinity;
  root1 = root1 > scalar_t(0) ? root1 : infinity;
  root2 = root2 > scalar_t(0) ? root2 : infinity;
  scalar_t result = root1 < root2 ? root1 : root2;
  if (discriminant < scalar_t(0)) {
    result = infinity;
  }
  if (x0 >= scalar_t(0) && dx0 < scalar_t(0)) {
    const scalar_t cap = -x0 / dx0;
    result = cap < result ? cap : result;
  }
  return result;
}

template <typename scalar_t>
__global__ void soc_step_length_kernel(
    const scalar_t* __restrict__ s,
    const scalar_t* __restrict__ z,
    const scalar_t* __restrict__ ds,
    const scalar_t* __restrict__ dz,
    const int64_t* __restrict__ starts,
    const int64_t* __restrict__ dims,
    scalar_t* __restrict__ bound,
    int64_t batch_size,
    int64_t vector_size,
    int64_t z_stride_batch,
    int64_t z_stride_coordinate,
    int64_t ds_stride_batch,
    int64_t ds_stride_coordinate,
    int64_t dz_stride_batch,
    int64_t dz_stride_coordinate,
    int64_t cone_count) {
  const int64_t batch = static_cast<int64_t>(blockIdx.x);
  if (batch >= batch_size) {
    return;
  }
  scalar_t local_result = scalar_t(1e30);
  int local_nonfinite = 0;
  for (int64_t cone = threadIdx.x; cone < cone_count;
       cone += blockDim.x) {
    const int64_t start = starts[cone];
    const int64_t s_base = batch * vector_size + start;
    const int64_t z_base = batch * z_stride_batch
        + start * z_stride_coordinate;
    const int64_t ds_base = batch * ds_stride_batch
        + start * ds_stride_coordinate;
    const int64_t dz_base = batch * dz_stride_batch
        + start * dz_stride_coordinate;
    const scalar_t sb = one_soc_step_length(
        s + s_base, ds + ds_base, 1, ds_stride_coordinate, dims[cone]);
    const scalar_t zb = one_soc_step_length(
        z + z_base, dz + dz_base, z_stride_coordinate,
        dz_stride_coordinate, dims[cone]);
    if (!isfinite(static_cast<double>(sb))
        || !isfinite(static_cast<double>(zb))) {
      local_nonfinite = 1;
    } else {
      local_result = sb < local_result ? sb : local_result;
      local_result = zb < local_result ? zb : local_result;
    }
  }

  __shared__ scalar_t min_buffer[kThreads];
  __shared__ int nonfinite_buffer[kThreads];
  min_buffer[threadIdx.x] = local_result;
  nonfinite_buffer[threadIdx.x] = local_nonfinite;
  __syncthreads();
  for (int offset = blockDim.x / 2; offset > 0; offset >>= 1) {
    if (threadIdx.x < offset) {
      const scalar_t other = min_buffer[threadIdx.x + offset];
      min_buffer[threadIdx.x] = other < min_buffer[threadIdx.x]
          ? other : min_buffer[threadIdx.x];
      nonfinite_buffer[threadIdx.x] |= nonfinite_buffer[threadIdx.x + offset];
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    bound[batch] = nonfinite_buffer[0]
        ? std::numeric_limits<scalar_t>::quiet_NaN()
        : min_buffer[0];
  }
}

template <typename scalar_t>
__global__ void soc_combined_offset_kernel(
    scalar_t* __restrict__ output,
    const scalar_t* __restrict__ ds,
    const scalar_t* __restrict__ dz,
    const scalar_t* __restrict__ z,
    const int64_t* __restrict__ starts,
    const scalar_t* __restrict__ eta,
    const scalar_t* __restrict__ w,
    const scalar_t* __restrict__ lam,
    const scalar_t* __restrict__ multiplier,
    const scalar_t* __restrict__ target,
    int64_t batch_size,
    int64_t vector_size,
    int64_t ds_stride_batch,
    int64_t ds_stride_coordinate,
    int64_t dz_stride_batch,
    int64_t dz_stride_coordinate,
    int64_t z_stride_batch,
    int64_t z_stride_coordinate,
    int64_t cone_count,
    int64_t cone_dim) {
  const int64_t row =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (row >= batch_size * cone_count) {
    return;
  }
  const int64_t batch = row / cone_count;
  const int64_t cone = row - batch * cone_count;
  const int64_t base = batch * vector_size + starts[cone];
  const int64_t ds_base = batch * ds_stride_batch
      + starts[cone] * ds_stride_coordinate;
  const int64_t dz_base = batch * dz_stride_batch
      + starts[cone] * dz_stride_coordinate;
  const int64_t z_base = batch * z_stride_batch
      + starts[cone] * z_stride_coordinate;
  const int64_t packed = row * cone_dim;
  const scalar_t eta_value = eta[row];
  const scalar_t multiplier_value = multiplier[batch];

  scalar_t w_ds_tail = scalar_t(0);
  scalar_t w_dz_tail = scalar_t(0);
  for (int64_t i = 1; i < cone_dim; ++i) {
    w_ds_tail += w[packed + i]
        * ds[ds_base + i * ds_stride_coordinate];
    w_dz_tail += w[packed + i]
        * dz[dz_base + i * dz_stride_coordinate] * multiplier_value;
  }
  const scalar_t winv_c =
      -ds[ds_base] + w_ds_tail / (scalar_t(1) + w[packed]);
  const scalar_t w_c = dz[dz_base] * multiplier_value
      + w_dz_tail / (scalar_t(1) + w[packed]);
  const scalar_t winv0 =
      (w[packed] * ds[ds_base] - w_ds_tail) / eta_value;
  const scalar_t wdz0 = eta_value * (
      w[packed] * dz[dz_base] * multiplier_value + w_dz_tail);

  scalar_t correction0 = winv0 * wdz0;
  scalar_t lambda_square0 = lam[packed] * lam[packed];
  for (int64_t i = 1; i < cone_dim; ++i) {
    const scalar_t winvi =
        (ds[ds_base + i * ds_stride_coordinate]
         + winv_c * w[packed + i]) / eta_value;
    const scalar_t wdzi = eta_value * (
        dz[dz_base + i * dz_stride_coordinate] * multiplier_value
        + w_c * w[packed + i]);
    correction0 += winvi * wdzi;
    lambda_square0 += lam[packed + i] * lam[packed + i];
  }
  const scalar_t rhs0 = lambda_square0 + correction0 - target[batch];

  scalar_t lam_rhs_tail = scalar_t(0);
  scalar_t w_rhs_tail = scalar_t(0);
  for (int64_t i = 1; i < cone_dim; ++i) {
    const scalar_t winvi =
        (ds[ds_base + i * ds_stride_coordinate]
         + winv_c * w[packed + i]) / eta_value;
    const scalar_t wdzi = eta_value * (
        dz[dz_base + i * dz_stride_coordinate] * multiplier_value
        + w_c * w[packed + i]);
    const scalar_t rhsi = scalar_t(2) * lam[packed] * lam[packed + i]
        + winv0 * wdzi + wdz0 * winvi;
    lam_rhs_tail += lam[packed + i] * rhsi;
    w_rhs_tail += w[packed + i] * rhsi;
  }

  const scalar_t z_tail_sq = torch_like_dot_strided(
      z + z_base, z_stride_coordinate, z + z_base,
      z_stride_coordinate, 1, cone_dim);
  const scalar_t resz = clamp_min(rounded_add(
      rounded_multiply(z[z_base], z[z_base]), -z_tail_sq), scalar_t(1e-30));
  const scalar_t c = lam[packed] * rhs0 - lam_rhs_tail;
  const scalar_t factor = c / resz;
  output[base] = (z[z_base] * factor + eta_value * w_rhs_tail) / lam[packed];
  const scalar_t tail_factor = w_rhs_tail / (scalar_t(1) + w[packed]);
  for (int64_t i = 1; i < cone_dim; ++i) {
    const scalar_t winvi =
        (ds[ds_base + i * ds_stride_coordinate]
         + winv_c * w[packed + i]) / eta_value;
    const scalar_t wdzi = eta_value * (
        dz[dz_base + i * dz_stride_coordinate] * multiplier_value
        + w_c * w[packed + i]);
    const scalar_t rhsi = scalar_t(2) * lam[packed] * lam[packed + i]
        + winv0 * wdzi + wdz0 * winvi;
    output[base + i] = (-z[z_base + i * z_stride_coordinate] * factor
        + eta_value * (rhsi + tail_factor * w[packed + i])) / lam[packed];
  }
}

template <typename scalar_t>
__global__ void soc_centering_offsets_kernel(
    scalar_t* __restrict__ offset,
    scalar_t* __restrict__ h_tau,
    const scalar_t* __restrict__ z,
    const int64_t* __restrict__ starts,
    const scalar_t* __restrict__ eta,
    const scalar_t* __restrict__ w,
    const scalar_t* __restrict__ lam,
    const scalar_t* __restrict__ target,
    const scalar_t* __restrict__ beta,
    bool write_h_tau,
    int64_t batch_size,
    int64_t vector_size,
    int64_t cone_count,
    int64_t cone_dim) {
  const int64_t row =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (row >= batch_size * cone_count) {
    return;
  }
  const int64_t batch = row / cone_count;
  const int64_t cone = row - batch * cone_count;
  const int64_t base = batch * vector_size + starts[cone];
  const int64_t packed = row * cone_dim;
  scalar_t rhs0 = torch_like_square_sum(
      lam + packed, 0, cone_dim);
  rhs0 -= target[batch];
  scalar_t lam_rhs_tail = scalar_t(0);
  scalar_t w_rhs_tail = scalar_t(0);
  for (int64_t i = 1; i < cone_dim; ++i) {
    const scalar_t product = lam[packed] * lam[packed + i];
    const scalar_t rhsi = product + product;
    lam_rhs_tail = rounded_add(
        lam_rhs_tail, rounded_multiply(lam[packed + i], rhsi));
    w_rhs_tail = rounded_add(
        w_rhs_tail, rounded_multiply(w[packed + i], rhsi));
  }

  const scalar_t z_tail_sq = torch_like_square_sum(
      z + base, 1, cone_dim);
  const scalar_t resz = clamp_min(rounded_add(
      rounded_multiply(z[base], z[base]), -z_tail_sq), scalar_t(1e-30));
  const scalar_t c = lam[packed] * rhs0 - lam_rhs_tail;
  const scalar_t factor = c / resz;
  offset[base] = (z[base] * factor + eta[row] * w_rhs_tail) / lam[packed];
  const scalar_t tail_factor = w_rhs_tail / (scalar_t(1) + w[packed]);
  for (int64_t i = 1; i < cone_dim; ++i) {
    const scalar_t product = lam[packed] * lam[packed + i];
    const scalar_t rhsi = product + product;
    offset[base + i] = (-z[base + i] * factor
        + eta[row] * (rhsi + tail_factor * w[packed + i])) / lam[packed];
  }
  if (write_h_tau) {
    const scalar_t derivative_c = lam[packed] * beta[batch];
    const scalar_t derivative_factor = derivative_c / resz;
    h_tau[base] = (z[base] * derivative_factor) / lam[packed];
    for (int64_t i = 1; i < cone_dim; ++i) {
      h_tau[base + i] = (-z[base + i] * derivative_factor) / lam[packed];
    }
  }
}

template <typename scalar_t>
__global__ void soc_complementarity_kernel(
    scalar_t* __restrict__ output,
    const int64_t* __restrict__ starts,
    const scalar_t* __restrict__ lam,
    const scalar_t* __restrict__ target,
    int64_t batch_size,
    int64_t vector_size,
    int64_t cone_count,
    int64_t cone_dim) {
  const int64_t row =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (row >= batch_size * cone_count) {
    return;
  }
  const int64_t batch = row / cone_count;
  const int64_t cone = row - batch * cone_count;
  const int64_t base = batch * vector_size + starts[cone];
  const int64_t packed = row * cone_dim;
  scalar_t head = torch_like_square_sum(lam + packed, 0, cone_dim);
  head -= target[batch];
  output[base] = head;
  for (int64_t i = 1; i < cone_dim; ++i) {
    const scalar_t product = lam[packed] * lam[packed + i];
    output[base + i] = product + product;
  }
}

template <typename scalar_t>
__global__ void soc_clamp_kernel(
    scalar_t* __restrict__ s,
    scalar_t* __restrict__ z,
    const int64_t* __restrict__ starts,
    const int64_t* __restrict__ dims,
    int64_t batch_size,
    int64_t vector_size,
    int64_t cone_count) {
  const int64_t row =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (row >= batch_size * cone_count) {
    return;
  }
  const int64_t batch = row / cone_count;
  const int64_t cone = row - batch * cone_count;
  const int64_t base = batch * vector_size + starts[cone];
  const int64_t dim = dims[cone];
  const scalar_t s_tail_sq = torch_like_square_sum(s + base, 1, dim);
  const scalar_t z_tail_sq = torch_like_square_sum(z + base, 1, dim);
  const scalar_t s_min = sqrt(s_tail_sq) + scalar_t(1e-12);
  const scalar_t z_min = sqrt(z_tail_sq) + scalar_t(1e-12);
  s[base] = s[base] > s_min ? s[base] : s_min;
  z[base] = z[base] > z_min ? z[base] : z_min;
}

// All cones, whatever their dimension, in one launch. Each thread handles one
// (batch, cone) pair and sums its entries in order, so the result is always
// the same.
template <typename scalar_t>
__global__ void soc_shift_to_interior_kernel(
    scalar_t* __restrict__ target,
    const scalar_t* __restrict__ source,
    const int64_t* __restrict__ starts,
    const int64_t* __restrict__ dims,
    int64_t batch_size,
    int64_t vector_size,
    int64_t source_batch_stride,
    int64_t source_coordinate_stride,
    int64_t cone_count) {
  const int64_t row =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (row >= batch_size * cone_count) {
    return;
  }
  const int64_t batch = row / cone_count;
  const int64_t cone = row - batch * cone_count;
  const int64_t base = batch * vector_size + starts[cone];
  const int64_t source_base = batch * source_batch_stride
      + starts[cone] * source_coordinate_stride;
  const int64_t dim = dims[cone];
  const scalar_t tail_norm = sqrt(torch_like_dot_strided(
      source + source_base, source_coordinate_stride,
      source + source_base, source_coordinate_stride, 1, dim));
  const scalar_t head = source[source_base];
  const scalar_t margin = head - tail_norm;
  const scalar_t positive_margin = margin > scalar_t(0)
      ? margin : scalar_t(0);
  const scalar_t target_margin = positive_margin * scalar_t(0.1)
      > scalar_t(1)
      ? positive_margin * scalar_t(0.1) : scalar_t(1);

  // Each value is read before it is written, so target may be source.
  scalar_t shifted_head = head;
  if (margin <= scalar_t(0)) {
    shifted_head = tail_norm - margin + target_margin;
  } else if (margin < target_margin) {
    shifted_head = head + target_margin - margin;
  }
  for (int64_t i = 1; i < dim; ++i) {
    target[base + i] = source[source_base + i * source_coordinate_stride];
  }
  target[base] = shifted_head;
}

}  // namespace

void scatter_soc_blocks(
    torch::Tensor values,
    const torch::Tensor& blocks,
    const torch::Tensor& csr_pos,
    const torch::Tensor& cone_slot,
    const torch::Tensor& local_row,
    const torch::Tensor& local_col) {
  TORCH_CHECK(values.is_contiguous() && blocks.is_contiguous(),
              "values and blocks must be contiguous");
  TORCH_CHECK(csr_pos.is_contiguous() && cone_slot.is_contiguous()
              && local_row.is_contiguous() && local_col.is_contiguous(),
              "SOC assembly maps must be contiguous");
  TORCH_CHECK(values.dim() == 2,
              "values must have shape (B, nnz)");
  TORCH_CHECK(blocks.dim() == 4,
              "blocks must have shape (B, cones, dim, dim)");
  TORCH_CHECK(values.size(0) == blocks.size(0),
              "values and blocks batch sizes differ");
  TORCH_CHECK(blocks.size(2) == blocks.size(3),
              "SOC blocks must be square");
  TORCH_CHECK(values.scalar_type() == blocks.scalar_type(),
              "values and blocks floating dtypes differ");
  for (const auto& map : {csr_pos, cone_slot, local_row, local_col}) {
    TORCH_CHECK(map.scalar_type() == torch::kInt64,
                "SOC assembly maps must use int64");
    TORCH_CHECK(map.dim() == 1, "SOC assembly maps must be vectors");
    TORCH_CHECK(map.numel() == csr_pos.numel(),
                "SOC assembly map lengths differ");
  }

  c10::cuda::CUDAGuard device_guard(values.device());
  const int64_t batch_size = values.size(0);
  const int64_t entry_count = csr_pos.numel();
  const int64_t total = batch_size * entry_count;
  if (total == 0) {
    return;
  }
  const int blocks_count = static_cast<int>(
      (total + kThreads - 1) / kThreads);
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  AT_DISPATCH_FLOATING_TYPES(
      values.scalar_type(), "grakone_scatter_soc_blocks", [&] {
        scatter_soc_blocks_kernel<scalar_t>
            <<<blocks_count, kThreads, 0, stream>>>(
                values.data_ptr<scalar_t>(),
                blocks.data_ptr<scalar_t>(),
                csr_pos.data_ptr<int64_t>(),
                cone_slot.data_ptr<int64_t>(),
                local_row.data_ptr<int64_t>(),
                local_col.data_ptr<int64_t>(),
                batch_size, values.size(1), blocks.size(1),
                blocks.size(2), entry_count);
      });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void soc_nt_scaling(
    const torch::Tensor& s,
    const torch::Tensor& z,
    const torch::Tensor& starts,
    torch::Tensor eta,
    torch::Tensor w,
    torch::Tensor lam,
    torch::Tensor hs,
    bool common_rescale,
    bool materialize_h) {
  c10::cuda::CUDAGuard device_guard(s.device());
  const int64_t total = s.size(0) * starts.numel();
  if (total == 0) {
    return;
  }
  const int blocks = static_cast<int>((total + kThreads - 1) / kThreads);
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  AT_DISPATCH_FLOATING_TYPES(
      s.scalar_type(), "grakone_soc_nt_scaling", [&] {
        soc_nt_scaling_kernel<scalar_t><<<blocks, kThreads, 0, stream>>>(
            s.data_ptr<scalar_t>(), z.data_ptr<scalar_t>(),
            starts.data_ptr<int64_t>(), eta.data_ptr<scalar_t>(),
            w.data_ptr<scalar_t>(), lam.data_ptr<scalar_t>(),
            s.size(0), s.size(1), starts.numel(),
            w.size(2), common_rescale);
        if (materialize_h) {
          const int64_t hs_blocks = std::min<int64_t>(
              (hs.numel() + kThreads - 1) / kThreads, 65535);
          soc_nt_hs_kernel<scalar_t><<<hs_blocks, kThreads, 0, stream>>>(
              eta.data_ptr<scalar_t>(), w.data_ptr<scalar_t>(),
              hs.data_ptr<scalar_t>(), total, w.size(2));
        }
      });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void soc_apply_h(
    torch::Tensor target,
    const torch::Tensor& value,
    const torch::Tensor& starts,
    const torch::Tensor& eta,
    const torch::Tensor& w,
    double alpha) {
  c10::cuda::CUDAGuard device_guard(target.device());
  const int64_t total = target.size(0) * starts.numel();
  if (total == 0) {
    return;
  }
  const int blocks = static_cast<int>((total + kThreads - 1) / kThreads);
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  AT_DISPATCH_FLOATING_TYPES(
      target.scalar_type(), "grakone_soc_apply_h", [&] {
        soc_apply_h_kernel<scalar_t><<<blocks, kThreads, 0, stream>>>(
            target.data_ptr<scalar_t>(), value.data_ptr<scalar_t>(),
            starts.data_ptr<int64_t>(), eta.data_ptr<scalar_t>(),
            w.data_ptr<scalar_t>(), static_cast<scalar_t>(alpha),
            target.size(0), target.size(1), value.stride(0), value.stride(1),
            starts.numel(), w.size(2));
      });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void soc_block_matvec(
    torch::Tensor target,
    const torch::Tensor& value,
    const torch::Tensor& starts,
    const torch::Tensor& blocks_tensor) {
  c10::cuda::CUDAGuard device_guard(target.device());
  const int64_t total = target.size(0) * starts.numel();
  if (total == 0) {
    return;
  }
  const int blocks = static_cast<int>((total + kThreads - 1) / kThreads);
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  AT_DISPATCH_FLOATING_TYPES(
      target.scalar_type(), "grakone_soc_block_matvec", [&] {
        soc_block_matvec_kernel<scalar_t><<<blocks, kThreads, 0, stream>>>(
            target.data_ptr<scalar_t>(), value.data_ptr<scalar_t>(),
            starts.data_ptr<int64_t>(), blocks_tensor.data_ptr<scalar_t>(),
            target.size(0), target.size(1), value.stride(0), value.stride(1),
            starts.numel(), blocks_tensor.size(2));
      });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void soc_step_length(
    const torch::Tensor& s,
    const torch::Tensor& z,
    const torch::Tensor& ds,
    const torch::Tensor& dz,
    const torch::Tensor& starts,
    const torch::Tensor& dims,
    torch::Tensor bound) {
  c10::cuda::CUDAGuard device_guard(s.device());
  if (s.size(0) == 0) {
    return;
  }
  const int blocks = static_cast<int>(s.size(0));
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  AT_DISPATCH_FLOATING_TYPES(
      s.scalar_type(), "grakone_soc_step_length", [&] {
        soc_step_length_kernel<scalar_t><<<blocks, kThreads, 0, stream>>>(
            s.data_ptr<scalar_t>(), z.data_ptr<scalar_t>(),
            ds.data_ptr<scalar_t>(), dz.data_ptr<scalar_t>(),
            starts.data_ptr<int64_t>(), dims.data_ptr<int64_t>(),
            bound.data_ptr<scalar_t>(), s.size(0), s.size(1),
            z.stride(0), z.stride(1), ds.stride(0), ds.stride(1),
            dz.stride(0), dz.stride(1), starts.numel());
      });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void soc_combined_offset(
    torch::Tensor output,
    const torch::Tensor& ds,
    const torch::Tensor& dz,
    const torch::Tensor& z,
    const torch::Tensor& starts,
    const torch::Tensor& eta,
    const torch::Tensor& w,
    const torch::Tensor& lam,
    const torch::Tensor& multiplier,
    const torch::Tensor& target) {
  c10::cuda::CUDAGuard device_guard(output.device());
  const int64_t total = output.size(0) * starts.numel();
  if (total == 0) {
    return;
  }
  const int blocks = static_cast<int>((total + kThreads - 1) / kThreads);
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  AT_DISPATCH_FLOATING_TYPES(
      output.scalar_type(), "grakone_soc_combined_offset", [&] {
        soc_combined_offset_kernel<scalar_t><<<blocks, kThreads, 0, stream>>>(
            output.data_ptr<scalar_t>(), ds.data_ptr<scalar_t>(),
            dz.data_ptr<scalar_t>(), z.data_ptr<scalar_t>(),
            starts.data_ptr<int64_t>(), eta.data_ptr<scalar_t>(),
            w.data_ptr<scalar_t>(), lam.data_ptr<scalar_t>(),
            multiplier.data_ptr<scalar_t>(), target.data_ptr<scalar_t>(),
            output.size(0), output.size(1), ds.stride(0), ds.stride(1),
            dz.stride(0), dz.stride(1), z.stride(0), z.stride(1),
            starts.numel(), w.size(2));
      });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void soc_centering_offsets(
    torch::Tensor offset,
    torch::Tensor h_tau,
    const torch::Tensor& z,
    const torch::Tensor& starts,
    const torch::Tensor& eta,
    const torch::Tensor& w,
    const torch::Tensor& lam,
    const torch::Tensor& target,
    const torch::Tensor& beta,
    bool write_h_tau) {
  c10::cuda::CUDAGuard device_guard(offset.device());
  const int64_t total = offset.size(0) * starts.numel();
  if (total == 0) {
    return;
  }
  const int blocks = static_cast<int>((total + kThreads - 1) / kThreads);
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  AT_DISPATCH_FLOATING_TYPES(
      offset.scalar_type(), "grakone_soc_centering_offsets", [&] {
        soc_centering_offsets_kernel<scalar_t><<<blocks, kThreads, 0, stream>>>(
            offset.data_ptr<scalar_t>(), h_tau.data_ptr<scalar_t>(),
            z.data_ptr<scalar_t>(), starts.data_ptr<int64_t>(),
            eta.data_ptr<scalar_t>(), w.data_ptr<scalar_t>(),
            lam.data_ptr<scalar_t>(), target.data_ptr<scalar_t>(),
            beta.data_ptr<scalar_t>(), write_h_tau, offset.size(0),
            offset.size(1), starts.numel(), w.size(2));
      });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void soc_complementarity(
    torch::Tensor output,
    const torch::Tensor& starts,
    const torch::Tensor& lam,
    const torch::Tensor& target) {
  c10::cuda::CUDAGuard device_guard(output.device());
  const int64_t total = output.size(0) * starts.numel();
  if (total == 0) {
    return;
  }
  const int blocks = static_cast<int>((total + kThreads - 1) / kThreads);
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  AT_DISPATCH_FLOATING_TYPES(
      output.scalar_type(), "grakone_soc_complementarity", [&] {
        soc_complementarity_kernel<scalar_t><<<blocks, kThreads, 0, stream>>>(
            output.data_ptr<scalar_t>(), starts.data_ptr<int64_t>(),
            lam.data_ptr<scalar_t>(), target.data_ptr<scalar_t>(),
            output.size(0), output.size(1), starts.numel(), lam.size(2));
      });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void soc_clamp(
    torch::Tensor s,
    torch::Tensor z,
    const torch::Tensor& starts,
    const torch::Tensor& dims) {
  c10::cuda::CUDAGuard device_guard(s.device());
  const int64_t total = s.size(0) * starts.numel();
  if (total == 0) {
    return;
  }
  const int blocks = static_cast<int>((total + kThreads - 1) / kThreads);
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  AT_DISPATCH_FLOATING_TYPES(
      s.scalar_type(), "grakone_soc_clamp", [&] {
        soc_clamp_kernel<scalar_t><<<blocks, kThreads, 0, stream>>>(
            s.data_ptr<scalar_t>(), z.data_ptr<scalar_t>(),
            starts.data_ptr<int64_t>(), dims.data_ptr<int64_t>(),
            s.size(0), s.size(1), starts.numel());
      });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void soc_shift_to_interior(
    torch::Tensor target,
    const torch::Tensor& source,
    const torch::Tensor& starts,
    const torch::Tensor& dims) {
  c10::cuda::CUDAGuard device_guard(target.device());
  const int64_t total = target.size(0) * starts.numel();
  if (total == 0) {
    return;
  }
  const int blocks = static_cast<int>((total + kThreads - 1) / kThreads);
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  AT_DISPATCH_FLOATING_TYPES(
      target.scalar_type(), "grakone_soc_shift_to_interior", [&] {
        soc_shift_to_interior_kernel<scalar_t>
            <<<blocks, kThreads, 0, stream>>>(
                target.data_ptr<scalar_t>(), source.data_ptr<scalar_t>(),
                starts.data_ptr<int64_t>(), dims.data_ptr<int64_t>(),
                target.size(0), target.size(1), source.stride(0),
                source.stride(1), starts.numel());
      });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
