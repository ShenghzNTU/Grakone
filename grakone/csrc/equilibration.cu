// Ruiz equilibration.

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

// All rows of an SOC get one scale, the geometric mean of theirs. Each thread
// handles one (batch, cone) pair and goes through its rows in order, so cones
// of different dimensions need no padding and the sum is always formed in the
// same order.
template <typename scalar_t>
__global__ void soc_ruiz_geomean_kernel(
    scalar_t* __restrict__ e_step,
    const bool* __restrict__ nonzero,
    const int64_t* __restrict__ starts,
    const int64_t* __restrict__ dims,
    int64_t batch_size,
    int64_t vector_size,
    int64_t cone_count) {
  const int64_t linear =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (linear >= batch_size * cone_count) {
    return;
  }
  const int64_t batch = linear / cone_count;
  const int64_t cone = linear - batch * cone_count;
  const int64_t base = batch * vector_size + starts[cone];
  const int64_t dim = dims[cone];
  scalar_t log_sum = scalar_t(0);
  int64_t count = 0;
  for (int64_t i = 0; i < dim; ++i) {
    if (nonzero[base + i]) {
      log_sum += log(e_step[base + i]);
      ++count;
    }
  }
  const scalar_t mean = count > 0
      ? exp(log_sum / static_cast<scalar_t>(count))
      : scalar_t(1);
  for (int64_t i = 0; i < dim; ++i) {
    e_step[base + i] = mean;
  }
}

template <typename scalar_t>
__device__ __forceinline__ void atomic_max_nonnegative(
    scalar_t* address, scalar_t value);

template <>
__device__ __forceinline__ void atomic_max_nonnegative<float>(
    float* address, float value) {
  atomicMax(reinterpret_cast<int*>(address), __float_as_int(value));
}

template <>
__device__ __forceinline__ void atomic_max_nonnegative<double>(
    double* address, double value) {
  atomicMax(reinterpret_cast<unsigned long long int*>(address),
            __double_as_longlong(value));
}

template <typename scalar_t>
__global__ void sparse_shared_row_col_norm_kernel(
    const scalar_t* __restrict__ values,
    const int64_t* __restrict__ rows,
    const int64_t* __restrict__ cols,
    scalar_t* __restrict__ row_norms,
    scalar_t* __restrict__ col_norms,
    int64_t nnz) {
  const int64_t entry =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (entry >= nnz) {
    return;
  }
  const scalar_t value = fabs(values[entry]);
  atomic_max_nonnegative(row_norms + rows[entry], value);
  atomic_max_nonnegative(col_norms + cols[entry], value);
}

template <typename scalar_t>
__global__ void dense_p_col_norm_kernel(
    const scalar_t* __restrict__ values,
    scalar_t* __restrict__ col_norms,
    int64_t n) {
  const int64_t entry =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (entry < n * n) {
    atomic_max_nonnegative(col_norms + entry % n, fabs(values[entry]));
  }
}

template <typename scalar_t>
__global__ void sparse_symmetric_p_col_norm_kernel(
    const scalar_t* __restrict__ values,
    const int64_t* __restrict__ rows,
    const int64_t* __restrict__ cols,
    scalar_t* __restrict__ col_norms,
    int64_t nnz) {
  const int64_t entry =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (entry < nnz) {
    const scalar_t value = fabs(values[entry]);
    atomic_max_nonnegative(col_norms + cols[entry], value);
    if (rows[entry] != cols[entry]) {
      atomic_max_nonnegative(col_norms + rows[entry], value);
    }
  }
}

template <typename scalar_t>
__global__ void ruiz_compute_steps_kernel(
    const scalar_t* __restrict__ row_norms,
    const scalar_t* __restrict__ col_norms,
    const scalar_t* __restrict__ d,
    const scalar_t* __restrict__ e,
    scalar_t* __restrict__ d_step,
    scalar_t* __restrict__ e_step,
    bool* __restrict__ nonzero,
    int64_t n,
    int64_t m,
    scalar_t min_scale,
    scalar_t max_scale) {
  const int64_t index =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index < n) {
    scalar_t norm = col_norms[index];
    norm = norm < scalar_t(1e-12) ? scalar_t(1e-12) : norm;
    scalar_t step = scalar_t(1) / sqrt(norm);
    const scalar_t lower = min_scale / d[index];
    const scalar_t upper = max_scale / d[index];
    d_step[index] = clamp_range(step, lower, upper);
  }
  if (index < m) {
    const bool nz = row_norms[index] > scalar_t(1e-12);
    nonzero[index] = nz;
    scalar_t step = nz
        ? scalar_t(1) / sqrt(row_norms[index])
        : scalar_t(1);
    const scalar_t lower = min_scale / e[index];
    const scalar_t upper = max_scale / e[index];
    e_step[index] = clamp_range(step, lower, upper);
  }
}

template <typename scalar_t>
__global__ void ruiz_scale_sparse_values_kernel(
    scalar_t* __restrict__ values,
    const int64_t* __restrict__ rows,
    const int64_t* __restrict__ cols,
    const scalar_t* __restrict__ d_step,
    const scalar_t* __restrict__ e_step,
    int64_t nnz) {
  const int64_t entry =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (entry < nnz) {
    values[entry] *= e_step[rows[entry]] * d_step[cols[entry]];
  }
}

template <typename scalar_t>
__global__ void ruiz_scale_dense_p_kernel(
    scalar_t* __restrict__ values,
    const scalar_t* __restrict__ d_step,
    int64_t n) {
  const int64_t entry =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (entry < n * n) {
    const int64_t row = entry / n;
    const int64_t col = entry - row * n;
    values[entry] *= d_step[row] * d_step[col];
  }
}

template <typename scalar_t>
__global__ void ruiz_scale_sparse_p_kernel(
    scalar_t* __restrict__ values,
    const int64_t* __restrict__ rows,
    const int64_t* __restrict__ cols,
    const scalar_t* __restrict__ d_step,
    int64_t nnz) {
  const int64_t entry =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (entry < nnz) {
    values[entry] *= d_step[rows[entry]] * d_step[cols[entry]];
  }
}

template <typename scalar_t>
__global__ void ruiz_scale_vectors_kernel(
    scalar_t* __restrict__ q,
    scalar_t* __restrict__ b,
    scalar_t* __restrict__ d,
    scalar_t* __restrict__ e,
    const scalar_t* __restrict__ d_step,
    const scalar_t* __restrict__ e_step,
    int64_t batch_size,
    int64_t n,
    int64_t m) {
  const int64_t index =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t q_count = batch_size * n;
  const int64_t b_count = batch_size * m;
  if (index < q_count) {
    q[index] *= d_step[index % n];
  }
  if (index < b_count) {
    b[index] *= e_step[index % m];
  }
  if (index < n) {
    d[index] *= d_step[index];
  }
  if (index < m) {
    e[index] *= e_step[index];
  }
}

template <typename scalar_t>
__global__ void row_inf_norm_kernel(
    const scalar_t* __restrict__ q,
    scalar_t* __restrict__ row_max,
    int64_t batch_size,
    int64_t n) {
  const int64_t batch = blockIdx.x;
  if (batch >= batch_size) {
    return;
  }
  scalar_t local = scalar_t(0);
  for (int64_t j = threadIdx.x; j < n; j += blockDim.x) {
    const scalar_t value = fabs(q[batch * n + j]);
    local = value > local ? value : local;
  }
  __shared__ scalar_t workspace[kThreads];
  workspace[threadIdx.x] = local;
  __syncthreads();
  for (int offset = blockDim.x / 2; offset > 0; offset >>= 1) {
    if (threadIdx.x < offset) {
      const scalar_t other = workspace[threadIdx.x + offset];
      workspace[threadIdx.x] = other > workspace[threadIdx.x]
          ? other : workspace[threadIdx.x];
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    row_max[batch] = workspace[0];
  }
}

template <typename scalar_t>
__global__ void shared_cost_step_kernel(
    const scalar_t* __restrict__ row_max,
    const scalar_t* __restrict__ p_col_norms,
    const scalar_t* __restrict__ c,
    scalar_t* __restrict__ c_step,
    int64_t batch_size,
    int64_t n,
    scalar_t min_scale,
    scalar_t max_scale,
    bool p_is_zero) {
  scalar_t local_q = scalar_t(0);
  for (int64_t i = threadIdx.x; i < batch_size; i += blockDim.x) {
    local_q += row_max[i];
  }
  scalar_t local_p = scalar_t(0);
  if (!p_is_zero) {
    for (int64_t i = threadIdx.x; i < n; i += blockDim.x) {
      local_p += p_col_norms[i];
    }
  }
  __shared__ scalar_t q_workspace[kThreads];
  __shared__ scalar_t p_workspace[kThreads];
  q_workspace[threadIdx.x] = local_q;
  p_workspace[threadIdx.x] = local_p;
  __syncthreads();
  for (int offset = blockDim.x / 2; offset > 0; offset >>= 1) {
    if (threadIdx.x < offset) {
      q_workspace[threadIdx.x] += q_workspace[threadIdx.x + offset];
      p_workspace[threadIdx.x] += p_workspace[threadIdx.x + offset];
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    const scalar_t q_mean =
        q_workspace[0] / static_cast<scalar_t>(batch_size);
    const scalar_t p_mean = p_is_zero
        ? scalar_t(0)
        : p_workspace[0] / static_cast<scalar_t>(n);
    scalar_t denom = q_mean > p_mean ? q_mean : p_mean;
    denom = denom < scalar_t(1e-6) ? scalar_t(1e-6) : denom;
    scalar_t step = scalar_t(1) / denom;
    const scalar_t lower = min_scale / c[0];
    const scalar_t upper = max_scale / c[0];
    c_step[0] = clamp_range(step, lower, upper);
  }
}

template <typename scalar_t>
__global__ void apply_shared_cost_step_kernel(
    scalar_t* __restrict__ q,
    scalar_t* __restrict__ p,
    scalar_t* __restrict__ c,
    const scalar_t* __restrict__ c_step,
    int64_t q_count,
    int64_t p_count) {
  const int64_t index =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index < q_count) {
    q[index] *= c_step[0];
  }
  if (index < p_count) {
    p[index] *= c_step[0];
  }
  if (index == 0) {
    c[0] *= c_step[0];
  }
}

template <typename scalar_t>
__device__ __forceinline__ void atomic_max_positive(
    scalar_t* address, scalar_t value);

template <>
__device__ __forceinline__ void atomic_max_positive<float>(
    float* address, float value) {
  atomicMax(reinterpret_cast<int*>(address), __float_as_int(value));
}

template <>
__device__ __forceinline__ void atomic_max_positive<double>(
    double* address, double value) {
  atomicMax(reinterpret_cast<unsigned long long*>(address),
            __double_as_longlong(value));
}

template <typename scalar_t>
__global__ void sparse_ruiz_inner_norms_kernel(
    const scalar_t* __restrict__ a,
    const int64_t* __restrict__ rows,
    const int64_t* __restrict__ columns,
    const scalar_t* __restrict__ d,
    const scalar_t* __restrict__ e,
    scalar_t* __restrict__ row_inner,
    scalar_t* __restrict__ column_inner,
    int64_t batch_size,
    int64_t m,
    int64_t n,
    int64_t nnz,
    bool a_batched) {
  const int64_t total = batch_size * nnz;
  for (int64_t linear =
           static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       linear < total;
       linear += static_cast<int64_t>(blockDim.x) * gridDim.x) {
    const int64_t batch = linear / nnz;
    const int64_t entry = linear - batch * nnz;
    const int64_t row = rows[entry];
    const int64_t column = columns[entry];
    const scalar_t value = fabs(a[a_batched ? linear : entry]);
    atomic_max_positive(
        column_inner + batch * n + column,
        e[batch * m + row] * value);
    atomic_max_positive(
        row_inner + batch * m + row,
        d[batch * n + column] * value);
  }
}

template <typename scalar_t>
__global__ void dense_p_ruiz_inner_norm_kernel(
    const scalar_t* __restrict__ p,
    const scalar_t* __restrict__ d,
    scalar_t* __restrict__ column_inner,
    int64_t batch_size,
    int64_t n,
    bool p_batched) {
  const int64_t matrix_size = n * n;
  const int64_t total = batch_size * matrix_size;
  for (int64_t linear =
           static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       linear < total;
       linear += static_cast<int64_t>(blockDim.x) * gridDim.x) {
    const int64_t batch = linear / matrix_size;
    const int64_t entry = linear - batch * matrix_size;
    const int64_t row = entry / n;
    const int64_t column = entry - row * n;
    const scalar_t value = fabs(p[p_batched ? linear : entry]);
    atomic_max_positive(
        column_inner + batch * n + column,
        d[batch * n + row] * value);
  }
}

template <typename scalar_t>
__global__ void sparse_p_ruiz_inner_norm_kernel(
    const scalar_t* __restrict__ p,
    const int64_t* __restrict__ rows,
    const int64_t* __restrict__ columns,
    const scalar_t* __restrict__ d,
    scalar_t* __restrict__ column_inner,
    int64_t batch_size,
    int64_t n,
    int64_t nnz) {
  const int64_t total = batch_size * nnz;
  for (int64_t linear =
           static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       linear < total;
       linear += static_cast<int64_t>(blockDim.x) * gridDim.x) {
    const int64_t batch = linear / nnz;
    const int64_t entry = linear - batch * nnz;
    const int64_t row = rows[entry];
    const int64_t column = columns[entry];
    const scalar_t value = fabs(p[entry]);
    atomic_max_positive(
        column_inner + batch * n + column,
        d[batch * n + row] * value);
    if (row != column) {
      atomic_max_positive(
          column_inner + batch * n + row,
          d[batch * n + column] * value);
    }
  }
}

template <typename scalar_t>
__global__ void sparse_ruiz_steps_kernel(
    const scalar_t* __restrict__ row_inner,
    const scalar_t* __restrict__ column_inner,
    const scalar_t* __restrict__ p_column_inner,
    const scalar_t* __restrict__ d,
    const scalar_t* __restrict__ e,
    const scalar_t* __restrict__ c,
    scalar_t* __restrict__ d_step,
    scalar_t* __restrict__ e_step,
    bool* __restrict__ nonzero,
    int64_t batch_size,
    int64_t m,
    int64_t n,
    scalar_t min_scale,
    scalar_t max_scale,
    bool p_is_zero) {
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
      scalar_t norm = d[index] * column_inner[index];
      if (!p_is_zero) {
        const scalar_t p_norm =
            c[batch] * d[index] * p_column_inner[index];
        norm = p_norm > norm ? p_norm : norm;
      }
      norm = norm < scalar_t(1e-12) ? scalar_t(1e-12) : norm;
      scalar_t step = scalar_t(1) / sqrt(norm);
      const scalar_t lower = min_scale / d[index];
      const scalar_t upper = max_scale / d[index];
      step = step < lower ? lower : step;
      step = step > upper ? upper : step;
      d_step[index] = step;
    }
    if (coordinate < m) {
      const int64_t index = batch * m + coordinate;
      const scalar_t norm = e[index] * row_inner[index];
      const bool nz = norm > scalar_t(1e-12);
      nonzero[index] = nz;
      scalar_t step = nz ? scalar_t(1) / sqrt(norm) : scalar_t(1);
      const scalar_t lower = min_scale / e[index];
      const scalar_t upper = max_scale / e[index];
      step = step < lower ? lower : step;
      step = step > upper ? upper : step;
      e_step[index] = step;
    }
  }
}

template <typename scalar_t>
__global__ void sparse_ruiz_soc_geomean_kernel(
    scalar_t* __restrict__ e_step,
    const bool* __restrict__ nonzero,
    const int64_t* __restrict__ starts,
    const int64_t* __restrict__ dims,
    int64_t batch_size,
    int64_t m,
    int64_t cone_count) {
  const int64_t total = batch_size * cone_count;
  for (int64_t linear =
           static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       linear < total;
       linear += static_cast<int64_t>(blockDim.x) * gridDim.x) {
    const int64_t batch = linear / cone_count;
    const int64_t cone = linear - batch * cone_count;
    const int64_t base = batch * m + starts[cone];
    const int64_t dim = dims[cone];
    scalar_t log_sum = scalar_t(0);
    int64_t count = 0;
    for (int64_t local = 0; local < dim; ++local) {
      if (nonzero[base + local]) {
        log_sum += log(e_step[base + local]);
        ++count;
      }
    }
    const scalar_t mean = count > 0
        ? exp(log_sum / static_cast<scalar_t>(count))
        : scalar_t(1);
    for (int64_t local = 0; local < dim; ++local) {
      e_step[base + local] = mean;
    }
  }
}

template <typename scalar_t>
__global__ void sparse_ruiz_update_kernel(
    scalar_t* __restrict__ q,
    scalar_t* __restrict__ b,
    scalar_t* __restrict__ d,
    scalar_t* __restrict__ e,
    const scalar_t* __restrict__ d_step,
    const scalar_t* __restrict__ e_step,
    int64_t batch_size,
    int64_t m,
    int64_t n) {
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
      d[index] *= d_step[index];
      q[index] *= d_step[index];
    }
    if (coordinate < m) {
      const int64_t index = batch * m + coordinate;
      e[index] *= e_step[index];
      b[index] *= e_step[index];
    }
  }
}

template <typename scalar_t>
__global__ void sparse_ruiz_cost_kernel(
    scalar_t* __restrict__ q,
    scalar_t* __restrict__ c,
    const scalar_t* __restrict__ d,
    const scalar_t* __restrict__ p_column_inner,
    int64_t batch_size,
    int64_t n,
    scalar_t min_scale,
    scalar_t max_scale,
    bool p_is_zero) {
  const int64_t batch = blockIdx.x;
  scalar_t q_max = scalar_t(0);
  scalar_t p_sum = scalar_t(0);
  for (int64_t column = threadIdx.x; column < n;
       column += blockDim.x) {
    const scalar_t q_value = fabs(q[batch * n + column]);
    q_max = q_value > q_max ? q_value : q_max;
    if (!p_is_zero) {
      p_sum += c[batch] * d[batch * n + column]
          * p_column_inner[batch * n + column];
    }
  }
  __shared__ scalar_t q_workspace[kThreads];
  __shared__ scalar_t p_workspace[kThreads];
  q_workspace[threadIdx.x] = q_max;
  p_workspace[threadIdx.x] = p_sum;
  __syncthreads();
  for (int offset = blockDim.x / 2; offset > 0; offset >>= 1) {
    if (threadIdx.x < offset) {
      const scalar_t q_other = q_workspace[threadIdx.x + offset];
      q_workspace[threadIdx.x] = q_other > q_workspace[threadIdx.x]
          ? q_other : q_workspace[threadIdx.x];
      p_workspace[threadIdx.x] += p_workspace[threadIdx.x + offset];
    }
    __syncthreads();
  }
  __shared__ scalar_t step;
  if (threadIdx.x == 0) {
    const scalar_t p_mean = p_is_zero
        ? scalar_t(0) : p_workspace[0] / static_cast<scalar_t>(n);
    scalar_t denominator = q_workspace[0] > p_mean
        ? q_workspace[0] : p_mean;
    denominator = denominator < scalar_t(1e-6)
        ? scalar_t(1e-6) : denominator;
    scalar_t value = scalar_t(1) / denominator;
    const scalar_t lower = min_scale / c[batch];
    const scalar_t upper = max_scale / c[batch];
    value = value < lower ? lower : value;
    value = value > upper ? upper : value;
    step = value;
    c[batch] *= value;
  }
  __syncthreads();
  for (int64_t column = threadIdx.x; column < n;
       column += blockDim.x) {
    q[batch * n + column] *= step;
  }
}

}  // namespace

void soc_ruiz_geomean(
    torch::Tensor e_step,
    const torch::Tensor& nonzero,
    const torch::Tensor& starts,
    const torch::Tensor& dims) {
  c10::cuda::CUDAGuard device_guard(e_step.device());
  const int64_t batch_size = e_step.dim() == 1 ? 1 : e_step.size(0);
  const int64_t vector_size = e_step.size(-1);
  const int64_t total = batch_size * starts.numel();
  if (total == 0) {
    return;
  }
  const int blocks = static_cast<int>((total + kThreads - 1) / kThreads);
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  AT_DISPATCH_FLOATING_TYPES(
      e_step.scalar_type(), "grakone_soc_ruiz_geomean", [&] {
        soc_ruiz_geomean_kernel<scalar_t><<<blocks, kThreads, 0, stream>>>(
            e_step.data_ptr<scalar_t>(), nonzero.data_ptr<bool>(),
            starts.data_ptr<int64_t>(), dims.data_ptr<int64_t>(),
            batch_size, vector_size, starts.numel());
      });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

std::vector<torch::Tensor> ruiz_shared_sparse(
    const torch::Tensor& p,
    const torch::Tensor& p_rows,
    const torch::Tensor& p_cols,
    const torch::Tensor& a_values,
    const torch::Tensor& a_rows,
    const torch::Tensor& a_cols,
    const torch::Tensor& q,
    const torch::Tensor& b,
    const torch::Tensor& soc_starts,
    const torch::Tensor& soc_dims,
    int64_t m,
    int64_t n,
    int64_t max_iter,
    double min_scale,
    double max_scale,
    bool p_is_zero) {
  c10::cuda::CUDAGuard device_guard(a_values.device());
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  const int64_t batch_size = q.size(0);
  const int64_t nnz = a_values.numel();
  const int64_t q_count = batch_size * n;
  const int64_t b_count = batch_size * m;
  const bool sparse_p = !p_is_zero && p.dim() == 1;
  const int64_t p_count = p_is_zero ? 0 :
      (sparse_p ? p.numel() : n * n);
  const int64_t vector_count = std::max(
      std::max(q_count, b_count), std::max(n, m));

  auto p_work = p_is_zero
      ? torch::empty({0}, p.options())
      : p.clone();
  auto a_work = a_values.clone();
  auto q_eq = q.clone();
  auto b_eq = b.clone();
  auto d = torch::ones({n}, a_values.options());
  auto e = torch::ones({m}, a_values.options());
  auto c = torch::ones({1}, a_values.options());
  auto d_step = torch::empty({n}, a_values.options());
  auto e_step = torch::empty({m}, a_values.options());
  auto row_norms = torch::empty({m}, a_values.options());
  auto col_norms = torch::empty({n}, a_values.options());
  auto p_col_norms = torch::empty({n}, a_values.options());
  auto nonzero = torch::empty(
      {m}, a_values.options().dtype(torch::kBool));
  auto q_row_max = torch::empty({batch_size}, a_values.options());
  auto c_step = torch::empty({1}, a_values.options());

  const int norm_blocks = static_cast<int>(
      (nnz + kThreads - 1) / kThreads);
  const int step_blocks = static_cast<int>(
      (std::max(n, m) + kThreads - 1) / kThreads);
  const int vector_blocks = static_cast<int>(
      (vector_count + kThreads - 1) / kThreads);
  const int p_blocks = static_cast<int>(
      (p_count + kThreads - 1) / kThreads);
  const int cost_scale_blocks = static_cast<int>(
      (std::max(q_count, p_count) + kThreads - 1) / kThreads);
  const int soc_blocks = static_cast<int>(
      (soc_starts.numel() + kThreads - 1) / kThreads);

  AT_DISPATCH_FLOATING_TYPES(
      a_values.scalar_type(), "grakone_ruiz_shared_sparse_lp", [&] {
        for (int64_t iteration = 0; iteration < max_iter; ++iteration) {
          C10_CUDA_CHECK(cudaMemsetAsync(
              row_norms.data_ptr<scalar_t>(), 0,
              m * sizeof(scalar_t), stream));
          C10_CUDA_CHECK(cudaMemsetAsync(
              col_norms.data_ptr<scalar_t>(), 0,
              n * sizeof(scalar_t), stream));
          if (nnz > 0) {
            sparse_shared_row_col_norm_kernel<scalar_t>
                <<<norm_blocks, kThreads, 0, stream>>>(
                    a_work.data_ptr<scalar_t>(),
                    a_rows.data_ptr<int64_t>(),
                    a_cols.data_ptr<int64_t>(),
                    row_norms.data_ptr<scalar_t>(),
                    col_norms.data_ptr<scalar_t>(), nnz);
          }
          if (!p_is_zero) {
            if (sparse_p) {
              sparse_symmetric_p_col_norm_kernel<scalar_t>
                  <<<p_blocks, kThreads, 0, stream>>>(
                      p_work.data_ptr<scalar_t>(),
                      p_rows.data_ptr<int64_t>(),
                      p_cols.data_ptr<int64_t>(),
                      col_norms.data_ptr<scalar_t>(), p_count);
            } else {
              dense_p_col_norm_kernel<scalar_t>
                  <<<p_blocks, kThreads, 0, stream>>>(
                      p_work.data_ptr<scalar_t>(),
                      col_norms.data_ptr<scalar_t>(), n);
            }
          }
          if (step_blocks > 0) {
            ruiz_compute_steps_kernel<scalar_t>
                <<<step_blocks, kThreads, 0, stream>>>(
                    row_norms.data_ptr<scalar_t>(),
                    col_norms.data_ptr<scalar_t>(),
                    d.data_ptr<scalar_t>(), e.data_ptr<scalar_t>(),
                    d_step.data_ptr<scalar_t>(),
                    e_step.data_ptr<scalar_t>(), nonzero.data_ptr<bool>(),
                    n, m, static_cast<scalar_t>(min_scale),
                    static_cast<scalar_t>(max_scale));
          }
          if (soc_blocks > 0) {
            soc_ruiz_geomean_kernel<scalar_t>
                <<<soc_blocks, kThreads, 0, stream>>>(
                    e_step.data_ptr<scalar_t>(), nonzero.data_ptr<bool>(),
                    soc_starts.data_ptr<int64_t>(),
                    soc_dims.data_ptr<int64_t>(), 1, m,
                    soc_starts.numel());
          }
          if (nnz > 0) {
            ruiz_scale_sparse_values_kernel<scalar_t>
                <<<norm_blocks, kThreads, 0, stream>>>(
                    a_work.data_ptr<scalar_t>(),
                    a_rows.data_ptr<int64_t>(),
                    a_cols.data_ptr<int64_t>(),
                    d_step.data_ptr<scalar_t>(),
                    e_step.data_ptr<scalar_t>(), nnz);
          }
          if (!p_is_zero) {
            if (sparse_p) {
              ruiz_scale_sparse_p_kernel<scalar_t>
                  <<<p_blocks, kThreads, 0, stream>>>(
                      p_work.data_ptr<scalar_t>(),
                      p_rows.data_ptr<int64_t>(),
                      p_cols.data_ptr<int64_t>(),
                      d_step.data_ptr<scalar_t>(), p_count);
            } else {
              ruiz_scale_dense_p_kernel<scalar_t>
                  <<<p_blocks, kThreads, 0, stream>>>(
                      p_work.data_ptr<scalar_t>(),
                      d_step.data_ptr<scalar_t>(), n);
            }
          }
          if (vector_blocks > 0) {
            ruiz_scale_vectors_kernel<scalar_t>
                <<<vector_blocks, kThreads, 0, stream>>>(
                    q_eq.data_ptr<scalar_t>(), b_eq.data_ptr<scalar_t>(),
                    d.data_ptr<scalar_t>(), e.data_ptr<scalar_t>(),
                    d_step.data_ptr<scalar_t>(),
                    e_step.data_ptr<scalar_t>(), batch_size, n, m);
          }
          row_inf_norm_kernel<scalar_t>
              <<<batch_size, kThreads, 0, stream>>>(
                  q_eq.data_ptr<scalar_t>(),
                  q_row_max.data_ptr<scalar_t>(), batch_size, n);
          C10_CUDA_CHECK(cudaMemsetAsync(
              p_col_norms.data_ptr<scalar_t>(), 0,
              n * sizeof(scalar_t), stream));
          if (!p_is_zero) {
            if (sparse_p) {
              sparse_symmetric_p_col_norm_kernel<scalar_t>
                  <<<p_blocks, kThreads, 0, stream>>>(
                      p_work.data_ptr<scalar_t>(),
                      p_rows.data_ptr<int64_t>(),
                      p_cols.data_ptr<int64_t>(),
                      p_col_norms.data_ptr<scalar_t>(), p_count);
            } else {
              dense_p_col_norm_kernel<scalar_t>
                  <<<p_blocks, kThreads, 0, stream>>>(
                      p_work.data_ptr<scalar_t>(),
                      p_col_norms.data_ptr<scalar_t>(), n);
            }
          }
          shared_cost_step_kernel<scalar_t><<<1, kThreads, 0, stream>>>(
              q_row_max.data_ptr<scalar_t>(),
              p_col_norms.data_ptr<scalar_t>(), c.data_ptr<scalar_t>(),
              c_step.data_ptr<scalar_t>(), batch_size, n,
              static_cast<scalar_t>(min_scale),
              static_cast<scalar_t>(max_scale), p_is_zero);
          if (cost_scale_blocks > 0) {
            apply_shared_cost_step_kernel<scalar_t>
                <<<cost_scale_blocks, kThreads, 0, stream>>>(
                    q_eq.data_ptr<scalar_t>(), p_work.data_ptr<scalar_t>(),
                    c.data_ptr<scalar_t>(), c_step.data_ptr<scalar_t>(),
                    q_count, p_count);
          }
        }
      });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {d, e, c, q_eq, b_eq};
}

std::vector<torch::Tensor> ruiz_sparse_per_sample(
    const torch::Tensor& p,
    const torch::Tensor& p_rows,
    const torch::Tensor& p_columns,
    const torch::Tensor& a,
    const torch::Tensor& a_rows,
    const torch::Tensor& a_columns,
    const torch::Tensor& q,
    const torch::Tensor& b,
    const torch::Tensor& soc_starts,
    const torch::Tensor& soc_dims,
    int64_t max_iterations,
    double min_scale,
    double max_scale,
    bool p_is_zero) {
  TORCH_CHECK(p.is_cuda() && a.is_cuda() && q.is_cuda() && b.is_cuda(),
              "Ruiz inputs must use CUDA storage");
  TORCH_CHECK(p.is_contiguous() && a.is_contiguous() &&
                  q.is_contiguous() && b.is_contiguous(),
              "Ruiz numerical inputs must be contiguous");
  TORCH_CHECK(a_rows.is_contiguous() && a_columns.is_contiguous(),
              "Ruiz sparse coordinates must be contiguous");
  TORCH_CHECK(q.dim() == 2 && b.dim() == 2,
              "Ruiz q/b must be batched matrices");
  const bool sparse_p = !p_is_zero && p.dim() == 1;
  TORCH_CHECK((p_is_zero && p.numel() == 0) || sparse_p ||
                  p.dim() == 2 || p.dim() == 3,
              "Ruiz P must be an empty structural-zero sentinel or "
              "shared/batched dense or shared sparse storage");
  TORCH_CHECK(a.dim() == 1 || a.dim() == 2,
              "Ruiz A values must be shared or batched");
  TORCH_CHECK(max_iterations >= 0,
              "Ruiz iteration count must be nonnegative");

  c10::cuda::CUDAGuard guard(q.device());
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  const int64_t batch_size = q.size(0);
  const int64_t n = q.size(1);
  const int64_t m = b.size(1);
  const int64_t nnz = a_rows.numel();
  const bool p_batched = p.dim() == 3;
  const bool a_batched = a.dim() == 2;
  TORCH_CHECK(!p_batched || p.size(0) == batch_size,
              "batched P does not match q batch size");
  TORCH_CHECK(!a_batched || a.size(0) == batch_size,
              "batched A does not match q batch size");
  TORCH_CHECK(a.size(-1) == nnz && a_columns.numel() == nnz,
              "A sparse value/coordinate lengths differ");

  auto d = torch::ones({batch_size, n}, q.options());
  auto e = torch::ones({batch_size, m}, q.options());
  auto c = torch::ones({batch_size}, q.options());
  auto q_scaled = q.clone();
  auto b_scaled = b.clone();
  auto d_step = torch::empty_like(d);
  auto e_step = torch::empty_like(e);
  auto row_inner = torch::empty_like(e);
  auto column_inner = torch::empty_like(d);
  auto p_column_inner = torch::empty_like(d);
  auto nonzero = torch::empty(
      {batch_size, m}, q.options().dtype(torch::kBool));

  const int64_t sparse_total = batch_size * nnz;
  const int64_t p_nnz = sparse_p ? p.numel() : n * n;
  const int64_t p_total = p_is_zero ? 0 : batch_size * p_nnz;
  const int64_t vector_total = batch_size * std::max(m, n);
  const int64_t soc_total = batch_size * soc_starts.numel();
  const int sparse_blocks = static_cast<int>(std::min<int64_t>(
      (sparse_total + kThreads - 1) / kThreads, 65535));
  const int p_blocks = static_cast<int>(std::min<int64_t>(
      (p_total + kThreads - 1) / kThreads, 65535));
  const int vector_blocks = static_cast<int>(std::min<int64_t>(
      (vector_total + kThreads - 1) / kThreads, 65535));
  const int soc_blocks = static_cast<int>(std::min<int64_t>(
      (soc_total + kThreads - 1) / kThreads, 65535));

  AT_DISPATCH_FLOATING_TYPES(
      q.scalar_type(), "grakone_ruiz_sparse_per_sample", [&] {
        for (int64_t iteration = 0; iteration < max_iterations;
             ++iteration) {
          C10_CUDA_CHECK(cudaMemsetAsync(
              row_inner.data_ptr<scalar_t>(), 0,
              row_inner.numel() * sizeof(scalar_t), stream));
          C10_CUDA_CHECK(cudaMemsetAsync(
              column_inner.data_ptr<scalar_t>(), 0,
              column_inner.numel() * sizeof(scalar_t), stream));
          if (sparse_total > 0) {
            sparse_ruiz_inner_norms_kernel<scalar_t>
                <<<sparse_blocks, kThreads, 0, stream>>>(
                    a.data_ptr<scalar_t>(), a_rows.data_ptr<int64_t>(),
                    a_columns.data_ptr<int64_t>(), d.data_ptr<scalar_t>(),
                    e.data_ptr<scalar_t>(), row_inner.data_ptr<scalar_t>(),
                    column_inner.data_ptr<scalar_t>(), batch_size, m, n,
                    nnz, a_batched);
          }
          if (!p_is_zero) {
            C10_CUDA_CHECK(cudaMemsetAsync(
                p_column_inner.data_ptr<scalar_t>(), 0,
                p_column_inner.numel() * sizeof(scalar_t), stream));
            if (sparse_p) {
              sparse_p_ruiz_inner_norm_kernel<scalar_t>
                  <<<p_blocks, kThreads, 0, stream>>>(
                      p.data_ptr<scalar_t>(), p_rows.data_ptr<int64_t>(),
                      p_columns.data_ptr<int64_t>(), d.data_ptr<scalar_t>(),
                      p_column_inner.data_ptr<scalar_t>(), batch_size, n,
                      p_nnz);
            } else {
              dense_p_ruiz_inner_norm_kernel<scalar_t>
                  <<<p_blocks, kThreads, 0, stream>>>(
                      p.data_ptr<scalar_t>(), d.data_ptr<scalar_t>(),
                      p_column_inner.data_ptr<scalar_t>(), batch_size, n,
                      p_batched);
            }
          }
          if (vector_total > 0) {
            sparse_ruiz_steps_kernel<scalar_t>
                <<<vector_blocks, kThreads, 0, stream>>>(
                    row_inner.data_ptr<scalar_t>(),
                    column_inner.data_ptr<scalar_t>(),
                    p_column_inner.data_ptr<scalar_t>(),
                    d.data_ptr<scalar_t>(), e.data_ptr<scalar_t>(),
                    c.data_ptr<scalar_t>(), d_step.data_ptr<scalar_t>(),
                    e_step.data_ptr<scalar_t>(), nonzero.data_ptr<bool>(),
                    batch_size, m, n, static_cast<scalar_t>(min_scale),
                    static_cast<scalar_t>(max_scale), p_is_zero);
          }
          if (soc_total > 0) {
            sparse_ruiz_soc_geomean_kernel<scalar_t>
                <<<soc_blocks, kThreads, 0, stream>>>(
                    e_step.data_ptr<scalar_t>(), nonzero.data_ptr<bool>(),
                    soc_starts.data_ptr<int64_t>(),
                    soc_dims.data_ptr<int64_t>(), batch_size, m,
                    soc_starts.numel());
          }
          if (vector_total > 0) {
            sparse_ruiz_update_kernel<scalar_t>
                <<<vector_blocks, kThreads, 0, stream>>>(
                    q_scaled.data_ptr<scalar_t>(),
                    b_scaled.data_ptr<scalar_t>(), d.data_ptr<scalar_t>(),
                    e.data_ptr<scalar_t>(), d_step.data_ptr<scalar_t>(),
                    e_step.data_ptr<scalar_t>(), batch_size, m, n);
          }
          if (!p_is_zero) {
            C10_CUDA_CHECK(cudaMemsetAsync(
                p_column_inner.data_ptr<scalar_t>(), 0,
                p_column_inner.numel() * sizeof(scalar_t), stream));
            if (sparse_p) {
              sparse_p_ruiz_inner_norm_kernel<scalar_t>
                  <<<p_blocks, kThreads, 0, stream>>>(
                      p.data_ptr<scalar_t>(), p_rows.data_ptr<int64_t>(),
                      p_columns.data_ptr<int64_t>(), d.data_ptr<scalar_t>(),
                      p_column_inner.data_ptr<scalar_t>(), batch_size, n,
                      p_nnz);
            } else {
              dense_p_ruiz_inner_norm_kernel<scalar_t>
                  <<<p_blocks, kThreads, 0, stream>>>(
                      p.data_ptr<scalar_t>(), d.data_ptr<scalar_t>(),
                      p_column_inner.data_ptr<scalar_t>(), batch_size, n,
                      p_batched);
            }
          }
          sparse_ruiz_cost_kernel<scalar_t>
              <<<batch_size, kThreads, 0, stream>>>(
                  q_scaled.data_ptr<scalar_t>(), c.data_ptr<scalar_t>(),
                  d.data_ptr<scalar_t>(),
                  p_column_inner.data_ptr<scalar_t>(), batch_size, n,
                  static_cast<scalar_t>(min_scale),
                  static_cast<scalar_t>(max_scale), p_is_zero);
        }
      });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {d, e, c, q_scaled, b_scaled};
}
