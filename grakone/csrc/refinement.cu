// Refinement of linear solves: residuals, corrections, acceptance.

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
__global__ void guarded_residual_kernel(
    const scalar_t* __restrict__ values,
    const int32_t* __restrict__ row_ptr,
    const int32_t* __restrict__ col_idx,
    const int32_t* __restrict__ value_pos,
    const scalar_t* __restrict__ rhs,
    const scalar_t* __restrict__ solution,
    scalar_t* __restrict__ residual,
    scalar_t* __restrict__ error,
    int batch_size,
    int matrix_size,
    int upper_nnz,
    int nrhs) {
  const int system = blockIdx.x;
  const int batch = system / nrhs;
  const int rhs_index = system - batch * nrhs;
  if (batch >= batch_size) {
    return;
  }

  scalar_t local_max = scalar_t(0);
  int local_nonfinite = 0;
  for (int row = threadIdx.x; row < matrix_size; row += blockDim.x) {
    scalar_t product = scalar_t(0);
    for (int entry = row_ptr[row]; entry < row_ptr[row + 1]; ++entry) {
      const int col = col_idx[entry];
      const int position = value_pos[entry];
      product += values[batch * upper_nnz + position]
                 * solution[(batch * matrix_size + col) * nrhs + rhs_index];
    }
    const int output_index =
        (batch * matrix_size + row) * nrhs + rhs_index;
    const scalar_t value = rhs[output_index] - product;
    residual[output_index] = value;
    if (!isfinite(static_cast<double>(value))) {
      local_nonfinite = 1;
    } else {
      const scalar_t magnitude = value < scalar_t(0) ? -value : value;
      local_max = magnitude > local_max ? magnitude : local_max;
    }
  }

  __shared__ scalar_t max_buffer[kThreads];
  __shared__ int nonfinite_buffer[kThreads];
  max_buffer[threadIdx.x] = local_max;
  nonfinite_buffer[threadIdx.x] = local_nonfinite;
  __syncthreads();

  for (int offset = blockDim.x / 2; offset > 0; offset >>= 1) {
    if (threadIdx.x < offset) {
      const scalar_t other = max_buffer[threadIdx.x + offset];
      max_buffer[threadIdx.x] =
          other > max_buffer[threadIdx.x] ? other : max_buffer[threadIdx.x];
      nonfinite_buffer[threadIdx.x] |= nonfinite_buffer[threadIdx.x + offset];
    }
    __syncthreads();
  }

  if (threadIdx.x == 0) {
    error[batch * nrhs + rhs_index] = nonfinite_buffer[0]
        ? std::numeric_limits<scalar_t>::quiet_NaN()
        : max_buffer[0];
  }
}

// row_scaled: the error of a row is |r_i| / (sum_j |K_ij x_j| + |b_i|), its
// residual relative to the size of its own terms. The rows of a rotated SOC
// differ in size by many orders of magnitude: with one absolute bound for all
// rows, the large ones never meet it or the small ones pass unchecked.
template <typename scalar_t, bool row_scaled>
__global__ void guarded_rhs_major_residual_kernel(
    const scalar_t* __restrict__ values,
    const int32_t* __restrict__ row_offsets,
    const int32_t* __restrict__ columns,
    const int32_t* __restrict__ value_positions,
    const scalar_t* __restrict__ rhs,
    const scalar_t* __restrict__ solution,
    scalar_t* __restrict__ residual,
    scalar_t* __restrict__ error,
    bool* __restrict__ active,
    int* __restrict__ any_active,
    int64_t matrix_size,
    int64_t upper_nnz,
    int64_t nrhs,
    scalar_t tolerance) {
  const int64_t packed = blockIdx.x;
  const int64_t batch = packed / nrhs;
  const int64_t right_hand_side = packed - batch * nrhs;
  const scalar_t* batch_values = values + batch * upper_nnz;
  const int64_t vector_base = (batch * nrhs + right_hand_side) * matrix_size;
  scalar_t local_error = scalar_t(0);
  scalar_t local_rhs = scalar_t(0);
  int local_nonfinite = 0;
  for (int64_t row = threadIdx.x; row < matrix_size;
       row += blockDim.x) {
    scalar_t product = scalar_t(0);
    scalar_t magnitude = scalar_t(0);
    for (int32_t position = row_offsets[row];
         position < row_offsets[row + 1]; ++position) {
      if constexpr (row_scaled) {
        const scalar_t term = batch_values[value_positions[position]]
            * solution[vector_base + columns[position]];
        product += term;
        magnitude += fabs(term);
      } else {
        product += batch_values[value_positions[position]]
            * solution[vector_base + columns[position]];
      }
    }
    const scalar_t value = rhs[vector_base + row] - product;
    residual[vector_base + row] = value;
    const scalar_t rhs_value = rhs[vector_base + row];
    if (!isfinite(static_cast<double>(value))
        || !isfinite(static_cast<double>(rhs_value))) {
      local_nonfinite = 1;
    } else {
      scalar_t absolute = fabs(value);
      const scalar_t rhs_absolute = fabs(rhs_value);
      if constexpr (row_scaled) {
        const scalar_t scale = magnitude + rhs_absolute;
        absolute = scale > scalar_t(0) ? absolute / scale : scalar_t(0);
      }
      local_error = absolute > local_error ? absolute : local_error;
      local_rhs = rhs_absolute > local_rhs ? rhs_absolute : local_rhs;
    }
  }
  __shared__ scalar_t error_workspace[kThreads];
  __shared__ scalar_t rhs_workspace[kThreads];
  __shared__ int nonfinite_workspace[kThreads];
  error_workspace[threadIdx.x] = local_error;
  rhs_workspace[threadIdx.x] = local_rhs;
  nonfinite_workspace[threadIdx.x] = local_nonfinite;
  __syncthreads();
  for (int offset = blockDim.x / 2; offset > 0; offset >>= 1) {
    if (threadIdx.x < offset) {
      const scalar_t other_error = error_workspace[threadIdx.x + offset];
      const scalar_t other_rhs = rhs_workspace[threadIdx.x + offset];
      error_workspace[threadIdx.x] = other_error > error_workspace[threadIdx.x]
          ? other_error : error_workspace[threadIdx.x];
      rhs_workspace[threadIdx.x] = other_rhs > rhs_workspace[threadIdx.x]
          ? other_rhs : rhs_workspace[threadIdx.x];
      nonfinite_workspace[threadIdx.x] |=
          nonfinite_workspace[threadIdx.x + offset];
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    const scalar_t value = nonfinite_workspace[0]
        ? std::numeric_limits<scalar_t>::quiet_NaN()
        : error_workspace[0];
    const scalar_t threshold = row_scaled ? tolerance
        : scalar_t(1e-12) + tolerance * rhs_workspace[0];
    const bool flag = isfinite(static_cast<double>(value))
        && value > threshold;
    error[packed] = value;
    active[packed] = flag;
    if (flag) atomicOr(any_active, 1 << right_hand_side);
  }
}

template <typename scalar_t>
__global__ void mask_rhs_major_kernel(
    scalar_t* __restrict__ target,
    const scalar_t* __restrict__ source,
    const bool* __restrict__ active,
    int64_t total,
    int64_t matrix_size) {
  for (int64_t index =
           static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       index < total;
       index += static_cast<int64_t>(blockDim.x) * gridDim.x) {
    target[index] = active[index / matrix_size] ? source[index] : scalar_t(0);
  }
}

template <typename scalar_t>
__global__ void mask_selected_rhs_major_kernel(
    scalar_t* __restrict__ target,
    const scalar_t* __restrict__ source,
    const bool* __restrict__ active,
    int64_t total,
    int64_t matrix_size,
    int64_t nrhs,
    int64_t selected_rhs) {
  for (int64_t index =
           static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       index < total;
       index += static_cast<int64_t>(blockDim.x) * gridDim.x) {
    const int64_t batch = index / matrix_size;
    const int64_t row = index - batch * matrix_size;
    const int64_t source_base =
        (batch * nrhs + selected_rhs) * matrix_size;
    target[index] = active[batch * nrhs + selected_rhs]
        ? source[source_base + row] : scalar_t(0);
  }
}

template <typename scalar_t>
__global__ void add_rhs_major_kernel(
    scalar_t* __restrict__ target,
    const scalar_t* __restrict__ left,
    const scalar_t* __restrict__ right,
    int64_t total) {
  for (int64_t index =
           static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       index < total;
       index += static_cast<int64_t>(blockDim.x) * gridDim.x) {
    target[index] = left[index] + right[index];
  }
}

template <typename scalar_t>
__global__ void add_selected_rhs_major_kernel(
    scalar_t* __restrict__ target,
    const scalar_t* __restrict__ source,
    const scalar_t* __restrict__ selected_correction,
    int64_t total,
    int64_t matrix_size,
    int64_t nrhs,
    int64_t selected_rhs) {
  for (int64_t index =
           static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       index < total;
       index += static_cast<int64_t>(blockDim.x) * gridDim.x) {
    const int64_t packed = index / matrix_size;
    const int64_t rhs_index = packed % nrhs;
    const int64_t batch = packed / nrhs;
    const int64_t row = index - packed * matrix_size;
    const scalar_t correction = rhs_index == selected_rhs
        ? selected_correction[batch * matrix_size + row] : scalar_t(0);
    target[index] = source[index] + correction;
  }
}

template <typename scalar_t>
__global__ void accept_guarded_candidate_kernel(
    scalar_t* __restrict__ solution,
    scalar_t* __restrict__ residual,
    scalar_t* __restrict__ error,
    bool* __restrict__ active,
    const scalar_t* __restrict__ candidate,
    const scalar_t* __restrict__ candidate_residual,
    const scalar_t* __restrict__ candidate_error,
    const bool* __restrict__ candidate_active,
    int* __restrict__ any_active,
    int64_t matrix_size,
    int64_t nrhs) {
  const int64_t packed = blockIdx.x;
  const bool improved = active[packed]
      && isfinite(static_cast<double>(candidate_error[packed]))
      && candidate_error[packed] < error[packed];
  const bool keep_active = improved && candidate_active[packed];
  const int64_t vector_base = packed * matrix_size;
  if (improved) {
    for (int64_t row = threadIdx.x; row < matrix_size;
         row += blockDim.x) {
      solution[vector_base + row] = candidate[vector_base + row];
      residual[vector_base + row] = candidate_residual[vector_base + row];
    }
  }
  if (threadIdx.x == 0) {
    if (improved) error[packed] = candidate_error[packed];
    active[packed] = keep_active;
    if (keep_active) atomicOr(any_active, 1 << (packed % nrhs));
  }
}

}  // namespace

std::vector<torch::Tensor> guarded_residual(
    const torch::Tensor& values,
    const torch::Tensor& row_ptr,
    const torch::Tensor& col_idx,
    const torch::Tensor& value_pos,
    const torch::Tensor& rhs,
    const torch::Tensor& solution) {
  TORCH_CHECK(values.is_contiguous(), "values must be contiguous");
  TORCH_CHECK(row_ptr.is_contiguous() && col_idx.is_contiguous()
              && value_pos.is_contiguous(), "CSR maps must be contiguous");
  TORCH_CHECK(rhs.is_contiguous() && solution.is_contiguous(),
              "rhs and solution must be contiguous");
  TORCH_CHECK(values.dim() == 2, "values must have shape (B, nnz)");
  TORCH_CHECK(rhs.dim() == 3 && solution.dim() == 3,
              "rhs and solution must have shape (B, N, nrhs)");
  TORCH_CHECK(rhs.sizes() == solution.sizes(),
              "rhs and solution shapes differ");
  TORCH_CHECK(values.scalar_type() == rhs.scalar_type()
              && rhs.scalar_type() == solution.scalar_type(),
              "floating dtypes differ");
  TORCH_CHECK(row_ptr.scalar_type() == torch::kInt32
              && col_idx.scalar_type() == torch::kInt32
              && value_pos.scalar_type() == torch::kInt32,
              "CSR maps must use int32");

  const int batch_size = static_cast<int>(rhs.size(0));
  const int matrix_size = static_cast<int>(rhs.size(1));
  const int nrhs = static_cast<int>(rhs.size(2));
  const int upper_nnz = static_cast<int>(values.size(1));
  TORCH_CHECK(values.size(0) == batch_size, "batch sizes differ");
  TORCH_CHECK(row_ptr.numel() == matrix_size + 1,
              "row_ptr length must be N + 1");
  TORCH_CHECK(nrhs > 0, "nrhs must be positive");

  c10::cuda::CUDAGuard device_guard(values.device());
  auto residual = torch::empty_like(rhs);
  auto error = torch::empty(
      {batch_size, nrhs}, rhs.options());
  const int blocks = batch_size * nrhs;
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();

  AT_DISPATCH_FLOATING_TYPES(
      rhs.scalar_type(), "grakone_guarded_residual", [&] {
        guarded_residual_kernel<scalar_t><<<blocks, kThreads, 0, stream>>>(
            values.data_ptr<scalar_t>(),
            row_ptr.data_ptr<int32_t>(),
            col_idx.data_ptr<int32_t>(),
            value_pos.data_ptr<int32_t>(),
            rhs.data_ptr<scalar_t>(),
            solution.data_ptr<scalar_t>(),
            residual.data_ptr<scalar_t>(),
            error.data_ptr<scalar_t>(),
            batch_size, matrix_size, upper_nnz, nrhs);
      });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {residual, error};
}

int guarded_residual_rhs_major(
    const torch::Tensor& values,
    const torch::Tensor& row_offsets,
    const torch::Tensor& columns,
    const torch::Tensor& value_positions,
    const torch::Tensor& rhs,
    const torch::Tensor& solution,
    torch::Tensor residual,
    torch::Tensor error,
    torch::Tensor active,
    torch::Tensor control,
    double tolerance,
    bool synchronize,
    bool row_scaled) {
  TORCH_CHECK(rhs.dim() == 3 && rhs.is_contiguous() &&
                  solution.is_contiguous() && residual.is_contiguous(),
              "guarded RHS-major tensors must be contiguous (B,R,N)");
  TORCH_CHECK(error.sizes() == active.sizes() && error.dim() == 2,
              "guarded error/active shapes differ");
  TORCH_CHECK(rhs.size(1) > 0 && rhs.size(1) <= 30,
              "guarded RHS bitmask supports between 1 and 30 columns");
  c10::cuda::CUDAGuard guard(values.device());
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  C10_CUDA_CHECK(cudaMemsetAsync(control.data_ptr<int>(), 0, sizeof(int),
                                 stream));
  const int blocks = rhs.size(0) * rhs.size(1);
  AT_DISPATCH_FLOATING_TYPES(
      rhs.scalar_type(), "grakone_guarded_rhs_major", [&] {
        if (row_scaled) {
          guarded_rhs_major_residual_kernel<scalar_t, true>
              <<<blocks, kThreads, 0, stream>>>(
                  values.data_ptr<scalar_t>(),
                  row_offsets.data_ptr<int32_t>(),
                  columns.data_ptr<int32_t>(),
                  value_positions.data_ptr<int32_t>(),
                  rhs.data_ptr<scalar_t>(), solution.data_ptr<scalar_t>(),
                  residual.data_ptr<scalar_t>(), error.data_ptr<scalar_t>(),
                  active.data_ptr<bool>(), control.data_ptr<int>(),
                  rhs.size(2), values.size(1), rhs.size(1),
                  static_cast<scalar_t>(tolerance));
        } else {
          guarded_rhs_major_residual_kernel<scalar_t, false>
              <<<blocks, kThreads, 0, stream>>>(
                  values.data_ptr<scalar_t>(),
                  row_offsets.data_ptr<int32_t>(),
                  columns.data_ptr<int32_t>(),
                  value_positions.data_ptr<int32_t>(),
                  rhs.data_ptr<scalar_t>(), solution.data_ptr<scalar_t>(),
                  residual.data_ptr<scalar_t>(), error.data_ptr<scalar_t>(),
                  active.data_ptr<bool>(), control.data_ptr<int>(),
                  rhs.size(2), values.size(1), rhs.size(1),
                  static_cast<scalar_t>(tolerance));
        }
      });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  if (!synchronize) return 0;
  int host_control = 0;
  C10_CUDA_CHECK(cudaMemcpyAsync(
      &host_control, control.data_ptr<int>(), sizeof(int),
      cudaMemcpyDeviceToHost, stream));
  C10_CUDA_CHECK(cudaStreamSynchronize(stream));
  return host_control;
}

void mask_rhs_major(
    torch::Tensor target,
    const torch::Tensor& source,
    const torch::Tensor& active) {
  c10::cuda::CUDAGuard guard(target.device());
  const int64_t total = target.numel();
  const int blocks = static_cast<int>(std::min<int64_t>(
      (total + kThreads - 1) / kThreads, 65535));
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  AT_DISPATCH_FLOATING_TYPES(
      target.scalar_type(), "grakone_mask_rhs_major", [&] {
        mask_rhs_major_kernel<scalar_t><<<blocks, kThreads, 0, stream>>>(
            target.data_ptr<scalar_t>(), source.data_ptr<scalar_t>(),
            active.data_ptr<bool>(), total, target.size(2));
      });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void mask_selected_rhs_major(
    torch::Tensor target,
    const torch::Tensor& source,
    const torch::Tensor& active,
    int64_t selected_rhs) {
  TORCH_CHECK(target.dim() == 3 && target.size(1) == 1 &&
                  source.dim() == 3 && target.size(0) == source.size(0) &&
                  target.size(2) == source.size(2),
              "selected guarded RHS workspace has incompatible shape");
  TORCH_CHECK(selected_rhs >= 0 && selected_rhs < source.size(1),
              "selected guarded RHS index is out of range");
  c10::cuda::CUDAGuard guard(target.device());
  const int64_t total = target.numel();
  const int blocks = static_cast<int>(std::min<int64_t>(
      (total + kThreads - 1) / kThreads, 65535));
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  AT_DISPATCH_FLOATING_TYPES(
      target.scalar_type(), "grakone_mask_selected_rhs_major", [&] {
        mask_selected_rhs_major_kernel<scalar_t>
            <<<blocks, kThreads, 0, stream>>>(
                target.data_ptr<scalar_t>(), source.data_ptr<scalar_t>(),
                active.data_ptr<bool>(), total, target.size(2),
                source.size(1), selected_rhs);
      });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void add_rhs_major(
    torch::Tensor target,
    const torch::Tensor& left,
    const torch::Tensor& right) {
  c10::cuda::CUDAGuard guard(target.device());
  const int64_t total = target.numel();
  const int blocks = static_cast<int>(std::min<int64_t>(
      (total + kThreads - 1) / kThreads, 65535));
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  AT_DISPATCH_FLOATING_TYPES(
      target.scalar_type(), "grakone_add_rhs_major", [&] {
        add_rhs_major_kernel<scalar_t><<<blocks, kThreads, 0, stream>>>(
            target.data_ptr<scalar_t>(), left.data_ptr<scalar_t>(),
            right.data_ptr<scalar_t>(), total);
      });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void add_selected_rhs_major(
    torch::Tensor target,
    const torch::Tensor& source,
    const torch::Tensor& selected_correction,
    int64_t selected_rhs) {
  TORCH_CHECK(target.sizes() == source.sizes() && target.dim() == 3 &&
                  selected_correction.dim() == 3 &&
                  selected_correction.size(0) == target.size(0) &&
                  selected_correction.size(1) == 1 &&
                  selected_correction.size(2) == target.size(2),
              "selected guarded correction workspace has incompatible shape");
  TORCH_CHECK(selected_rhs >= 0 && selected_rhs < target.size(1),
              "selected guarded correction index is out of range");
  c10::cuda::CUDAGuard guard(target.device());
  const int64_t total = target.numel();
  const int blocks = static_cast<int>(std::min<int64_t>(
      (total + kThreads - 1) / kThreads, 65535));
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  AT_DISPATCH_FLOATING_TYPES(
      target.scalar_type(), "grakone_add_selected_rhs_major", [&] {
        add_selected_rhs_major_kernel<scalar_t>
            <<<blocks, kThreads, 0, stream>>>(
                target.data_ptr<scalar_t>(), source.data_ptr<scalar_t>(),
                selected_correction.data_ptr<scalar_t>(), total,
                target.size(2), target.size(1), selected_rhs);
      });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

int accept_guarded_candidate(
    torch::Tensor solution,
    torch::Tensor residual,
    torch::Tensor error,
    torch::Tensor active,
    const torch::Tensor& candidate,
    const torch::Tensor& candidate_residual,
    const torch::Tensor& candidate_error,
    const torch::Tensor& candidate_active,
    torch::Tensor control) {
  c10::cuda::CUDAGuard guard(solution.device());
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  C10_CUDA_CHECK(cudaMemsetAsync(control.data_ptr<int>(), 0, sizeof(int),
                                 stream));
  const int blocks = solution.size(0) * solution.size(1);
  AT_DISPATCH_FLOATING_TYPES(
      solution.scalar_type(), "grakone_accept_guarded", [&] {
        accept_guarded_candidate_kernel<scalar_t>
            <<<blocks, kThreads, 0, stream>>>(
                solution.data_ptr<scalar_t>(), residual.data_ptr<scalar_t>(),
                error.data_ptr<scalar_t>(), active.data_ptr<bool>(),
                candidate.data_ptr<scalar_t>(),
                candidate_residual.data_ptr<scalar_t>(),
                candidate_error.data_ptr<scalar_t>(),
                candidate_active.data_ptr<bool>(), control.data_ptr<int>(),
                solution.size(2), solution.size(1));
      });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  int host_control = 0;
  C10_CUDA_CHECK(cudaMemcpyAsync(
      &host_control, control.data_ptr<int>(), sizeof(int),
      cudaMemcpyDeviceToHost, stream));
  C10_CUDA_CHECK(cudaStreamSynchronize(stream));
  return host_control;
}
