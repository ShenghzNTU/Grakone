// KKT matrix: assembly of P, A and the scaling blocks, products with P and A.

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
__global__ void assemble_p_kernel(
    scalar_t* __restrict__ kkt,
    const scalar_t* __restrict__ p,
    const scalar_t* __restrict__ d,
    const scalar_t* __restrict__ c,
    const int64_t* __restrict__ positions,
    const int64_t* __restrict__ rows,
    const int64_t* __restrict__ columns,
    int64_t batch_size,
    int64_t n,
    int64_t kkt_nnz,
    int64_t count,
    scalar_t epsilon,
    bool p_batched,
    bool p_sparse,
    bool p_is_zero) {
  const int64_t total = batch_size * count;
  for (int64_t linear =
           static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       linear < total;
       linear += static_cast<int64_t>(blockDim.x) * gridDim.x) {
    const int64_t batch = linear / count;
    const int64_t entry = linear - batch * count;
    const int64_t row = rows[entry];
    const int64_t column = columns[entry];
    scalar_t value = scalar_t(0);
    if (!p_is_zero) {
      const int64_t p_index = row * n + column;
      value = p_sparse ? p[entry] :
          p[p_batched ? batch * n * n + p_index : p_index];
      value *= c[batch] * d[batch * n + row]
          * d[batch * n + column];
    }
    if (row == column) value += epsilon;
    kkt[batch * kkt_nnz + positions[entry]] = value;
  }
}

template <typename scalar_t>
__global__ void assemble_a_kernel(
    scalar_t* __restrict__ kkt,
    const scalar_t* __restrict__ a,
    const scalar_t* __restrict__ d,
    const scalar_t* __restrict__ e,
    const int64_t* __restrict__ positions,
    const int64_t* __restrict__ rows,
    const int64_t* __restrict__ columns,
    const int64_t* __restrict__ source,
    int64_t batch_size,
    int64_t m,
    int64_t n,
    int64_t a_nnz,
    int64_t kkt_nnz,
    int64_t count,
    bool a_batched) {
  const int64_t total = batch_size * count;
  for (int64_t linear =
           static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       linear < total;
       linear += static_cast<int64_t>(blockDim.x) * gridDim.x) {
    const int64_t batch = linear / count;
    const int64_t entry = linear - batch * count;
    const int64_t row = rows[entry];
    const int64_t column = columns[entry];
    const int64_t source_entry = source[entry];
    const scalar_t value =
        a[a_batched ? batch * a_nnz + source_entry : source_entry]
        * e[batch * m + row] * d[batch * n + column];
    kkt[batch * kkt_nnz + positions[entry]] = value;
  }
}

template <typename scalar_t>
__global__ void dense_p_matvec_kernel(
    scalar_t* __restrict__ output,
    const scalar_t* __restrict__ p,
    const scalar_t* __restrict__ d,
    const scalar_t* __restrict__ c,
    const scalar_t* __restrict__ input,
    int64_t batch_size,
    int64_t n,
    int64_t p_stride0,
    int64_t p_stride1,
    int64_t p_stride2,
    int64_t input_stride0,
    int64_t input_stride1,
    bool p_batched,
    bool p_is_zero) {
  const int64_t item = blockIdx.x;
  const int64_t batch = item / n;
  const int64_t row = item - batch * n;
  if (batch >= batch_size) return;
  scalar_t partial = scalar_t(0);
  if (!p_is_zero) {
    for (int64_t column = threadIdx.x; column < n;
         column += blockDim.x) {
      const int64_t p_index = p_batched
          ? batch * p_stride0 + row * p_stride1 + column * p_stride2
          : row * p_stride1 + column * p_stride2;
      partial += p[p_index]
          * d[batch * n + column]
          * input[batch * input_stride0 + column * input_stride1];
    }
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
  if (threadIdx.x == 0) {
    output[batch * n + row] = p_is_zero
        ? scalar_t(0)
        : c[batch] * d[batch * n + row] * reduction[0];
  }
}

template <typename scalar_t>
__global__ void sparse_p_matvec_kernel(
    scalar_t* __restrict__ output,
    const scalar_t* __restrict__ p,
    const scalar_t* __restrict__ d,
    const scalar_t* __restrict__ c,
    const scalar_t* __restrict__ input,
    const int64_t* __restrict__ row_offsets,
    const int64_t* __restrict__ columns,
    const int64_t* __restrict__ source,
    int64_t batch_size,
    int64_t n,
    int64_t input_stride0,
    int64_t input_stride1) {
  const int64_t total = batch_size * n;
  for (int64_t linear =
           static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       linear < total;
       linear += static_cast<int64_t>(blockDim.x) * gridDim.x) {
    const int64_t batch = linear / n;
    const int64_t row = linear - batch * n;
    scalar_t sum = scalar_t(0);
    for (int64_t entry = row_offsets[row];
         entry < row_offsets[row + 1]; ++entry) {
      const int64_t column = columns[entry];
      sum += p[source[entry]] * d[batch * n + column]
          * input[batch * input_stride0 + column * input_stride1];
    }
    output[linear] = c[batch] * d[linear] * sum;
  }
}

// One thread computes one row of one sample. The rows are short: the
// branch-flow OPF matrix has at most five entries per row of A and seven per
// row of A^T, so a warp or a block per row would mostly be idle.
template <typename scalar_t, bool Transpose>
__global__ void sparse_a_matvec_short_row_kernel(
    scalar_t* __restrict__ output,
    const scalar_t* __restrict__ a,
    const scalar_t* __restrict__ d,
    const scalar_t* __restrict__ e,
    const scalar_t* __restrict__ input,
    const int64_t* __restrict__ row_offsets,
    const int64_t* __restrict__ source_order,
    const int64_t* __restrict__ pattern_rows,
    const int64_t* __restrict__ pattern_columns,
    int64_t batch_size,
    int64_t m,
    int64_t n,
    int64_t nnz,
    int64_t input_stride0,
    int64_t input_stride1,
    bool a_batched) {
  const int64_t output_size = Transpose ? n : m;
  const int64_t total = batch_size * output_size;
  for (int64_t item =
           static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       item < total;
       item += static_cast<int64_t>(blockDim.x) * gridDim.x) {
    const int64_t batch = item / output_size;
    const int64_t row = item - batch * output_size;
    scalar_t partial = scalar_t(0);
    const int64_t begin = row_offsets[row];
    const int64_t end = row_offsets[row + 1];
    for (int64_t position = begin; position < end; ++position) {
      const int64_t source = source_order[position];
      const scalar_t value = a[a_batched ? batch * nnz + source : source];
      if constexpr (Transpose) {
        const int64_t original_row = pattern_rows[source];
        partial += value * e[batch * m + original_row]
            * input[batch * input_stride0
                    + original_row * input_stride1];
      } else {
        const int64_t column = pattern_columns[source];
        partial += value * d[batch * n + column]
            * input[batch * input_stride0 + column * input_stride1];
      }
    }
    output[batch * output_size + row] = Transpose
        ? d[batch * n + row] * partial
        : e[batch * m + row] * partial;
  }
}

template <typename scalar_t>
__global__ void assemble_diagonal_scaling_kernel(
    scalar_t* __restrict__ values,
    scalar_t* __restrict__ hs_nn,
    const scalar_t* __restrict__ s,
    const scalar_t* __restrict__ z,
    const int64_t* __restrict__ diagonal_positions,
    const int64_t* __restrict__ diagonal_rows,
    int64_t batch_size,
    int64_t m,
    int64_t values_stride,
    int64_t diagonal_count,
    int64_t zero_dim,
    int64_t nonnegative_dim,
    scalar_t zero_diagonal,
    scalar_t epsilon) {
  const int64_t total = batch_size * diagonal_count;
  for (int64_t index =
           static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       index < total;
       index += static_cast<int64_t>(blockDim.x) * gridDim.x) {
    const int64_t batch = index / diagonal_count;
    const int64_t item = index - batch * diagonal_count;
    const int64_t row = diagonal_rows[item];
    scalar_t diagonal = epsilon;
    if (row < zero_dim) {
      diagonal = zero_diagonal;
    } else if (row < zero_dim + nonnegative_dim) {
      const scalar_t scaling =
          s[batch * m + row] / z[batch * m + row];
      hs_nn[batch * nonnegative_dim + row - zero_dim] = scaling;
      diagonal = scaling + epsilon;
    }
    values[batch * values_stride + diagonal_positions[item]] = -diagonal;
  }
}

template <typename scalar_t>
__global__ void assemble_soc_scaling_implicit_kernel(
    scalar_t* __restrict__ values,
    const scalar_t* __restrict__ eta,
    const scalar_t* __restrict__ w,
    const int64_t* __restrict__ csr_positions,
    const int64_t* __restrict__ cone_slots,
    const int64_t* __restrict__ local_rows,
    const int64_t* __restrict__ local_columns,
    int64_t batch_size,
    int64_t values_stride,
    int64_t cone_count,
    int64_t cone_dim,
    int64_t entry_count,
    scalar_t epsilon) {
  const int64_t total = batch_size * entry_count;
  for (int64_t index =
           static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       index < total;
       index += static_cast<int64_t>(blockDim.x) * gridDim.x) {
    const int64_t batch = index / entry_count;
    const int64_t entry = index - batch * entry_count;
    const int64_t cone = cone_slots[entry];
    const int64_t local_row = local_rows[entry];
    const int64_t local_column = local_columns[entry];
    const int64_t cone_offset = (batch * cone_count + cone) * cone_dim;
    scalar_t value = rounded_multiply(
        scalar_t(2), rounded_multiply(
            w[cone_offset + local_row], w[cone_offset + local_column]));
    if (local_row == local_column) {
      value = rounded_add(
          value, -(local_row == 0 ? scalar_t(1) : scalar_t(-1)));
    }
    const scalar_t eta_value = eta[batch * cone_count + cone];
    const scalar_t eta_squared = eta_value * eta_value;
    value = rounded_multiply(eta_squared, value);
    if (local_row == local_column) value += epsilon;
    values[batch * values_stride + csr_positions[entry]] = -value;
  }
}

}  // namespace

void assemble_pa(
    torch::Tensor kkt,
    const torch::Tensor& p,
    const torch::Tensor& a,
    const torch::Tensor& d,
    const torch::Tensor& e,
    const torch::Tensor& c,
    const torch::Tensor& p_positions,
    const torch::Tensor& p_rows,
    const torch::Tensor& p_columns,
    const torch::Tensor& a_positions,
    const torch::Tensor& a_rows,
    const torch::Tensor& a_columns,
    const torch::Tensor& a_source,
    double epsilon,
    bool p_is_zero) {
  TORCH_CHECK(kkt.is_contiguous() && p.is_contiguous() &&
                  a.is_contiguous() && d.is_contiguous() &&
                  e.is_contiguous() && c.is_contiguous(),
              "KKT assembly inputs must be contiguous");
  c10::cuda::CUDAGuard guard(kkt.device());
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  const int64_t batch_size = kkt.size(0);
  const int64_t n = d.size(1);
  const int64_t m = e.size(1);
  const int64_t p_count = p_positions.numel();
  const int64_t a_count = a_positions.numel();
  const int64_t a_nnz = a.size(-1);
  const int p_blocks = static_cast<int>(std::min<int64_t>(
      (batch_size * p_count + kThreads - 1) / kThreads, 65535));
  const int a_blocks = static_cast<int>(std::min<int64_t>(
      (batch_size * a_count + kThreads - 1) / kThreads, 65535));
  C10_CUDA_CHECK(cudaMemsetAsync(
      kkt.data_ptr(), 0, kkt.numel() * kkt.element_size(), stream));
  AT_DISPATCH_FLOATING_TYPES(
      kkt.scalar_type(), "grakone_assemble_pa", [&] {
        if (p_count > 0) {
          assemble_p_kernel<scalar_t><<<p_blocks, kThreads, 0, stream>>>(
              kkt.data_ptr<scalar_t>(), p.data_ptr<scalar_t>(),
              d.data_ptr<scalar_t>(), c.data_ptr<scalar_t>(),
              p_positions.data_ptr<int64_t>(), p_rows.data_ptr<int64_t>(),
              p_columns.data_ptr<int64_t>(), batch_size, n, kkt.size(1),
              p_count, static_cast<scalar_t>(epsilon), p.dim() == 3,
              p.dim() == 1 && !p_is_zero,
              p_is_zero);
        }
        if (a_count > 0) {
          assemble_a_kernel<scalar_t><<<a_blocks, kThreads, 0, stream>>>(
              kkt.data_ptr<scalar_t>(), a.data_ptr<scalar_t>(),
              d.data_ptr<scalar_t>(), e.data_ptr<scalar_t>(),
              a_positions.data_ptr<int64_t>(), a_rows.data_ptr<int64_t>(),
              a_columns.data_ptr<int64_t>(), a_source.data_ptr<int64_t>(),
              batch_size, m, n, a_nnz, kkt.size(1), a_count,
              a.dim() == 2);
        }
      });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void dense_p_matvec(
    torch::Tensor output,
    const torch::Tensor& p,
    const torch::Tensor& d,
    const torch::Tensor& c,
    const torch::Tensor& input,
    bool p_is_zero) {
  TORCH_CHECK(output.is_contiguous() && d.is_contiguous() &&
                  c.is_contiguous(),
              "P matvec inputs must be contiguous");
  c10::cuda::CUDAGuard guard(output.device());
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  AT_DISPATCH_FLOATING_TYPES(
      output.scalar_type(), "grakone_dense_p_matvec", [&] {
        dense_p_matvec_kernel<scalar_t>
            <<<output.size(0) * output.size(1), kThreads, 0, stream>>>(
                output.data_ptr<scalar_t>(), p.data_ptr<scalar_t>(),
                d.data_ptr<scalar_t>(), c.data_ptr<scalar_t>(),
                input.data_ptr<scalar_t>(), output.size(0), output.size(1),
                p.dim() == 3 ? p.stride(0) : 0, p.stride(-2), p.stride(-1),
                input.stride(0), input.stride(1),
                p.dim() == 3, p_is_zero);
      });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void sparse_p_matvec(
    torch::Tensor output,
    const torch::Tensor& p,
    const torch::Tensor& d,
    const torch::Tensor& c,
    const torch::Tensor& input,
    const torch::Tensor& row_offsets,
    const torch::Tensor& columns,
    const torch::Tensor& source) {
  TORCH_CHECK(output.is_contiguous() && p.is_contiguous() &&
                  d.is_contiguous() && c.is_contiguous() &&
                  row_offsets.is_contiguous() && columns.is_contiguous() &&
                  source.is_contiguous(),
              "sparse P matvec inputs must be contiguous");
  c10::cuda::CUDAGuard guard(output.device());
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  const int64_t total = output.numel();
  const int blocks = static_cast<int>(std::min<int64_t>(
      (total + kThreads - 1) / kThreads, 65535));
  AT_DISPATCH_FLOATING_TYPES(
      output.scalar_type(), "grakone_sparse_p_matvec", [&] {
        sparse_p_matvec_kernel<scalar_t><<<blocks, kThreads, 0, stream>>>(
            output.data_ptr<scalar_t>(), p.data_ptr<scalar_t>(),
            d.data_ptr<scalar_t>(), c.data_ptr<scalar_t>(),
            input.data_ptr<scalar_t>(), row_offsets.data_ptr<int64_t>(),
            columns.data_ptr<int64_t>(), source.data_ptr<int64_t>(),
            output.size(0), output.size(1), input.stride(0), input.stride(1));
      });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void sparse_a_matvec(
    torch::Tensor output,
    const torch::Tensor& a,
    const torch::Tensor& d,
    const torch::Tensor& e,
    const torch::Tensor& input,
    const torch::Tensor& row_offsets,
    const torch::Tensor& source_order,
    const torch::Tensor& pattern_rows,
    const torch::Tensor& pattern_columns,
    bool transpose) {
  TORCH_CHECK(output.is_contiguous() && a.is_contiguous() &&
                  d.is_contiguous() && e.is_contiguous(),
              "sparse A matvec inputs must be contiguous");
  c10::cuda::CUDAGuard guard(output.device());
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  const int64_t batch_size = d.size(0);
  const int64_t n = d.size(1);
  const int64_t m = e.size(1);
  const int64_t output_rows = batch_size * (transpose ? n : m);
  const int64_t blocks = std::min<int64_t>(
      (output_rows + kThreads - 1) / kThreads, 65535);
  AT_DISPATCH_FLOATING_TYPES(
      output.scalar_type(), "grakone_sparse_a_matvec", [&] {
        if (transpose) {
          sparse_a_matvec_short_row_kernel<scalar_t, true>
              <<<blocks, kThreads, 0, stream>>>(
                  output.data_ptr<scalar_t>(), a.data_ptr<scalar_t>(),
                  d.data_ptr<scalar_t>(), e.data_ptr<scalar_t>(),
                  input.data_ptr<scalar_t>(),
                  row_offsets.data_ptr<int64_t>(),
                  source_order.data_ptr<int64_t>(),
                  pattern_rows.data_ptr<int64_t>(),
                  pattern_columns.data_ptr<int64_t>(), batch_size, m, n,
                  pattern_rows.numel(), input.stride(0), input.stride(1),
                  a.dim() == 2);
        } else {
          sparse_a_matvec_short_row_kernel<scalar_t, false>
              <<<blocks, kThreads, 0, stream>>>(
                  output.data_ptr<scalar_t>(), a.data_ptr<scalar_t>(),
                  d.data_ptr<scalar_t>(), e.data_ptr<scalar_t>(),
                  input.data_ptr<scalar_t>(),
                  row_offsets.data_ptr<int64_t>(),
                  source_order.data_ptr<int64_t>(),
                  pattern_rows.data_ptr<int64_t>(),
                  pattern_columns.data_ptr<int64_t>(), batch_size, m, n,
                  pattern_rows.numel(), input.stride(0), input.stride(1),
                  a.dim() == 2);
        }
      });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void assemble_diagonal_scaling(
    torch::Tensor values,
    torch::Tensor hs_nn,
    const torch::Tensor& s,
    const torch::Tensor& z,
    const torch::Tensor& diagonal_positions,
    const torch::Tensor& diagonal_rows,
    int64_t zero_dim,
    int64_t nonnegative_dim,
    double zero_diagonal,
    double epsilon) {
  TORCH_CHECK(values.is_contiguous() && hs_nn.is_contiguous() &&
                  s.is_contiguous() && z.is_contiguous(),
              "diagonal scaling inputs must be contiguous");
  TORCH_CHECK(diagonal_positions.numel() == diagonal_rows.numel(),
              "diagonal scaling maps differ in length");
  c10::cuda::CUDAGuard guard(values.device());
  const int64_t total = values.size(0) * diagonal_positions.numel();
  if (total == 0) return;
  const int blocks = static_cast<int>(std::min<int64_t>(
      (total + kThreads - 1) / kThreads, 65535));
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  AT_DISPATCH_FLOATING_TYPES(
      values.scalar_type(), "grakone_assemble_diagonal_scaling", [&] {
        assemble_diagonal_scaling_kernel<scalar_t>
            <<<blocks, kThreads, 0, stream>>>(
                values.data_ptr<scalar_t>(), hs_nn.data_ptr<scalar_t>(),
                s.data_ptr<scalar_t>(), z.data_ptr<scalar_t>(),
                diagonal_positions.data_ptr<int64_t>(),
                diagonal_rows.data_ptr<int64_t>(), values.size(0), s.size(1),
                values.size(1), diagonal_positions.numel(), zero_dim,
                nonnegative_dim, static_cast<scalar_t>(zero_diagonal),
                static_cast<scalar_t>(epsilon));
      });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void assemble_soc_scaling_implicit(
    torch::Tensor values,
    const torch::Tensor& eta,
    const torch::Tensor& w,
    const torch::Tensor& csr_positions,
    const torch::Tensor& cone_slots,
    const torch::Tensor& local_rows,
    const torch::Tensor& local_columns,
    double epsilon) {
  TORCH_CHECK(values.is_contiguous() && eta.is_contiguous() &&
                  w.is_contiguous(),
              "implicit SOC scaling inputs must be contiguous");
  const int64_t entry_count = csr_positions.numel();
  TORCH_CHECK(cone_slots.numel() == entry_count &&
                  local_rows.numel() == entry_count &&
                  local_columns.numel() == entry_count,
              "implicit SOC scaling maps differ in length");
  TORCH_CHECK(eta.dim() == 2 && w.dim() == 3 &&
                  eta.size(0) == values.size(0) &&
                  w.size(0) == values.size(0) &&
                  eta.size(1) == w.size(1),
              "implicit SOC scaling shapes differ");
  c10::cuda::CUDAGuard guard(values.device());
  const int64_t total = values.size(0) * entry_count;
  if (total == 0) return;
  const int launch_blocks = static_cast<int>(std::min<int64_t>(
      (total + kThreads - 1) / kThreads, 65535));
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  AT_DISPATCH_FLOATING_TYPES(
      values.scalar_type(), "grakone_assemble_soc_scaling_implicit",
      [&] {
        assemble_soc_scaling_implicit_kernel<scalar_t>
            <<<launch_blocks, kThreads, 0, stream>>>(
                values.data_ptr<scalar_t>(), eta.data_ptr<scalar_t>(),
                w.data_ptr<scalar_t>(), csr_positions.data_ptr<int64_t>(),
                cone_slots.data_ptr<int64_t>(),
                local_rows.data_ptr<int64_t>(),
                local_columns.data_ptr<int64_t>(), values.size(0),
                values.size(1), w.size(1), w.size(2), entry_count,
                static_cast<scalar_t>(epsilon));
      });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
