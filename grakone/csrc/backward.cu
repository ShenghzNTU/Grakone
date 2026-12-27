// Backward pass: the adjoint system and the vector-Jacobian products.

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
__global__ void hsd_adjoint_initial_rhs_kernel(
    const scalar_t* __restrict__ dl_dx,
    const scalar_t* __restrict__ equilibration_d,
    const scalar_t* __restrict__ prepared_x,
    const scalar_t* __restrict__ prepared_tau,
    scalar_t* __restrict__ gx,
    scalar_t* __restrict__ gz,
    scalar_t* __restrict__ gs,
    scalar_t* __restrict__ gt,
    scalar_t* __restrict__ gk,
    int64_t batch_size,
    int64_t n,
    int64_t m) {
  const int64_t batch = blockIdx.x;
  if (batch >= batch_size) return;
  scalar_t local = scalar_t(0);
  const scalar_t tau_value = prepared_tau[batch];
  for (int64_t column = threadIdx.x; column < n;
       column += blockDim.x) {
    const int64_t index = batch * n + column;
    const scalar_t equilibrated = dl_dx[index] * equilibration_d[index];
    gx[index] = equilibrated / tau_value;
    local += equilibrated * prepared_x[index];
  }
  for (int64_t row = threadIdx.x; row < m; row += blockDim.x) {
    const int64_t index = batch * m + row;
    gz[index] = scalar_t(0);
    gs[index] = scalar_t(0);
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
    gt[batch] = -reduction[0] / (tau_value * tau_value);
    gk[batch] = scalar_t(0);
  }
}

template <typename scalar_t>
__global__ void hsd_apply_diagonal_h_kernel(
    scalar_t* __restrict__ output,
    const scalar_t* __restrict__ input,
    const scalar_t* __restrict__ hs_nn,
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
    if (coordinate >= zero_dim &&
        coordinate < zero_dim + nonnegative_dim) {
      value = hs_nn[batch * nonnegative_dim + coordinate - zero_dim]
          * input[index];
    }
    output[index] = value;
  }
}

template <typename scalar_t>
__global__ void hsd_adjoint_pack_rhs_kernel(
    scalar_t* __restrict__ rhs,
    const scalar_t* __restrict__ gx,
    const scalar_t* __restrict__ gz,
    const scalar_t* __restrict__ hgs,
    const scalar_t* __restrict__ adjoint_p,
    const scalar_t* __restrict__ b,
    int64_t batch_size,
    int64_t n,
    int64_t m,
    int64_t nrhs,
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
    scalar_t* first = rhs + (batch * nrhs) * dimension;
    scalar_t* second = nrhs == 2 ? first + dimension : nullptr;
    if (coordinate < n) {
      first[coordinate] = gx[batch * n + coordinate];
      if (second != nullptr) {
        second[coordinate] = -adjoint_p[batch * n + coordinate];
      }
    }
    if (coordinate < m) {
      const int64_t item = batch * m + coordinate;
      first[n + coordinate] = gz[item] - hgs[item];
      if (second != nullptr) {
        second[n + coordinate] =
            -b[batch * b_stride0 + coordinate * b_stride1];
      }
    }
  }
}

template <typename scalar_t>
__global__ void hsd_adjoint_recover_kernel(
    const scalar_t* __restrict__ first_solution,
    const scalar_t* __restrict__ border_solution,
    const scalar_t* __restrict__ adjoint_a,
    const scalar_t* __restrict__ adjoint_d,
    const scalar_t* __restrict__ h_tau,
    const scalar_t* __restrict__ adjoint_t,
    const scalar_t* __restrict__ tau,
    const scalar_t* __restrict__ kap,
    const scalar_t* __restrict__ beta,
    const scalar_t* __restrict__ gs,
    const scalar_t* __restrict__ gt,
    const scalar_t* __restrict__ gk,
    scalar_t* __restrict__ l1,
    scalar_t* __restrict__ l2,
    scalar_t* __restrict__ l3,
    scalar_t* __restrict__ l4,
    scalar_t* __restrict__ l5,
    int64_t batch_size,
    int64_t n,
    int64_t m,
    int64_t first_stride0,
    scalar_t tiny) {
  const int64_t batch = blockIdx.x;
  if (batch >= batch_size) return;
  const int64_t dimension = n + m;
  const scalar_t* first = first_solution + batch * first_stride0;
  const scalar_t* second = border_solution + batch * dimension;
  scalar_t scalar0 = scalar_t(0);
  scalar_t denominator = scalar_t(0);
  for (int64_t column = threadIdx.x; column < n;
       column += blockDim.x) {
    const scalar_t av = adjoint_a[batch * n + column];
    scalar0 += av * first[column];
    denominator += av * second[column];
  }
  for (int64_t row = threadIdx.x; row < m; row += blockDim.x) {
    const int64_t item = batch * m + row;
    const scalar_t border = adjoint_d[item] + h_tau[item];
    scalar0 += border * first[n + row] - h_tau[item] * gs[item];
    denominator += border * second[n + row];
  }
  __shared__ scalar_t reduction[2][kThreads];
  reduction[0][threadIdx.x] = scalar0;
  reduction[1][threadIdx.x] = denominator;
  __syncthreads();
  for (int offset = blockDim.x / 2; offset > 0; offset >>= 1) {
    if (threadIdx.x < offset) {
      reduction[0][threadIdx.x] += reduction[0][threadIdx.x + offset];
      reduction[1][threadIdx.x] += reduction[1][threadIdx.x + offset];
    }
    __syncthreads();
  }
  __shared__ scalar_t homogeneous;
  if (threadIdx.x == 0) {
    const scalar_t border = (kap[batch] - beta[batch]) / tau[batch];
    scalar_t denominator_value = reduction[1][0] + adjoint_t[batch] - border;
    if (fabs(denominator_value) < tiny) {
      denominator_value = denominator_value >= scalar_t(0) ? tiny : -tiny;
    }
    const scalar_t scalar0_value = reduction[0][0] + border * gk[batch];
    homogeneous = (gt[batch] - scalar0_value) / denominator_value;
    l3[batch] = homogeneous;
    l5[batch] = (gk[batch] - homogeneous) / tau[batch];
  }
  __syncthreads();
  for (int64_t column = threadIdx.x; column < n;
       column += blockDim.x) {
    l1[batch * n + column] =
        first[column] + homogeneous * second[column];
  }
  for (int64_t row = threadIdx.x; row < m; row += blockDim.x) {
    const int64_t item = batch * m + row;
    const scalar_t value = first[n + row] + homogeneous * second[n + row];
    l2[item] = value;
    l4[item] = gs[item] - value;
  }
}

template <typename scalar_t>
__global__ void hsd_adjoint_residual_kernel(
    const scalar_t* __restrict__ rhs_x,
    const scalar_t* __restrict__ rhs_z,
    const scalar_t* __restrict__ rhs_s,
    const scalar_t* __restrict__ rhs_t,
    const scalar_t* __restrict__ rhs_k,
    const scalar_t* __restrict__ l1,
    const scalar_t* __restrict__ l2,
    const scalar_t* __restrict__ l3,
    const scalar_t* __restrict__ l4,
    const scalar_t* __restrict__ l5,
    const scalar_t* __restrict__ px_l1,
    const scalar_t* __restrict__ at_l2,
    const scalar_t* __restrict__ ax_l1,
    const scalar_t* __restrict__ h_l4,
    const scalar_t* __restrict__ adjoint_p,
    const scalar_t* __restrict__ adjoint_a,
    const scalar_t* __restrict__ adjoint_d,
    const scalar_t* __restrict__ adjoint_t,
    const scalar_t* __restrict__ h_tau,
    const scalar_t* __restrict__ b,
    const scalar_t* __restrict__ tau,
    const scalar_t* __restrict__ kap,
    const scalar_t* __restrict__ beta,
    scalar_t* __restrict__ residual_x,
    scalar_t* __restrict__ residual_z,
    scalar_t* __restrict__ residual_s,
    scalar_t* __restrict__ residual_t,
    scalar_t* __restrict__ residual_k,
    scalar_t* __restrict__ relative,
    int64_t batch_size,
    int64_t n,
    int64_t m,
    int64_t b_stride0,
    int64_t b_stride1) {
  const int64_t batch = blockIdx.x;
  if (batch >= batch_size) return;
  scalar_t residual_norm = scalar_t(0);
  scalar_t rhs_norm = scalar_t(0);
  scalar_t jt_value = scalar_t(0);
  const scalar_t homogeneous = l3[batch];
  for (int64_t column = threadIdx.x; column < n;
       column += blockDim.x) {
    const int64_t item = batch * n + column;
    const scalar_t value = rhs_x[item] -
        (px_l1[item] + at_l2[item] + adjoint_p[item] * homogeneous);
    residual_x[item] = value;
    residual_norm += value * value;
    rhs_norm += rhs_x[item] * rhs_x[item];
    jt_value += adjoint_a[item] * l1[item];
  }
  for (int64_t row = threadIdx.x; row < m; row += blockDim.x) {
    const int64_t item = batch * m + row;
    const scalar_t bv = b[batch * b_stride0 + row * b_stride1];
    scalar_t value = rhs_z[item] -
        (ax_l1[item] + bv * homogeneous + h_l4[item]);
    residual_z[item] = value;
    residual_norm += value * value;
    rhs_norm += rhs_z[item] * rhs_z[item];
    value = rhs_s[item] - (l2[item] + l4[item]);
    residual_s[item] = value;
    residual_norm += value * value;
    rhs_norm += rhs_s[item] * rhs_s[item];
    jt_value += adjoint_d[item] * l2[item] - h_tau[item] * l4[item];
  }
  __shared__ scalar_t reduction[3][kThreads];
  reduction[0][threadIdx.x] = residual_norm;
  reduction[1][threadIdx.x] = rhs_norm;
  reduction[2][threadIdx.x] = jt_value;
  __syncthreads();
  for (int offset = blockDim.x / 2; offset > 0; offset >>= 1) {
    if (threadIdx.x < offset) {
#pragma unroll
      for (int item = 0; item < 3; ++item) {
        reduction[item][threadIdx.x] +=
            reduction[item][threadIdx.x + offset];
      }
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    const scalar_t jt = reduction[2][0] + adjoint_t[batch] * homogeneous
        + (kap[batch] - beta[batch]) * l5[batch];
    const scalar_t rt = rhs_t[batch] - jt;
    const scalar_t rk = rhs_k[batch] -
        (homogeneous + tau[batch] * l5[batch]);
    residual_t[batch] = rt;
    residual_k[batch] = rk;
    scalar_t numerator = reduction[0][0] + rt * rt + rk * rk;
    scalar_t denominator = reduction[1][0]
        + rhs_t[batch] * rhs_t[batch] + rhs_k[batch] * rhs_k[batch];
    denominator = denominator > scalar_t(1e-30)
        ? denominator : scalar_t(1e-30);
    relative[batch] = sqrt(numerator / denominator);
  }
}

template <typename scalar_t>
__global__ void hsd_adjoint_active_kernel(
    const scalar_t* __restrict__ relative,
    bool* __restrict__ active,
    int* __restrict__ any_active,
    int64_t batch_size,
    scalar_t tolerance) {
  const int64_t batch =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (batch >= batch_size) return;
  const bool value = isfinite(static_cast<double>(relative[batch]))
      && relative[batch] > tolerance;
  active[batch] = value;
  if (value) atomicExch(any_active, 1);
}

template <typename scalar_t>
__global__ void hsd_adjoint_add_kernel(
    scalar_t* __restrict__ out_x,
    scalar_t* __restrict__ out_z,
    scalar_t* __restrict__ out_s,
    scalar_t* __restrict__ out_t,
    scalar_t* __restrict__ out_k,
    const scalar_t* __restrict__ left_x,
    const scalar_t* __restrict__ left_z,
    const scalar_t* __restrict__ left_s,
    const scalar_t* __restrict__ left_t,
    const scalar_t* __restrict__ left_k,
    const scalar_t* __restrict__ right_x,
    const scalar_t* __restrict__ right_z,
    const scalar_t* __restrict__ right_s,
    const scalar_t* __restrict__ right_t,
    const scalar_t* __restrict__ right_k,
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
    if (coordinate < n) {
      const int64_t item = batch * n + coordinate;
      out_x[item] = left_x[item] + right_x[item];
    }
    if (coordinate < m) {
      const int64_t item = batch * m + coordinate;
      out_z[item] = left_z[item] + right_z[item];
      out_s[item] = left_s[item] + right_s[item];
    }
    if (coordinate == 0) {
      out_t[batch] = left_t[batch] + right_t[batch];
      out_k[batch] = left_k[batch] + right_k[batch];
    }
  }
}

template <typename scalar_t>
__global__ void hsd_adjoint_accept_kernel(
    scalar_t* __restrict__ l1,
    scalar_t* __restrict__ l2,
    scalar_t* __restrict__ l3,
    scalar_t* __restrict__ l4,
    scalar_t* __restrict__ l5,
    scalar_t* __restrict__ residual_x,
    scalar_t* __restrict__ residual_z,
    scalar_t* __restrict__ residual_s,
    scalar_t* __restrict__ residual_t,
    scalar_t* __restrict__ residual_k,
    const scalar_t* __restrict__ candidate_l1,
    const scalar_t* __restrict__ candidate_l2,
    const scalar_t* __restrict__ candidate_l3,
    const scalar_t* __restrict__ candidate_l4,
    const scalar_t* __restrict__ candidate_l5,
    const scalar_t* __restrict__ candidate_residual_x,
    const scalar_t* __restrict__ candidate_residual_z,
    const scalar_t* __restrict__ candidate_residual_s,
    const scalar_t* __restrict__ candidate_residual_t,
    const scalar_t* __restrict__ candidate_residual_k,
    const bool* __restrict__ active,
    scalar_t* __restrict__ current_relative,
    const scalar_t* __restrict__ candidate_relative,
    int* __restrict__ any_improved,
    int64_t batch_size,
    int64_t n,
    int64_t m) {
  const int64_t batch = blockIdx.x;
  if (batch >= batch_size) return;
  const int64_t width = n > m ? n : m;
  __shared__ bool accept;
  if (threadIdx.x == 0) {
    accept = active[batch]
        && isfinite(static_cast<double>(candidate_relative[batch]))
        && candidate_relative[batch] < current_relative[batch];
  }
  __syncthreads();
  const bool improved = accept;
  if (!improved) return;
  for (int64_t coordinate = threadIdx.x; coordinate < width;
       coordinate += blockDim.x) {
    if (coordinate < n) {
      const int64_t item = batch * n + coordinate;
      l1[item] = candidate_l1[item];
      residual_x[item] = candidate_residual_x[item];
    }
    if (coordinate < m) {
      const int64_t item = batch * m + coordinate;
      l2[item] = candidate_l2[item];
      l4[item] = candidate_l4[item];
      residual_z[item] = candidate_residual_z[item];
      residual_s[item] = candidate_residual_s[item];
    }
  }
  if (threadIdx.x == 0) {
    l3[batch] = candidate_l3[batch];
    l5[batch] = candidate_l5[batch];
    residual_t[batch] = candidate_residual_t[batch];
    residual_k[batch] = candidate_residual_k[batch];
    current_relative[batch] = candidate_relative[batch];
    atomicExch(any_improved, 1);
  }
}

template <typename scalar_t>
__global__ void hsd_adjoint_vjp_vector_kernel(
    const scalar_t* __restrict__ l1,
    const scalar_t* __restrict__ l2,
    const scalar_t* __restrict__ l3,
    const scalar_t* __restrict__ x,
    const scalar_t* __restrict__ z,
    const scalar_t* __restrict__ tau,
    const scalar_t* __restrict__ d,
    const scalar_t* __restrict__ e,
    const scalar_t* __restrict__ cost_scale,
    scalar_t* __restrict__ dq,
    scalar_t* __restrict__ db,
    scalar_t* __restrict__ a_left1,
    scalar_t* __restrict__ a_right1,
    scalar_t* __restrict__ a_left2,
    scalar_t* __restrict__ a_right2,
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
    if (coordinate < n) {
      const int64_t item = batch * n + coordinate;
      dq[item] = -(tau[batch] * l1[item] + l3[batch] * x[item])
          * cost_scale[batch] * d[item];
      a_right1[item] = d[item] * l1[item];
      a_right2[item] = d[item] * x[item];
    }
    if (coordinate < m) {
      const int64_t item = batch * m + coordinate;
      db[item] = (tau[batch] * l2[item] - l3[batch] * z[item]) * e[item];
      a_left1[item] = e[item] * z[item];
      a_left2[item] = e[item] * l2[item];
    }
  }
}

template <typename scalar_t>
__global__ void hsd_adjoint_vjp_matrix_kernel(
    const scalar_t* __restrict__ l1,
    const scalar_t* __restrict__ l3,
    const scalar_t* __restrict__ x,
    const scalar_t* __restrict__ tau,
    const scalar_t* __restrict__ d,
    const scalar_t* __restrict__ cost_scale,
    scalar_t* __restrict__ dP,
    int64_t total,
    int64_t n) {
  for (int64_t index =
           static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       index < total;
       index += static_cast<int64_t>(blockDim.x) * gridDim.x) {
    const int64_t local = index % (n * n);
    const int64_t batch = index / (n * n);
    const int64_t row = local / n;
    const int64_t column = local - row * n;
    const int64_t row_item = batch * n + row;
    const int64_t column_item = batch * n + column;
    const scalar_t symmetric = scalar_t(0.5) *
        (l1[row_item] * x[column_item] + x[row_item] * l1[column_item]);
    const scalar_t curvature =
        l3[batch] * x[row_item] * x[column_item] / tau[batch];
    dP[index] = cost_scale[batch] * d[row_item] * d[column_item]
        * (-symmetric - curvature);
  }
}

}  // namespace

void hsd_adjoint_initial_rhs(
    const torch::Tensor& dl_dx, const torch::Tensor& equilibration_d,
    const torch::Tensor& prepared_x, const torch::Tensor& prepared_tau,
    torch::Tensor gx, torch::Tensor gz, torch::Tensor gs,
    torch::Tensor gt, torch::Tensor gk) {
  c10::cuda::CUDAGuard guard(dl_dx.device());
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  AT_DISPATCH_FLOATING_TYPES(
      dl_dx.scalar_type(), "grakone_hsd_adjoint_initial_rhs", [&] {
        hsd_adjoint_initial_rhs_kernel<scalar_t>
            <<<dl_dx.size(0), kThreads, 0, stream>>>(
                dl_dx.data_ptr<scalar_t>(),
                equilibration_d.data_ptr<scalar_t>(),
                prepared_x.data_ptr<scalar_t>(),
                prepared_tau.data_ptr<scalar_t>(), gx.data_ptr<scalar_t>(),
                gz.data_ptr<scalar_t>(), gs.data_ptr<scalar_t>(),
                gt.data_ptr<scalar_t>(), gk.data_ptr<scalar_t>(),
                dl_dx.size(0), dl_dx.size(1), gz.size(1));
      });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void hsd_apply_diagonal_h(
    torch::Tensor output, const torch::Tensor& input,
    const torch::Tensor& hs_nn, int64_t zero_dim,
    int64_t nonnegative_dim) {
  c10::cuda::CUDAGuard guard(input.device());
  const int64_t total = input.numel();
  const int blocks = static_cast<int>(std::min<int64_t>(
      (total + kThreads - 1) / kThreads, 65535));
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  AT_DISPATCH_FLOATING_TYPES(
      input.scalar_type(), "grakone_hsd_apply_diagonal_h", [&] {
        hsd_apply_diagonal_h_kernel<scalar_t>
            <<<blocks, kThreads, 0, stream>>>(
                output.data_ptr<scalar_t>(), input.data_ptr<scalar_t>(),
                hs_nn.data_ptr<scalar_t>(), total, input.size(1), zero_dim,
                nonnegative_dim);
      });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void hsd_adjoint_pack_rhs(
    torch::Tensor rhs, const torch::Tensor& gx,
    const torch::Tensor& gz, const torch::Tensor& hgs,
    const torch::Tensor& adjoint_p, const torch::Tensor& b) {
  c10::cuda::CUDAGuard guard(rhs.device());
  TORCH_CHECK(rhs.dim() == 3 &&
                  (rhs.size(1) == 1 || rhs.size(1) == 2),
              "HSD adjoint RHS must contain one or two columns");
  const int64_t total = gx.size(0) * std::max(gx.size(1), gz.size(1));
  const int blocks = static_cast<int>(std::min<int64_t>(
      (total + kThreads - 1) / kThreads, 65535));
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  AT_DISPATCH_FLOATING_TYPES(
      rhs.scalar_type(), "grakone_hsd_adjoint_pack_rhs", [&] {
        hsd_adjoint_pack_rhs_kernel<scalar_t>
            <<<blocks, kThreads, 0, stream>>>(
                rhs.data_ptr<scalar_t>(), gx.data_ptr<scalar_t>(),
                gz.data_ptr<scalar_t>(), hgs.data_ptr<scalar_t>(),
                adjoint_p.data_ptr<scalar_t>(), b.data_ptr<scalar_t>(),
                gx.size(0), gx.size(1), gz.size(1), rhs.size(1), b.stride(0),
                b.stride(1));
      });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void hsd_adjoint_recover(
    const torch::Tensor& first_solution,
    const torch::Tensor& border_solution,
    const torch::Tensor& adjoint_a,
    const torch::Tensor& adjoint_d, const torch::Tensor& h_tau,
    const torch::Tensor& adjoint_t, const torch::Tensor& tau,
    const torch::Tensor& kap, const torch::Tensor& beta,
    const torch::Tensor& gs, const torch::Tensor& gt,
    const torch::Tensor& gk, torch::Tensor l1, torch::Tensor l2,
    torch::Tensor l3, torch::Tensor l4, torch::Tensor l5,
    double tiny) {
  TORCH_CHECK(first_solution.dim() == 3 && first_solution.size(1) >= 1 &&
                  border_solution.dim() == 2 &&
                  first_solution.size(0) == border_solution.size(0) &&
                  first_solution.size(2) == border_solution.size(1),
              "HSD adjoint solution buffers are incompatible");
  c10::cuda::CUDAGuard guard(first_solution.device());
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  AT_DISPATCH_FLOATING_TYPES(
      first_solution.scalar_type(), "grakone_hsd_adjoint_recover", [&] {
        hsd_adjoint_recover_kernel<scalar_t>
            <<<first_solution.size(0), kThreads, 0, stream>>>(
                first_solution.data_ptr<scalar_t>(),
                border_solution.data_ptr<scalar_t>(),
                adjoint_a.data_ptr<scalar_t>(),
                adjoint_d.data_ptr<scalar_t>(),
                h_tau.data_ptr<scalar_t>(), adjoint_t.data_ptr<scalar_t>(),
                tau.data_ptr<scalar_t>(), kap.data_ptr<scalar_t>(),
                beta.data_ptr<scalar_t>(), gs.data_ptr<scalar_t>(),
                gt.data_ptr<scalar_t>(), gk.data_ptr<scalar_t>(),
                l1.data_ptr<scalar_t>(), l2.data_ptr<scalar_t>(),
                l3.data_ptr<scalar_t>(), l4.data_ptr<scalar_t>(),
                l5.data_ptr<scalar_t>(), first_solution.size(0), l1.size(1),
                l2.size(1), first_solution.stride(0),
                static_cast<scalar_t>(tiny));
      });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void hsd_adjoint_residual(
    const torch::Tensor& rhs_x, const torch::Tensor& rhs_z,
    const torch::Tensor& rhs_s, const torch::Tensor& rhs_t,
    const torch::Tensor& rhs_k, const torch::Tensor& l1,
    const torch::Tensor& l2, const torch::Tensor& l3,
    const torch::Tensor& l4, const torch::Tensor& l5,
    const torch::Tensor& px_l1, const torch::Tensor& at_l2,
    const torch::Tensor& ax_l1, const torch::Tensor& h_l4,
    const torch::Tensor& adjoint_p, const torch::Tensor& adjoint_a,
    const torch::Tensor& adjoint_d, const torch::Tensor& adjoint_t,
    const torch::Tensor& h_tau, const torch::Tensor& b,
    const torch::Tensor& tau, const torch::Tensor& kap,
    const torch::Tensor& beta, torch::Tensor residual_x,
    torch::Tensor residual_z, torch::Tensor residual_s,
    torch::Tensor residual_t, torch::Tensor residual_k,
    torch::Tensor relative) {
  c10::cuda::CUDAGuard guard(rhs_x.device());
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  AT_DISPATCH_FLOATING_TYPES(
      rhs_x.scalar_type(), "grakone_hsd_adjoint_residual", [&] {
        hsd_adjoint_residual_kernel<scalar_t>
            <<<rhs_x.size(0), kThreads, 0, stream>>>(
                rhs_x.data_ptr<scalar_t>(), rhs_z.data_ptr<scalar_t>(),
                rhs_s.data_ptr<scalar_t>(), rhs_t.data_ptr<scalar_t>(),
                rhs_k.data_ptr<scalar_t>(), l1.data_ptr<scalar_t>(),
                l2.data_ptr<scalar_t>(), l3.data_ptr<scalar_t>(),
                l4.data_ptr<scalar_t>(), l5.data_ptr<scalar_t>(),
                px_l1.data_ptr<scalar_t>(), at_l2.data_ptr<scalar_t>(),
                ax_l1.data_ptr<scalar_t>(), h_l4.data_ptr<scalar_t>(),
                adjoint_p.data_ptr<scalar_t>(),
                adjoint_a.data_ptr<scalar_t>(),
                adjoint_d.data_ptr<scalar_t>(),
                adjoint_t.data_ptr<scalar_t>(), h_tau.data_ptr<scalar_t>(),
                b.data_ptr<scalar_t>(), tau.data_ptr<scalar_t>(),
                kap.data_ptr<scalar_t>(), beta.data_ptr<scalar_t>(),
                residual_x.data_ptr<scalar_t>(),
                residual_z.data_ptr<scalar_t>(),
                residual_s.data_ptr<scalar_t>(),
                residual_t.data_ptr<scalar_t>(),
                residual_k.data_ptr<scalar_t>(), relative.data_ptr<scalar_t>(),
                rhs_x.size(0), rhs_x.size(1), rhs_z.size(1), b.stride(0),
                b.stride(1));
      });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

bool hsd_adjoint_active(
    const torch::Tensor& relative, torch::Tensor active,
    torch::Tensor control, double tolerance) {
  c10::cuda::CUDAGuard guard(relative.device());
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  C10_CUDA_CHECK(cudaMemsetAsync(control.data_ptr<int>(), 0, sizeof(int),
                                 stream));
  const int blocks = static_cast<int>(
      (relative.numel() + kThreads - 1) / kThreads);
  AT_DISPATCH_FLOATING_TYPES(
      relative.scalar_type(), "grakone_hsd_adjoint_active", [&] {
        hsd_adjoint_active_kernel<scalar_t><<<blocks, kThreads, 0, stream>>>(
            relative.data_ptr<scalar_t>(), active.data_ptr<bool>(),
            control.data_ptr<int>(), relative.numel(),
            static_cast<scalar_t>(tolerance));
      });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  int host_control = 0;
  C10_CUDA_CHECK(cudaMemcpyAsync(&host_control, control.data_ptr<int>(),
      sizeof(int), cudaMemcpyDeviceToHost, stream));
  C10_CUDA_CHECK(cudaStreamSynchronize(stream));
  return host_control != 0;
}

void hsd_adjoint_add(
    torch::Tensor out_x, torch::Tensor out_z, torch::Tensor out_s,
    torch::Tensor out_t, torch::Tensor out_k,
    const torch::Tensor& left_x, const torch::Tensor& left_z,
    const torch::Tensor& left_s, const torch::Tensor& left_t,
    const torch::Tensor& left_k, const torch::Tensor& right_x,
    const torch::Tensor& right_z, const torch::Tensor& right_s,
    const torch::Tensor& right_t, const torch::Tensor& right_k) {
  c10::cuda::CUDAGuard guard(out_x.device());
  const int64_t total = out_x.size(0) * std::max(out_x.size(1), out_z.size(1));
  const int blocks = static_cast<int>(std::min<int64_t>(
      (total + kThreads - 1) / kThreads, 65535));
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  AT_DISPATCH_FLOATING_TYPES(
      out_x.scalar_type(), "grakone_hsd_adjoint_add", [&] {
        hsd_adjoint_add_kernel<scalar_t><<<blocks, kThreads, 0, stream>>>(
            out_x.data_ptr<scalar_t>(), out_z.data_ptr<scalar_t>(),
            out_s.data_ptr<scalar_t>(), out_t.data_ptr<scalar_t>(),
            out_k.data_ptr<scalar_t>(), left_x.data_ptr<scalar_t>(),
            left_z.data_ptr<scalar_t>(), left_s.data_ptr<scalar_t>(),
            left_t.data_ptr<scalar_t>(), left_k.data_ptr<scalar_t>(),
            right_x.data_ptr<scalar_t>(), right_z.data_ptr<scalar_t>(),
            right_s.data_ptr<scalar_t>(), right_t.data_ptr<scalar_t>(),
            right_k.data_ptr<scalar_t>(), out_x.size(0), out_x.size(1),
            out_z.size(1));
      });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

bool hsd_adjoint_accept(
    torch::Tensor l1, torch::Tensor l2, torch::Tensor l3,
    torch::Tensor l4, torch::Tensor l5,
    torch::Tensor residual_x, torch::Tensor residual_z,
    torch::Tensor residual_s, torch::Tensor residual_t,
    torch::Tensor residual_k,
    const torch::Tensor& candidate_l1,
    const torch::Tensor& candidate_l2,
    const torch::Tensor& candidate_l3,
    const torch::Tensor& candidate_l4,
    const torch::Tensor& candidate_l5,
    const torch::Tensor& candidate_residual_x,
    const torch::Tensor& candidate_residual_z,
    const torch::Tensor& candidate_residual_s,
    const torch::Tensor& candidate_residual_t,
    const torch::Tensor& candidate_residual_k,
    const torch::Tensor& active,
    torch::Tensor current_relative,
    const torch::Tensor& candidate_relative,
    torch::Tensor control) {
  c10::cuda::CUDAGuard guard(l1.device());
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  C10_CUDA_CHECK(cudaMemsetAsync(control.data_ptr<int>(), 0, sizeof(int),
                                 stream));
  const int blocks = static_cast<int>(l1.size(0));
  AT_DISPATCH_FLOATING_TYPES(
      l1.scalar_type(), "grakone_hsd_adjoint_accept", [&] {
        hsd_adjoint_accept_kernel<scalar_t><<<blocks, kThreads, 0, stream>>>(
            l1.data_ptr<scalar_t>(), l2.data_ptr<scalar_t>(),
            l3.data_ptr<scalar_t>(), l4.data_ptr<scalar_t>(),
            l5.data_ptr<scalar_t>(), residual_x.data_ptr<scalar_t>(),
            residual_z.data_ptr<scalar_t>(),
            residual_s.data_ptr<scalar_t>(),
            residual_t.data_ptr<scalar_t>(),
            residual_k.data_ptr<scalar_t>(),
            candidate_l1.data_ptr<scalar_t>(),
            candidate_l2.data_ptr<scalar_t>(),
            candidate_l3.data_ptr<scalar_t>(),
            candidate_l4.data_ptr<scalar_t>(),
            candidate_l5.data_ptr<scalar_t>(),
            candidate_residual_x.data_ptr<scalar_t>(),
            candidate_residual_z.data_ptr<scalar_t>(),
            candidate_residual_s.data_ptr<scalar_t>(),
            candidate_residual_t.data_ptr<scalar_t>(),
            candidate_residual_k.data_ptr<scalar_t>(),
            active.data_ptr<bool>(),
            current_relative.data_ptr<scalar_t>(),
            candidate_relative.data_ptr<scalar_t>(), control.data_ptr<int>(),
            l1.size(0), l1.size(1), l2.size(1));
      });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  int host_control = 0;
  C10_CUDA_CHECK(cudaMemcpyAsync(&host_control, control.data_ptr<int>(),
      sizeof(int), cudaMemcpyDeviceToHost, stream));
  C10_CUDA_CHECK(cudaStreamSynchronize(stream));
  return host_control != 0;
}

void hsd_adjoint_vjp(
    const torch::Tensor& l1, const torch::Tensor& l2,
    const torch::Tensor& l3, const torch::Tensor& prepared_x,
    const torch::Tensor& prepared_z, const torch::Tensor& prepared_tau,
    const torch::Tensor& equilibration_d,
    const torch::Tensor& equilibration_e,
    const torch::Tensor& cost_scale, torch::Tensor dq,
    torch::Tensor db, torch::Tensor a_left1, torch::Tensor a_right1,
    torch::Tensor a_left2, torch::Tensor a_right2,
    torch::Tensor dP) {
  c10::cuda::CUDAGuard guard(l1.device());
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  const int64_t vector_total = l1.size(0) * std::max(l1.size(1), l2.size(1));
  const int vector_blocks = static_cast<int>(std::min<int64_t>(
      (vector_total + kThreads - 1) / kThreads, 65535));
  AT_DISPATCH_FLOATING_TYPES(
      l1.scalar_type(), "grakone_hsd_adjoint_vjp", [&] {
        hsd_adjoint_vjp_vector_kernel<scalar_t>
            <<<vector_blocks, kThreads, 0, stream>>>(
                l1.data_ptr<scalar_t>(), l2.data_ptr<scalar_t>(),
                l3.data_ptr<scalar_t>(), prepared_x.data_ptr<scalar_t>(),
                prepared_z.data_ptr<scalar_t>(),
                prepared_tau.data_ptr<scalar_t>(),
                equilibration_d.data_ptr<scalar_t>(),
                equilibration_e.data_ptr<scalar_t>(),
                cost_scale.data_ptr<scalar_t>(), dq.data_ptr<scalar_t>(),
                db.data_ptr<scalar_t>(), a_left1.data_ptr<scalar_t>(),
                a_right1.data_ptr<scalar_t>(), a_left2.data_ptr<scalar_t>(),
                a_right2.data_ptr<scalar_t>(), l1.size(0), l1.size(1),
                l2.size(1));
        if (dP.defined() && dP.numel() > 0) {
          const int64_t matrix_total = dP.numel();
          const int matrix_blocks = static_cast<int>(std::min<int64_t>(
              (matrix_total + kThreads - 1) / kThreads, 65535));
          hsd_adjoint_vjp_matrix_kernel<scalar_t>
              <<<matrix_blocks, kThreads, 0, stream>>>(
                  l1.data_ptr<scalar_t>(), l3.data_ptr<scalar_t>(),
                  prepared_x.data_ptr<scalar_t>(),
                  prepared_tau.data_ptr<scalar_t>(),
                  equilibration_d.data_ptr<scalar_t>(),
                  cost_scale.data_ptr<scalar_t>(), dP.data_ptr<scalar_t>(),
                  matrix_total, l1.size(1));
        }
      });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
