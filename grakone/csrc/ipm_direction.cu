// Interior-point search directions: right-hand sides, recovery, borders, step bound.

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
__global__ void hsd_pack_affine_rhs_kernel(
    scalar_t* __restrict__ ds_aff,
    scalar_t* __restrict__ rhs,
    const scalar_t* __restrict__ s,
    const scalar_t* __restrict__ rx,
    const scalar_t* __restrict__ rz,
    const scalar_t* __restrict__ q,
    const scalar_t* __restrict__ b,
    int64_t batch_size, int64_t n, int64_t m,
    int64_t q_stride0, int64_t q_stride1,
    int64_t b_stride0, int64_t b_stride1) {
  const int64_t width = n > m ? n : m;
  const int64_t linear = static_cast<int64_t>(blockIdx.x) * blockDim.x
      + threadIdx.x;
  if (linear >= batch_size * width) return;
  const int64_t batch = linear / width;
  const int64_t coordinate = linear - batch * width;
  const int64_t system_size = n + m;
  if (coordinate < n) {
    const int64_t row = batch * system_size + coordinate;
    rhs[row * 2] = rx[batch * n + coordinate];
    rhs[row * 2 + 1] = -q[batch * q_stride0
                              + coordinate * q_stride1];
  }
  if (coordinate < m) {
    const int64_t cone = batch * m + coordinate;
    const scalar_t slack = s[cone];
    ds_aff[cone] = slack;
    const int64_t row = batch * system_size + n + coordinate;
    rhs[row * 2] = rounded_add(slack, -rz[cone]);
    rhs[row * 2 + 1] = b[batch * b_stride0
                              + coordinate * b_stride1];
  }
}

template <typename scalar_t>
__global__ void hsd_recover_affine_ds_kernel(
    scalar_t* __restrict__ ds1,
    scalar_t* __restrict__ ds2,
    const scalar_t* __restrict__ s,
    const scalar_t* __restrict__ dz1,
    const scalar_t* __restrict__ dz2,
    const scalar_t* __restrict__ hs_nn,
    int64_t batch_size, int64_t m,
    int64_t zero_dim, int64_t nonnegative_dim,
    int64_t dz1_stride0, int64_t dz1_stride1,
    int64_t dz2_stride0, int64_t dz2_stride1) {
  const int64_t linear = static_cast<int64_t>(blockIdx.x) * blockDim.x
      + threadIdx.x;
  if (linear >= batch_size * m) return;
  const int64_t coordinate = linear % m;
  scalar_t first = -s[linear];
  scalar_t second = scalar_t(0);
  if (coordinate >= zero_dim
      && coordinate < zero_dim + nonnegative_dim) {
    const int64_t batch = linear / m;
    const int64_t local = batch * nonnegative_dim
        + coordinate - zero_dim;
    first = rounded_add(first, -rounded_multiply(
        hs_nn[local], dz1[batch * dz1_stride0
                           + coordinate * dz1_stride1]));
    second = -rounded_multiply(
        hs_nn[local], dz2[batch * dz2_stride0
                           + coordinate * dz2_stride1]);
  }
  ds1[linear] = first;
  ds2[linear] = second;
}

template <typename scalar_t>
__global__ void hsd_combine_directions_kernel(
    scalar_t* __restrict__ dx,
    scalar_t* __restrict__ dz,
    scalar_t* __restrict__ ds,
    const scalar_t* __restrict__ dx1,
    const scalar_t* __restrict__ dz1,
    const scalar_t* __restrict__ ds1,
    const scalar_t* __restrict__ dx2,
    const scalar_t* __restrict__ dz2,
    const scalar_t* __restrict__ ds2,
    const scalar_t* __restrict__ dtau,
    int64_t batch_size, int64_t n, int64_t m,
    int64_t dx1_stride0, int64_t dx1_stride1,
    int64_t dz1_stride0, int64_t dz1_stride1,
    int64_t ds1_stride0, int64_t ds1_stride1,
    int64_t dx2_stride0, int64_t dx2_stride1,
    int64_t dz2_stride0, int64_t dz2_stride1,
    int64_t ds2_stride0, int64_t ds2_stride1) {
  const int64_t width = n > m ? n : m;
  const int64_t linear = static_cast<int64_t>(blockIdx.x) * blockDim.x
      + threadIdx.x;
  if (linear >= batch_size * width) return;
  const int64_t batch = linear / width;
  const int64_t coordinate = linear - batch * width;
  const scalar_t value = dtau[batch];
  if (coordinate < n) {
    const int64_t index = batch * n + coordinate;
    dx[index] = rounded_add(
        dx1[batch * dx1_stride0 + coordinate * dx1_stride1],
        rounded_multiply(value,
            dx2[batch * dx2_stride0 + coordinate * dx2_stride1]));
  }
  if (coordinate < m) {
    const int64_t index = batch * m + coordinate;
    dz[index] = rounded_add(
        dz1[batch * dz1_stride0 + coordinate * dz1_stride1],
        rounded_multiply(value,
            dz2[batch * dz2_stride0 + coordinate * dz2_stride1]));
    ds[index] = rounded_add(
        ds1[batch * ds1_stride0 + coordinate * ds1_stride1],
        rounded_multiply(value,
            ds2[batch * ds2_stride0 + coordinate * ds2_stride1]));
  }
}

template <typename scalar_t>
__global__ void hsd_corrector_offsets_kernel(
    scalar_t* __restrict__ ds_comb,
    scalar_t* __restrict__ sigma_out,
    scalar_t* __restrict__ m_scale_out,
    scalar_t* __restrict__ kap_comb_out,
    const scalar_t* __restrict__ alpha_aff,
    const scalar_t* __restrict__ mu,
    const scalar_t* __restrict__ dtau_aff,
    const scalar_t* __restrict__ dkap_aff,
    const scalar_t* __restrict__ tau,
    const scalar_t* __restrict__ kap,
    const scalar_t* __restrict__ s,
    const scalar_t* __restrict__ z,
    const scalar_t* __restrict__ ds_aff,
    const scalar_t* __restrict__ dz_aff,
    int64_t batch_size, int64_t m,
    int64_t zero_dim, int64_t nonnegative_dim,
    bool first_iteration) {
  const int64_t linear = static_cast<int64_t>(blockIdx.x) * blockDim.x
      + threadIdx.x;
  if (linear >= batch_size * m) return;
  const int64_t batch = linear / m;
  const int64_t coordinate = linear - batch * m;
  const scalar_t one_minus = rounded_add(scalar_t(1), -alpha_aff[batch]);
  const scalar_t sigma = rounded_multiply(
      rounded_multiply(one_minus, one_minus), one_minus);
  const scalar_t multiplier = first_iteration ? alpha_aff[batch] : scalar_t(1);
  if (coordinate == 0) {
    sigma_out[batch] = sigma;
    m_scale_out[batch] = multiplier;
    scalar_t value = -rounded_multiply(sigma, mu[batch]);
    value = rounded_add(value, rounded_multiply(
        multiplier, rounded_multiply(dtau_aff[batch], dkap_aff[batch])));
    value = rounded_add(value, rounded_multiply(tau[batch], kap[batch]));
    kap_comb_out[batch] = value;
  }
  scalar_t value = scalar_t(0);
  if (coordinate >= zero_dim
      && coordinate < zero_dim + nonnegative_dim) {
    const scalar_t correction = rounded_multiply(
        multiplier, rounded_multiply(ds_aff[linear], dz_aff[linear]));
    value = rounded_add(s[linear],
        (rounded_add(correction, -rounded_multiply(sigma, mu[batch])))
        / z[linear]);
  }
  ds_comb[linear] = value;
}

template <typename scalar_t>
__global__ void hsd_pack_combined_rhs_kernel(
    scalar_t* __restrict__ rhs,
    const scalar_t* __restrict__ ds_comb,
    const scalar_t* __restrict__ rx,
    const scalar_t* __restrict__ rz,
    const scalar_t* __restrict__ sigma,
    int64_t batch_size, int64_t n, int64_t m) {
  const int64_t width = n > m ? n : m;
  const int64_t linear = static_cast<int64_t>(blockIdx.x) * blockDim.x
      + threadIdx.x;
  if (linear >= batch_size * width) return;
  const int64_t batch = linear / width;
  const int64_t coordinate = linear - batch * width;
  const scalar_t multiplier = rounded_add(scalar_t(1), -sigma[batch]);
  if (coordinate < n) {
    rhs[batch * (n + m) + coordinate] = rounded_multiply(
        multiplier, rx[batch * n + coordinate]);
  }
  if (coordinate < m) {
    const int64_t cone = batch * m + coordinate;
    rhs[batch * (n + m) + n + coordinate] = rounded_add(
        ds_comb[cone], -rounded_multiply(multiplier, rz[cone]));
  }
}

template <typename scalar_t>
__global__ void hsd_recover_combined_ds_kernel(
    scalar_t* __restrict__ ds1,
    const scalar_t* __restrict__ ds_comb,
    const scalar_t* __restrict__ dz1,
    const scalar_t* __restrict__ hs_nn,
    int64_t batch_size, int64_t m,
    int64_t zero_dim, int64_t nonnegative_dim,
    int64_t dz1_stride0, int64_t dz1_stride1) {
  const int64_t linear = static_cast<int64_t>(blockIdx.x) * blockDim.x
      + threadIdx.x;
  if (linear >= batch_size * m) return;
  const int64_t coordinate = linear % m;
  scalar_t value = -ds_comb[linear];
  if (coordinate >= zero_dim
      && coordinate < zero_dim + nonnegative_dim) {
    const int64_t batch = linear / m;
    const int64_t local = batch * nonnegative_dim
        + coordinate - zero_dim;
    value = rounded_add(value, -rounded_multiply(
        hs_nn[local], dz1[batch * dz1_stride0
                           + coordinate * dz1_stride1]));
  }
  ds1[linear] = value;
}

template <typename scalar_t>
__global__ void hsd_step_bound_kernel(
    scalar_t* __restrict__ alpha,
    const scalar_t* __restrict__ s,
    const scalar_t* __restrict__ z,
    const scalar_t* __restrict__ ds,
    const scalar_t* __restrict__ dz,
    const scalar_t* __restrict__ tau,
    const scalar_t* __restrict__ kap,
    const scalar_t* __restrict__ dtau,
    const scalar_t* __restrict__ dkap,
    const scalar_t* __restrict__ cone_bound,
    const bool* __restrict__ finished,
    int64_t m, int64_t zero_dim, int64_t nonnegative_dim,
    scalar_t step_fraction, bool mask_finished) {
  const int64_t batch = blockIdx.x;
  scalar_t local = scalar_t(1e30);
  const int64_t base = batch * m;
  for (int64_t local_coordinate = threadIdx.x;
       local_coordinate < nonnegative_dim;
       local_coordinate += blockDim.x) {
    const int64_t coordinate = zero_dim + local_coordinate;
    const int64_t index = base + coordinate;
    if (dz[index] < scalar_t(0)) {
      const scalar_t candidate = -z[index] / dz[index];
      local = candidate < local ? candidate : local;
    }
    if (ds[index] < scalar_t(0)) {
      const scalar_t candidate = -s[index] / ds[index];
      local = candidate < local ? candidate : local;
    }
  }
  __shared__ scalar_t reduction[kThreads];
  reduction[threadIdx.x] = local;
  __syncthreads();
  for (int offset = blockDim.x / 2; offset > 0; offset >>= 1) {
    if (threadIdx.x < offset) {
      const scalar_t other = reduction[threadIdx.x + offset];
      reduction[threadIdx.x] = other < reduction[threadIdx.x]
          ? other : reduction[threadIdx.x];
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    scalar_t value = reduction[0];
    value = cone_bound[batch] < value ? cone_bound[batch] : value;
    if (dtau[batch] < scalar_t(0)) {
      const scalar_t candidate = -tau[batch] / dtau[batch];
      value = candidate < value ? candidate : value;
    }
    if (dkap[batch] < scalar_t(0)) {
      const scalar_t candidate = -kap[batch] / dkap[batch];
      value = candidate < value ? candidate : value;
    }
    value = value < scalar_t(1) ? value : scalar_t(1);
    value = rounded_multiply(value, step_fraction);
    alpha[batch] = mask_finished && finished[batch] ? scalar_t(0) : value;
  }
}

template <typename scalar_t>
__global__ void pack_affine_rhs_major_kernel(
    scalar_t* __restrict__ ds_aff,
    scalar_t* __restrict__ rhs,
    const scalar_t* __restrict__ s,
    const scalar_t* __restrict__ rx,
    const scalar_t* __restrict__ rz,
    const scalar_t* __restrict__ q,
    const scalar_t* __restrict__ b,
    int64_t batch_size,
    int64_t n,
    int64_t m) {
  const int64_t width = n > m ? n : m;
  const int64_t total = batch_size * width;
  const int64_t system_size = n + m;
  for (int64_t linear =
           static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       linear < total;
       linear += static_cast<int64_t>(blockDim.x) * gridDim.x) {
    const int64_t batch = linear / width;
    const int64_t coordinate = linear - batch * width;
    scalar_t* first = rhs + batch * 2 * system_size;
    scalar_t* second = first + system_size;
    if (coordinate < n) {
      const int64_t index = batch * n + coordinate;
      first[coordinate] = rx[index];
      second[coordinate] = -q[index];
    }
    if (coordinate < m) {
      const int64_t index = batch * m + coordinate;
      const scalar_t slack = s[index];
      ds_aff[index] = slack;
      first[n + coordinate] = slack - rz[index];
      second[n + coordinate] = b[index];
    }
  }
}

template <typename scalar_t>
__global__ void hsd_affine_border_kernel(
    const scalar_t* __restrict__ x,
    const scalar_t* __restrict__ z,
    const scalar_t* __restrict__ tau,
    const scalar_t* __restrict__ kap,
    const scalar_t* __restrict__ px,
    const scalar_t* __restrict__ q,
    const scalar_t* __restrict__ b,
    const scalar_t* __restrict__ dx1,
    const scalar_t* __restrict__ dz1,
    const scalar_t* __restrict__ p_dx1,
    const scalar_t* __restrict__ dx2,
    const scalar_t* __restrict__ dz2,
    const scalar_t* __restrict__ p_dx2,
    const scalar_t* __restrict__ difference,
    const scalar_t* __restrict__ p_difference,
    scalar_t* __restrict__ r_tau,
    scalar_t* __restrict__ tau_denominator,
    scalar_t* __restrict__ d_tau,
    scalar_t* __restrict__ d_kap,
    int64_t batch_size,
    int64_t n,
    int64_t m,
    int64_t dx1_stride,
    int64_t dz1_stride,
    int64_t dx2_stride,
    int64_t dz2_stride,
    int64_t q_stride0,
    int64_t q_stride1,
    int64_t b_stride0,
    int64_t b_stride1,
    scalar_t denominator_floor) {
  const int64_t batch = blockIdx.x;
  if (batch >= batch_size) return;
  scalar_t local[10] = {};
  for (int64_t column = threadIdx.x; column < n;
       column += blockDim.x) {
    const scalar_t xv = x[batch * n + column];
    const scalar_t pxv = px[batch * n + column];
    const scalar_t qv = q[batch * q_stride0 + column * q_stride1];
    const scalar_t d1 = dx1[batch * dx1_stride + column];
    const scalar_t d2 = dx2[batch * dx2_stride + column];
    const scalar_t pd1 = p_dx1[batch * n + column];
    const scalar_t pd2 = p_dx2[batch * n + column];
    const scalar_t xi = xv / tau[batch];
    local[0] += qv * xv;
    local[2] += xv * pxv;
    local[3] += qv * d1;
    local[5] += xi * pd1;
    local[6] += qv * d2;
    local[8] += difference[batch * n + column]
        * p_difference[batch * n + column];
    local[9] += d2 * pd2;
  }
  for (int64_t row = threadIdx.x; row < m; row += blockDim.x) {
    const scalar_t bv = b[batch * b_stride0 + row * b_stride1];
    local[1] += bv * z[batch * m + row];
    local[4] += bv * dz1[batch * dz1_stride + row];
    local[7] += bv * dz2[batch * dz2_stride + row];
  }
  __shared__ scalar_t reduction[10][kThreads];
#pragma unroll
  for (int item = 0; item < 10; ++item) {
    reduction[item][threadIdx.x] = local[item];
  }
  __syncthreads();
  for (int offset = blockDim.x / 2; offset > 0; offset >>= 1) {
    if (threadIdx.x < offset) {
#pragma unroll
      for (int item = 0; item < 10; ++item) {
        reduction[item][threadIdx.x] +=
            reduction[item][threadIdx.x + offset];
      }
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    const scalar_t rt = reduction[0][0] + reduction[1][0] + kap[batch]
        + reduction[2][0] / tau[batch];
    const scalar_t numerator = rt - kap[batch] + reduction[3][0]
        + reduction[4][0] + scalar_t(2) * reduction[5][0];
    scalar_t denominator = kap[batch] / tau[batch] - reduction[6][0]
        - reduction[7][0] + reduction[8][0] - reduction[9][0];
    if (fabs(denominator) < denominator_floor) {
      denominator = denominator_floor;
    }
    const scalar_t dt = numerator / denominator;
    r_tau[batch] = rt;
    tau_denominator[batch] = denominator;
    d_tau[batch] = dt;
    d_kap[batch] = -(kap[batch] * tau[batch] + kap[batch] * dt)
        / tau[batch];
  }
}

template <typename scalar_t>
__global__ void hsd_difference_kernel(
    scalar_t* __restrict__ difference,
    const scalar_t* __restrict__ dx2,
    const scalar_t* __restrict__ x,
    const scalar_t* __restrict__ tau,
    int64_t total,
    int64_t n,
    int64_t dx2_stride) {
  for (int64_t index =
           static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       index < total;
       index += static_cast<int64_t>(blockDim.x) * gridDim.x) {
    const int64_t batch = index / n;
    const int64_t column = index - batch * n;
    difference[index] = dx2[batch * dx2_stride + column]
        - x[index] / tau[batch];
  }
}

template <typename scalar_t>
__global__ void hsd_combined_border_kernel(
    const scalar_t* __restrict__ x,
    const scalar_t* __restrict__ tau,
    const scalar_t* __restrict__ kap,
    const scalar_t* __restrict__ px,
    const scalar_t* __restrict__ q,
    const scalar_t* __restrict__ b,
    const scalar_t* __restrict__ dx,
    const scalar_t* __restrict__ dz,
    const scalar_t* __restrict__ p_dx,
    const scalar_t* __restrict__ sigma,
    const scalar_t* __restrict__ kap_combined,
    const scalar_t* __restrict__ r_tau,
    const scalar_t* __restrict__ tau_denominator,
    scalar_t* __restrict__ d_tau,
    scalar_t* __restrict__ d_kap,
    int64_t batch_size,
    int64_t n,
    int64_t m,
    int64_t dx_stride,
    int64_t dz_stride,
    int64_t q_stride0,
    int64_t q_stride1,
    int64_t b_stride0,
    int64_t b_stride1) {
  const int64_t batch = blockIdx.x;
  if (batch >= batch_size) return;
  scalar_t q_dx = scalar_t(0);
  scalar_t b_dz = scalar_t(0);
  scalar_t xi_pdx = scalar_t(0);
  for (int64_t column = threadIdx.x; column < n;
       column += blockDim.x) {
    q_dx += q[batch * q_stride0 + column * q_stride1]
        * dx[batch * dx_stride + column];
    xi_pdx += (x[batch * n + column] / tau[batch])
        * p_dx[batch * n + column];
  }
  for (int64_t row = threadIdx.x; row < m; row += blockDim.x) {
    b_dz += b[batch * b_stride0 + row * b_stride1]
        * dz[batch * dz_stride + row];
  }
  __shared__ scalar_t reduction[3][kThreads];
  reduction[0][threadIdx.x] = q_dx;
  reduction[1][threadIdx.x] = b_dz;
  reduction[2][threadIdx.x] = xi_pdx;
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
    const scalar_t numerator =
        (scalar_t(1) - sigma[batch]) * r_tau[batch]
        - kap_combined[batch] / tau[batch] + reduction[0][0]
        + reduction[1][0] + scalar_t(2) * reduction[2][0];
    const scalar_t dt = numerator / tau_denominator[batch];
    d_tau[batch] = dt;
    d_kap[batch] = -(kap_combined[batch] + kap[batch] * dt) / tau[batch];
  }
}

}  // namespace

void hsd_pack_affine_rhs(
    torch::Tensor ds_aff, torch::Tensor rhs_aff,
    const torch::Tensor& s, const torch::Tensor& rx,
    const torch::Tensor& rz, const torch::Tensor& q,
    const torch::Tensor& b) {
  c10::cuda::CUDAGuard device_guard(ds_aff.device());
  const int64_t width = std::max(rx.size(1), s.size(1));
  const int64_t total = s.size(0) * width;
  const int blocks = static_cast<int>((total + kThreads - 1) / kThreads);
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  AT_DISPATCH_FLOATING_TYPES(ds_aff.scalar_type(),
      "grakone_hsd_pack_affine_rhs", [&] {
        hsd_pack_affine_rhs_kernel<scalar_t><<<blocks, kThreads, 0, stream>>>(
            ds_aff.data_ptr<scalar_t>(), rhs_aff.data_ptr<scalar_t>(),
            s.data_ptr<scalar_t>(), rx.data_ptr<scalar_t>(),
            rz.data_ptr<scalar_t>(), q.data_ptr<scalar_t>(),
            b.data_ptr<scalar_t>(), s.size(0), rx.size(1), s.size(1),
            q.stride(0), q.stride(1), b.stride(0), b.stride(1));
      });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void hsd_recover_affine_ds(
    torch::Tensor ds1, torch::Tensor ds2,
    const torch::Tensor& s, const torch::Tensor& dz1,
    const torch::Tensor& dz2, const torch::Tensor& hs_nn,
    int64_t zero_dim, int64_t nonnegative_dim) {
  c10::cuda::CUDAGuard device_guard(ds1.device());
  const int64_t total = ds1.numel();
  const int blocks = static_cast<int>((total + kThreads - 1) / kThreads);
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  AT_DISPATCH_FLOATING_TYPES(ds1.scalar_type(),
      "grakone_hsd_recover_affine_ds", [&] {
        hsd_recover_affine_ds_kernel<scalar_t>
            <<<blocks, kThreads, 0, stream>>>(
                ds1.data_ptr<scalar_t>(), ds2.data_ptr<scalar_t>(),
                s.data_ptr<scalar_t>(), dz1.data_ptr<scalar_t>(),
                dz2.data_ptr<scalar_t>(), hs_nn.data_ptr<scalar_t>(),
                ds1.size(0), ds1.size(1), zero_dim, nonnegative_dim,
                dz1.stride(0), dz1.stride(1),
                dz2.stride(0), dz2.stride(1));
      });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void hsd_combine_directions(
    torch::Tensor dx, torch::Tensor dz, torch::Tensor ds,
    const torch::Tensor& dx1, const torch::Tensor& dz1,
    const torch::Tensor& ds1, const torch::Tensor& dx2,
    const torch::Tensor& dz2, const torch::Tensor& ds2,
    const torch::Tensor& dtau) {
  c10::cuda::CUDAGuard device_guard(dx.device());
  const int64_t width = std::max(dx.size(1), dz.size(1));
  const int64_t total = dx.size(0) * width;
  const int blocks = static_cast<int>((total + kThreads - 1) / kThreads);
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  AT_DISPATCH_FLOATING_TYPES(dx.scalar_type(),
      "grakone_hsd_combine_directions", [&] {
        hsd_combine_directions_kernel<scalar_t>
            <<<blocks, kThreads, 0, stream>>>(
                dx.data_ptr<scalar_t>(), dz.data_ptr<scalar_t>(),
                ds.data_ptr<scalar_t>(), dx1.data_ptr<scalar_t>(),
                dz1.data_ptr<scalar_t>(), ds1.data_ptr<scalar_t>(),
                dx2.data_ptr<scalar_t>(), dz2.data_ptr<scalar_t>(),
                ds2.data_ptr<scalar_t>(), dtau.data_ptr<scalar_t>(),
                dx.size(0), dx.size(1), dz.size(1),
                dx1.stride(0), dx1.stride(1),
                dz1.stride(0), dz1.stride(1),
                ds1.stride(0), ds1.stride(1),
                dx2.stride(0), dx2.stride(1),
                dz2.stride(0), dz2.stride(1),
                ds2.stride(0), ds2.stride(1));
      });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void hsd_corrector_offsets(
    torch::Tensor ds_comb, torch::Tensor sigma,
    torch::Tensor m_scale, torch::Tensor kap_comb,
    const torch::Tensor& alpha_aff, const torch::Tensor& mu,
    const torch::Tensor& dtau_aff, const torch::Tensor& dkap_aff,
    const torch::Tensor& tau, const torch::Tensor& kap,
    const torch::Tensor& s, const torch::Tensor& z,
    const torch::Tensor& ds_aff, const torch::Tensor& dz_aff,
    int64_t zero_dim, int64_t nonnegative_dim,
    bool first_iteration) {
  c10::cuda::CUDAGuard device_guard(ds_comb.device());
  const int64_t total = ds_comb.numel();
  const int blocks = static_cast<int>((total + kThreads - 1) / kThreads);
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  AT_DISPATCH_FLOATING_TYPES(ds_comb.scalar_type(),
      "grakone_hsd_corrector_offsets", [&] {
        hsd_corrector_offsets_kernel<scalar_t>
            <<<blocks, kThreads, 0, stream>>>(
                ds_comb.data_ptr<scalar_t>(), sigma.data_ptr<scalar_t>(),
                m_scale.data_ptr<scalar_t>(), kap_comb.data_ptr<scalar_t>(),
                alpha_aff.data_ptr<scalar_t>(), mu.data_ptr<scalar_t>(),
                dtau_aff.data_ptr<scalar_t>(), dkap_aff.data_ptr<scalar_t>(),
                tau.data_ptr<scalar_t>(), kap.data_ptr<scalar_t>(),
                s.data_ptr<scalar_t>(), z.data_ptr<scalar_t>(),
                ds_aff.data_ptr<scalar_t>(), dz_aff.data_ptr<scalar_t>(),
                ds_comb.size(0), ds_comb.size(1), zero_dim,
                nonnegative_dim, first_iteration);
      });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void hsd_pack_combined_rhs(
    torch::Tensor rhs, const torch::Tensor& ds_comb,
    const torch::Tensor& rx, const torch::Tensor& rz,
    const torch::Tensor& sigma) {
  c10::cuda::CUDAGuard device_guard(rhs.device());
  const int64_t width = std::max(rx.size(1), rz.size(1));
  const int64_t total = rhs.size(0) * width;
  const int blocks = static_cast<int>((total + kThreads - 1) / kThreads);
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  AT_DISPATCH_FLOATING_TYPES(rhs.scalar_type(),
      "grakone_hsd_pack_combined_rhs", [&] {
        hsd_pack_combined_rhs_kernel<scalar_t>
            <<<blocks, kThreads, 0, stream>>>(
                rhs.data_ptr<scalar_t>(), ds_comb.data_ptr<scalar_t>(),
                rx.data_ptr<scalar_t>(), rz.data_ptr<scalar_t>(),
                sigma.data_ptr<scalar_t>(), rhs.size(0), rx.size(1),
                rz.size(1));
      });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void hsd_recover_combined_ds(
    torch::Tensor ds1, const torch::Tensor& ds_comb,
    const torch::Tensor& dz1, const torch::Tensor& hs_nn,
    int64_t zero_dim, int64_t nonnegative_dim) {
  c10::cuda::CUDAGuard device_guard(ds1.device());
  const int64_t total = ds1.numel();
  const int blocks = static_cast<int>((total + kThreads - 1) / kThreads);
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  AT_DISPATCH_FLOATING_TYPES(ds1.scalar_type(),
      "grakone_hsd_recover_combined_ds", [&] {
        hsd_recover_combined_ds_kernel<scalar_t>
            <<<blocks, kThreads, 0, stream>>>(
                ds1.data_ptr<scalar_t>(), ds_comb.data_ptr<scalar_t>(),
                dz1.data_ptr<scalar_t>(), hs_nn.data_ptr<scalar_t>(),
                ds1.size(0), ds1.size(1), zero_dim, nonnegative_dim,
                dz1.stride(0), dz1.stride(1));
      });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void hsd_step_bound(
    torch::Tensor alpha, const torch::Tensor& s,
    const torch::Tensor& z, const torch::Tensor& ds,
    const torch::Tensor& dz, const torch::Tensor& tau,
    const torch::Tensor& kap, const torch::Tensor& dtau,
    const torch::Tensor& dkap, const torch::Tensor& cone_bound,
    const torch::Tensor& finished, int64_t zero_dim,
    int64_t nonnegative_dim, double step_fraction,
    bool mask_finished) {
  c10::cuda::CUDAGuard device_guard(alpha.device());
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  AT_DISPATCH_FLOATING_TYPES(alpha.scalar_type(),
      "grakone_hsd_step_bound", [&] {
        hsd_step_bound_kernel<scalar_t><<<alpha.size(0), kThreads, 0, stream>>>(
            alpha.data_ptr<scalar_t>(), s.data_ptr<scalar_t>(),
            z.data_ptr<scalar_t>(), ds.data_ptr<scalar_t>(),
            dz.data_ptr<scalar_t>(), tau.data_ptr<scalar_t>(),
            kap.data_ptr<scalar_t>(), dtau.data_ptr<scalar_t>(),
            dkap.data_ptr<scalar_t>(), cone_bound.data_ptr<scalar_t>(),
            finished.data_ptr<bool>(), s.size(1), zero_dim,
            nonnegative_dim, static_cast<scalar_t>(step_fraction),
            mask_finished);
      });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void pack_affine_rhs_major(
    torch::Tensor ds_aff,
    torch::Tensor rhs,
    const torch::Tensor& s,
    const torch::Tensor& rx,
    const torch::Tensor& rz,
    const torch::Tensor& q,
    const torch::Tensor& b) {
  TORCH_CHECK(rhs.dim() == 3 && rhs.size(1) == 2 &&
                  rhs.is_contiguous(),
              "affine RHS must have contiguous (B,2,N) layout");
  c10::cuda::CUDAGuard guard(rhs.device());
  const int64_t total = rhs.size(0) * std::max(rx.size(1), rz.size(1));
  const int blocks = static_cast<int>(std::min<int64_t>(
      (total + kThreads - 1) / kThreads, 65535));
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  AT_DISPATCH_FLOATING_TYPES(
      rhs.scalar_type(), "grakone_pack_affine_rhs_major", [&] {
        pack_affine_rhs_major_kernel<scalar_t>
            <<<blocks, kThreads, 0, stream>>>(
                ds_aff.data_ptr<scalar_t>(), rhs.data_ptr<scalar_t>(),
                s.data_ptr<scalar_t>(), rx.data_ptr<scalar_t>(),
                rz.data_ptr<scalar_t>(), q.data_ptr<scalar_t>(),
                b.data_ptr<scalar_t>(), rhs.size(0), rx.size(1), rz.size(1));
      });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void hsd_affine_border(
    const torch::Tensor& x,
    const torch::Tensor& z,
    const torch::Tensor& tau,
    const torch::Tensor& kap,
    const torch::Tensor& px,
    const torch::Tensor& q,
    const torch::Tensor& b,
    const torch::Tensor& dx1,
    const torch::Tensor& dz1,
    const torch::Tensor& p_dx1,
    const torch::Tensor& dx2,
    const torch::Tensor& dz2,
    const torch::Tensor& p_dx2,
    const torch::Tensor& difference,
    const torch::Tensor& p_difference,
    torch::Tensor r_tau,
    torch::Tensor tau_denominator,
    torch::Tensor d_tau,
    torch::Tensor d_kap,
    double denominator_floor) {
  c10::cuda::CUDAGuard guard(x.device());
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  AT_DISPATCH_FLOATING_TYPES(
      x.scalar_type(), "grakone_hsd_affine_border", [&] {
        hsd_affine_border_kernel<scalar_t>
            <<<x.size(0), kThreads, 0, stream>>>(
                x.data_ptr<scalar_t>(), z.data_ptr<scalar_t>(),
                tau.data_ptr<scalar_t>(), kap.data_ptr<scalar_t>(),
                px.data_ptr<scalar_t>(), q.data_ptr<scalar_t>(),
                b.data_ptr<scalar_t>(), dx1.data_ptr<scalar_t>(),
                dz1.data_ptr<scalar_t>(), p_dx1.data_ptr<scalar_t>(),
                dx2.data_ptr<scalar_t>(), dz2.data_ptr<scalar_t>(),
                p_dx2.data_ptr<scalar_t>(), difference.data_ptr<scalar_t>(),
                p_difference.data_ptr<scalar_t>(),
                r_tau.data_ptr<scalar_t>(),
                tau_denominator.data_ptr<scalar_t>(),
                d_tau.data_ptr<scalar_t>(), d_kap.data_ptr<scalar_t>(),
                x.size(0), x.size(1), z.size(1), dx1.stride(0),
                dz1.stride(0), dx2.stride(0), dz2.stride(0),
                q.stride(0), q.stride(1), b.stride(0), b.stride(1),
                static_cast<scalar_t>(denominator_floor));
      });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void hsd_difference(
    torch::Tensor difference,
    const torch::Tensor& dx2,
    const torch::Tensor& x,
    const torch::Tensor& tau) {
  c10::cuda::CUDAGuard guard(x.device());
  const int64_t total = x.numel();
  const int blocks = static_cast<int>(std::min<int64_t>(
      (total + kThreads - 1) / kThreads, 65535));
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  AT_DISPATCH_FLOATING_TYPES(
      x.scalar_type(), "grakone_hsd_difference", [&] {
        hsd_difference_kernel<scalar_t><<<blocks, kThreads, 0, stream>>>(
            difference.data_ptr<scalar_t>(), dx2.data_ptr<scalar_t>(),
            x.data_ptr<scalar_t>(), tau.data_ptr<scalar_t>(), total,
            x.size(1), dx2.stride(0));
      });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void hsd_combined_border(
    const torch::Tensor& x,
    const torch::Tensor& tau,
    const torch::Tensor& kap,
    const torch::Tensor& px,
    const torch::Tensor& q,
    const torch::Tensor& b,
    const torch::Tensor& dx,
    const torch::Tensor& dz,
    const torch::Tensor& p_dx,
    const torch::Tensor& sigma,
    const torch::Tensor& kap_combined,
    const torch::Tensor& r_tau,
    const torch::Tensor& tau_denominator,
    torch::Tensor d_tau,
    torch::Tensor d_kap) {
  c10::cuda::CUDAGuard guard(x.device());
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  AT_DISPATCH_FLOATING_TYPES(
      x.scalar_type(), "grakone_hsd_combined_border", [&] {
        hsd_combined_border_kernel<scalar_t>
            <<<x.size(0), kThreads, 0, stream>>>(
                x.data_ptr<scalar_t>(), tau.data_ptr<scalar_t>(),
                kap.data_ptr<scalar_t>(), px.data_ptr<scalar_t>(),
                q.data_ptr<scalar_t>(), b.data_ptr<scalar_t>(),
                dx.data_ptr<scalar_t>(), dz.data_ptr<scalar_t>(),
                p_dx.data_ptr<scalar_t>(), sigma.data_ptr<scalar_t>(),
                kap_combined.data_ptr<scalar_t>(),
                r_tau.data_ptr<scalar_t>(),
                tau_denominator.data_ptr<scalar_t>(),
                d_tau.data_ptr<scalar_t>(), d_kap.data_ptr<scalar_t>(),
                x.size(0), x.size(1), b.size(1), dx.stride(0),
                dz.stride(0), q.stride(0), q.stride(1), b.stride(0),
                b.stride(1));
      });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
