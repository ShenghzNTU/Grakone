#include "spectral.hpp"
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <limits>

namespace grakone::spectral {
namespace {
constexpr int threads = 128;
constexpr double inv_sqrt2 = 0.7071067811865475244;

// One block per sample, launched once per cone dimension. The risk of a cone
// is the rounding error of the largest eigenvalue of H over the smallest one
// plus epsilon; the eigenvalues are eta^2 * (r, 1/r, 1, ...).
template <class T>
__global__ void risk_kernel(T* max_risk, const T* eta, const T* w,
                            int64_t count, int64_t d, T epsilon, T u) {
  __shared__ T scores[threads];
  const auto row = blockIdx.x;
  const int lane = threadIdx.x;
  T worst = 0;
  for (int64_t i = lane; i < count; i += threads) {
    const int64_t k = row*count+i;
    const T* v = w+k*d;
    T tail2 = 0;
    for (int j=1; j<d; ++j) tail2 += v[j]*v[j];
    const T t = v[0]+sqrt(tail2);
    const T r = t*t, scale = eta[k]*eta[k];
    const T risk = (u*scale)*r / (scale/r + epsilon);
    worst = isfinite(risk) ? max(worst,risk) : T(INFINITY);
  }
  scores[lane] = worst;
  __syncthreads();
  for (int s = threads/2; s; s >>= 1) {
    if (lane < s) scores[lane] = max(scores[lane],scores[lane+s]);
    __syncthreads();
  }
  if (!lane) max_risk[row] = max(max_risk[row],scores[0]);
}

// With u the unit vector along the tail of w, the first two rows of R are
// (1, u)/sqrt(2) and (1, -u)/sqrt(2); the others are rows of a Householder
// reflector made from u. Only u is stored. The eigenvalues of H are
// eta^2 * (r, 1/r, 1, ...).
template <class T>
__global__ void frame_kernel(
    const T* eta, const T* w, T* axis, T* eigen, T* values,
    const int64_t* starts, const int64_t* diag, int64_t count,
    int64_t d, int64_t stride, T epsilon) {
  const int64_t i = blockIdx.x * threads + threadIdx.x;
  if (i >= count) return;
  const int64_t k = blockIdx.y * count + i;
  const int64_t row = starts[i];
  w += k*d;
  axis += k*d;
  eigen += k*d;
  values += blockIdx.y*stride;
  T norm = 0;
  for (int j = 1; j < d; ++j) norm += w[j]*w[j];
  norm = sqrt(norm);
  for (int j = 1; j < d; ++j)
    axis[j] = norm > 0 ? w[j]/norm : T(j == 1);
  axis[0] = T(1)/(1+fabs(axis[1]));
  T r = (w[0]+norm)*(w[0]+norm), scale = eta[k]*eta[k];
  for (int j = 0; j < d; ++j) {
    const T h = j == 0 ? scale*r : (j == 1 ? scale/r : scale);
    eigen[j] = h;
    values[diag[row+j]] = -(h + epsilon);
  }
}

// R x for a panel of the sparse A or for a dense right-hand side. The latter
// is done in place: the sums over x are formed before anything is written.
template <class T, bool sparse>
__device__ T read(const T* x, const int64_t* src, int j) {
  if constexpr (sparse) return src[j] < 0 ? T(0) : x[src[j]];
  return x[j];
}

template <class T, bool sparse>
__device__ void project(const T* x, T* y, const T* u, int d,
                        const int64_t* src, const int64_t* dst) {
  const T sign = u[1] >= 0 ? T(1) : T(-1);
  const T first = read<T,sparse>(x, src, 0);
  T dot = 0;
  for (int j = 1; j < d; ++j) dot += u[j]*read<T,sparse>(x, src, j);
  const T h = (dot + sign*read<T,sparse>(x, src, 1))*u[0];
  y[sparse ? dst[0] : 0] = (first+dot)*T(inv_sqrt2);
  y[sparse ? dst[1] : 1] = (first-dot)*T(inv_sqrt2);
  for (int j = 2; j < d; ++j)
    y[sparse ? dst[j] : j] = read<T,sparse>(x, src, j) - u[j]*h;
}

template <class T>
__global__ void panel_kernel(
    const T* original, T* values, const T* axis, const int64_t* slots,
    const int64_t* src, const int64_t* dst, int64_t panels, int64_t count,
    int64_t d, int64_t old_stride, int64_t stride) {
  const int64_t i = blockIdx.x * threads + threadIdx.x;
  if (i >= panels) return;
  project<T,true>(original + blockIdx.y*old_stride, values + blockIdx.y*stride,
                  axis + (blockIdx.y*count + slots[i])*d, d, src + i*d, dst + i*d);
}

// R' y, or output -= R' diag(eigen) (saved_0 + border*saved_1). Multiplying
// before rotating back keeps the component along the smallest eigenvalue.
template <class T, bool subtract>
__device__ void recover(T* out, const T* u, const T* y, int d,
                        const T* second, const T* eigen, T border) {
  auto input = [&](int j) {
    if constexpr (subtract) return eigen[j]*(y[j]+border*second[j]);
    return y[j];
  };
  auto emit = [&](int j, T v) {
    if constexpr (subtract) out[j] -= v;
    else out[j] = v;
  };
  const T sum = (input(0) + input(1))*T(inv_sqrt2);
  const T diff = (input(0) - input(1))*T(inv_sqrt2);
  T dot = 0;
  for (int j = 2; j < d; ++j) dot += u[j]*input(j);
  emit(0, sum);
  emit(1, u[1]*diff - (u[1] >= 0 ? dot : -dot));
  for (int j = 2; j < d; ++j)
    emit(j, input(j) + u[j]*(diff-u[0]*dot));
}

template <class T>
__global__ void transform_kernel(T* vectors, T* saved, const T* axis,
                                 const int64_t* starts, int64_t count, int64_t d,
                                 int64_t nrhs, int64_t nm, int64_t m, bool inverse) {
  const int64_t i = blockIdx.x * threads + threadIdx.x;
  if (i >= count) return;
  const T* u = axis + (blockIdx.y*count+i)*d;
  T* x = vectors + (blockIdx.y*nrhs+blockIdx.z)*nm + nm - m + starts[i];
  if (inverse) {
    // Kept for subtract_h. Later solves have one right-hand side and leave the
    // second column, the border, in place.
    T* copy = saved + (blockIdx.y*2+blockIdx.z)*m + starts[i];
    for (int j = 0; j < d; ++j) copy[j] = x[j];
    recover<T,false>(x, u, x, d, nullptr, nullptr, T(0));
  } else {
    project<T,false>(x, x, u, d, nullptr, nullptr);
  }
}

template <class T>
__global__ void product_kernel(T* out, const T* saved, const T* border,
                               const T* axis, const T* eigen, const int64_t* starts,
                               int64_t count, int64_t d, int64_t m) {
  const int64_t i = blockIdx.x * threads + threadIdx.x;
  if (i >= count) return;
  const int64_t pos = (blockIdx.y*count+i)*d;
  const T* x = saved + blockIdx.y*2*m + starts[i];
  recover<T,true>(out + blockIdx.y*m + starts[i], axis+pos, x, d,
                  x+m, eigen+pos, border[blockIdx.y]);
}

dim3 grid(int64_t n, int64_t b, int64_t k=1) {
  return dim3((n+threads-1)/threads,b,k);
}
}  // namespace

void update_risk(torch::Tensor max_risk, const torch::Tensor& eta,
                 const torch::Tensor& w, double epsilon) {
  const auto stream = at::cuda::getCurrentCUDAStream();
  AT_DISPATCH_FLOATING_TYPES(w.scalar_type(), "soc_checkpoint_risk", [&] {
    risk_kernel<<<w.size(0),threads,0,stream>>>(
        max_risk.data_ptr<scalar_t>(), eta.data_ptr<scalar_t>(), w.data_ptr<scalar_t>(),
        w.size(1), w.size(2), scalar_t(epsilon), std::numeric_limits<scalar_t>::epsilon()/scalar_t(2));
  });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void Frame::assemble(const torch::Tensor& original, torch::Tensor values,
                     const torch::Tensor& diagonal, const torch::Tensor& eta,
                     const torch::Tensor& w, double epsilon) const {
  const auto stream = at::cuda::getCurrentCUDAStream();
  const auto b = axis.size(0), n = axis.size(1), d = axis.size(2);
  AT_DISPATCH_FLOATING_TYPES(values.scalar_type(), "soc_spectral_assemble", [&] {
    frame_kernel<<<grid(n,b),threads,0,stream>>>(
        eta.data_ptr<scalar_t>(), w.data_ptr<scalar_t>(), axis.data_ptr<scalar_t>(),
        eigen.data_ptr<scalar_t>(), values.data_ptr<scalar_t>(),
        starts.data_ptr<int64_t>(), diagonal.data_ptr<int64_t>(),
        n, d, values.size(1), scalar_t(epsilon));
    if (slots.numel()) {
      panel_kernel<<<grid(slots.numel(),b),threads,0,stream>>>(
          original.data_ptr<scalar_t>(), values.data_ptr<scalar_t>(),
          axis.data_ptr<scalar_t>(), slots.data_ptr<int64_t>(), source.data_ptr<int64_t>(),
          destination.data_ptr<int64_t>(), slots.numel(), n, d,
          original.size(1), values.size(1));
    }
  });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void Frame::transform(torch::Tensor vectors, torch::Tensor saved, bool inverse) const {
  const auto stream = at::cuda::getCurrentCUDAStream();
  const auto b = axis.size(0), n = axis.size(1), d = axis.size(2);
  AT_DISPATCH_FLOATING_TYPES(vectors.scalar_type(), "soc_spectral_transform", [&] {
    transform_kernel<<<grid(n,b,vectors.size(1)),threads,0,stream>>>(
        vectors.data_ptr<scalar_t>(), saved.data_ptr<scalar_t>(),
        axis.data_ptr<scalar_t>(), starts.data_ptr<int64_t>(), n, d,
        vectors.size(1), vectors.size(2), saved.size(2), inverse);
  });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void Frame::subtract_h(torch::Tensor output, const torch::Tensor& saved,
                       const torch::Tensor& border) const {
  const auto stream = at::cuda::getCurrentCUDAStream();
  const auto b = axis.size(0), n = axis.size(1), d = axis.size(2);
  AT_DISPATCH_FLOATING_TYPES(output.scalar_type(), "soc_spectral_product", [&] {
    product_kernel<<<grid(n,b),threads,0,stream>>>(
        output.data_ptr<scalar_t>(), saved.data_ptr<scalar_t>(),
        border.data_ptr<scalar_t>(), axis.data_ptr<scalar_t>(),
        eigen.data_ptr<scalar_t>(), starts.data_ptr<int64_t>(),
        n, d, saved.size(2));
  });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
}  // namespace grakone::spectral
