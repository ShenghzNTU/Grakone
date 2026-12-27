#pragma once

// Constants and small device functions used by the kernels of more than one
// .cu file of this directory.

namespace {

constexpr int kThreads = 256;

template <typename scalar_t>
__device__ __forceinline__ scalar_t clamp_range(
    scalar_t value, scalar_t lower, scalar_t upper) {
  return value < lower ? lower : (value > upper ? upper : value);
}

template <typename scalar_t>
__device__ __forceinline__ scalar_t rounded_multiply(
    scalar_t left, scalar_t right);

template <>
__device__ __forceinline__ float rounded_multiply<float>(
    float left, float right) {
  return __fmul_rn(left, right);
}

template <>
__device__ __forceinline__ double rounded_multiply<double>(
    double left, double right) {
  return __dmul_rn(left, right);
}

template <typename scalar_t>
__device__ __forceinline__ scalar_t rounded_add(
    scalar_t left, scalar_t right);

template <>
__device__ __forceinline__ float rounded_add<float>(
    float left, float right) {
  return __fadd_rn(left, right);
}

template <>
__device__ __forceinline__ double rounded_add<double>(
    double left, double right) {
  return __dadd_rn(left, right);
}

}  // namespace
