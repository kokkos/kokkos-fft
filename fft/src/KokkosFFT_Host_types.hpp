// SPDX-FileCopyrightText: (C) The Kokkos-FFT development team, see COPYRIGHT.md file
//
// SPDX-License-Identifier: MIT OR Apache-2.0 WITH LLVM-exception

#ifndef KOKKOSFFT_HOST_TYPES_HPP
#define KOKKOSFFT_HOST_TYPES_HPP

#include <cstddef>
#include <fftw3.h>
#include "KokkosFFT_FFTW_Types.hpp"

#if defined(KOKKOSFFT_ENABLE_CALLBACK)
// Backend-agnostic aliases for the callback function pointer types, same as
// on the device backends (KokkosFFT_{Cuda,HIP,ROCM}_types.hpp), so that the
// shared Test_Callback.cpp compiles unchanged on host. Real data are plain
// float/double and complex data are Kokkos::complex<T>. Unlike on device,
// the callback is a plain function pointer stored in host memory: there is
// no device symbol to read it from.
using kokkosfftCallbackLoadR = float (*)(void *dataIn, std::size_t offset,
                                         void *callerInfo, void *sharedPointer);
using kokkosfftCallbackLoadD = double (*)(void *dataIn, std::size_t offset,
                                          void *callerInfo,
                                          void *sharedPointer);
using kokkosfftCallbackLoadC = Kokkos::complex<float> (*)(void *dataIn,
                                                          std::size_t offset,
                                                          void *callerInfo,
                                                          void *sharedPointer);
using kokkosfftCallbackLoadZ = Kokkos::complex<double> (*)(void *dataIn,
                                                           std::size_t offset,
                                                           void *callerInfo,
                                                           void *sharedPointer);

using kokkosfftCallbackStoreR = void (*)(void *dataOut, std::size_t offset,
                                         float element, void *callerInfo,
                                         void *sharedPointer);
using kokkosfftCallbackStoreD = void (*)(void *dataOut, std::size_t offset,
                                         double element, void *callerInfo,
                                         void *sharedPointer);
using kokkosfftCallbackStoreC = void (*)(void *dataOut, std::size_t offset,
                                         Kokkos::complex<float> element,
                                         void *callerInfo, void *sharedPointer);
using kokkosfftCallbackStoreZ = void (*)(void *dataOut, std::size_t offset,
                                         Kokkos::complex<double> element,
                                         void *callerInfo, void *sharedPointer);
#endif

namespace KokkosFFT {
namespace Impl {
template <typename ExecutionSpace>
struct FFTDataType {
  using float32    = float;
  using float64    = double;
  using complex64  = fftwf_complex;
  using complex128 = fftw_complex;
};

template <typename ExecutionSpace, typename T1, typename T2>
struct FFTPlanType {
  using type = ScopedFFTWPlan<ExecutionSpace, T1, T2>;
};

template <typename ExecutionSpace, typename T1, typename T2>
struct FFTDynPlanType {
  using type = ScopedFFTWPlan<ExecutionSpace, T1, T2>;
};

template <typename ExecutionSpace>
auto direction_type(Direction direction) {
  return direction == Direction::forward ? FFTW_FORWARD : FFTW_BACKWARD;
}

}  // namespace Impl
}  // namespace KokkosFFT

#endif
