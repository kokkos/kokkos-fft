// SPDX-FileCopyrightText: (C) The Kokkos-FFT development team, see COPYRIGHT.md file
//
// SPDX-License-Identifier: MIT OR Apache-2.0 WITH LLVM-exception

#ifndef KOKKOSFFT_HOST_TRANSFORM_HPP
#define KOKKOSFFT_HOST_TRANSFORM_HPP

#include <fftw3.h>
#include <utility>
#include <Kokkos_Profiling_ScopedRegion.hpp>
#include "KokkosFFT_Common_Types.hpp"

namespace KokkosFFT {
namespace Impl {

// When callbacks are enabled and set on the plan, run them as separate
// Kokkos::parallel_for before/after the FFTW execute (host fallback, see
// ScopedFFTWPlan::execute_with_callbacks); otherwise execute directly.
template <typename ScopedPlanType, typename InT, typename OutT,
          typename FFTWExecFn>
void exec_plan_fftw(const ScopedPlanType& scoped_plan, InT* idata, OutT* odata,
                    FFTWExecFn&& fftw_exec) {
#if defined(KOKKOSFFT_ENABLE_CALLBACK)
  scoped_plan.execute_with_callbacks(idata, odata,
                                     std::forward<FFTWExecFn>(fftw_exec));
#else
  fftw_exec(scoped_plan.plan(), idata, odata);
#endif
}

template <typename ScopedPlanType>
inline void exec_plan(const ScopedPlanType& scoped_plan, float* idata,
                      fftwf_complex* odata,
                      KokkosFFT::Direction /*direction*/) {
  // FFTW plans embed the SIMD alignment of the planning arrays: make sure
  // the execution arrays do not violate it before executing.
  scoped_plan.check_alignment(idata, odata);

  Kokkos::Profiling::ScopedRegion region(
      "KokkosFFT::exec_plan[TPL_fftwExecR2C]");
  exec_plan_fftw(scoped_plan, idata, odata,
                 [](fftwf_plan p, float* in, fftwf_complex* out) {
                   fftwf_execute_dft_r2c(p, in, out);
                 });
}

template <typename ScopedPlanType>
inline void exec_plan(const ScopedPlanType& scoped_plan, double* idata,
                      fftw_complex* odata, KokkosFFT::Direction /*direction*/) {
  scoped_plan.check_alignment(idata, odata);

  Kokkos::Profiling::ScopedRegion region(
      "KokkosFFT::exec_plan[TPL_fftwExecD2Z]");
  exec_plan_fftw(scoped_plan, idata, odata,
                 [](fftw_plan p, double* in, fftw_complex* out) {
                   fftw_execute_dft_r2c(p, in, out);
                 });
}

template <typename ScopedPlanType>
inline void exec_plan(const ScopedPlanType& scoped_plan, fftwf_complex* idata,
                      float* odata, KokkosFFT::Direction /*direction*/) {
  scoped_plan.check_alignment(idata, odata);

  Kokkos::Profiling::ScopedRegion region(
      "KokkosFFT::exec_plan[TPL_fftwExecC2R]");
  exec_plan_fftw(scoped_plan, idata, odata,
                 [](fftwf_plan p, fftwf_complex* in, float* out) {
                   fftwf_execute_dft_c2r(p, in, out);
                 });
}

template <typename ScopedPlanType>
inline void exec_plan(const ScopedPlanType& scoped_plan, fftw_complex* idata,
                      double* odata, KokkosFFT::Direction /*direction*/) {
  scoped_plan.check_alignment(idata, odata);

  Kokkos::Profiling::ScopedRegion region(
      "KokkosFFT::exec_plan[TPL_fftwExecZ2D]");
  exec_plan_fftw(scoped_plan, idata, odata,
                 [](fftw_plan p, fftw_complex* in, double* out) {
                   fftw_execute_dft_c2r(p, in, out);
                 });
}

template <typename ScopedPlanType>
inline void exec_plan(const ScopedPlanType& scoped_plan, fftwf_complex* idata,
                      fftwf_complex* odata,
                      KokkosFFT::Direction /*direction*/) {
  scoped_plan.check_alignment(idata, odata);

  Kokkos::Profiling::ScopedRegion region(
      "KokkosFFT::exec_plan[TPL_fftwExecC2C]");
  exec_plan_fftw(scoped_plan, idata, odata,
                 [](fftwf_plan p, fftwf_complex* in, fftwf_complex* out) {
                   fftwf_execute_dft(p, in, out);
                 });
}

template <typename ScopedPlanType>
inline void exec_plan(const ScopedPlanType& scoped_plan, fftw_complex* idata,
                      fftw_complex* odata, KokkosFFT::Direction /*direction*/) {
  scoped_plan.check_alignment(idata, odata);

  Kokkos::Profiling::ScopedRegion region(
      "KokkosFFT::exec_plan[TPL_fftwExecZ2Z]");
  exec_plan_fftw(scoped_plan, idata, odata,
                 [](fftw_plan p, fftw_complex* in, fftw_complex* out) {
                   fftw_execute_dft(p, in, out);
                 });
}
}  // namespace Impl
}  // namespace KokkosFFT

#endif
