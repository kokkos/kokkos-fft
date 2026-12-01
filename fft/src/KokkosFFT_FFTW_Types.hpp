// SPDX-FileCopyrightText: (C) The Kokkos-FFT development team, see COPYRIGHT.md file
//
// SPDX-License-Identifier: MIT OR Apache-2.0 WITH LLVM-exception

#ifndef KOKKOSFFT_FFTW_TYPES_HPP
#define KOKKOSFFT_FFTW_TYPES_HPP

#include <concepts>
#include <fftw3.h>
#include <cstdint>
#include <cstring>
#include <memory>
#include <Kokkos_Core.hpp>
#include <Kokkos_Profiling_ScopedRegion.hpp>
#include "KokkosFFT_Asserts.hpp"
#include "KokkosFFT_Common_Types.hpp"
#include "KokkosFFT_Convert_Types.hpp"
#include "KokkosFFT_Traits.hpp"

// Check the size of complex type
static_assert(sizeof(fftwf_complex) == sizeof(Kokkos::complex<float>));
static_assert(alignof(fftwf_complex) <= alignof(Kokkos::complex<float>));

static_assert(sizeof(fftw_complex) == sizeof(Kokkos::complex<double>));
static_assert(alignof(fftw_complex) <= alignof(Kokkos::complex<double>));

namespace KokkosFFT {
namespace Impl {

#if defined(KOKKOSFFT_ENABLE_CALLBACK)
/// \brief A raw work buffer whose data pointer is given the same FFTW
/// alignment as a reference array, so that executing a plan created on that
/// array with the new-array execute functions on this buffer stays valid
/// (FFTW requires matching alignment unless the plan was created with
/// FFTW_UNALIGNED).
template <typename T>
struct AlignedWorkBuffer {
  std::unique_ptr<char[]> storage;
  T *data = nullptr;

  AlignedWorkBuffer() = default;

  AlignedWorkBuffer(std::size_t count, int target_alignment) {
    reset(count, target_alignment);
  }

  void reset(std::size_t count, int target_alignment) {
    // FFTW SIMD alignment is at most 64 bytes: over-allocate by that much
    // and pick the offset whose fftw_alignment_of matches the target.
    constexpr std::size_t max_alignment = 64;
    storage.reset(new char[count * sizeof(T) + max_alignment]);
    auto base          = reinterpret_cast<std::uintptr_t>(storage.get());
    std::size_t offset = 0;
    for (; offset < max_alignment; ++offset) {
      if (fftw_alignment_of(reinterpret_cast<double *>(base + offset)) ==
          target_alignment) {
        break;
      }
    }
    data = reinterpret_cast<T *>(base + offset);
  }
};
#endif

/// \brief A class that wraps fftw_plan and fftwf_plan for RAII
/// \tparam ExecutionSpace The execution space for the FFT plan
/// \tparam InValueType The value type of the input view
/// \tparam OutValueType The value type of the output view
template <typename ExecutionSpace, typename InValueType, typename OutValueType>
struct ScopedFFTWPlan {
  static_assert(
      have_same_base_floating_point_type_v<InValueType, OutValueType>,
      "ScopedFFTWPlan: input and output must have the same precision");

  //! Transform kind deduced from the input/output value types
  static constexpr TransformKind transform_kind =
      transform_kind_v<InValueType, OutValueType>;

 private:
  using floating_point_type = base_floating_point_type<InValueType>;
  using plan_type = std::conditional_t<std::same_as<floating_point_type, float>,
                                       fftwf_plan, fftw_plan>;
  plan_type m_plan;

  using in_float_type  = base_floating_point_type<InValueType>;
  using out_float_type = base_floating_point_type<OutValueType>;
  // Callback function pointer types matching the input (load) and output
  // (store) of this plan. They are the same types as the
  // kokkosfftCallback{Load,Store}{R,D,C,Z} aliases, written out here so this
  // header does not depend on which backend types header was included first.
  using load_callback_type = std::conditional_t<
      is_complex_v<InValueType>,
      Kokkos::complex<in_float_type> (*)(void *, std::size_t, void *, void *),
      in_float_type (*)(void *, std::size_t, void *, void *)>;
  using store_callback_type = std::conditional_t<
      is_complex_v<OutValueType>,
      void (*)(void *, std::size_t, Kokkos::complex<out_float_type>, void *,
               void *),
      void (*)(void *, std::size_t, out_float_type, void *, void *)>;
  using store_element_type =
      std::conditional_t<is_complex_v<OutValueType>,
                         Kokkos::complex<out_float_type>, out_float_type>;

  //! Execution space
  ExecutionSpace m_exec_space;

  //! Number of input/output elements seen by the callbacks
  std::size_t m_in_size = 0, m_out_size = 0;

  //! fftw_alignment_of of the planning arrays, to be matched by work buffers
  int m_in_alignment = 0, m_out_alignment = 0;

#if defined(KOKKOSFFT_ENABLE_CALLBACK)
  load_callback_type m_load_callback   = nullptr;
  store_callback_type m_store_callback = nullptr;
  std::shared_ptr<void> m_load_params;
  std::shared_ptr<void> m_store_params;
#endif

 public:
  template <typename InScalarType, typename OutScalarType>
  ScopedFFTWPlan(const ExecutionSpace &exec_space, int rank, const int *n,
                 int howmany, InScalarType *in, const int *inembed, int istride,
                 int idist, OutScalarType *out, const int *onembed, int ostride,
                 int odist, Direction direction) {
    init_threads(exec_space);

    unsigned flags = FFTW_ESTIMATE;
    if constexpr (transform_kind == TransformKind::C2C) {
      auto sign =
          (direction == Direction::forward) ? FFTW_FORWARD : FFTW_BACKWARD;
      if constexpr (std::same_as<floating_point_type, float>) {
        m_plan =
            fftwf_plan_many_dft(rank, n, howmany, in, inembed, istride, idist,
                                out, onembed, ostride, odist, sign, flags);
      } else {
        m_plan =
            fftw_plan_many_dft(rank, n, howmany, in, inembed, istride, idist,
                               out, onembed, ostride, odist, sign, flags);
      }
    } else if constexpr (transform_kind == TransformKind::R2C) {
      if constexpr (std::same_as<floating_point_type, float>) {
        m_plan =
            fftwf_plan_many_dft_r2c(rank, n, howmany, in, inembed, istride,
                                    idist, out, onembed, ostride, odist, flags);
      } else {
        m_plan =
            fftw_plan_many_dft_r2c(rank, n, howmany, in, inembed, istride,
                                   idist, out, onembed, ostride, odist, flags);
      }
    } else if constexpr (transform_kind == TransformKind::C2R) {
      if constexpr (std::same_as<floating_point_type, float>) {
        m_plan =
            fftwf_plan_many_dft_c2r(rank, n, howmany, in, inembed, istride,
                                    idist, out, onembed, ostride, odist, flags);
      } else {
        m_plan =
            fftw_plan_many_dft_c2r(rank, n, howmany, in, inembed, istride,
                                   idist, out, onembed, ostride, odist, flags);
      }
    } else {
      static_assert(always_false_v<InValueType, OutValueType>,
                    "ScopedFFTWPlan: unsupported transform kind");
    }

    m_exec_space = exec_space;

    // Total number of input/output elements, seen by the callbacks as the
    // range of offsets. For R2C the complex output has n[rank-1]/2+1
    // elements along the transformed (last) dimension; for C2R it is
    // the complex input that does.
    std::size_t total = static_cast<std::size_t>(howmany);
    for (int i = 0; i < rank; ++i) {
      total *= static_cast<std::size_t>(n[i]);
    }
    const auto last_dim = static_cast<std::size_t>(n[rank - 1]);
    const auto half_dim = last_dim / 2 + 1;
    if constexpr (transform_kind == TransformKind::R2C) {
      m_in_size  = total;
      m_out_size = total / last_dim * half_dim;
    } else if constexpr (transform_kind == TransformKind::C2R) {
      m_out_size = total;
      m_in_size  = total / last_dim * half_dim;
    } else {
      m_in_size = m_out_size = total;
    }

    // Record the alignment of the planning arrays so that work buffers used
    // by the callback fallback can be given the same alignment (see
    // AlignedWorkBuffer).
    m_in_alignment = in ? fftw_alignment_of(reinterpret_cast<double *>(in)) : 0;
    m_out_alignment =
        out ? fftw_alignment_of(reinterpret_cast<double *>(out)) : 0;
  }

  ~ScopedFFTWPlan() noexcept {
    Kokkos::Profiling::ScopedRegion region("KokkosFFT::cleanup_plan[TPL_fftw]");
    if constexpr (std::same_as<floating_point_type, float>) {
      fftwf_destroy_plan(m_plan);
    } else {
      fftw_destroy_plan(m_plan);
    }
  }

  ScopedFFTWPlan()                                  = delete;
  ScopedFFTWPlan(const ScopedFFTWPlan &)            = delete;
  ScopedFFTWPlan &operator=(const ScopedFFTWPlan &) = delete;
  ScopedFFTWPlan &operator=(ScopedFFTWPlan &&)      = delete;
  ScopedFFTWPlan(ScopedFFTWPlan &&)                 = delete;

  plan_type plan() const noexcept { return m_plan; }

  /// \brief Return the workspace size in Byte
  /// For FFTW, we do not need to manage workspace separately
  /// \return the workspace size in Byte
  std::size_t workspace_size() const noexcept { return 0; }

  template <typename WorkViewType>
  void set_work_area(const WorkViewType & /*work*/) const {}

  /// \brief Attach a load or store callback to this plan, deduced from
  /// CallbackSymbolType (the kokkosfft alias, e.g. kokkosfftCallbackLoadR vs
  /// kokkosfftCallbackStoreR, already encodes which one it is).
  ///
  /// The callback is checked against the plan at compile time: it must be
  /// the alias matching the input (load callback) or the output (store
  /// callback) of the plan, in both data kind (real or complex) and
  /// precision. Each of load and store may be set at most once per plan.
  ///
  /// \tparam CallbackSymbolType The type of the callback symbol
  /// \tparam CallbackParamsType The type of the caller-provided params
  /// \param[in] callback_symbol The function pointer to the callback
  /// \param[in] params The callback parameters, copied into host memory
  /// owned by this ScopedFFTWPlan -- the caller never has to manage that
  /// memory themselves.
  ///
  /// \note When KOKKOSFFT_ENABLE_CALLBACK is off, calling this method fails
  /// to compile (static_assert) rather than silently doing nothing.
  ///
  /// \note \p params must always be a real struct, even if the callback
  /// itself never reads it. Passing nullptr fails to compile (static_assert).
  template <typename CallbackSymbolType, typename CallbackParamsType>
  void set_callback(const CallbackSymbolType &callback_symbol,
                    const CallbackParamsType &params) {
#if defined(KOKKOSFFT_ENABLE_CALLBACK)
    static_assert(!std::is_null_pointer_v<CallbackParamsType>,
                  "set_callback() requires a real params struct -- passing "
                  "nullptr is almost certainly not what you want");
    if constexpr (std::is_same_v<CallbackSymbolType, load_callback_type>) {
      KOKKOSFFT_THROW_IF(m_load_callback != nullptr,
                         "set_callback() may only set a load callback once per "
                         "plan");
      m_load_callback = callback_symbol;
      m_load_params   = std::make_shared<CallbackParamsType>(params);
    } else {
      static_assert(
          std::is_same_v<CallbackSymbolType, store_callback_type>,
          "set_callback(): unsupported callback type. Declare the callback "
          "with the kokkosfftCallback{Load,Store}{R,D,C,Z} aliases, matching "
          "the plan: a load callback takes the input data type (real for "
          "R2C/D2Z, complex otherwise) and a store callback the output data "
          "type (real for C2R/Z2D, complex otherwise), at the plan's "
          "precision; complex data are Kokkos::complex<T>, not the FFTW "
          "array type");
      KOKKOSFFT_THROW_IF(m_store_callback != nullptr,
                         "set_callback() may only set a store callback once "
                         "per plan");
      m_store_callback = callback_symbol;
      m_store_params   = std::make_shared<CallbackParamsType>(params);
    }
#else
    static_assert(std::is_void_v<CallbackSymbolType>,
                  "set_callback() requires KokkosFFT to be built with "
                  "-DKokkosFFT_ENABLE_CALLBACK=ON");
#endif
  }

#if defined(KOKKOSFFT_ENABLE_CALLBACK)
  /// \brief Run the FFTW execute function, wrapped by the load/store
  /// callbacks if any are set. The load callback runs as a separate
  /// Kokkos::parallel_for before the FFT and the store callback as another
  /// one after it; the callbacks are called with the index of the element in
  /// the contiguous buffer they process. For an out-of-place transform the
  /// FFT runs on work buffers (so the user's input is not modified by a load
  /// callback and keeps its previous contents where a store callback skips
  /// writes); for an in-place transform the callbacks are applied element by
  /// element on the user's own buffer, which needs no work buffer.
  template <typename InT, typename OutT, typename FFTWExecFn>
  void execute_with_callbacks(InT *idata, OutT *odata,
                              FFTWExecFn &&fftw_exec) const {
    const bool is_inplace = reinterpret_cast<const void *>(idata) ==
                            reinterpret_cast<const void *>(odata);
    InT *exec_idata  = idata;
    OutT *exec_odata = odata;
    AlignedWorkBuffer<InT> work_in;
    AlignedWorkBuffer<OutT> work_out;

    if (m_load_callback != nullptr) {
      if (is_inplace) {
        run_load_callback(idata, idata, m_in_size);
      } else {
        work_in.reset(m_in_size, m_in_alignment);
        run_load_callback(idata, work_in.data, m_in_size);
        exec_idata = work_in.data;
      }
    }

    if (m_store_callback != nullptr && !is_inplace) {
      work_out.reset(m_out_size, m_out_alignment);
      exec_odata = work_out.data;
    }

    fftw_exec(m_plan, exec_idata, exec_odata);

    if (m_store_callback != nullptr) {
      if (is_inplace) {
        run_store_callback(odata, odata, m_out_size);
      } else {
        run_store_callback(work_out.data, odata, m_out_size);
      }
    }
  }
#endif

 private:
#if defined(KOKKOSFFT_ENABLE_CALLBACK)
  // The callback data types (plain float/double or Kokkos::complex<T>) and
  // the FFTW data types (float/double or fftw*_complex, an array type) have
  // the same size (static_assert'ed above), so values are converted with a
  // byte copy, which also works for the array types.
  template <typename T>
  void run_load_callback(T *src, T *dst, std::size_t count) const {
    auto load    = m_load_callback;
    void *params = m_load_params.get();
    T *s         = src;
    T *d         = dst;
    Kokkos::parallel_for(
        "KokkosFFT::load_callback[TPL_fftw]",
        Kokkos::RangePolicy(m_exec_space, std::size_t(0), count),
        KOKKOS_LAMBDA(const std::size_t i) {
          auto value = load(s, i, params, nullptr);
          std::memcpy(&d[i], &value, sizeof(T));
        });
  }

  template <typename T>
  void run_store_callback(const T *src, T *dst, std::size_t count) const {
    auto store   = m_store_callback;
    void *params = m_store_params.get();
    const T *s   = src;
    T *d         = dst;
    Kokkos::parallel_for(
        "KokkosFFT::store_callback[TPL_fftw]",
        Kokkos::RangePolicy(m_exec_space, std::size_t(0), count),
        KOKKOS_LAMBDA(const std::size_t i) {
          store_element_type element;
          std::memcpy(&element, &s[i], sizeof(T));
          store(d, i, element, params, nullptr);
        });
  }
#endif

  void init_threads([[maybe_unused]] const ExecutionSpace &exec_space) {
#if defined(KOKKOS_ENABLE_OPENMP) || defined(KOKKOS_ENABLE_THREADS)
    if constexpr (std::same_as<ExecutionSpace,
                               Kokkos::DefaultHostExecutionSpace>) {
      int nthreads = exec_space.concurrency();

      if constexpr (std::same_as<floating_point_type, float>) {
        fftwf_init_threads();
        fftwf_plan_with_nthreads(nthreads);
      } else {
        fftw_init_threads();
        fftw_plan_with_nthreads(nthreads);
      }
    }
#endif
  }
};

}  // namespace Impl
}  // namespace KokkosFFT

#endif
