// SPDX-FileCopyrightText: (C) The Kokkos-FFT development team, see COPYRIGHT.md file
//
// SPDX-License-Identifier: MIT OR Apache-2.0 WITH LLVM-exception

#ifndef KOKKOSFFT_FFTW_TYPES_HPP
#define KOKKOSFFT_FFTW_TYPES_HPP

#include <concepts>
#include <fftw3.h>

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

/// \brief fftw_alignment_of of an array, in the units of the given
/// precision: float plans vectorize on floats, so their alignment is
/// measured by fftwf_alignment_of, double plans by fftw_alignment_of.
/// Both the plan creation and the execution-time alignment check measure
/// through this same function, so the verdict matches what the plan's
/// SIMD codelets assume.
///
/// \tparam FloatingPointType float or double, the precision of the plan
/// \param[in] ptr The array to measure; may not be null
/// \return The alignment of the array in the units of the given
/// precision; 0 means aligned
template <typename FloatingPointType>
int alignment_of(const void *ptr) {
  if constexpr (std::same_as<FloatingPointType, float>) {
    return fftwf_alignment_of(
        reinterpret_cast<float *>(const_cast<void *>(ptr)));
  } else {
    static_assert(std::same_as<FloatingPointType, double>,
                  "alignment_of: only float and double precisions are "
                  "supported by FFTW");
    return fftw_alignment_of(
        reinterpret_cast<double *>(const_cast<void *>(ptr)));
  }
}

#if defined(KOKKOSFFT_ENABLE_CALLBACK)
// The load/store passes of the callback fallback, as named functors and free
// functions rather than KOKKOS_LAMBDA member functions: nvcc rejects an
// extended __host__ __device__ lambda defined inside a member function with
// private or protected access in its class, and a KOKKOS_LAMBDA in a
// template instantiated in several translation units of one executable can
// hit the COMDAT merge issue described in #583. Being free functions also
// lets a future callback fallback for another backend (e.g. SYCL/oneMKL)
// reuse the same passes.
//
// The callback data types (plain float/double or Kokkos::complex<T>) and the
// FFTW data types (float/double or fftw*_complex) have the same size and
// alignment (static_assert'ed above), but they are unrelated C++ types and
// fftw*_complex is an array type (float[2]): it can neither be assigned to
// nor copy-constructed from, so a plain `dst[i] = value` between the two
// families does not compile. The buffers are therefore viewed through the
// callback's element type -- the same pointer reinterpretation the library
// already applies between View data and FFTW pointers (e.g. in
// Plan::execute_fft), guarded by the size/alignment static_asserts above.

/// \brief Load pass functor: element i of dst receives the load callback's
/// return value for offset i of src.
template <typename T, typename LoadCallbackType>
struct LoadCallbackFunctor {
  using value_type = std::invoke_result_t<LoadCallbackType, void *, std::size_t,
                                          void *, void *>;
  LoadCallbackType load;
  void *params;
  T *src;
  T *dst;

  KOKKOS_FUNCTION void operator()(const std::size_t i) const {
    reinterpret_cast<value_type *>(dst)[i] = load(src, i, params, nullptr);
  }
};

/// \brief The element type seen by a store callback: the third parameter of
/// the callback function pointer type (e.g. Kokkos::complex<float> for
/// kokkosfftCallbackStoreC).
template <typename StoreCallbackType>
struct store_callback_element_type {
  static_assert(sizeof(StoreCallbackType) == 0,
                "store_callback_element_type: not a store callback alias");
};

template <typename ReturnType, typename ElementType>
struct store_callback_element_type<ReturnType (*)(
    void *, std::size_t, ElementType, void *, void *)> {
  using type = ElementType;
};

template <typename StoreCallbackType>
using store_callback_element_type_t =
    typename store_callback_element_type<StoreCallbackType>::type;

/// \brief Store pass functor: the store callback receives element i of src
/// and writes (or skips) element i of dst.
template <typename T, typename StoreCallbackType>
struct StoreCallbackFunctor {
  using element_type = store_callback_element_type_t<StoreCallbackType>;
  StoreCallbackType store;
  void *params;
  const T *src;
  T *dst;

  KOKKOS_FUNCTION void operator()(const std::size_t i) const {
    store(dst, i, reinterpret_cast<const element_type *>(src)[i], params,
          nullptr);
  }
};

/// \brief Run the load callback of the fallback: element i of dst receives
/// the callback's return value for offset i of src.
///
/// \param[in] exec_space The execution space of the plan
/// \param[in] load The load callback function pointer
/// \param[in] params The caller info passed to the callback
/// \param[in] src The contiguous buffer whose offsets the callback sees
/// \param[out] dst The contiguous buffer receiving the loaded values
/// \param[in] count The number of elements to process
template <typename ExecutionSpace, typename T, typename LoadCallbackType>
void run_load_callback(const ExecutionSpace &exec_space, LoadCallbackType load,
                       void *params, T *src, T *dst, std::size_t count) {
  Kokkos::parallel_for(
      "KokkosFFT::load_callback[TPL_fftw]",
      Kokkos::RangePolicy(exec_space, std::size_t(0), count),
      LoadCallbackFunctor<T, LoadCallbackType>{load, params, src, dst});
}

/// \brief Run the store callback of the fallback: the callback receives
/// element i of src and writes (or skips) element i of dst.
///
/// \param[in] exec_space The execution space of the plan
/// \param[in] store The store callback function pointer
/// \param[in] params The caller info passed to the callback
/// \param[in] src The contiguous buffer holding the FFT result
/// \param[out] dst The contiguous buffer the callback writes to
/// \param[in] count The number of elements to process
template <typename ExecutionSpace, typename T, typename StoreCallbackType>
void run_store_callback(const ExecutionSpace &exec_space,
                        StoreCallbackType store, void *params, const T *src,
                        T *dst, std::size_t count) {
  Kokkos::parallel_for(
      "KokkosFFT::store_callback[TPL_fftw]",
      Kokkos::RangePolicy(exec_space, std::size_t(0), count),
      StoreCallbackFunctor<T, StoreCallbackType>{store, params, src, dst});
}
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

  //! fftw_alignment_of of the arrays used to create this plan, compared
  //! against the execution arrays by check_alignment()
  int m_in_alignment = 0, m_out_alignment = 0;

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

  //! Execution space
  ExecutionSpace m_exec_space;

  //! Number of input/output elements seen by the callbacks
  std::size_t m_in_size = 0, m_out_size = 0;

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

    // Record the alignment of the planning arrays: FFTW plans embed the
    // SIMD alignment of the arrays they are created on, and the new-array
    // execute functions require the arrays passed at execution time to be
    // as aligned (see check_alignment()).
    m_in_alignment  = in ? alignment_of<floating_point_type>(in) : 0;
    m_out_alignment = out ? alignment_of<floating_point_type>(out) : 0;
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

  /// \brief Check the FFTW alignment rule for the arrays about to be
  /// passed to the new-array execute functions, and throw a clear error
  /// instead of the undefined behaviour (measured to segfault) FFTW would
  /// otherwise give.
  ///
  /// FFTW plans embed the SIMD alignment of the arrays used to create
  /// them, and executing on less-aligned arrays is undefined. The
  /// opposite direction is safe: a plan created on misaligned arrays
  /// uses non-SIMD codelets and runs on arrays of any alignment. Only
  /// the crashing direction is rejected (see PR #572). Executing on
  /// null arrays (null Views) is rejected as well.
  ///
  /// \param[in] in The input array of the execution
  /// \param[in] out The output array of the execution
  void check_alignment(const void *in, const void *out) const {
    check_alignment_impl(m_in_alignment, in, "input");
    check_alignment_impl(m_out_alignment, out, "output");
  }

 private:
  /// \brief Check the alignment of one execution array against the
  /// alignment recorded for the corresponding planning array.
  ///
  /// Throw if the plan was created on a SIMD-aligned array but this
  /// execution array is less aligned, or if this execution array is
  /// null. The alignment is measured in the units of the plan's
  /// precision: float plans vectorize on floats, so their alignment is
  /// measured by fftwf_alignment_of, double plans by fftw_alignment_of
  /// (a 4-byte-shifted float array is misaligned yet invisible to the
  /// double-based measure). The recording in the constructor uses the
  /// same measure.
  ///
  /// \param[in] plan_alignment The alignment recorded for the planning
  /// array; 0 means aligned (also the convention for a null planning
  /// array, see #580)
  /// \param[in] ptr The execution array to check
  /// \param[in] which "input" or "output", for the error message
  /// \return None; throws std::runtime_error on violation
  void check_alignment_impl(int plan_alignment, const void *ptr,
                            const char *which) const {
    // a null array must be rejected
    KOKKOSFFT_THROW_IF(ptr == nullptr,
                       "plans cannot be executed on null Views");

    int exec_alignment = alignment_of<floating_point_type>(ptr);
    KOKKOSFFT_THROW_IF(
        plan_alignment == 0 && exec_alignment != 0,
        "executing an FFTW plan on a less aligned array than the one used "
        "to create it is not allowed: this plan was created on an aligned " +
            std::string(which) + " array (fftw_alignment_of == 0), but the " +
            "execution " + which +
            " array is misaligned (fftw_alignment_of == " +
            std::to_string(exec_alignment) + "). FFTW plans embed the SIMD " +
            "alignment of the planning arrays; reuse a plan only with Views " +
            "at least as aligned as those used to create it");
  }

 public:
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
  void set_callback([[maybe_unused]] const CallbackSymbolType &callback_symbol,
                    [[maybe_unused]] const CallbackParamsType &params) {
#if defined(KOKKOSFFT_ENABLE_CALLBACK)
    static_assert(!std::is_null_pointer_v<CallbackParamsType>,
                  "set_callback() requires a real params struct -- passing "
                  "nullptr is almost certainly not what you want");
    if constexpr (std::same_as<CallbackSymbolType, load_callback_type>) {
      KOKKOSFFT_THROW_IF(m_load_callback != nullptr,
                         "set_callback() may only set a load callback once per "
                         "plan");
      m_load_callback = callback_symbol;
      m_load_params   = std::make_shared<CallbackParamsType>(params);
    } else {
      static_assert(
          std::same_as<CallbackSymbolType, store_callback_type>,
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
  ///
  /// The work buffers are plain Kokkos Views: fresh Views are SIMD-aligned,
  /// and a plan created on misaligned arrays uses non-SIMD codelets and runs
  /// on arrays of any alignment (see check_alignment()), so no alignment
  /// matching is needed.
  template <typename InT, typename OutT, typename FFTWExecFn>
  void execute_with_callbacks(InT *idata, OutT *odata,
                              FFTWExecFn &&fftw_exec) const {
    const bool is_inplace = reinterpret_cast<const void *>(idata) ==
                            reinterpret_cast<const void *>(odata);
    InT *exec_idata  = idata;
    OutT *exec_odata = odata;
    // Allocated in the plan's execution space memory space, not the
    // default one: in dual (device + FFTW) builds the default memory space
    // is the device's, where FFTW cannot run.
    Kokkos::View<InValueType *, typename ExecutionSpace::memory_space> work_in;
    Kokkos::View<OutValueType *, typename ExecutionSpace::memory_space>
        work_out;

    if (m_load_callback != nullptr) {
      if (is_inplace) {
        run_load_callback(m_exec_space, m_load_callback, m_load_params.get(),
                          idata, idata, m_in_size);
      } else {
        work_in =
            Kokkos::View<InValueType *, typename ExecutionSpace::memory_space>(
                "work_in", m_in_size);
        auto *w = reinterpret_cast<InT *>(work_in.data());
        run_load_callback(m_exec_space, m_load_callback, m_load_params.get(),
                          idata, w, m_in_size);
        exec_idata = w;
      }
    }

    if (m_store_callback != nullptr && !is_inplace) {
      work_out =
          Kokkos::View<OutValueType *, typename ExecutionSpace::memory_space>(
              "work_out", m_out_size);
      exec_odata = reinterpret_cast<OutT *>(work_out.data());
    }

    fftw_exec(m_plan, exec_idata, exec_odata);

    if (m_store_callback != nullptr) {
      if (is_inplace) {
        run_store_callback(m_exec_space, m_store_callback, m_store_params.get(),
                           odata, odata, m_out_size);
      } else {
        run_store_callback(m_exec_space, m_store_callback, m_store_params.get(),
                           reinterpret_cast<OutT *>(work_out.data()), odata,
                           m_out_size);
      }
    }
  }
#endif

 private:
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
