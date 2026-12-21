// SPDX-FileCopyrightText: (C) The Kokkos-FFT development team, see COPYRIGHT.md file
//
// SPDX-License-Identifier: MIT OR Apache-2.0 WITH LLVM-exception

#include <gtest/gtest.h>
#include <algorithm>
#include <array>
#include <concepts>
#include <cstddef>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>
#include <Kokkos_Random.hpp>
#include "KokkosFFT_Container_Helpers.hpp"
#include "KokkosFFT_Mapping.hpp"
#include "KokkosFFT_Transform.hpp"
#include "KokkosFFT_Testing_Allclose.hpp"
#include "KokkosFFT_Testing_TypeCartesianProduct.hpp"
#include "Test_Utils.hpp"

namespace {
#if defined(KOKKOSFFT_HAS_DEVICE_TPL)
using execution_space = Kokkos::DefaultExecutionSpace;
#else
using execution_space = Kokkos::DefaultHostExecutionSpace;
#endif

template <std::size_t DIM>
using shape_type = KokkosFFT::shape_type<DIM>;

template <std::size_t DIM>
using axis_type = KokkosFFT::axis_type<DIM>;

// Constness of the input Views of the transforms
using input_constness = std::integer_sequence<bool, false>;

// Layouts first: the first type varies fastest, so the types keep the order
// (float, LayoutLeft), (float, LayoutRight), (double, LayoutLeft), ...
using test_types = KokkosFFT::Testing::make_cartesian_types<
    std::tuple<Kokkos::LayoutLeft, Kokkos::LayoutRight>,
    std::tuple<float, double>, input_constness>;

template <typename T>
struct TransformTest : public ::testing::Test {
  using layout_type                    = std::tuple_element_t<0, T>;
  using float_type                     = std::tuple_element_t<1, T>;
  static constexpr bool is_const_input = std::tuple_element_t<2, T>::value;
};

// Basically the same fixtures, used for labeling tests
template <typename T>
struct FFT1D : public TransformTest<T> {};

template <typename T>
struct FFT2D : public TransformTest<T> {};

template <typename T>
struct FFTND : public TransformTest<T> {};

// Generic checks

enum class TransformKind { c2c_forward, c2c_backward, r2c, c2r };

constexpr KokkosFFT::Direction direction_of(TransformKind kind) {
  return kind == TransformKind::c2c_forward || kind == TransformKind::r2c
             ? KokkosFFT::Direction::forward
             : KokkosFFT::Direction::backward;
}

const char* name_of(KokkosFFT::Normalization norm) {
  switch (norm) {
    case KokkosFFT::Normalization::forward: return "forward";
    case KokkosFFT::Normalization::backward: return "backward";
    case KokkosFFT::Normalization::ortho: return "ortho";
    case KokkosFFT::Normalization::none: return "none";
  }
  return "unknown";
}

/// \brief fft, ifft, rfft and irfft: the axis is an int, the shape is n
struct FFT1Api {
  static constexpr std::size_t dim                 = 1;
  static constexpr bool has_default_norm_with_axes = false;
  static axis_type<1> default_axes() { return {-1}; }

  template <TransformKind Kind, typename InViewType, typename OutViewType>
  static void transform(const execution_space& exec, const InViewType& in,
                        const OutViewType& out,
                        std::optional<KokkosFFT::Normalization> norm,
                        const axis_type<1>& axes, const shape_type<1>& s = {}) {
    const auto nrm = norm.value_or(KokkosFFT::Normalization::backward);
    const int axis = axes.at(0);
    // n is passed only if set: a std::optional built here gives a false
    // -Wmaybe-uninitialized with GCC 12 at -O3
    auto call = [&](auto... n) {
      if constexpr (Kind == TransformKind::c2c_forward) {
        KokkosFFT::fft(exec, in, out, nrm, axis, n...);
      } else if constexpr (Kind == TransformKind::c2c_backward) {
        KokkosFFT::ifft(exec, in, out, nrm, axis, n...);
      } else if constexpr (Kind == TransformKind::r2c) {
        KokkosFFT::rfft(exec, in, out, nrm, axis, n...);
      } else {
        KokkosFFT::irfft(exec, in, out, nrm, axis, n...);
      }
    };
    if (s.at(0) > 0) {
      call(s.at(0));
    } else {
      call();
    }
  }

  template <TransformKind Kind, typename InViewType, typename OutViewType>
  static void transform_default(const execution_space& exec,
                                const InViewType& in, const OutViewType& out) {
    if constexpr (Kind == TransformKind::c2c_forward) {
      KokkosFFT::fft(exec, in, out);
    } else if constexpr (Kind == TransformKind::c2c_backward) {
      KokkosFFT::ifft(exec, in, out);
    } else if constexpr (Kind == TransformKind::r2c) {
      KokkosFFT::rfft(exec, in, out);
    } else {
      KokkosFFT::irfft(exec, in, out);
    }
  }
};

/// \brief fft2, ifft2, rfft2 and irfft2
struct FFT2Api {
  static constexpr std::size_t dim                 = 2;
  static constexpr bool has_default_norm_with_axes = false;
  static axis_type<2> default_axes() { return {-2, -1}; }

  template <TransformKind Kind, typename InViewType, typename OutViewType>
  static void transform(const execution_space& exec, const InViewType& in,
                        const OutViewType& out,
                        std::optional<KokkosFFT::Normalization> norm,
                        const axis_type<2>& axes, const shape_type<2>& s = {}) {
    const auto nrm = norm.value_or(KokkosFFT::Normalization::backward);
    if constexpr (Kind == TransformKind::c2c_forward) {
      KokkosFFT::fft2(exec, in, out, nrm, axes, s);
    } else if constexpr (Kind == TransformKind::c2c_backward) {
      KokkosFFT::ifft2(exec, in, out, nrm, axes, s);
    } else if constexpr (Kind == TransformKind::r2c) {
      KokkosFFT::rfft2(exec, in, out, nrm, axes, s);
    } else {
      KokkosFFT::irfft2(exec, in, out, nrm, axes, s);
    }
  }

  template <TransformKind Kind, typename InViewType, typename OutViewType>
  static void transform_default(const execution_space& exec,
                                const InViewType& in, const OutViewType& out) {
    if constexpr (Kind == TransformKind::c2c_forward) {
      KokkosFFT::fft2(exec, in, out);
    } else if constexpr (Kind == TransformKind::c2c_backward) {
      KokkosFFT::ifft2(exec, in, out);
    } else if constexpr (Kind == TransformKind::r2c) {
      KokkosFFT::rfft2(exec, in, out);
    } else {
      KokkosFFT::irfft2(exec, in, out);
    }
  }
};

/// \brief fftn, ifftn, rfftn and irfftn on DIM axes
template <std::size_t DIM>
struct FFTNApi {
  static constexpr std::size_t dim                 = DIM;
  static constexpr bool has_default_norm_with_axes = true;
  static axis_type<DIM> default_axes() {
    axis_type<DIM> axes = {};
    for (std::size_t i = 0; i < DIM; i++) {
      axes.at(i) = static_cast<int>(i) - static_cast<int>(DIM);
    }
    return axes;
  }

  /// norm == std::nullopt: the default normalization (s must be empty)
  template <TransformKind Kind, typename InViewType, typename OutViewType>
  static void transform(const execution_space& exec, const InViewType& in,
                        const OutViewType& out,
                        std::optional<KokkosFFT::Normalization> norm,
                        const axis_type<DIM>& axes,
                        const shape_type<DIM>& s = {}) {
    if (!norm) {
      if constexpr (Kind == TransformKind::c2c_forward) {
        KokkosFFT::fftn(exec, in, out, axes);
      } else if constexpr (Kind == TransformKind::c2c_backward) {
        KokkosFFT::ifftn(exec, in, out, axes);
      } else if constexpr (Kind == TransformKind::r2c) {
        KokkosFFT::rfftn(exec, in, out, axes);
      } else {
        KokkosFFT::irfftn(exec, in, out, axes);
      }
      return;
    }
    if constexpr (Kind == TransformKind::c2c_forward) {
      KokkosFFT::fftn(exec, in, out, axes, *norm, s);
    } else if constexpr (Kind == TransformKind::c2c_backward) {
      KokkosFFT::ifftn(exec, in, out, axes, *norm, s);
    } else if constexpr (Kind == TransformKind::r2c) {
      KokkosFFT::rfftn(exec, in, out, axes, *norm, s);
    } else {
      KokkosFFT::irfftn(exec, in, out, axes, *norm, s);
    }
  }

  template <TransformKind Kind, typename InViewType, typename OutViewType>
  static void transform_default(const execution_space& exec,
                                const InViewType& in, const OutViewType& out) {
    if constexpr (Kind == TransformKind::c2c_forward) {
      KokkosFFT::fftn(exec, in, out);
    } else if constexpr (Kind == TransformKind::c2c_backward) {
      KokkosFFT::ifftn(exec, in, out);
    } else if constexpr (Kind == TransformKind::r2c) {
      KokkosFFT::rfftn(exec, in, out);
    } else {
      KokkosFFT::irfftn(exec, in, out);
    }
  }
};

/// \brief A new View with the same layout and values as view
template <typename ViewType>
auto copy_of(const ViewType& view) {
  typename ViewType::non_const_type copy(
      Kokkos::view_alloc(std::string(view.label()) + "_copy",
                         Kokkos::WithoutInitializing),
      view.layout());
  Kokkos::deep_copy(copy, view);
  return copy;
}

/// \brief Calls f with view as input, const if IsConst, and checks that a
/// const input is unchanged
template <bool IsConst, typename ViewType, typename F>
void with_input(const ViewType& view, F&& f) {
  auto input = as_input<IsConst>(view);
  if constexpr (IsConst) {
    InputGuard guard(input);
    f(input);
    guard.check_unchanged();
  } else {
    f(input);
  }
}

/// \brief A random input of the transform Kind: real for R2C, complex
/// otherwise; for C2R, with the complex extents of real_extents
template <TransformKind Kind, typename T, typename LayoutType, std::size_t Rank,
          std::size_t DIM>
auto make_random_input(const std::array<std::size_t, Rank>& real_extents,
                       const axis_type<DIM>& axes) {
  execution_space exec;
  Kokkos::Random_XorShift64_Pool<execution_space> random_pool(12345);
  if constexpr (Kind == TransformKind::r2c) {
    auto x = make_view<T, LayoutType, execution_space>("x", real_extents);
    Kokkos::fill_random(exec, x, random_pool, 1);
    exec.fence();
    return x;
  } else {
    const auto extents = Kind == TransformKind::c2r
                             ? r2c_extents(real_extents, axes)
                             : real_extents;
    auto x = make_view<Kokkos::complex<T>, LayoutType, execution_space>(
        "x", extents);
    const Kokkos::complex<T> z(1.0, 1.0);
    Kokkos::fill_random(exec, x, random_pool, z);
    exec.fence();
    return x;
  }
}

/// \brief The transform Kind along axes, as 1D transforms of the library
/// (backward normalization), the last axis first; in is not changed
///
/// \param real_extents [in]: Extents of the real side (the input of R2C, the
/// output of C2R), or of the input of C2C
template <TransformKind Kind, typename InViewType, std::size_t DIM>
auto reference_by_1d_transforms(
    const InViewType& in, const axis_type<DIM>& axes,
    const std::array<std::size_t, InViewType::rank()>& real_extents) {
  using value_type = typename InViewType::non_const_value_type;
  using T          = KokkosFFT::Impl::base_floating_point_type<value_type>;
  using layout     = typename InViewType::array_layout;
  constexpr bool is_real_transform =
      Kind == TransformKind::r2c || Kind == TransformKind::c2r;
  const auto backward = KokkosFFT::Normalization::backward;
  const auto complex_extents =
      is_real_transform ? r2c_extents(real_extents, axes) : real_extents;
  auto make_complex = [&]() {
    return make_view<Kokkos::complex<T>, layout, execution_space>(
        "ref", complex_extents);
  };

  execution_space exec;
  if constexpr (Kind == TransformKind::r2c) {
    auto current = make_complex();
    KokkosFFT::rfft(exec, copy_of(in), current, backward, axes.at(DIM - 1));
    for (std::size_t i = DIM - 1; i-- > 0;) {
      auto next = make_complex();
      KokkosFFT::fft(exec, current, next, backward, axes.at(i));
      current = next;
    }
    return current;
  } else {
    auto current = make_complex();
    Kokkos::deep_copy(current, in);
    if constexpr (Kind == TransformKind::c2r) {
      for (std::size_t i = 0; i + 1 < DIM; i++) {
        auto next = make_complex();
        KokkosFFT::ifft(exec, current, next, backward, axes.at(i));
        current = next;
      }
      auto out = make_view<T, layout, execution_space>("ref", real_extents);
      KokkosFFT::irfft(exec, current, out, backward, axes.at(DIM - 1));
      return out;
    } else {
      for (std::size_t i = DIM; i-- > 0;) {
        auto next = make_complex();
        if constexpr (Kind == TransformKind::c2c_forward) {
          KokkosFFT::fft(exec, current, next, backward, axes.at(i));
        } else {
          KokkosFFT::ifft(exec, current, next, backward, axes.at(i));
        }
        current = next;
      }
      return current;
    }
  }
}

/// \brief Runs the transform Kind of Api on in with each normalization and
/// compares each result, rescaled to the normalization ref_norm, with ref
///
/// The transform is called with the default arguments (when axes are the
/// default ones and s is empty), with the default normalization and given
/// axes (fftn family), and with the backward, ortho and forward
/// normalizations; with with_plan, also through one Plan executed with each
/// normalization. A const input is checked unchanged after each call; a
/// non-const one is restored.
///
/// \param in [in]: Input of the transform
/// \param ref [in]: Expected result with the normalization ref_norm
/// \param n [in]: Number of points of the transform (product of the logical
/// extents along axes)
template <bool IsConst, typename Api, TransformKind Kind, typename InViewType,
          typename RefViewType>
void check_normalizations(const InViewType& in, const RefViewType& ref,
                          KokkosFFT::Normalization ref_norm,
                          const axis_type<Api::dim>& axes,
                          const shape_type<Api::dim>& s, std::size_t n,
                          double atol, bool with_plan) {
  using value_type = typename RefViewType::non_const_value_type;
  using T          = KokkosFFT::Impl::base_floating_point_type<value_type>;
  using KokkosFFT::Normalization;
  constexpr auto direction = direction_of(Kind);
  const bool no_shape      = s == shape_type<Api::dim>{};

  execution_space exec;
  auto input = as_input<IsConst>(in);
  InputGuard guard(input);

  auto new_out = [&]() {
    return typename RefViewType::non_const_type("out", ref.layout());
  };
  auto check = [&](const auto& out, std::optional<Normalization> norm,
                   const char* how) {
    SCOPED_TRACE(::testing::Message() << how << ", normalization: "
                                      << (norm ? name_of(*norm) : "default"));
    guard.check_unchanged();
    const T factor =
        scale_for<T>(norm.value_or(Normalization::backward), n, direction) /
        scale_for<T>(ref_norm, n, direction);
    multiply(exec, out, factor);
    KOKKOSFFT_EXPECT_ALLCLOSE(out, ref, 1.e-5, atol);
    guard.restore();
  };

  if (axes == Api::default_axes() && no_shape) {
    auto out = new_out();
    Api::template transform_default<Kind>(exec, input, out);
    check(out, std::nullopt, "default arguments");
  }
  if constexpr (Api::has_default_norm_with_axes) {
    if (no_shape) {
      auto out = new_out();
      Api::template transform<Kind>(exec, input, out, std::nullopt, axes);
      check(out, std::nullopt, "axes");
    }
  }

  const std::array<Normalization, 3> norms = {
      Normalization::backward, Normalization::ortho, Normalization::forward};
  for (auto norm : norms) {
    auto out = new_out();
    Api::template transform<Kind>(exec, input, out, norm, axes, s);
    check(out, norm, "transform");
  }

  if (with_plan) {
    auto out = new_out();
    KokkosFFT::Plan plan(exec, input, out, direction, axes);
    KokkosFFT::execute(plan, input, out);
    check(out, std::nullopt, "plan");
    for (auto norm : norms) {
      auto out_norm = new_out();
      KokkosFFT::execute(plan, input, out_norm, norm);
      check(out_norm, norm, "plan");
    }
  }
}

/// \brief C2C forward then backward, and R2C then C2R round trips along axes
/// on a random input, compared with the input cropped or padded by offsets
///
/// \param offsets [in]: Change of the extents along axes, given to the
/// transforms as the shape; without offsets, no shape is given
template <bool IsConst, typename Api, typename T, typename LayoutType,
          std::size_t Rank, std::size_t DIM>
void check_round_trip(const std::array<std::size_t, Rank>& extents,
                      const axis_type<DIM>& axes,
                      const std::optional<std::array<int, DIM>>& offsets,
                      T atol) {
  SCOPED_TRACE(::testing::Message()
               << "axes = " << ::testing::PrintToString(axes) << ", offsets = "
               << (offsets ? ::testing::PrintToString(*offsets) : "none"));
  using complex_type = Kokkos::complex<T>;
  const auto norm    = KokkosFFT::Normalization::backward;
  const auto new_extents =
      offsets ? modified_extents(extents, axes, *offsets) : extents;
  const auto s = offsets ? extents_along(new_extents, axes) : shape_type<DIM>{};
  auto make_complex = [&](const std::string& label,
                          const std::array<std::size_t, Rank>& ext) {
    return make_view<complex_type, LayoutType, execution_space>(label, ext);
  };
  auto make_real = [&](const std::string& label) {
    return make_view<T, LayoutType, execution_space>(label, new_extents);
  };

  execution_space exec;
  const complex_type z(1.0, 1.0);
  Kokkos::Random_XorShift64_Pool<execution_space> random_pool(12345);
  auto x  = make_complex("x", extents);
  auto xr = make_real("xr");
  Kokkos::fill_random(exec, x, random_pool, z);
  Kokkos::fill_random(exec, xr, random_pool, 1);

  // The input cropped or padded; a copy, since the input may be overwritten
  auto ref_x  = make_complex("ref_x", new_extents);
  auto ref_xr = make_real("ref_xr");
  KokkosFFT::Impl::crop_or_pad(exec, x, ref_x);
  Kokkos::deep_copy(exec, ref_xr, xr);

  auto x_hat     = make_complex("x_hat", new_extents);
  auto inv_x_hat = make_complex("inv_x_hat", new_extents);
  with_input<IsConst>(x, [&](const auto& in) {
    Api::template transform<TransformKind::c2c_forward>(exec, in, x_hat, norm,
                                                        axes, s);
  });
  with_input<IsConst>(x_hat, [&](const auto& in) {
    Api::template transform<TransformKind::c2c_backward>(exec, in, inv_x_hat,
                                                         norm, axes, s);
  });
  KOKKOSFFT_EXPECT_ALLCLOSE(inv_x_hat, ref_x, 1.e-5, atol);

  auto xr_hat     = make_complex("xr_hat", r2c_extents(new_extents, axes));
  auto inv_xr_hat = make_real("inv_xr_hat");
  with_input<IsConst>(xr, [&](const auto& in) {
    Api::template transform<TransformKind::r2c>(exec, in, xr_hat, norm, axes,
                                                s);
  });
  with_input<IsConst>(xr_hat, [&](const auto& in) {
    Api::template transform<TransformKind::c2r>(exec, in, inv_xr_hat, norm,
                                                axes, s);
  });
  KOKKOSFFT_EXPECT_ALLCLOSE(inv_xr_hat, ref_xr, 1.e-5, atol);
  exec.fence();
}

/// \brief The transform Kind of Api along axes compared with the same
/// transform as 1D transforms of the library, for each normalization and
/// through a Plan
///
/// \param extents [in]: Extents of the real side (or of the C2C input)
template <bool IsConst, typename Api, TransformKind Kind, typename T,
          typename LayoutType, std::size_t Rank>
void check_reference(const std::array<std::size_t, Rank>& extents,
                     const axis_type<Api::dim>& axes, double atol) {
  SCOPED_TRACE(::testing::Message()
               << "axes = " << ::testing::PrintToString(axes));
  auto in  = make_random_input<Kind, T, LayoutType>(extents, axes);
  auto ref = reference_by_1d_transforms<Kind>(in, axes, extents);
  check_normalizations<IsConst, Api, Kind>(
      in, ref, KokkosFFT::Normalization::backward, axes, {},
      KokkosFFT::Impl::total_size(extents_along(extents, axes)), atol,
      /*with_plan=*/true);
}

/// \brief R2C and C2R transforms of Api along axes with the shapes n / 2, n
/// and 2 n on each axis: each normalization compared with no normalization
template <bool IsConst, typename Api, typename T, typename LayoutType,
          std::size_t Rank>
void check_shapes(const std::array<std::size_t, Rank>& extents,
                  const axis_type<Api::dim>& axes, T atol) {
  constexpr std::size_t DIM = Api::dim;
  using complex_type        = Kokkos::complex<T>;
  const auto none           = KokkosFFT::Normalization::none;

  execution_space exec;
  const complex_type z(1.0, 1.0);
  Kokkos::Random_XorShift64_Pool<execution_space> random_pool(12345);
  auto xr = make_view<T, LayoutType, execution_space>("xr", extents);
  auto x  = make_view<complex_type, LayoutType, execution_space>(
      "x", r2c_extents(extents, axes));
  Kokkos::fill_random(exec, xr, random_pool, 1.0);
  Kokkos::fill_random(exec, x, random_pool, z);
  exec.fence();

  const auto n_along = extents_along(extents, axes);
  const auto non_negative_axes =
      KokkosFFT::Impl::convert_negative_axes(axes, Rank);
  for (const auto& factors : crop_pad_offsets<DIM>()) {
    // -1: n / 2, 0: n, 1: 2 n
    shape_type<DIM> s  = {};
    auto shape_extents = extents;
    for (std::size_t i = 0; i < DIM; i++) {
      const auto n = n_along.at(i);
      s.at(i) = factors.at(i) < 0 ? n / 2 : (factors.at(i) == 0 ? n : 2 * n);
      shape_extents.at(non_negative_axes.at(i)) = s.at(i);
    }
    SCOPED_TRACE(::testing::Message()
                 << "shape = " << ::testing::PrintToString(s));

    auto outr_ref = make_view<complex_type, LayoutType, execution_space>(
        "outr_ref", r2c_extents(shape_extents, axes));
    Api::template transform<TransformKind::r2c>(exec, copy_of(xr), outr_ref,
                                                none, axes, s);
    check_normalizations<IsConst, Api, TransformKind::r2c>(
        xr, outr_ref, none, axes, s, KokkosFFT::Impl::total_size(s), atol,
        /*with_plan=*/false);

    auto out_ref =
        make_view<T, LayoutType, execution_space>("out_ref", shape_extents);
    Api::template transform<TransformKind::c2r>(exec, copy_of(x), out_ref, none,
                                                axes, s);
    check_normalizations<IsConst, Api, TransformKind::c2r>(
        x, out_ref, none, axes, s, KokkosFFT::Impl::total_size(s), atol,
        /*with_plan=*/false);
  }
}

/// \brief Batched 1D FFT along axis compared with the reference DFT for each
/// normalization, then the C2C and R2C round trips along axis
template <bool IsConst, typename T, typename LayoutType, std::size_t Rank>
void check_fft1_reference(const std::array<std::size_t, Rank>& extents,
                          int axis, T atol) {
  SCOPED_TRACE(::testing::Message() << "axis = " << axis);
  execution_space exec;
  auto x = make_random_input<TransformKind::c2c_forward, T, LayoutType>(
      extents, axis_type<1>{axis});
  auto ref = make_view<Kokkos::complex<T>, LayoutType, execution_space>(
      "ref", extents);
  reference_fft_along(exec, x, ref, axis, KokkosFFT::Direction::forward);
  check_normalizations<IsConst, FFT1Api, TransformKind::c2c_forward>(
      x, ref, KokkosFFT::Normalization::none, {axis}, {},
      extents_along(extents, axis_type<1>{axis}).at(0), atol,
      /*with_plan=*/false);
  check_round_trip<IsConst, FFT1Api, T, LayoutType, Rank, 1>(
      extents, {axis}, std::nullopt, atol);
}

/// \brief nb_trials sets of DIM distinct axes of a View of rank Rank, from a
/// fixed sequence of random permutations
template <std::size_t DIM, std::size_t Rank>
std::vector<axis_type<DIM>> random_axes(int nb_trials = 32) {
  axis_type<Rank> default_axes = {};
  for (std::size_t i = 0; i < Rank; i++) {
    default_axes.at(i) = static_cast<int>(i);
  }

  std::vector<axis_type<DIM>> list_of_axes;
  auto rng = std::default_random_engine{};
  for (int i = 0; i < nb_trials; i++) {
    auto tmp_axes = default_axes;
    std::shuffle(std::begin(tmp_axes), std::end(tmp_axes), rng);

    // pickup DIM elements only
    axis_type<DIM> trimmed_axes;
    std::copy(std::begin(tmp_axes) + Rank - DIM, std::end(tmp_axes),
              std::begin(trimmed_axes));
    list_of_axes.push_back(trimmed_axes);
  }
  return list_of_axes;
}

// Tests for 1D FFT
template <typename T, typename LayoutType>
void test_fft1_identity(T atol = 1.0e-12) {
  const int maxlen     = 32;
  using RealView1DType = Kokkos::View<T*, LayoutType, execution_space>;
  using ComplexView1DType =
      Kokkos::View<Kokkos::complex<T>*, LayoutType, execution_space>;
  execution_space exec;
  for (int i = 1; i < maxlen; i++) {
    ComplexView1DType a("a", i), a_ref("a_ref", i);
    ComplexView1DType a_hat("a_hat", i), inv_a_hat("inv_a_hat", i);

    // Used for Real transforms
    RealView1DType ar("ar", i), inv_ar_hat("inv_ar_hat", i),
        ar_ref("ar_ref", i);
    ComplexView1DType ar_hat("ar_hat", i / 2 + 1);

    const Kokkos::complex<T> z(1.0, 1.0);
    Kokkos::Random_XorShift64_Pool<execution_space> random_pool(/*seed=*/12345);
    Kokkos::fill_random(exec, a, random_pool, z);
    Kokkos::fill_random(exec, ar, random_pool, 1.0);
    exec.fence();

    Kokkos::deep_copy(a_ref, a);
    Kokkos::deep_copy(ar_ref, ar);

    KokkosFFT::fft(exec, a, a_hat);
    KokkosFFT::ifft(exec, a_hat, inv_a_hat);

    KokkosFFT::rfft(exec, ar, ar_hat);
    KokkosFFT::irfft(exec, ar_hat, inv_ar_hat);

    KOKKOSFFT_EXPECT_ALLCLOSE(inv_a_hat, a_ref, 1.e-5, atol);
    KOKKOSFFT_EXPECT_ALLCLOSE(inv_ar_hat, ar_ref, 1.e-5, atol);
    exec.fence();
  }
}

template <typename T, typename LayoutType>
void test_fft1_identity_inplace(T atol = 1.0e-12) {
  const int maxlen     = 32;
  using RealView1DType = Kokkos::View<T*, LayoutType, execution_space>;
  using ComplexView1DType =
      Kokkos::View<Kokkos::complex<T>*, LayoutType, execution_space>;
  execution_space exec;
  for (int i = 1; i < maxlen; i++) {
    ComplexView1DType a("a", i), a_ref("a_ref", i);
    ComplexView1DType a_hat(a.data(), i), inv_a_hat(a.data(), i);

    // Used for Real transforms
    ComplexView1DType ar_hat("ar_hat", i / 2 + 1);
    RealView1DType ar(reinterpret_cast<T*>(ar_hat.data()), i),
        inv_ar_hat(reinterpret_cast<T*>(ar_hat.data()), i);
    RealView1DType ar_ref("ar_ref", i);

    const Kokkos::complex<T> z(1.0, 1.0);
    Kokkos::Random_XorShift64_Pool<execution_space> random_pool(/*seed=*/12345);
    Kokkos::fill_random(exec, a, random_pool, z);
    Kokkos::fill_random(exec, ar, random_pool, 1.0);
    exec.fence();

    Kokkos::deep_copy(a_ref, a);
    Kokkos::deep_copy(ar_ref, ar);

    KokkosFFT::fft(exec, a, a_hat);
    KokkosFFT::ifft(exec, a_hat, inv_a_hat);

    KokkosFFT::rfft(exec, ar, ar_hat);
    KokkosFFT::irfft(exec, ar_hat, inv_ar_hat);

    exec.fence();

    KOKKOSFFT_EXPECT_ALLCLOSE(inv_a_hat, a_ref, 1.e-5, atol);
    KOKKOSFFT_EXPECT_ALLCLOSE(inv_ar_hat, ar_ref, 1.e-5, atol);

    // Create a plan for inplace transform
    Kokkos::deep_copy(a_ref, a);
    Kokkos::deep_copy(ar_ref, ar);

    int axis = -1;
    KokkosFFT::Plan fft_plan(exec, a, a_hat, KokkosFFT::Direction::forward,
                             axis);
    KokkosFFT::execute(fft_plan, a, a_hat);

    KokkosFFT::Plan ifft_plan(exec, a_hat, inv_a_hat,
                              KokkosFFT::Direction::backward, axis);
    KokkosFFT::execute(ifft_plan, a_hat, inv_a_hat);

    KokkosFFT::Plan rfft_plan(exec, ar, ar_hat, KokkosFFT::Direction::forward,
                              axis);
    KokkosFFT::execute(rfft_plan, ar, ar_hat);

    KokkosFFT::Plan irfft_plan(exec, ar_hat, inv_ar_hat,
                               KokkosFFT::Direction::backward, axis);
    KokkosFFT::execute(irfft_plan, ar_hat, inv_ar_hat);

    KOKKOSFFT_EXPECT_ALLCLOSE(inv_a_hat, a_ref, 1.e-5, atol);
    KOKKOSFFT_EXPECT_ALLCLOSE(inv_ar_hat, ar_ref, 1.e-5, atol);

    // inplace Plan cannot be reused for out-of-place case
    ComplexView1DType a_hat_out("a_hat_out", i),
        inv_a_hat_out("inv_a_hat_out", i);

    RealView1DType inv_ar_hat_out("inv_ar_hat_out", i);
    ComplexView1DType ar_hat_out("ar_hat_out", i / 2 + 1);

    EXPECT_THROW(KokkosFFT::execute(fft_plan, a, a_hat_out),
                 std::runtime_error);
    EXPECT_THROW(KokkosFFT::execute(ifft_plan, a_hat_out, inv_a_hat_out),
                 std::runtime_error);
    EXPECT_THROW(KokkosFFT::execute(rfft_plan, ar, ar_hat_out),
                 std::runtime_error);
    EXPECT_THROW(KokkosFFT::execute(irfft_plan, ar_hat_out, inv_ar_hat_out),
                 std::runtime_error);
    exec.fence();
  }
}

template <typename T, typename LayoutType>
void test_fft1_identity_reuse_plan(T atol = 1.0e-12) {
  const int maxlen     = 32;
  using RealView1DType = Kokkos::View<T*, LayoutType, execution_space>;
  using ComplexView1DType =
      Kokkos::View<Kokkos::complex<T>*, LayoutType, execution_space>;
  execution_space exec;
  for (int i = 1; i < maxlen; i++) {
    ComplexView1DType a("a", i), a_ref("a_ref", i);
    ComplexView1DType a_hat("a_hat", i), inv_a_hat("inv_a_hat", i);

    // Used for Real transforms
    RealView1DType ar("ar", i), inv_ar_hat("inv_ar_hat", i),
        ar_ref("ar_ref", i);
    ComplexView1DType ar_hat("ar_hat", i / 2 + 1);

    const Kokkos::complex<T> z(1.0, 1.0);
    Kokkos::Random_XorShift64_Pool<execution_space> random_pool(/*seed=*/12345);
    Kokkos::fill_random(exec, a, random_pool, z);
    Kokkos::fill_random(exec, ar, random_pool, 1.0);
    exec.fence();

    Kokkos::deep_copy(a_ref, a);
    Kokkos::deep_copy(ar_ref, ar);

    int axis = -1;
    KokkosFFT::Plan fft_plan(exec, a, a_hat, KokkosFFT::Direction::forward,
                             axis);
    KokkosFFT::execute(fft_plan, a, a_hat);

    KokkosFFT::Plan ifft_plan(exec, a_hat, inv_a_hat,
                              KokkosFFT::Direction::backward, axis);
    KokkosFFT::execute(ifft_plan, a_hat, inv_a_hat);

    KokkosFFT::Plan rfft_plan(exec, ar, ar_hat, KokkosFFT::Direction::forward,
                              axis);
    KokkosFFT::execute(rfft_plan, ar, ar_hat);

    KokkosFFT::Plan irfft_plan(exec, ar_hat, inv_ar_hat,
                               KokkosFFT::Direction::backward, axis);
    KokkosFFT::execute(irfft_plan, ar_hat, inv_ar_hat);
    exec.fence();

    KOKKOSFFT_EXPECT_ALLCLOSE(inv_a_hat, a_ref, 1.e-5, atol);
    KOKKOSFFT_EXPECT_ALLCLOSE(inv_ar_hat, ar_ref, 1.e-5, atol);
    exec.fence();
  }

  ComplexView1DType a("a", maxlen), a_ref("a_ref", maxlen);
  ComplexView1DType a_hat("a_hat", maxlen), inv_a_hat("inv_a_hat", maxlen);

  // Used for Real transforms
  RealView1DType ar("ar", maxlen), inv_ar_hat("inv_ar_hat", maxlen),
      ar_ref("ar_ref", maxlen);
  ComplexView1DType ar_hat("ar_hat", maxlen / 2 + 1);

  const Kokkos::complex<T> z(1.0, 1.0);
  Kokkos::Random_XorShift64_Pool<execution_space> random_pool(/*seed=*/12345);
  Kokkos::fill_random(exec, a, random_pool, z);
  Kokkos::fill_random(exec, ar, random_pool, 1.0);
  exec.fence();

  Kokkos::deep_copy(a_ref, a);
  Kokkos::deep_copy(ar_ref, ar);

  // Create correct plans
  int axis = -1;
  KokkosFFT::Plan fft_plan(exec, a, a_hat, KokkosFFT::Direction::forward, axis);

  KokkosFFT::Plan ifft_plan(exec, a_hat, inv_a_hat,
                            KokkosFFT::Direction::backward, axis);

  KokkosFFT::Plan rfft_plan(exec, ar, ar_hat, KokkosFFT::Direction::forward,
                            axis);

  KokkosFFT::Plan irfft_plan(exec, ar_hat, inv_ar_hat,
                             KokkosFFT::Direction::backward, axis);

  // Check if errors are correctly raised against wrong extents
  const int maxlen_wrong = 32 * 2;
  ComplexView1DType a_wrong("a_wrong", maxlen_wrong),
      inv_a_hat_wrong("inv_a_hat_wrong", maxlen_wrong);
  ComplexView1DType a_hat_wrong("a_hat_wrong", maxlen_wrong),
      ar_hat_wrong("ar_hat_wrong", maxlen_wrong / 2 + 1);
  RealView1DType ar_wrong("ar_wrong", maxlen_wrong),
      inv_ar_hat_wrong("inv_ar_hat_wrong", maxlen_wrong);

  // fft
  // With incorrect input shape
  EXPECT_THROW(KokkosFFT::execute(fft_plan, a_wrong, a_hat,
                                  KokkosFFT::Normalization::backward),
               std::runtime_error);

  // With incorrect output shape
  EXPECT_THROW(KokkosFFT::execute(fft_plan, a, a_hat_wrong,
                                  KokkosFFT::Normalization::backward),
               std::runtime_error);

  // ifft
  // With incorrect input shape
  EXPECT_THROW(KokkosFFT::execute(ifft_plan, a_hat_wrong, inv_a_hat,
                                  KokkosFFT::Normalization::backward),
               std::runtime_error);

  // With incorrect output shape
  EXPECT_THROW(KokkosFFT::execute(ifft_plan, a_hat, inv_a_hat_wrong,
                                  KokkosFFT::Normalization::backward),
               std::runtime_error);

  // rfft
  // With incorrect input shape
  EXPECT_THROW(KokkosFFT::execute(rfft_plan, ar_wrong, ar_hat,
                                  KokkosFFT::Normalization::backward),
               std::runtime_error);

  // With incorrect output shape
  EXPECT_THROW(KokkosFFT::execute(rfft_plan, ar, ar_hat_wrong,
                                  KokkosFFT::Normalization::backward),
               std::runtime_error);

  // irfft
  // With incorrect input shape
  EXPECT_THROW(KokkosFFT::execute(irfft_plan, ar_hat_wrong, inv_ar_hat,
                                  KokkosFFT::Normalization::backward),
               std::runtime_error);

  // With incorrect output shape
  EXPECT_THROW(KokkosFFT::execute(irfft_plan, ar_hat, inv_ar_hat_wrong,
                                  KokkosFFT::Normalization::backward),
               std::runtime_error);
}

// Tests for 1D FFT
template <bool IsConst, typename T, typename LayoutType>
void test_fft1_1dfft_1dview() {
  const std::size_t len = 30;
  using RealView1DType  = Kokkos::View<T*, LayoutType, execution_space>;
  using ComplexView1DType =
      Kokkos::View<Kokkos::complex<T>*, LayoutType, execution_space>;

  execution_space exec;
  auto x = make_random_input<TransformKind::c2c_forward, T, LayoutType>(
      std::array<std::size_t, 1>{len}, axis_type<1>{-1});
  ComplexView1DType ref("ref", len);
  reference_fft_along(exec, x, ref, -1, KokkosFFT::Direction::forward);
  check_normalizations<IsConst, FFT1Api, TransformKind::c2c_forward>(
      x, ref, KokkosFFT::Normalization::none, {-1}, {}, len, 1.e-6,
      /*with_plan=*/false);

  // Analytical tests with real signal
  const int len_sig = 6;
  RealView1DType signal("signal", len_sig);
  ComplexView1DType signal_out("signal_out", len_sig),
      ref_signal("ref_signal", len_sig);

  auto h_signal                 = Kokkos::create_mirror_view(signal);
  auto h_ref_signal             = Kokkos::create_mirror_view(ref_signal);
  std::vector<T> signal_val     = {1.0, 2.0, 3.0, 4.0, 3.0, 2.0};
  std::vector<T> ref_signal_val = {15.0, -4.0, 0.0, -1.0, 0.0, -4.0};
  for (std::size_t i = 0; i < signal_val.size(); i++) {
    h_signal(i) = signal_val.at(i);
  }
  for (std::size_t i = 0; i < ref_signal_val.size(); i++) {
    h_ref_signal(i) = ref_signal_val.at(i);
  }

  Kokkos::deep_copy(signal, h_signal);
  Kokkos::deep_copy(ref_signal, h_ref_signal);

  KokkosFFT::fft(exec, signal, signal_out);
  KOKKOSFFT_EXPECT_ALLCLOSE(signal_out, ref_signal, 1.e-5, 1.e-6);
  exec.fence();
}

template <bool IsConst, typename T, typename LayoutType>
void test_fft1_1difft_1dview() {
  const std::size_t len = 30;
  execution_space exec;
  auto x = make_random_input<TransformKind::c2c_backward, T, LayoutType>(
      std::array<std::size_t, 1>{len}, axis_type<1>{-1});
  Kokkos::View<Kokkos::complex<T>*, LayoutType, execution_space> ref("ref",
                                                                     len);
  reference_fft_along(exec, x, ref, -1, KokkosFFT::Direction::backward);
  check_normalizations<IsConst, FFT1Api, TransformKind::c2c_backward>(
      x, ref, KokkosFFT::Normalization::none, {-1}, {}, len, 1.e-6,
      /*with_plan=*/false);
}

template <typename T, typename LayoutType>
void test_fft1_1dhfft_1dview() {
  const int len_herm = 16, len = len_herm * 2 - 2;
  using RealView1DType = Kokkos::View<T*, LayoutType, execution_space>;
  using ComplexView1DType =
      Kokkos::View<Kokkos::complex<T>*, LayoutType, execution_space>;
  using ConstComplexView1DType =
      Kokkos::View<const Kokkos::complex<T>*, LayoutType, execution_space>;

  ComplexView1DType x_herm("x_herm", len_herm),
      x_herm_ref("x_herm_ref", len_herm);
  ComplexView1DType x("x", len), ref("ref", len);
  RealView1DType out("out", len);
  RealView1DType out_b("out_b", len), out_o("out_o", len), out_f("out_f", len);

  // Analytical tests with real signal
  const int len_sig = 6;
  RealView1DType signal("signal", len_sig / 2 + 1),
      signal_out("signal_out", len_sig), ref_signal("ref_signal", len_sig);

  execution_space exec;
  const Kokkos::complex<T> z(1.0, 1.0);
  Kokkos::Random_XorShift64_Pool<execution_space> random_pool(12345);
  Kokkos::fill_random(exec, x_herm, random_pool, z);
  exec.fence();

  auto h_x          = Kokkos::create_mirror_view(x);
  auto h_x_herm     = Kokkos::create_mirror_view(x_herm);
  auto h_signal     = Kokkos::create_mirror_view(signal);
  auto h_ref_signal = Kokkos::create_mirror_view(ref_signal);
  Kokkos::deep_copy(h_x_herm, x_herm);

  auto last      = h_x_herm.extent(0) - 1;
  h_x_herm(0)    = h_x_herm(0).real();
  h_x_herm(last) = h_x_herm(last).real();

  for (int i = 0; i < len_herm; i++) {
    h_x(i) = h_x_herm(i);
  }

  // h_x_herm(last-1), h_x_herm(last-2), ..., h_x_herm(1)
  for (int i = last - 1; i > 0; i--) {
    h_x(len - i) = Kokkos::conj(h_x_herm(i));
  }

  // For analytical tests
  std::vector<T> signal_val     = {1.0, 2.0, 3.0, 4.0};
  std::vector<T> ref_signal_val = {15.0, -4.0, 0.0, -1.0, 0.0, -4.0};
  for (std::size_t i = 0; i < signal_val.size(); i++) {
    h_signal(i) = signal_val.at(i);
  }
  for (std::size_t i = 0; i < ref_signal_val.size(); i++) {
    h_ref_signal(i) = ref_signal_val.at(i);
  }

  Kokkos::deep_copy(x_herm, h_x_herm);
  Kokkos::deep_copy(x_herm_ref, h_x_herm);
  Kokkos::deep_copy(x, h_x);
  Kokkos::deep_copy(signal, h_signal);
  Kokkos::deep_copy(ref_signal, h_ref_signal);

  KokkosFFT::fft(exec, x, ref);
  Kokkos::deep_copy(x_herm, x_herm_ref);

  // The FFT of a Hermitian signal is real: compare hfft against its real part
  RealView1DType ref_real("ref_real", len);
  auto h_ref = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), ref);
  auto h_ref_real = Kokkos::create_mirror_view(ref_real);
  for (int i = 0; i < len; i++) {
    h_ref_real(i) = h_ref(i).real();
  }
  Kokkos::deep_copy(ref_real, h_ref_real);

  // Testing for const Views
  ConstComplexView1DType x_herm_const = x_herm;

  // Check if the input is unchanged
  T eps = std::numeric_limits<T>::epsilon() * 10;
  KokkosFFT::hfft(exec, x_herm_const, out);
  KOKKOSFFT_ASSERT_ALLCLOSE(x_herm_const, x_herm_ref, eps, eps);
  KokkosFFT::hfft(exec, x_herm_const, out_b,
                  KokkosFFT::Normalization::backward);
  KOKKOSFFT_ASSERT_ALLCLOSE(x_herm_const, x_herm_ref, eps, eps);
  KokkosFFT::hfft(exec, x_herm_const, out_o, KokkosFFT::Normalization::ortho);
  KOKKOSFFT_ASSERT_ALLCLOSE(x_herm_const, x_herm_ref, eps, eps);
  KokkosFFT::hfft(exec, x_herm_const, out_f, KokkosFFT::Normalization::forward);
  KOKKOSFFT_EXPECT_ALLCLOSE(x_herm_const, x_herm_ref, eps, eps);

  multiply(exec, out_o, Kokkos::sqrt(static_cast<T>(len)));
  multiply(exec, out_f, static_cast<T>(len));

  KOKKOSFFT_EXPECT_ALLCLOSE(out, ref_real, 1.e-5, 1.e-6);
  KOKKOSFFT_EXPECT_ALLCLOSE(out_b, out, 1.e-5, 1.e-6);
  KOKKOSFFT_EXPECT_ALLCLOSE(out_o, out, 1.e-5, 1.e-6);
  KOKKOSFFT_EXPECT_ALLCLOSE(out_f, out, 1.e-5, 1.e-6);

  // Testing for non-const Views, input can be overwritten
  KokkosFFT::hfft(exec, x_herm, out);

  Kokkos::deep_copy(x_herm, x_herm_ref);
  KokkosFFT::hfft(exec, x_herm, out_b, KokkosFFT::Normalization::backward);

  Kokkos::deep_copy(x_herm, x_herm_ref);
  KokkosFFT::hfft(exec, x_herm, out_o, KokkosFFT::Normalization::ortho);

  Kokkos::deep_copy(x_herm, x_herm_ref);
  KokkosFFT::hfft(exec, x_herm, out_f, KokkosFFT::Normalization::forward);

  multiply(exec, out_o, Kokkos::sqrt(static_cast<T>(len)));
  multiply(exec, out_f, static_cast<T>(len));

  KOKKOSFFT_EXPECT_ALLCLOSE(out, ref_real, 1.e-5, 1.e-6);
  KOKKOSFFT_EXPECT_ALLCLOSE(out_b, out, 1.e-5, 1.e-6);
  KOKKOSFFT_EXPECT_ALLCLOSE(out_o, out, 1.e-5, 1.e-6);
  KOKKOSFFT_EXPECT_ALLCLOSE(out_f, out, 1.e-5, 1.e-6);
  exec.fence();

  // Analytical tests
  KokkosFFT::hfft(exec, signal, signal_out);
  KOKKOSFFT_EXPECT_ALLCLOSE(signal_out, ref_signal, 1.e-5, 1.e-6);
  exec.fence();
}

template <typename T, typename LayoutType>
void test_fft1_1dihfft_1dview() {
  const int len_herm = 16, len = len_herm * 2 - 2;
  using RealView1DType = Kokkos::View<T*, LayoutType, execution_space>;
  using ComplexView1DType =
      Kokkos::View<Kokkos::complex<T>*, LayoutType, execution_space>;

  ComplexView1DType x_herm("x_herm", len_herm),
      x_herm_ref("x_herm_ref", len_herm);
  RealView1DType out1("out1", len);
  RealView1DType out1_b("out1_b", len), out1_o("out1_o", len),
      out1_f("out1_f", len);
  ComplexView1DType out2("out2", len_herm), out2_b("out2_b", len_herm),
      out2_o("out2_o", len_herm), out2_f("out2_f", len_herm);

  execution_space exec;
  const Kokkos::complex<T> z(1.0, 1.0);
  Kokkos::Random_XorShift64_Pool<execution_space> random_pool(12345);
  Kokkos::fill_random(exec, x_herm, random_pool, z);
  exec.fence();

  auto h_x_herm = Kokkos::create_mirror_view(x_herm);
  Kokkos::deep_copy(h_x_herm, x_herm);

  auto last      = h_x_herm.extent(0) - 1;
  h_x_herm(0)    = h_x_herm(0).real();
  h_x_herm(last) = h_x_herm(last).real();

  Kokkos::deep_copy(x_herm, h_x_herm);
  Kokkos::deep_copy(x_herm_ref, h_x_herm);

  Kokkos::deep_copy(x_herm, x_herm_ref);
  KokkosFFT::hfft(exec, x_herm,
                  out1);  // default: KokkosFFT::Normalization::backward
  KokkosFFT::ihfft(exec, out1,
                   out2);  // default: KokkosFFT::Normalization::backward

  Kokkos::deep_copy(x_herm, x_herm_ref);
  KokkosFFT::hfft(exec, x_herm, out1_b, KokkosFFT::Normalization::backward);
  KokkosFFT::ihfft(exec, out1_b, out2_b, KokkosFFT::Normalization::backward);

  Kokkos::deep_copy(x_herm, x_herm_ref);
  KokkosFFT::hfft(exec, x_herm, out1_o, KokkosFFT::Normalization::ortho);
  KokkosFFT::ihfft(exec, out1_o, out2_o, KokkosFFT::Normalization::ortho);

  Kokkos::deep_copy(x_herm, x_herm_ref);
  KokkosFFT::hfft(exec, x_herm, out1_f, KokkosFFT::Normalization::forward);
  KokkosFFT::ihfft(exec, out1_f, out2_f, KokkosFFT::Normalization::forward);

  KOKKOSFFT_EXPECT_ALLCLOSE(out2, x_herm_ref, 1.e-5, 1.e-6);
  KOKKOSFFT_EXPECT_ALLCLOSE(out2_b, x_herm_ref, 1.e-5, 1.e-6);
  KOKKOSFFT_EXPECT_ALLCLOSE(out2_o, x_herm_ref, 1.e-5, 1.e-6);
  KOKKOSFFT_EXPECT_ALLCLOSE(out2_f, x_herm_ref, 1.e-5, 1.e-6);
}

/// \brief Batched 1D FFT on a View of rank Rank along each axis, compared with
/// the reference DFT
template <bool IsConst, typename T, typename LayoutType, std::size_t Rank>
void test_fft1_reference(const std::array<std::size_t, Rank>& extents, T atol) {
  for (const auto& axes : ordered_axes<1, Rank>()) {
    check_fft1_reference<IsConst, T, LayoutType>(extents, axes.at(0), atol);
  }
}

/// \brief Round trips of the transforms of Api on a View of rank Rank, for all
/// the axes and with the extents cropped, unchanged or padded along them
template <bool IsConst, typename Api, typename T, typename LayoutType,
          std::size_t Rank>
void test_round_trip(const std::array<std::size_t, Rank>& extents, T atol) {
  constexpr std::size_t DIM = Api::dim;
  for (const auto& axes : ordered_axes<DIM, Rank>()) {
    for (const auto& offsets : crop_pad_offsets<DIM>()) {
      check_round_trip<IsConst, Api, T, LayoutType, Rank, DIM>(extents, axes,
                                                               offsets, atol);
    }
  }
}

/// \brief Round trips of the 3D transforms (fftn) on a View of rank Rank for
/// the given axes, without shape
template <bool IsConst, typename T, typename LayoutType, std::size_t Rank>
void test_fftn_round_trip(const std::array<std::size_t, Rank>& extents,
                          const std::vector<axis_type<3>>& list_of_axes,
                          T atol) {
  for (const auto& axes : list_of_axes) {
    check_round_trip<IsConst, FFTNApi<3>, T, LayoutType, Rank, 3>(
        extents, axes, std::nullopt, atol);
  }
}

// Tests for FFT2
template <typename T, typename LayoutType>
void test_fft2_2dfft_2dview_inplace(T atol) {
  const int n0 = 4, n1 = 6;
  using RealView2DType = Kokkos::View<T**, LayoutType, execution_space>;
  using ComplexView2DType =
      Kokkos::View<Kokkos::complex<T>**, LayoutType, execution_space>;

  ComplexView2DType x("x", n0, n1), x_ref("x_ref", n0, n1);
  ComplexView2DType x_hat(x.data(), n0, n1), inv_x_hat(x.data(), n0, n1);

  // Used for real transforms
  ComplexView2DType xr_hat("xr_hat", n0, n1 / 2 + 1),
      xr_hat_ref("xr_hat_ref", n0, n1 / 2 + 1);
  RealView2DType xr_ref("xr_ref", n0, n1),
      inv_xr_hat_unpadded("inv_xr_hat_unpadded", n0, n1),
      inv_xr_hat_ref("inv_xr_hat_ref", n0, n1);

  // Unmanaged views for in-place transforms
  RealView2DType xr(reinterpret_cast<T*>(xr_hat.data()), n0, n1),
      inv_xr_hat(reinterpret_cast<T*>(xr_hat.data()), n0, n1);
  RealView2DType xr_padded(reinterpret_cast<T*>(xr_hat.data()), n0,
                           (n1 / 2 + 1) * 2),
      inv_xr_hat_padded(reinterpret_cast<T*>(xr_hat.data()), n0,
                        (n1 / 2 + 1) * 2);

  // Initialize xr_hat through xr_padded
  auto sub_xr_padded =
      Kokkos::subview(xr_padded, Kokkos::ALL, Kokkos::pair<int, int>(0, n1));

  execution_space exec;
  const Kokkos::complex<T> z(1.0, 1.0);
  Kokkos::Random_XorShift64_Pool<execution_space> random_pool(12345);
  Kokkos::fill_random(exec, xr_ref, random_pool, 1.0);
  Kokkos::fill_random(exec, x, random_pool, z);
  exec.fence();

  Kokkos::deep_copy(sub_xr_padded, xr_ref);
  Kokkos::deep_copy(x_ref, x);

  using axes_type = KokkosFFT::axis_type<2>;
  axes_type axes  = {-2, -1};

  // Identity tests for complex transforms
  KokkosFFT::fft2(exec, x, x_hat, KokkosFFT::Normalization::backward, axes);
  KokkosFFT::ifft2(exec, x_hat, inv_x_hat, KokkosFFT::Normalization::backward,
                   axes);
  KOKKOSFFT_EXPECT_ALLCLOSE(inv_x_hat, x_ref, 1.e-5, atol);
  exec.fence();

  // In-place transforms
  KokkosFFT::rfft2(exec, xr, xr_hat, KokkosFFT::Normalization::backward, axes);

  // Out-of-place transforms (reference)
  KokkosFFT::rfft2(exec, xr_ref, xr_hat_ref, KokkosFFT::Normalization::backward,
                   axes);
  KOKKOSFFT_EXPECT_ALLCLOSE(xr_hat, xr_hat_ref, 1.e-5, atol);
  exec.fence();

  // In-place transforms
  Kokkos::fill_random(exec, xr_hat, random_pool, z);
  Kokkos::deep_copy(xr_hat_ref, xr_hat);
  KokkosFFT::irfft2(exec, xr_hat, inv_xr_hat,
                    KokkosFFT::Normalization::backward, axes);

  // Out-of-place transforms (reference)
  KokkosFFT::irfft2(exec, xr_hat_ref, inv_xr_hat_ref,
                    KokkosFFT::Normalization::backward, axes);
  exec.fence();
  auto sub_inv_xr_hat_padded = Kokkos::subview(inv_xr_hat_padded, Kokkos::ALL,
                                               Kokkos::pair<int, int>(0, n1));
  Kokkos::deep_copy(inv_xr_hat_unpadded, sub_inv_xr_hat_padded);

  KOKKOSFFT_EXPECT_ALLCLOSE(inv_xr_hat_unpadded, inv_xr_hat_ref, 1.e-5, atol);
  exec.fence();
}

// Tests for hfft on overlapping input/output Views
template <typename T, typename LayoutType>
void test_fft1_hfft_overlap(T atol = 1.0e-12) {
  const std::size_t n = 16, m = n / 2 + 1;
  using RealView1DType = Kokkos::View<T*, LayoutType, execution_space>;
  using ComplexView1DType =
      Kokkos::View<Kokkos::complex<T>*, LayoutType, execution_space>;
  using ConstComplexView1DType =
      Kokkos::View<const Kokkos::complex<T>*, LayoutType, execution_space>;
  execution_space exec;
  Kokkos::Random_XorShift64_Pool<execution_space> random_pool(/*seed=*/12345);
  const Kokkos::complex<T> z(1.0, 1.0);

  // Random half spectrum whose first and last (Nyquist) terms are real, so
  // that the C2R result does not depend on how a backend treats them
  auto fill_half_spectrum = [&](const ComplexView1DType& x) {
    Kokkos::fill_random(exec, x, random_pool, z);
    exec.fence();
    auto h_x   = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), x);
    h_x(0)     = Kokkos::complex<T>(h_x(0).real(), 0);
    h_x(m - 1) = Kokkos::complex<T>(h_x(m - 1).real(), 0);
    Kokkos::deep_copy(x, h_x);
  };

  // Non-const complex input partly overlapping the output: throws before the
  // input is conjugated in place, so the input is unchanged
  ComplexView1DType buffer("buffer", 2 * n);
  ComplexView1DType x(buffer.data(), m), x_ref("x_ref", m);
  RealView1DType out_partial(reinterpret_cast<T*>(buffer.data() + 1),
                             n);  // starts inside x
  fill_half_spectrum(x);
  Kokkos::deep_copy(x_ref, x);

  EXPECT_THROW(KokkosFFT::hfft(exec, x, out_partial), std::runtime_error);
  exec.fence();
  KOKKOSFFT_EXPECT_ALLCLOSE(x, x_ref, 0.0, 0.0);

  // Non-const complex input with the output on the same data (in-place):
  // allowed, with the same result as out-of-place
  ComplexView1DType y("y", m), y_ref("y_ref", m);
  RealView1DType y_out(reinterpret_cast<T*>(y.data()), n),
      out_ref("out_ref", n);
  fill_half_spectrum(y);
  Kokkos::deep_copy(y_ref, y);
  KokkosFFT::hfft(exec, y_ref, out_ref);
  KokkosFFT::hfft(exec, y, y_out);
  exec.fence();
  KOKKOSFFT_EXPECT_ALLCLOSE(y_out, out_ref, 1.e-5, atol);

  // Const complex input partly overlapping the output: the input is copied
  // before the output is written, so the overlap is harmless
  fill_half_spectrum(x);
  ComplexView1DType x_copy("x_copy", m);
  RealView1DType out_ref2("out_ref2", n);
  Kokkos::deep_copy(x_copy, x);
  KokkosFFT::hfft(exec, x_copy, out_ref2);

  ConstComplexView1DType x_const = x;
  EXPECT_NO_THROW(KokkosFFT::hfft(exec, x_const, out_partial));
  exec.fence();
  KOKKOSFFT_EXPECT_ALLCLOSE(out_partial, out_ref2, 1.e-5, atol);
}

}  // namespace

TYPED_TEST_SUITE(FFT1D, test_types);
TYPED_TEST_SUITE(FFT2D, test_types);
TYPED_TEST_SUITE(FFTND, test_types);

// Tests for 1D FFT
TYPED_TEST(FFT1D, Identity_1DView) {
  using float_type  = typename TestFixture::float_type;
  using layout_type = typename TestFixture::layout_type;

  float_type atol = std::is_same_v<float_type, float> ? 1.0e-6 : 1.0e-12;
  test_fft1_identity<float_type, layout_type>(atol);
}

TYPED_TEST(FFT1D, Identity_1DView_inplace) {
  using float_type  = typename TestFixture::float_type;
  using layout_type = typename TestFixture::layout_type;

  float_type atol = std::is_same_v<float_type, float> ? 1.0e-6 : 1.0e-12;
  test_fft1_identity_inplace<float_type, layout_type>(atol);
}

TYPED_TEST(FFT1D, Identity_1DView_reuse_plans) {
  using float_type  = typename TestFixture::float_type;
  using layout_type = typename TestFixture::layout_type;

  float_type atol = std::is_same_v<float_type, float> ? 1.0e-6 : 1.0e-12;
  test_fft1_identity_reuse_plan<float_type, layout_type>(atol);
}

TYPED_TEST(FFT1D, FFT_1DView) {
  using float_type        = typename TestFixture::float_type;
  using layout_type       = typename TestFixture::layout_type;
  constexpr bool is_const = TestFixture::is_const_input;

  test_fft1_1dfft_1dview<is_const, float_type, layout_type>();
}

TYPED_TEST(FFT1D, IFFT_1DView) {
  using float_type        = typename TestFixture::float_type;
  using layout_type       = typename TestFixture::layout_type;
  constexpr bool is_const = TestFixture::is_const_input;

  test_fft1_1difft_1dview<is_const, float_type, layout_type>();
}

TYPED_TEST(FFT1D, HFFT_1DView) {
  using float_type  = typename TestFixture::float_type;
  using layout_type = typename TestFixture::layout_type;

  test_fft1_1dhfft_1dview<float_type, layout_type>();
}

TYPED_TEST(FFT1D, IHFFT_1DView) {
  using float_type  = typename TestFixture::float_type;
  using layout_type = typename TestFixture::layout_type;

  test_fft1_1dihfft_1dview<float_type, layout_type>();
}

TYPED_TEST(FFT1D, FFT_1DView_shape) {
  using float_type        = typename TestFixture::float_type;
  using layout_type       = typename TestFixture::layout_type;
  constexpr bool is_const = TestFixture::is_const_input;

  float_type atol = std::is_same_v<float_type, float> ? 1.0e-6 : 1.0e-12;
  check_shapes<is_const, FFT1Api, float_type, layout_type, 1>({32}, {-1}, atol);
}

TYPED_TEST(FFT1D, FFT_batched_2DView) {
  using float_type        = typename TestFixture::float_type;
  using layout_type       = typename TestFixture::layout_type;
  constexpr bool is_const = TestFixture::is_const_input;

  float_type atol = std::is_same_v<float_type, float> ? 1.0e-6 : 1.0e-12;
  test_fft1_reference<is_const, float_type, layout_type, 2>({10, 12}, atol);
}

TYPED_TEST(FFT1D, FFT_batched_3DView) {
  using float_type        = typename TestFixture::float_type;
  using layout_type       = typename TestFixture::layout_type;
  constexpr bool is_const = TestFixture::is_const_input;

  float_type atol = std::is_same_v<float_type, float> ? 1.0e-6 : 1.0e-12;
  test_fft1_reference<is_const, float_type, layout_type, 3>({10, 12, 8}, atol);
}

TYPED_TEST(FFT1D, FFT_batched_4DView) {
  using float_type        = typename TestFixture::float_type;
  using layout_type       = typename TestFixture::layout_type;
  constexpr bool is_const = TestFixture::is_const_input;

  float_type atol = std::is_same_v<float_type, float> ? 1.0e-6 : 1.0e-12;
  test_fft1_reference<is_const, float_type, layout_type, 4>({10, 12, 8, 5},
                                                            atol);
}

TYPED_TEST(FFT1D, FFT_batched_5DView) {
  using float_type        = typename TestFixture::float_type;
  using layout_type       = typename TestFixture::layout_type;
  constexpr bool is_const = TestFixture::is_const_input;

  float_type atol = std::is_same_v<float_type, float> ? 1.0e-6 : 1.0e-12;
  test_round_trip<is_const, FFT1Api, float_type, layout_type, 5>(
      {10, 6, 8, 5, 4}, atol);
}

TYPED_TEST(FFT1D, FFT_batched_6DView) {
  using float_type        = typename TestFixture::float_type;
  using layout_type       = typename TestFixture::layout_type;
  constexpr bool is_const = TestFixture::is_const_input;

  float_type atol = std::is_same_v<float_type, float> ? 1.0e-6 : 1.0e-12;
  test_round_trip<is_const, FFT1Api, float_type, layout_type, 6>(
      {10, 6, 8, 5, 4, 3}, atol);
}

TYPED_TEST(FFT1D, FFT_batched_7DView) {
  using float_type        = typename TestFixture::float_type;
  using layout_type       = typename TestFixture::layout_type;
  constexpr bool is_const = TestFixture::is_const_input;

  float_type atol = std::is_same_v<float_type, float> ? 1.0e-6 : 1.0e-12;
  test_round_trip<is_const, FFT1Api, float_type, layout_type, 7>(
      {2, 6, 8, 5, 4, 3, 4}, atol);
}

TYPED_TEST(FFT1D, FFT_batched_8DView) {
  using float_type        = typename TestFixture::float_type;
  using layout_type       = typename TestFixture::layout_type;
  constexpr bool is_const = TestFixture::is_const_input;

  float_type atol = std::is_same_v<float_type, float> ? 1.0e-6 : 1.0e-12;
  test_round_trip<is_const, FFT1Api, float_type, layout_type, 8>(
      {4, 6, 8, 5, 4, 3, 4, 3}, atol);
}

// Tests for FFT2
TYPED_TEST(FFT2D, FFT2_2DView) {
  using float_type        = typename TestFixture::float_type;
  using layout_type       = typename TestFixture::layout_type;
  constexpr bool is_const = TestFixture::is_const_input;

  for (axis_type<2> axes : {axis_type<2>{-2, -1}, axis_type<2>{-1, -2}}) {
    check_reference<is_const, FFT2Api, TransformKind::c2c_forward, float_type,
                    layout_type, 2>({4, 6}, axes, 1.e-6);
  }
}

TYPED_TEST(FFT2D, IFFT2_2DView) {
  using float_type        = typename TestFixture::float_type;
  using layout_type       = typename TestFixture::layout_type;
  constexpr bool is_const = TestFixture::is_const_input;

  for (axis_type<2> axes : {axis_type<2>{-2, -1}, axis_type<2>{-1, -2}}) {
    check_reference<is_const, FFT2Api, TransformKind::c2c_backward, float_type,
                    layout_type, 2>({4, 6}, axes, 1.e-6);
  }
}

TYPED_TEST(FFT2D, RFFT2_2DView) {
  using float_type        = typename TestFixture::float_type;
  using layout_type       = typename TestFixture::layout_type;
  constexpr bool is_const = TestFixture::is_const_input;

  check_reference<is_const, FFT2Api, TransformKind::r2c, float_type,
                  layout_type, 2>({4, 6}, {-2, -1}, 1.e-6);
}

TYPED_TEST(FFT2D, IRFFT2_2DView) {
  using float_type        = typename TestFixture::float_type;
  using layout_type       = typename TestFixture::layout_type;
  constexpr bool is_const = TestFixture::is_const_input;

  check_reference<is_const, FFT2Api, TransformKind::c2r, float_type,
                  layout_type, 2>({4, 6}, {-2, -1}, 1.e-6);
}

TYPED_TEST(FFT2D, 2DFFT_2DView_shape) {
  using float_type        = typename TestFixture::float_type;
  using layout_type       = typename TestFixture::layout_type;
  constexpr bool is_const = TestFixture::is_const_input;

  check_shapes<is_const, FFT2Api, float_type, layout_type, 2>(
      {4, 6}, {-2, -1}, float_type(1.0e-12));
}

TYPED_TEST(FFT2D, 2DFFT_2DView_inplace) {
  using float_type  = typename TestFixture::float_type;
  using layout_type = typename TestFixture::layout_type;

  float_type atol = std::is_same_v<float_type, float> ? 1.0e-5 : 1.0e-12;
  test_fft2_2dfft_2dview_inplace<float_type, layout_type>(atol);
}

TYPED_TEST(FFT2D, FFT_batched_3DView) {
  using float_type        = typename TestFixture::float_type;
  using layout_type       = typename TestFixture::layout_type;
  constexpr bool is_const = TestFixture::is_const_input;

  float_type atol = std::is_same_v<float_type, float> ? 1.0e-6 : 1.0e-12;
  test_round_trip<is_const, FFT2Api, float_type, layout_type, 3>({10, 6, 8},
                                                                 atol);
}

TYPED_TEST(FFT2D, FFT_batched_4DView) {
  using float_type        = typename TestFixture::float_type;
  using layout_type       = typename TestFixture::layout_type;
  constexpr bool is_const = TestFixture::is_const_input;

  float_type atol = std::is_same_v<float_type, float> ? 1.0e-6 : 1.0e-12;
  test_round_trip<is_const, FFT2Api, float_type, layout_type, 4>({10, 6, 8, 5},
                                                                 atol);
}

TYPED_TEST(FFT2D, FFT_batched_5DView) {
  using float_type        = typename TestFixture::float_type;
  using layout_type       = typename TestFixture::layout_type;
  constexpr bool is_const = TestFixture::is_const_input;

  float_type atol = std::is_same_v<float_type, float> ? 1.0e-6 : 1.0e-12;
  test_round_trip<is_const, FFT2Api, float_type, layout_type, 5>(
      {10, 6, 8, 5, 4}, atol);
}

TYPED_TEST(FFT2D, FFT_batched_6DView) {
  using float_type        = typename TestFixture::float_type;
  using layout_type       = typename TestFixture::layout_type;
  constexpr bool is_const = TestFixture::is_const_input;

  float_type atol = std::is_same_v<float_type, float> ? 1.0e-6 : 1.0e-12;
  test_round_trip<is_const, FFT2Api, float_type, layout_type, 6>(
      {10, 6, 8, 5, 4, 3}, atol);
}

TYPED_TEST(FFT2D, FFT_batched_7DView) {
  using float_type        = typename TestFixture::float_type;
  using layout_type       = typename TestFixture::layout_type;
  constexpr bool is_const = TestFixture::is_const_input;

  float_type atol = std::is_same_v<float_type, float> ? 1.0e-6 : 1.0e-12;
  test_round_trip<is_const, FFT2Api, float_type, layout_type, 7>(
      {2, 6, 8, 5, 4, 3, 4}, atol);
}

TYPED_TEST(FFT2D, FFT_batched_8DView) {
  using float_type        = typename TestFixture::float_type;
  using layout_type       = typename TestFixture::layout_type;
  constexpr bool is_const = TestFixture::is_const_input;

  float_type atol = std::is_same_v<float_type, float> ? 1.0e-6 : 1.0e-12;
  test_round_trip<is_const, FFT2Api, float_type, layout_type, 8>(
      {2, 6, 8, 5, 4, 3, 4, 3}, atol);
}

// Tests for FFTN
TYPED_TEST(FFTND, 2DFFT_2DView) {
  using float_type        = typename TestFixture::float_type;
  using layout_type       = typename TestFixture::layout_type;
  constexpr bool is_const = TestFixture::is_const_input;

  check_reference<is_const, FFTNApi<2>, TransformKind::c2c_forward, float_type,
                  layout_type, 2>({4, 6}, {-2, -1}, 1.e-6);
}

TYPED_TEST(FFTND, 2DIFFT_2DView) {
  using float_type        = typename TestFixture::float_type;
  using layout_type       = typename TestFixture::layout_type;
  constexpr bool is_const = TestFixture::is_const_input;

  check_reference<is_const, FFTNApi<2>, TransformKind::c2c_backward, float_type,
                  layout_type, 2>({4, 6}, {-2, -1}, 1.e-6);
}

TYPED_TEST(FFTND, 2DRFFT_2DView) {
  using float_type        = typename TestFixture::float_type;
  using layout_type       = typename TestFixture::layout_type;
  constexpr bool is_const = TestFixture::is_const_input;

  check_reference<is_const, FFTNApi<2>, TransformKind::r2c, float_type,
                  layout_type, 2>({4, 6}, {-2, -1}, 1.e-6);
}

TYPED_TEST(FFTND, 2DIRFFT_2DView) {
  using float_type        = typename TestFixture::float_type;
  using layout_type       = typename TestFixture::layout_type;
  constexpr bool is_const = TestFixture::is_const_input;

  check_reference<is_const, FFTNApi<2>, TransformKind::c2r, float_type,
                  layout_type, 2>({4, 6}, {-2, -1}, 1.e-6);
}

TYPED_TEST(FFTND, 2DFFT_2DView_shape) {
  using float_type        = typename TestFixture::float_type;
  using layout_type       = typename TestFixture::layout_type;
  constexpr bool is_const = TestFixture::is_const_input;

  check_shapes<is_const, FFTNApi<2>, float_type, layout_type, 2>(
      {4, 6}, {-2, -1}, float_type(1.0e-12));
}

TYPED_TEST(FFTND, 3DFFT_3DView) {
  using float_type        = typename TestFixture::float_type;
  using layout_type       = typename TestFixture::layout_type;
  constexpr bool is_const = TestFixture::is_const_input;

  float_type atol = std::is_same_v<float_type, float> ? 5.0e-5 : 1.0e-10;
  check_reference<is_const, FFTNApi<3>, TransformKind::c2c_forward, float_type,
                  layout_type, 3>({4, 6, 8}, {-3, -2, -1}, atol);
}

TYPED_TEST(FFTND, 3DIFFT_3DView) {
  using float_type        = typename TestFixture::float_type;
  using layout_type       = typename TestFixture::layout_type;
  constexpr bool is_const = TestFixture::is_const_input;

  check_reference<is_const, FFTNApi<3>, TransformKind::c2c_backward, float_type,
                  layout_type, 3>({4, 6, 8}, {-3, -2, -1}, 1.e-6);
}

TYPED_TEST(FFTND, 3DRFFT_3DView) {
  using float_type        = typename TestFixture::float_type;
  using layout_type       = typename TestFixture::layout_type;
  constexpr bool is_const = TestFixture::is_const_input;

  check_reference<is_const, FFTNApi<3>, TransformKind::r2c, float_type,
                  layout_type, 3>({4, 6, 8}, {-3, -2, -1}, 1.e-6);
}

TYPED_TEST(FFTND, 3DIRFFT_3DView) {
  using float_type        = typename TestFixture::float_type;
  using layout_type       = typename TestFixture::layout_type;
  constexpr bool is_const = TestFixture::is_const_input;

  check_reference<is_const, FFTNApi<3>, TransformKind::c2r, float_type,
                  layout_type, 3>({4, 6, 8}, {-3, -2, -1}, 1.e-6);
}

TYPED_TEST(FFTND, 3DFFT_3DView_shape) {
  using float_type        = typename TestFixture::float_type;
  using layout_type       = typename TestFixture::layout_type;
  constexpr bool is_const = TestFixture::is_const_input;

  check_shapes<is_const, FFTNApi<3>, float_type, layout_type, 3>(
      {4, 6, 8}, {-3, -2, -1}, float_type(1.0e-12));
}

TYPED_TEST(FFTND, 3DFFT_batched_4DView) {
  using float_type        = typename TestFixture::float_type;
  using layout_type       = typename TestFixture::layout_type;
  constexpr bool is_const = TestFixture::is_const_input;

  float_type atol = std::is_same_v<float_type, float> ? 1.0e-5 : 1.0e-10;
  test_fftn_round_trip<is_const, float_type, layout_type, 4>(
      {10, 6, 8, 5}, ordered_axes<3, 4>(), atol);
}

TYPED_TEST(FFTND, 3DFFT_batched_5DView) {
  using float_type        = typename TestFixture::float_type;
  using layout_type       = typename TestFixture::layout_type;
  constexpr bool is_const = TestFixture::is_const_input;

  // Too many combinations, choose axes randomly
  float_type atol = std::is_same_v<float_type, float> ? 1.0e-5 : 1.0e-10;
  test_fftn_round_trip<is_const, float_type, layout_type, 5>(
      {10, 6, 8, 5, 4}, random_axes<3, 5>(), atol);
}

TYPED_TEST(FFTND, 3DFFT_batched_6DView) {
  using float_type        = typename TestFixture::float_type;
  using layout_type       = typename TestFixture::layout_type;
  constexpr bool is_const = TestFixture::is_const_input;

  float_type atol = std::is_same_v<float_type, float> ? 1.0e-5 : 1.0e-10;
  test_fftn_round_trip<is_const, float_type, layout_type, 6>(
      {2, 3, 4, 5, 6, 7}, random_axes<3, 6>(), atol);
}

TYPED_TEST(FFTND, 3DFFT_batched_7DView) {
  using float_type        = typename TestFixture::float_type;
  using layout_type       = typename TestFixture::layout_type;
  constexpr bool is_const = TestFixture::is_const_input;

  float_type atol = std::is_same_v<float_type, float> ? 1.0e-5 : 1.0e-10;
  test_fftn_round_trip<is_const, float_type, layout_type, 7>(
      {2, 3, 4, 5, 6, 7, 8}, random_axes<3, 7>(), atol);
}

TYPED_TEST(FFTND, 3DFFT_batched_8DView) {
  using float_type        = typename TestFixture::float_type;
  using layout_type       = typename TestFixture::layout_type;
  constexpr bool is_const = TestFixture::is_const_input;

  float_type atol = std::is_same_v<float_type, float> ? 1.0e-5 : 1.0e-10;
  test_fftn_round_trip<is_const, float_type, layout_type, 8>(
      {2, 3, 4, 5, 6, 7, 8, 9}, random_axes<3, 8>(), atol);
}

TYPED_TEST(FFT1D, 1DFFT_1DView_hfft_overlap) {
  using float_type  = typename TestFixture::float_type;
  using layout_type = typename TestFixture::layout_type;

  float_type atol = std::same_as<float_type, float> ? 1.0e-6 : 1.0e-12;
  test_fft1_hfft_overlap<float_type, layout_type>(atol);
}
