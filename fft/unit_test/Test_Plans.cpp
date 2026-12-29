// SPDX-FileCopyrightText: (C) The Kokkos-FFT development team, see COPYRIGHT.md file
//
// SPDX-License-Identifier: MIT OR Apache-2.0 WITH LLVM-exception

#include <array>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <gtest/gtest.h>
#include <Kokkos_Random.hpp>
#include "KokkosFFT_Plans.hpp"
#include "KokkosFFT_Transform.hpp"
#include "KokkosFFT_Testing_Allclose.hpp"
#include "Test_Utils.hpp"

namespace {
#if defined(KOKKOSFFT_HAS_DEVICE_TPL)
using execution_space = Kokkos::DefaultExecutionSpace;
#else
using execution_space = Kokkos::DefaultHostExecutionSpace;
#endif

using test_types = ::testing::Types<std::pair<float, Kokkos::LayoutLeft>,
                                    std::pair<float, Kokkos::LayoutRight>,
                                    std::pair<double, Kokkos::LayoutLeft>,
                                    std::pair<double, Kokkos::LayoutRight> >;

#if defined(KOKKOS_ENABLE_SERIAL)
using execution_spaces =
    ::testing::Types<Kokkos::Serial, Kokkos::DefaultHostExecutionSpace,
                     Kokkos::DefaultExecutionSpace>;
#else
using execution_spaces = ::testing::Types<Kokkos::DefaultHostExecutionSpace,
                                          Kokkos::DefaultExecutionSpace>;
#endif

template <typename T>
struct ExecutionSpaceType : public ::testing::Test {
  using execution_space_type = T;

  virtual void SetUp() {
    GTEST_SKIP() << "Skipping all tests for this fixture";
  }
};

// Basically the same fixtures, used for labeling tests
template <typename T>
struct Plans1D : public ::testing::Test {
  using float_type  = typename T::first_type;
  using layout_type = typename T::second_type;
};

template <typename T>
struct Plans2D : public ::testing::Test {
  using float_type  = typename T::first_type;
  using layout_type = typename T::second_type;
};

template <typename T>
struct Plans3D : public ::testing::Test {
  using float_type  = typename T::first_type;
  using layout_type = typename T::second_type;
};

// Tests for execution space
template <typename ExecutionSpace>
void test_allowed_exec_space() {
#if defined(KOKKOSFFT_HAS_DEVICE_TPL)
#if defined(KOKKOSFFT_ENABLE_TPL_FFTW)
  // A plan can be constructible from Kokkos::DefaultExecutionSpace,
  // Kokkos::DefaultHostExecutionSpace or Kokkos::Serial (if enabled)
  static_assert(KokkosFFT::Impl::is_allowed_space_v<ExecutionSpace>);
#else
  // Only device backend library is available
  if constexpr (std::same_as<ExecutionSpace, Kokkos::DefaultExecutionSpace>) {
    static_assert(KokkosFFT::Impl::is_allowed_space_v<ExecutionSpace>);
  } else {
    static_assert(!KokkosFFT::Impl::is_allowed_space_v<ExecutionSpace>);
  }
#endif
#else
  // Only host backend library is available
  // If device libraries are not enabled, at least FFTW is enabled
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP) || \
    defined(KOKKOS_ENABLE_SYCL)
  // A plan can only be constructible from HostSpace
  if constexpr (std::same_as<ExecutionSpace, Kokkos::DefaultExecutionSpace>) {
    static_assert(!KokkosFFT::Impl::is_allowed_space_v<ExecutionSpace>);
  } else {
    static_assert(KokkosFFT::Impl::is_allowed_space_v<ExecutionSpace>);
  }
#else
  // A plan can be constructible from HostSpace
  static_assert(KokkosFFT::Impl::is_allowed_space_v<ExecutionSpace>);
#endif
#endif
}

// Tests for execution space
template <typename ExecutionSpace>
void test_plan_constructible() {
  using ValueType      = double;
  using RealView1DType = Kokkos::View<ValueType*, ExecutionSpace>;
  using ComplexView1DType =
      Kokkos::View<Kokkos::complex<ValueType>*, ExecutionSpace>;
  using PlanType =
      KokkosFFT::Plan<ExecutionSpace, RealView1DType, ComplexView1DType>;

#if defined(KOKKOSFFT_HAS_DEVICE_TPL)
#if defined(KOKKOSFFT_ENABLE_TPL_FFTW)
  // A plan can be constructible from Kokkos::DefaultExecutionSpace,
  // Kokkos::DefaultHostExecutionSpace or Kokkos::Serial (if enabled)
  static_assert(
      std::is_constructible_v<PlanType, const ExecutionSpace&, RealView1DType&,
                              ComplexView1DType&, KokkosFFT::Direction, int>);
#else
  // Only device backend library is available
  if constexpr (std::same_as<ExecutionSpace, Kokkos::DefaultExecutionSpace>) {
    static_assert(std::is_constructible_v<PlanType, const ExecutionSpace&,
                                          RealView1DType&, ComplexView1DType&,
                                          KokkosFFT::Direction, int>);
  }
#endif
#else
  // Only host backend library is available
  // If device libraries are not enabled, at least FFTW is enabled
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP) || \
    defined(KOKKOS_ENABLE_SYCL)
  // A plan can only be constructible from HostSpace
  if constexpr (!std::same_as<ExecutionSpace, Kokkos::DefaultExecutionSpace>) {
    static_assert(std::is_constructible_v<PlanType, const ExecutionSpace&,
                                          RealView1DType&, ComplexView1DType&,
                                          KokkosFFT::Direction, int>);
  }
#else
  // A plan can be constructible from HostSpace
  static_assert(
      std::is_constructible_v<PlanType, const ExecutionSpace&, RealView1DType&,
                              ComplexView1DType&, KokkosFFT::Direction, int>);
#endif
#endif
}

/// \brief Check the plans for one set of axes on Views of the given extents
///
/// R2C forward, C2R backward, C2C forward and backward plans can be made;
/// R2C backward and C2R forward plans throw. For DIM == 1, the same is
/// checked with the constructor taking an int axis.
///
/// \param[in] extents: Extents of the real View
/// \param[in] axes: Axes in [-Rank, Rank)
template <typename T, typename LayoutType, std::size_t Rank, std::size_t DIM>
void check_plans_on_axes(const std::array<std::size_t, Rank>& extents,
                         const KokkosFFT::axis_type<DIM>& axes) {
  SCOPED_TRACE(::testing::Message()
               << "axes = " << ::testing::PrintToString(axes));
  using complex_type = Kokkos::complex<T>;
  using KokkosFFT::Direction;

  auto x   = make_view<T, LayoutType, execution_space>("x", extents);
  auto x_c = make_view<complex_type, LayoutType, execution_space>(
      "x_c", r2c_extents(extents, axes));
  auto x_cin =
      make_view<complex_type, LayoutType, execution_space>("x_cin", extents);
  auto x_cout =
      make_view<complex_type, LayoutType, execution_space>("x_cout", extents);
  execution_space exec;

  // axis_arg: axes, or for DIM == 1 also the int axis
  auto check = [&](const auto& axis_arg) {
    // R2C must be forward, C2R must be backward, C2C can be both
    EXPECT_NO_THROW(
        { KokkosFFT::Plan plan(exec, x, x_c, Direction::forward, axis_arg); });
    EXPECT_NO_THROW(
        { KokkosFFT::Plan plan(exec, x_c, x, Direction::backward, axis_arg); });
    EXPECT_NO_THROW({
      KokkosFFT::Plan plan(exec, x_cin, x_cout, Direction::forward, axis_arg);
    });
    EXPECT_NO_THROW({
      KokkosFFT::Plan plan(exec, x_cin, x_cout, Direction::backward, axis_arg);
    });

    EXPECT_THROW(
        { KokkosFFT::Plan plan(exec, x, x_c, Direction::backward, axis_arg); },
        std::runtime_error);
    EXPECT_THROW(
        { KokkosFFT::Plan plan(exec, x_c, x, Direction::forward, axis_arg); },
        std::runtime_error);
  };

  check(axes);
  if constexpr (DIM == 1) {
    SCOPED_TRACE("int axis");
    check(axes.at(0));
  }
}

/// \brief Check the plans of a DIM-dimensional FFT for all the axes of a View
/// of rank Rank, counted from the start and from the end
template <typename T, typename LayoutType, std::size_t DIM, std::size_t Rank>
void test_plans_on_all_axes(const std::array<std::size_t, Rank>& extents) {
  for (const auto& axes : ordered_axes<DIM, Rank>()) {
    check_plans_on_axes<T, LayoutType>(extents, axes);
    check_plans_on_axes<T, LayoutType>(extents, negative(axes, Rank));
  }
}

// Tests for overlapping input/output Views
template <typename T, typename LayoutType>
void test_plan_1dfft_1dview_overlap() {
  const std::size_t n  = 16;
  using RealView1DType = Kokkos::View<T*, LayoutType, execution_space>;
  using ComplexView1DType =
      Kokkos::View<Kokkos::complex<T>*, LayoutType, execution_space>;
  execution_space exec;

  // Views at different offsets in one buffer
  ComplexView1DType buffer("buffer", 2 * n);
  ComplexView1DType in(buffer.data(), n),
      out_partial(buffer.data() + 1, n),   // starts inside in
      out_adjacent(buffer.data() + n, n);  // starts right after in
  RealView1DType in_r(reinterpret_cast<T*>(buffer.data()), n);
  ComplexView1DType out_c_partial(buffer.data() + 1,
                                  n / 2 + 1);  // starts inside in_r

  // Partial overlap: neither in-place nor out-of-place
  EXPECT_THROW(
      {
        KokkosFFT::Plan plan_c2c(exec, in, out_partial,
                                 KokkosFFT::Direction::forward, /*axis=*/-1);
      },
      std::runtime_error);
  EXPECT_THROW(
      {
        KokkosFFT::Plan plan_c2c(exec, out_partial, in,
                                 KokkosFFT::Direction::backward, /*axis=*/-1);
      },
      std::runtime_error);
  EXPECT_THROW(
      {
        KokkosFFT::Plan plan_r2c(exec, in_r, out_c_partial,
                                 KokkosFFT::Direction::forward, /*axis=*/-1);
      },
      std::runtime_error);
  EXPECT_THROW(
      {
        KokkosFFT::Plan plan_c2r(exec, out_c_partial, in_r,
                                 KokkosFFT::Direction::backward, /*axis=*/-1);
      },
      std::runtime_error);

  // Adjacent Views: out-of-place, with the same result as separate Views
  Kokkos::Random_XorShift64_Pool<execution_space> random_pool(/*seed=*/12345);
  const Kokkos::complex<T> z(1.0, 1.0);
  Kokkos::fill_random(exec, in, random_pool, z);
  ComplexView1DType in_ref("in_ref", n), out_ref("out_ref", n);
  Kokkos::deep_copy(exec, in_ref, in);

  KokkosFFT::Plan plan_ref(exec, in_ref, out_ref, KokkosFFT::Direction::forward,
                           /*axis=*/-1);
  KokkosFFT::execute(plan_ref, in_ref, out_ref);
  KokkosFFT::Plan plan_adjacent(exec, in, out_adjacent,
                                KokkosFFT::Direction::forward, /*axis=*/-1);
  KokkosFFT::execute(plan_adjacent, in, out_adjacent);
  exec.fence();

  const double atol = std::same_as<T, float> ? 1.0e-6 : 1.0e-12;
  KOKKOSFFT_EXPECT_ALLCLOSE(out_adjacent, out_ref, 1.e-5, atol);

  // Plans executed with Views whose placement differs from the plan
  ComplexView1DType a("a", n), b("b", n), a_alias(a.data(), n);
  KokkosFFT::Plan plan_out_of_place(exec, a, b, KokkosFFT::Direction::forward,
                                    /*axis=*/-1);
  KokkosFFT::Plan plan_in_place(exec, a, a, KokkosFFT::Direction::forward,
                                /*axis=*/-1);

  EXPECT_THROW(KokkosFFT::execute(plan_out_of_place, a, a_alias),
               std::runtime_error);
  EXPECT_THROW(KokkosFFT::execute(plan_out_of_place, in, out_partial),
               std::runtime_error);
  EXPECT_THROW(KokkosFFT::execute(plan_in_place, a, b), std::runtime_error);
  EXPECT_THROW(KokkosFFT::execute(plan_in_place, in, out_partial),
               std::runtime_error);

  // Views on null data, e.g. a plan made before the data is allocated: two
  // null Views count as in-place, so the plan can be made and then executed on
  // in-place Views
  using complex_type = Kokkos::complex<T>;
  ComplexView1DType in_null(static_cast<complex_type*>(nullptr), n),
      out_null(static_cast<complex_type*>(nullptr), n);
  KokkosFFT::Plan plan_null(exec, in_null, out_null,
                            KokkosFFT::Direction::forward, /*axis=*/-1);

  ComplexView1DType c("c", n), c_ref("c_ref", n), c_hat_ref("c_hat_ref", n);
  Kokkos::fill_random(exec, c, random_pool, z);
  Kokkos::deep_copy(exec, c_ref, c);
  KokkosFFT::execute(plan_ref, c_ref, c_hat_ref);
  KokkosFFT::execute(plan_null, c, c);
  exec.fence();
  KOKKOSFFT_EXPECT_ALLCLOSE(c, c_hat_ref, 1.e-5, atol);
  EXPECT_THROW(KokkosFFT::execute(plan_null, a, b), std::runtime_error);
}

// Tests for Plans of const input Views

/// \brief In-place C2C, R2C and C2R Plans along axes: accepted with a
/// non-const input, rejected with a const one, which would be overwritten
///
/// \param[in] extents: Extents of the C2C input and of the real side
/// \param[in] axes: Axes in [-Rank, Rank)
template <typename T, typename LayoutType, std::size_t Rank, std::size_t DIM>
void check_const_input_inplace(const std::array<std::size_t, Rank>& extents,
                               const KokkosFFT::axis_type<DIM>& axes) {
  SCOPED_TRACE(::testing::Message()
               << "axes = " << ::testing::PrintToString(axes));
  using complex_type = Kokkos::complex<T>;
  using KokkosFFT::Direction;
  execution_space exec;

  auto c = make_view<complex_type, LayoutType, execution_space>("c", extents);
  auto c_hat = make_view<complex_type, LayoutType, execution_space>(
      "c_hat", r2c_extents(extents, axes));
  // The real side of the in-place R2C and C2R, on the data of c_hat
  using RealViewType = Kokkos::View<KokkosFFT::Impl::add_pointer_n_t<T, Rank>,
                                    LayoutType, execution_space>;
  RealViewType r(reinterpret_cast<T*>(c_hat.data()),
                 KokkosFFT::Impl::create_layout<LayoutType>(extents));
  auto c_const     = as_input<true>(c);
  auto c_hat_const = as_input<true>(c_hat);
  auto r_const     = as_input<true>(r);

  EXPECT_NO_THROW(
      { KokkosFFT::Plan plan(exec, c, c, Direction::forward, axes); });
  EXPECT_NO_THROW(
      { KokkosFFT::Plan plan(exec, r, c_hat, Direction::forward, axes); });
  EXPECT_NO_THROW(
      { KokkosFFT::Plan plan(exec, c_hat, r, Direction::backward, axes); });

  EXPECT_THROW(
      { KokkosFFT::Plan plan(exec, c_const, c, Direction::forward, axes); },
      std::runtime_error);
  EXPECT_THROW(
      { KokkosFFT::Plan plan(exec, r_const, c_hat, Direction::forward, axes); },
      std::runtime_error);
  EXPECT_THROW(
      {
        KokkosFFT::Plan plan(exec, c_hat_const, r, Direction::backward, axes);
      },
      std::runtime_error);
}

/// \brief A C2C Plan of a const input along axes executed several times with
/// other Views of the same shape: the same results as a Plan of a non-const
/// input, and the inputs are unchanged
template <typename T, typename LayoutType, std::size_t Rank, std::size_t DIM>
void check_const_input_plan_reuse(const std::array<std::size_t, Rank>& extents,
                                  const KokkosFFT::axis_type<DIM>& axes) {
  SCOPED_TRACE(::testing::Message()
               << "axes = " << ::testing::PrintToString(axes));
  using complex_type = Kokkos::complex<T>;
  auto make_complex  = [&](const std::string& label) {
    return make_view<complex_type, LayoutType, execution_space>(label, extents);
  };
  execution_space exec;

  Kokkos::Random_XorShift64_Pool<execution_space> random_pool(/*seed=*/12345);
  const complex_type z(1.0, 1.0);
  auto x0 = make_complex("x0"), x1 = make_complex("x1");
  Kokkos::fill_random(exec, x0, random_pool, z);
  Kokkos::fill_random(exec, x1, random_pool, z);
  exec.fence();
  auto x0_const = as_input<true>(x0), x1_const = as_input<true>(x1);
  InputGuard guard0(x0_const), guard1(x1_const);

  auto y0 = make_complex("y0"), y1 = make_complex("y1");
  KokkosFFT::Plan plan(exec, x0_const, y0, KokkosFFT::Direction::forward, axes);
  auto x_tmp = make_complex("x_tmp"), y_ref = make_complex("y_ref");
  KokkosFFT::Plan plan_ref(exec, x_tmp, y_ref, KokkosFFT::Direction::forward,
                           axes);

  const double atol = std::same_as<T, float> ? 1.0e-5 : 1.0e-12;
  for (auto norm :
       {KokkosFFT::Normalization::backward, KokkosFFT::Normalization::ortho}) {
    KokkosFFT::execute(plan, x0_const, y0, norm);
    KokkosFFT::execute(plan, x1_const, y1, norm);
    exec.fence();
    guard0.check_unchanged();
    guard1.check_unchanged();

    Kokkos::deep_copy(exec, x_tmp, guard0.original());
    KokkosFFT::execute(plan_ref, x_tmp, y_ref, norm);
    KOKKOSFFT_EXPECT_ALLCLOSE(y0, y_ref, 1.e-5, atol);
    Kokkos::deep_copy(exec, x_tmp, guard1.original());
    KokkosFFT::execute(plan_ref, x_tmp, y_ref, norm);
    KOKKOSFFT_EXPECT_ALLCLOSE(y1, y_ref, 1.e-5, atol);
  }
}

/// \brief The checks of Plans of const input for all the axes of a
/// DIM-dimensional FFT on a View of rank Rank, counted from the start and from
/// the end
template <typename T, typename LayoutType, std::size_t DIM, std::size_t Rank>
void test_const_input_on_all_axes(
    const std::array<std::size_t, Rank>& extents) {
  for (const auto& axes : ordered_axes<DIM, Rank>()) {
    for (const auto& ax : {axes, negative(axes, Rank)}) {
      check_const_input_inplace<T, LayoutType>(extents, ax);
      check_const_input_plan_reuse<T, LayoutType>(extents, ax);
    }
  }
}

/// \brief Count the allocations made through Kokkos by one execution of plan,
/// after a first execution, which may allocate lazily (e.g. Kokkos internal
/// buffers)
template <typename PlanType, typename InViewType, typename OutViewType>
int count_allocations_in_execute(const PlanType& plan, const InViewType& in,
                                 const OutViewType& out) {
  execution_space exec;
  KokkosFFT::execute(plan, in, out);
  exec.fence();

  // The callback is a function pointer without user data, hence it can only
  // count into a variable of static storage
  static int count = 0;
  count            = 0;
  auto callbacks   = Kokkos::Tools::Experimental::get_callbacks();
  // Count the allocations, except the internal ones of Kokkos
  Kokkos::Tools::Experimental::set_allocate_data_callback(
      [](const Kokkos::Tools::SpaceHandle, const char* label, const void*,
         const std::uint64_t) {
        if (!std::string_view(label).starts_with("Kokkos::")) count++;
      });
  KokkosFFT::execute(plan, in, out);
  exec.fence();
  Kokkos::Tools::Experimental::set_callbacks(callbacks);
  return count;
}

/// \brief The number of buffers allocated by the execution of 1D Plans along
/// axis, for C2C, R2C and C2R with and without crop/pad, for non-const and
/// const input, and for in-place C2C
///
/// At most one buffer is allocated: one with transpose or crop/pad (merged
/// into the transpose), none otherwise, except for a const input of C2R,
/// which needs a buffer since the output is too small for the FFT.
///
/// \param[in] extents: Extents of the C2C input and of the real side
/// \param[in] axis: Axis in [0, Rank)
template <typename T, typename LayoutType, std::size_t Rank>
void check_buffer_allocations(const std::array<std::size_t, Rank>& extents,
                              int axis) {
  SCOPED_TRACE(::testing::Message() << "axis = " << axis);
  using complex_type = Kokkos::complex<T>;
  using KokkosFFT::Direction;
  const KokkosFFT::axis_type<1> axes = {axis};
  auto make_real                     = [](const std::string& label,
                      const std::array<std::size_t, Rank>& ext) {
    return make_view<T, LayoutType, execution_space>(label, ext);
  };
  auto make_complex = [](const std::string& label,
                         const std::array<std::size_t, Rank>& ext) {
    return make_view<complex_type, LayoutType, execution_space>(label, ext);
  };
  execution_space exec;

  // Only the contiguous axis needs no transpose
  const int contiguous_axis =
      std::same_as<LayoutType, Kokkos::LayoutRight> ? int(Rank) - 1 : 0;
  const int transpose = axis == contiguous_axis ? 0 : 1;

  // Allocations of the execution of a Plan from in to out with the length n
  // (0: unchanged), with in and with a const View of in
  auto check = [&](const auto& in, const auto& out, std::size_t n,
                   Direction direction, int expected, int expected_const) {
    SCOPED_TRACE(::testing::Message() << "n = " << n);
    std::optional<std::size_t> n_opt;
    if (n > 0) n_opt = n;
    KokkosFFT::Plan plan(exec, in, out, direction, axis, n_opt);
    EXPECT_EQ(count_allocations_in_execute(plan, in, out), expected);

    auto in_const = as_input<true>(in);
    KokkosFFT::Plan plan_const(exec, in_const, out, direction, axis, n_opt);
    EXPECT_EQ(count_allocations_in_execute(plan_const, in_const, out),
              expected_const);
  };

  const std::size_t len = extents.at(axis);
  auto extents_with     = [&](int offset) {
    return modified_extents(extents, axes, std::array<int, 1>{offset});
  };

  // C2C: without transpose nor crop/pad, a const input is copied into out
  auto c  = make_complex("c", extents);
  auto c2 = make_complex("c2", extents);
  check(c, c2, 0, Direction::forward, transpose, transpose);
  // C2C with crop/pad: one buffer for the crop/pad (merged into the
  // transpose)
  auto c_crop = make_complex("c_crop", extents_with(-1));
  auto c_pad  = make_complex("c_pad", extents_with(2));
  check(c, c_crop, len - 1, Direction::forward, 1, 1);
  check(c, c_pad, len + 2, Direction::forward, 1, 1);

  // R2C: without transpose nor crop/pad, a const input is copied into out
  auto r  = make_real("r", extents);
  auto rc = make_complex("rc", r2c_extents(extents, axes));
  check(r, rc, 0, Direction::forward, transpose, transpose);
  auto rc_crop = make_complex("rc_crop", r2c_extents(extents_with(-2), axes));
  check(r, rc_crop, len - 2, Direction::forward, 1, 1);

  // C2R: a const input needs a buffer, since out is too small for the FFT
  check(rc, r, 0, Direction::backward, transpose, 1);
  auto r_pad = make_real("r_pad", extents_with(2));
  check(rc, r_pad, len + 2, Direction::backward, 1, 1);

  // In-place: one buffer with transpose
  KokkosFFT::Plan plan_inplace(exec, c, c, Direction::forward, axis);
  EXPECT_EQ(count_allocations_in_execute(plan_inplace, c, c), transpose);
}

/// \brief check_buffer_allocations for every axis of a View of rank Rank
template <typename T, typename LayoutType, std::size_t Rank>
void test_buffer_allocations_on_all_axes(
    const std::array<std::size_t, Rank>& extents) {
  for (int axis = 0; axis < static_cast<int>(Rank); axis++) {
    check_buffer_allocations<T, LayoutType>(extents, axis);
  }
}

}  // namespace

TYPED_TEST_SUITE(ExecutionSpaceType, execution_spaces);
TYPED_TEST_SUITE(Plans1D, test_types);
TYPED_TEST_SUITE(Plans2D, test_types);
TYPED_TEST_SUITE(Plans3D, test_types);

// Tests for plan constructiblility
TYPED_TEST(ExecutionSpaceType, is_allowed_space) {
  using execution_space_type = typename TestFixture::execution_space_type;
  test_allowed_exec_space<execution_space_type>();
}

// Tests for 1D FFT plan on 1D View
TYPED_TEST(ExecutionSpaceType, is_constrcutrible) {
  using execution_space_type = typename TestFixture::execution_space_type;
  test_plan_constructible<execution_space_type>();
}

// Tests for 1D FFT plan on 1D View
TYPED_TEST(Plans1D, 1DFFT_1DView) {
  using float_type  = typename TestFixture::float_type;
  using layout_type = typename TestFixture::layout_type;

  test_plans_on_all_axes<float_type, layout_type, 1, 1>({30});
}

// Tests for 1D batched FFT plan on 2D View
TYPED_TEST(Plans1D, 1DFFT_batched_2DView) {
  using float_type  = typename TestFixture::float_type;
  using layout_type = typename TestFixture::layout_type;

  test_plans_on_all_axes<float_type, layout_type, 1, 2>({10, 6});
}

// Tests for 1D batched FFT plan on 3D View
TYPED_TEST(Plans1D, 1DFFT_batched_3DView) {
  using float_type  = typename TestFixture::float_type;
  using layout_type = typename TestFixture::layout_type;

  test_plans_on_all_axes<float_type, layout_type, 1, 3>({10, 6, 8});
}

// Tests for 2D FFT plan on 2D View
TYPED_TEST(Plans2D, 2DFFT_2DView) {
  using float_type  = typename TestFixture::float_type;
  using layout_type = typename TestFixture::layout_type;

  test_plans_on_all_axes<float_type, layout_type, 2, 2>({10, 6});
}

// Tests for 2D batched FFT plan on 3D View
TYPED_TEST(Plans2D, 2DFFT_3DView) {
  using float_type  = typename TestFixture::float_type;
  using layout_type = typename TestFixture::layout_type;

  test_plans_on_all_axes<float_type, layout_type, 2, 3>({10, 6, 8});
}

// Tests for 3D FFT plan on 3D View
TYPED_TEST(Plans3D, 3DFFT_3DView) {
  using float_type  = typename TestFixture::float_type;
  using layout_type = typename TestFixture::layout_type;

  test_plans_on_all_axes<float_type, layout_type, 3, 3>({10, 6, 8});
}

// Tests for 1D FFT plans on overlapping input/output Views
TYPED_TEST(Plans1D, 1DFFT_1DView_overlap) {
  using float_type  = typename TestFixture::float_type;
  using layout_type = typename TestFixture::layout_type;

  test_plan_1dfft_1dview_overlap<float_type, layout_type>();
}

// Tests for Plans of const input Views
TYPED_TEST(Plans1D, 1DFFT_2DView_const) {
  using float_type  = typename TestFixture::float_type;
  using layout_type = typename TestFixture::layout_type;

  test_const_input_on_all_axes<float_type, layout_type, 1, 2>({4, 6});
}

TYPED_TEST(Plans2D, 2DFFT_2DView_const) {
  using float_type  = typename TestFixture::float_type;
  using layout_type = typename TestFixture::layout_type;

  test_const_input_on_all_axes<float_type, layout_type, 2, 2>({4, 6});
}

// Tests for the number of buffers allocated by the execution of a Plan
TYPED_TEST(Plans1D, 1DFFT_batched_3DView_buffers) {
  using float_type  = typename TestFixture::float_type;
  using layout_type = typename TestFixture::layout_type;

  test_buffer_allocations_on_all_axes<float_type, layout_type, 3>({4, 5, 6});
}
