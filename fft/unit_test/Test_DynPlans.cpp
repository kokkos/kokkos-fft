// SPDX-FileCopyrightText: (C) The Kokkos-FFT development team, see COPYRIGHT.md file
//
// SPDX-License-Identifier: MIT OR Apache-2.0 WITH LLVM-exception

#include <algorithm>
#include <array>
#include <concepts>
#include <cstddef>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <gtest/gtest.h>
#include <Kokkos_Core.hpp>
#include <Kokkos_Random.hpp>
#include "KokkosFFT_Convert_Types.hpp"
#include "KokkosFFT_DynPlans.hpp"
#include "KokkosFFT_Layout.hpp"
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
struct CompileTestDynPlan : public ::testing::Test {
  using execution_space_type = T;

  virtual void SetUp() {
    GTEST_SKIP() << "Skipping all tests for this fixture";
  }
};

template <typename T>
struct TestDynPlans : public ::testing::Test {
  using float_type   = typename T::first_type;
  using complex_type = Kokkos::complex<float_type>;
  using layout_type  = typename T::second_type;
};

// The same fixture, kept for the names of the workspace tests
template <typename T>
struct TestGetWorkSpaceSize : public TestDynPlans<T> {};

/// \brief Calls check(std::integral_constant<std::size_t, Rank>{}) for every
/// Rank in [FFT_DIM, 8], the ranks of the Views of an FFT_DIM-dimensional
/// DynPlan. Rank is passed as an argument so that check can deduce it.
template <std::size_t FFT_DIM, typename F>
void for_each_rank(F&& check) {
  [&]<std::size_t... Is>(std::index_sequence<Is...>) {
    (check(std::integral_constant<std::size_t, FFT_DIM + Is>{}), ...);
  }(std::make_index_sequence<9 - FFT_DIM>{});
}

/// \brief Extents of the input View of rank DIM
template <std::size_t DIM>
std::array<std::size_t, DIM> input_extents() {
  std::array<std::size_t, DIM> extents{};
  for (std::size_t i = 0; i < extents.size(); i++) {
    extents.at(i) = i % 2 == 0 ? 6 : 5;
  }
  return extents;
}

/// \brief The FFT_DIM innermost axes that a DynPlan transforms, the innermost
/// one last
template <typename LayoutType, std::size_t FFT_DIM>
KokkosFFT::axis_type<FFT_DIM> innermost_axes() {
  KokkosFFT::axis_type<FFT_DIM> axes;
  if constexpr (std::same_as<LayoutType, typename Kokkos::LayoutLeft>) {
    axes = KokkosFFT::Impl::index_sequence<int, FFT_DIM, 0>();
    std::reverse(axes.begin(), axes.end());
  } else {
    axes = KokkosFFT::Impl::index_sequence<int, FFT_DIM,
                                           -static_cast<int>(FFT_DIM)>();
  }
  return axes;
}

// Tests for execution space
template <typename ExecutionSpace, typename InValueType, typename OutValueType>
void test_dynplan_constructible() {
  using InView1DType  = Kokkos::View<InValueType*, ExecutionSpace>;
  using OutView1DType = Kokkos::View<OutValueType*, ExecutionSpace>;
  using DynPlanType =
      KokkosFFT::DynPlan<ExecutionSpace, InView1DType, OutView1DType>;

#if defined(KOKKOSFFT_HAS_DEVICE_TPL)
#if defined(KOKKOSFFT_ENABLE_TPL_FFTW)
  // A plan can be constructible from Kokkos::DefaultExecutionSpace,
  // Kokkos::DefaultHostExecutionSpace or Kokkos::Serial (if enabled)
  static_assert(
      std::is_constructible_v<DynPlanType, const ExecutionSpace&, InView1DType&,
                              OutView1DType&, KokkosFFT::Direction, int>);
#else
  // Only device backend library is available
  if constexpr (std::same_as<ExecutionSpace, Kokkos::DefaultExecutionSpace>) {
    static_assert(std::is_constructible_v<DynPlanType, const ExecutionSpace&,
                                          InView1DType&, OutView1DType&,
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
    static_assert(std::is_constructible_v<DynPlanType, const ExecutionSpace&,
                                          InView1DType&, OutView1DType&,
                                          KokkosFFT::Direction, int>);
  }
#else
  // A plan can be constructible from HostSpace
  static_assert(
      std::is_constructible_v<DynPlanType, const ExecutionSpace&, InView1DType&,
                              OutView1DType&, KokkosFFT::Direction, int>);
#endif
#endif
}

template <typename T, typename LayoutType, std::size_t DIM, std::size_t FFT_DIM>
void test_get_required_workspace_size() {
  SCOPED_TRACE(::testing::Message()
               << "rank = " << DIM << ", fft_dim = " << FFT_DIM);
  using complex_type    = Kokkos::complex<T>;
  const auto in_extents = input_extents<DIM>();
  const auto out_extents =
      r2c_extents(in_extents, innermost_axes<LayoutType, FFT_DIM>());

  auto u     = make_view<T, LayoutType, execution_space>("u", in_extents);
  auto u_inv = make_view<T, LayoutType, execution_space>("u_inv", in_extents);
  auto u_hat = make_view<complex_type, LayoutType, execution_space>(
      "u_hat", out_extents);

  // Calculate with DynPlan
  execution_space exec;
  KokkosFFT::DynPlan plan_r2c(exec, u, u_hat, KokkosFFT::Direction::forward,
                              FFT_DIM);
  KokkosFFT::DynPlan plan_c2r(exec, u_hat, u_inv,
                              KokkosFFT::Direction::backward, FFT_DIM);
  KokkosFFT::DynPlan plan_c2c(exec, u_hat, u_hat, KokkosFFT::Direction::forward,
                              FFT_DIM);

  // Using aligned data
  auto workspace_size_r2c =
      KokkosFFT::compute_required_workspace_size<complex_type>(plan_r2c);
  auto workspace_size_r2c_c2r =
      KokkosFFT::compute_required_workspace_size<complex_type>(plan_r2c,
                                                               plan_c2r);
  auto workspace_size =
      KokkosFFT::compute_required_workspace_size<complex_type>(
          plan_r2c, plan_c2r, plan_c2c);

  // Compute reference
  auto ws_r2c = plan_r2c.workspace_size(sizeof(complex_type));
  auto ws_c2r = plan_c2r.workspace_size(sizeof(complex_type));
  auto ws_c2c = plan_c2c.workspace_size(sizeof(complex_type));

  auto ref_workspace_size_r2c     = ws_r2c;
  auto ref_workspace_size_r2c_c2r = std::max(ws_r2c, ws_c2r);
  auto ref_workspace_size         = std::max({ws_r2c, ws_c2r, ws_c2c});

  EXPECT_EQ(workspace_size_r2c, ref_workspace_size_r2c);
  EXPECT_EQ(workspace_size_r2c_c2r, ref_workspace_size_r2c_c2r);
  EXPECT_EQ(workspace_size, ref_workspace_size);
}

template <typename T, typename LayoutType, std::size_t DIM, std::size_t FFT_DIM>
void test_dynplan() {
  SCOPED_TRACE(::testing::Message()
               << "rank = " << DIM << ", fft_dim = " << FFT_DIM);
  using float_type       = KokkosFFT::Impl::base_floating_point_type<T>;
  using complex_type     = Kokkos::complex<float_type>;
  constexpr bool is_R2C  = KokkosFFT::Impl::is_real_v<T>;
  const auto in_extents  = input_extents<DIM>();
  const auto axes        = innermost_axes<LayoutType, FFT_DIM>();
  const auto out_extents = is_R2C ? r2c_extents(in_extents, axes) : in_extents;

  auto u     = make_view<T, LayoutType, execution_space>("u", in_extents);
  auto u_inv = make_view<T, LayoutType, execution_space>("u_inv", in_extents);
  auto u_hat = make_view<complex_type, LayoutType, execution_space>(
      "u_hat", out_extents);
  auto u_hat_ref = make_view<complex_type, LayoutType, execution_space>(
      "u_hat_ref", out_extents);

  // Make a reference with a basic-API
  execution_space exec;
  Kokkos::Random_XorShift64_Pool<execution_space> random_pool(/*seed=*/12345);
  Kokkos::fill_random(exec, u, random_pool, 1.0);
  exec.fence();
  InputGuard guard(u);

  KokkosFFT::Plan plan(exec, u, u_hat_ref, KokkosFFT::Direction::forward, axes);
  KokkosFFT::execute(plan, u, u_hat_ref, KokkosFFT::Normalization::backward);

  // Some backends (e.g. hipFFT) overwrite the input: restore it
  guard.restore();

  // Calculate with DynPlan
  KokkosFFT::DynPlan plan_f(exec, u, u_hat, KokkosFFT::Direction::forward,
                            FFT_DIM);
  KokkosFFT::DynPlan plan_b(exec, u_hat, u_inv, KokkosFFT::Direction::backward,
                            FFT_DIM);

  // Using aligned data
  auto workspace_size =
      KokkosFFT::compute_required_workspace_size<complex_type>(plan_f, plan_b);

  // Allocate a 1D data buffer and set work areas
  using BufferType = Kokkos::View<complex_type*, execution_space>;
  BufferType buffer("buffer", workspace_size);
  plan_f.set_work_area(buffer);
  plan_b.set_work_area(buffer);

  auto atol = std::same_as<float_type, float> ? 1.0e-6 : 1.0e-12;
  KokkosFFT::execute(plan_f, u, u_hat);
  exec.fence();
  KOKKOSFFT_EXPECT_ALLCLOSE(u_hat, u_hat_ref, 1.e-5, atol);

#if !defined(KOKKOS_ENABLE_SYCL)
  // FIXME_SYCL: if we touch buffer, it gives the wrong result
  Kokkos::fill_random(exec, buffer, random_pool, 1.0);
#endif

  KokkosFFT::execute(plan_b, u_hat, u_inv);
  exec.fence();
  KOKKOSFFT_EXPECT_ALLCLOSE(u_inv, guard.original(), 1.e-5, atol);

  // Check if errors are correctly raised against too small buffer size
  if (workspace_size > 0) {
    BufferType small_buffer("small_buffer", workspace_size - 1);
    EXPECT_THROW({ plan_f.set_work_area(small_buffer); }, std::runtime_error);

    EXPECT_THROW({ plan_b.set_work_area(small_buffer); }, std::runtime_error);
  }
}

// Tests for overlapping input/output Views
template <typename T, typename LayoutType>
void test_dynplan_overlap() {
  const std::size_t n = 16;
  using ComplexView1DType =
      Kokkos::View<Kokkos::complex<T>*, LayoutType, execution_space>;
  execution_space exec;

  // Partial overlap: neither in-place nor out-of-place
  ComplexView1DType buffer("buffer", 2 * n);
  ComplexView1DType in(buffer.data(), n),
      out_partial(buffer.data() + 1, n);  // starts inside in
  EXPECT_THROW(
      {
        KokkosFFT::DynPlan plan(exec, in, out_partial,
                                KokkosFFT::Direction::forward, /*dim=*/1);
      },
      std::runtime_error);

  // Plans executed with Views whose placement differs from the plan. The
  // check runs before the FFT, so no work area is needed.
  ComplexView1DType a("a", n), b("b", n), a_alias(a.data(), n);
  KokkosFFT::DynPlan plan_out_of_place(exec, a, b,
                                       KokkosFFT::Direction::forward,
                                       /*dim=*/1);
  KokkosFFT::DynPlan plan_in_place(exec, a, a, KokkosFFT::Direction::forward,
                                   /*dim=*/1);

  // Out-of-place plan with aliased or partly overlapping Views
  EXPECT_THROW(KokkosFFT::execute(plan_out_of_place, a, a_alias),
               std::runtime_error);
  EXPECT_THROW(KokkosFFT::execute(plan_out_of_place, in, out_partial),
               std::runtime_error);

  // In-place plan with separate or partly overlapping Views
  EXPECT_THROW(KokkosFFT::execute(plan_in_place, a, b), std::runtime_error);
  EXPECT_THROW(KokkosFFT::execute(plan_in_place, in, out_partial),
               std::runtime_error);

  // Views on null data, e.g. a plan made before the data is allocated: two
  // null Views count as in-place, so the plan can be made and then executed on
  // in-place Views
  using complex_type = Kokkos::complex<T>;
  ComplexView1DType in_null(static_cast<complex_type*>(nullptr), n),
      out_null(static_cast<complex_type*>(nullptr), n);
  KokkosFFT::DynPlan plan_null(exec, in_null, out_null,
                               KokkosFFT::Direction::forward, /*dim=*/1);
  using BufferType = Kokkos::View<complex_type*, execution_space>;
  BufferType work(
      "work",
      KokkosFFT::compute_required_workspace_size<complex_type>(plan_null));
  plan_null.set_work_area(work);

  Kokkos::Random_XorShift64_Pool<execution_space> random_pool(/*seed=*/12345);
  const complex_type z(1.0, 1.0);
  ComplexView1DType c("c", n), c_ref("c_ref", n), c_hat_ref("c_hat_ref", n);
  Kokkos::fill_random(exec, c, random_pool, z);
  Kokkos::deep_copy(exec, c_ref, c);
  KokkosFFT::Plan plan_ref(exec, c_ref, c_hat_ref,
                           KokkosFFT::Direction::forward, /*axis=*/-1);
  KokkosFFT::execute(plan_ref, c_ref, c_hat_ref);
  KokkosFFT::execute(plan_null, c, c);
  exec.fence();

  const double atol = std::same_as<T, float> ? 1.0e-6 : 1.0e-12;
  KOKKOSFFT_EXPECT_ALLCLOSE(c, c_hat_ref, 1.e-5, atol);
  EXPECT_THROW(KokkosFFT::execute(plan_null, a, b), std::runtime_error);
}

}  // namespace

TYPED_TEST_SUITE(CompileTestDynPlan, execution_spaces);
TYPED_TEST_SUITE(TestGetWorkSpaceSize, test_types);
TYPED_TEST_SUITE(TestDynPlans, test_types);

// Tests for plan constructiblility
TYPED_TEST(CompileTestDynPlan, is_constrcutrible) {
  using execution_space_type = typename TestFixture::execution_space_type;
  using real_type            = double;
  using complex_type         = Kokkos::complex<real_type>;
  test_dynplan_constructible<execution_space_type, real_type, complex_type>();
  test_dynplan_constructible<execution_space_type, complex_type, real_type>();
  test_dynplan_constructible<execution_space_type, complex_type,
                             complex_type>();
}

// Tests for get_required_workspace_size on Views of rank FFT_DIM to 8
TYPED_TEST(TestGetWorkSpaceSize, FFT1D) {
  using float_type  = typename TestFixture::float_type;
  using layout_type = typename TestFixture::layout_type;

  for_each_rank<1>(
      []<std::size_t Rank>(std::integral_constant<std::size_t, Rank>) {
        test_get_required_workspace_size<float_type, layout_type, Rank, 1>();
      });
}

TYPED_TEST(TestGetWorkSpaceSize, FFT2D) {
  using float_type  = typename TestFixture::float_type;
  using layout_type = typename TestFixture::layout_type;

  for_each_rank<2>(
      []<std::size_t Rank>(std::integral_constant<std::size_t, Rank>) {
        test_get_required_workspace_size<float_type, layout_type, Rank, 2>();
      });
}

TYPED_TEST(TestGetWorkSpaceSize, FFT3D) {
  using float_type  = typename TestFixture::float_type;
  using layout_type = typename TestFixture::layout_type;

  for_each_rank<3>(
      []<std::size_t Rank>(std::integral_constant<std::size_t, Rank>) {
        test_get_required_workspace_size<float_type, layout_type, Rank, 3>();
      });
}

// Tests for DynPlans on Views of rank FFT_DIM to 8
TYPED_TEST(TestDynPlans, FFT1D_R2C) {
  using value_type  = typename TestFixture::float_type;
  using layout_type = typename TestFixture::layout_type;

  for_each_rank<1>(
      []<std::size_t Rank>(std::integral_constant<std::size_t, Rank>) {
        test_dynplan<value_type, layout_type, Rank, 1>();
      });
}

TYPED_TEST(TestDynPlans, FFT1D_C2C) {
  using value_type  = typename TestFixture::complex_type;
  using layout_type = typename TestFixture::layout_type;

  for_each_rank<1>(
      []<std::size_t Rank>(std::integral_constant<std::size_t, Rank>) {
        test_dynplan<value_type, layout_type, Rank, 1>();
      });
}

TYPED_TEST(TestDynPlans, FFT2D_R2C) {
  using value_type  = typename TestFixture::float_type;
  using layout_type = typename TestFixture::layout_type;

  for_each_rank<2>(
      []<std::size_t Rank>(std::integral_constant<std::size_t, Rank>) {
        test_dynplan<value_type, layout_type, Rank, 2>();
      });
}

TYPED_TEST(TestDynPlans, FFT2D_C2C) {
  using value_type  = typename TestFixture::complex_type;
  using layout_type = typename TestFixture::layout_type;

  for_each_rank<2>(
      []<std::size_t Rank>(std::integral_constant<std::size_t, Rank>) {
        test_dynplan<value_type, layout_type, Rank, 2>();
      });
}

TYPED_TEST(TestDynPlans, FFT3D_R2C) {
  using value_type  = typename TestFixture::float_type;
  using layout_type = typename TestFixture::layout_type;

  for_each_rank<3>(
      []<std::size_t Rank>(std::integral_constant<std::size_t, Rank>) {
        test_dynplan<value_type, layout_type, Rank, 3>();
      });
}

TYPED_TEST(TestDynPlans, FFT3D_C2C) {
  using value_type  = typename TestFixture::complex_type;
  using layout_type = typename TestFixture::layout_type;

  for_each_rank<3>(
      []<std::size_t Rank>(std::integral_constant<std::size_t, Rank>) {
        test_dynplan<value_type, layout_type, Rank, 3>();
      });
}

// Tests for DynPlans on overlapping input/output Views
TYPED_TEST(TestDynPlans, overlap) {
  using float_type  = typename TestFixture::float_type;
  using layout_type = typename TestFixture::layout_type;

  test_dynplan_overlap<float_type, layout_type>();
}
