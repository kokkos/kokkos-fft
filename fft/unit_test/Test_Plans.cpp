// SPDX-FileCopyrightText: (C) The Kokkos-FFT development team, see COPYRIGHT.md file
//
// SPDX-License-Identifier: MIT OR Apache-2.0 WITH LLVM-exception

#include <array>
#include <concepts>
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

template <std::size_t DIM>
using axes_type = std::array<int, DIM>;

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
  if constexpr (std::is_same_v<ExecutionSpace, Kokkos::DefaultExecutionSpace>) {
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
  if constexpr (std::is_same_v<ExecutionSpace, Kokkos::DefaultExecutionSpace>) {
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
  if constexpr (std::is_same_v<ExecutionSpace, Kokkos::DefaultExecutionSpace>) {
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
  if constexpr (!std::is_same_v<ExecutionSpace,
                                Kokkos::DefaultExecutionSpace>) {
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

// Tests for 1D FFT Plans
template <typename T, typename LayoutType>
void test_plan_1dfft_1dview() {
  const int n          = 30;
  using RealView1DType = Kokkos::View<T*, LayoutType, execution_space>;
  using ComplexView1DType =
      Kokkos::View<Kokkos::complex<T>*, LayoutType, execution_space>;

  RealView1DType x("x", n);
  ComplexView1DType x_c("x_c", n / 2 + 1);
  ComplexView1DType x_cin("x_cin", n), x_cout("x_cout", n);

  // R2C plan
  KokkosFFT::Plan plan_r2c_axis_0(execution_space(), x, x_c,
                                  KokkosFFT::Direction::forward,
                                  /*axis=*/0);
  KokkosFFT::Plan plan_r2c_axes_0(execution_space(), x, x_c,
                                  KokkosFFT::Direction::forward,
                                  /*axes=*/axes_type<1>({0}));

  // C2R plan
  KokkosFFT::Plan plan_c2r_axis0(execution_space(), x_c, x,
                                 KokkosFFT::Direction::backward,
                                 /*axis=*/0);
  KokkosFFT::Plan plan_c2r_axes0(execution_space(), x_c, x,
                                 KokkosFFT::Direction::backward,
                                 /*axes=*/axes_type<1>({0}));

  // C2C plan
  KokkosFFT::Plan plan_c2c_f_axis0(execution_space(), x_cin, x_cout,
                                   KokkosFFT::Direction::forward,
                                   /*axis=*/0);
  KokkosFFT::Plan plan_c2c_f_axes0(execution_space(), x_cin, x_cout,
                                   KokkosFFT::Direction::backward,
                                   /*axes=*/axes_type<1>({0}));

  // Check if errors are correctly raised against wrong direction
  // Input Real, Output Complex -> must be forward plan
  EXPECT_THROW(
      {
        KokkosFFT::Plan wrong_plan_r2c_axis0(execution_space(), x, x_c,
                                             KokkosFFT::Direction::backward,
                                             /*axis=*/0);
      },
      std::runtime_error);
  EXPECT_THROW(
      {
        KokkosFFT::Plan wrong_plan_r2c_axes0(execution_space(), x, x_c,
                                             KokkosFFT::Direction::backward,
                                             /*axes=*/axes_type<1>({0}));
      },
      std::runtime_error);

  // Input Complex, Output Real -> must be backward plan
  EXPECT_THROW(
      {
        KokkosFFT::Plan wrong_plan_c2r_axis0(execution_space(), x_c, x,
                                             KokkosFFT::Direction::forward,
                                             /*axis=*/0);
      },
      std::runtime_error);
  EXPECT_THROW(
      {
        KokkosFFT::Plan wrong_plan_c2r_axes0(execution_space(), x_c, x,
                                             KokkosFFT::Direction::forward,
                                             /*axes=*/axes_type<1>({0}));
      },
      std::runtime_error);
}

template <typename T, typename LayoutType>
void test_plan_1dfft_2dview() {
  const int n0 = 10, n1 = 6;
  using RealView2DType = Kokkos::View<T**, LayoutType, execution_space>;
  using ComplexView2DType =
      Kokkos::View<Kokkos::complex<T>**, LayoutType, execution_space>;
  RealView2DType x("x", n0, n1);
  ComplexView2DType x_c_axis_0("x_c_axis_0", n0 / 2 + 1, n1),
      x_c_axis_1("x_c_axis_1", n0, n1 / 2 + 1);
  ComplexView2DType x_cin("x_cin", n0, n1), x_cout("x_cout", n0, n1);

  // R2C plan
  KokkosFFT::Plan plan_r2c_axis_0(execution_space(), x, x_c_axis_0,
                                  KokkosFFT::Direction::forward,
                                  /*axis=*/0);
  KokkosFFT::Plan plan_r2c_axis_1(execution_space(), x, x_c_axis_1,
                                  KokkosFFT::Direction::forward,
                                  /*axis=*/1);
  KokkosFFT::Plan plan_r2c_axis_minus1(execution_space(), x, x_c_axis_1,
                                       KokkosFFT::Direction::forward,
                                       /*axis=*/-1);

  // C2R plan
  KokkosFFT::Plan plan_c2r_axis_0(execution_space(), x_c_axis_0, x,
                                  KokkosFFT::Direction::backward,
                                  /*axis=*/0);
  KokkosFFT::Plan plan_c2r_axis_1(execution_space(), x_c_axis_1, x,
                                  KokkosFFT::Direction::backward,
                                  /*axis=*/1);
  KokkosFFT::Plan plan_c2r_axis_minus1(execution_space(), x_c_axis_1, x,
                                       KokkosFFT::Direction::backward,
                                       /*axis=*/-1);

  // C2C plan
  KokkosFFT::Plan plan_c2c_f_axis_0(execution_space(), x_cin, x_cout,
                                    KokkosFFT::Direction::forward,
                                    /*axis=*/0);
  KokkosFFT::Plan plan_c2c_f_axis_1(execution_space(), x_cin, x_cout,
                                    KokkosFFT::Direction::forward,
                                    /*axis=*/1);

  // Check if errors are correctly raised against wrong direction
  // Input Real, Output Complex -> must be forward plan
  EXPECT_THROW(
      {
        KokkosFFT::Plan wrong_plan_r2c_axis_0(execution_space(), x, x_c_axis_0,
                                              KokkosFFT::Direction::backward,
                                              /*axis=*/0);
      },
      std::runtime_error);
  EXPECT_THROW(
      {
        KokkosFFT::Plan wrong_plan_r2c_axis_1(execution_space(), x, x_c_axis_1,
                                              KokkosFFT::Direction::backward,
                                              /*axis=*/1);
      },
      std::runtime_error);
  EXPECT_THROW(
      {
        KokkosFFT::Plan wrong_plan_r2c_axis_minus1(
            execution_space(), x, x_c_axis_1, KokkosFFT::Direction::backward,
            /*axis=*/-1);
      },
      std::runtime_error);

  // Input Complex, Output Real -> must be backward plan
  EXPECT_THROW(
      {
        KokkosFFT::Plan wrong_plan_c2r_axis_0(execution_space(), x_c_axis_0, x,
                                              KokkosFFT::Direction::forward,
                                              /*axis=*/0);
      },
      std::runtime_error);
  EXPECT_THROW(
      {
        KokkosFFT::Plan wrong_plan_c2r_axis_1(execution_space(), x_c_axis_1, x,
                                              KokkosFFT::Direction::forward,
                                              /*axis=*/1);
      },
      std::runtime_error);
  EXPECT_THROW(
      {
        KokkosFFT::Plan wrong_plan_c2r_axis_minus1(
            execution_space(), x_c_axis_1, x, KokkosFFT::Direction::forward,
            /*axis=*/-1);
      },
      std::runtime_error);
}

template <typename T, typename LayoutType>
void test_plan_1dfft_3dview() {
  const int n0 = 10, n1 = 6, n2 = 8;
  using RealView3DType = Kokkos::View<T***, LayoutType, execution_space>;
  using ComplexView3DType =
      Kokkos::View<Kokkos::complex<T>***, LayoutType, execution_space>;

  RealView3DType x("x", n0, n1, n2);
  ComplexView3DType x_c_axis_0("x_c_axis_0", n0 / 2 + 1, n1, n2),
      x_c_axis_1("x_c_axis_1", n0, n1 / 2 + 1, n2),
      x_c_axis_2("x_c_axis_2", n0, n1, n2 / 2 + 1);
  ComplexView3DType x_cin("x_cin", n0, n1, n2), x_cout("x_cout", n0, n1, n2);

  // R2C plan
  KokkosFFT::Plan plan_r2c_axis_0(execution_space(), x, x_c_axis_0,
                                  KokkosFFT::Direction::forward,
                                  /*axis=*/0);
  KokkosFFT::Plan plan_r2c_axis_1(execution_space(), x, x_c_axis_1,
                                  KokkosFFT::Direction::forward,
                                  /*axis=*/1);
  KokkosFFT::Plan plan_r2c_axis_2(execution_space(), x, x_c_axis_2,
                                  KokkosFFT::Direction::forward,
                                  /*axis=*/2);

  // C2R plan
  KokkosFFT::Plan plan_c2r_axis_0(execution_space(), x_c_axis_0, x,
                                  KokkosFFT::Direction::backward,
                                  /*axis=*/0);
  KokkosFFT::Plan plan_c2r_axis_1(execution_space(), x_c_axis_1, x,
                                  KokkosFFT::Direction::backward,
                                  /*axis=*/1);
  KokkosFFT::Plan plan_c2r_axis_2(execution_space(), x_c_axis_2, x,
                                  KokkosFFT::Direction::backward,
                                  /*axis=*/2);

  // C2C plan
  KokkosFFT::Plan plan_c2c_f_axis_0(execution_space(), x_cin, x_cout,
                                    KokkosFFT::Direction::forward,
                                    /*axis=*/0);
  KokkosFFT::Plan plan_c2c_f_axis_1(execution_space(), x_cin, x_cout,
                                    KokkosFFT::Direction::forward,
                                    /*axis=*/1);
  KokkosFFT::Plan plan_c2c_f_axis_2(execution_space(), x_cin, x_cout,
                                    KokkosFFT::Direction::forward,
                                    /*axis=*/2);
  KokkosFFT::Plan plan_c2c_b_axis_0(execution_space(), x_cin, x_cout,
                                    KokkosFFT::Direction::backward,
                                    /*axis=*/0);
  KokkosFFT::Plan plan_c2c_b_axis_1(execution_space(), x_cin, x_cout,
                                    KokkosFFT::Direction::backward,
                                    /*axis=*/1);
  KokkosFFT::Plan plan_c2c_b_axis_2(execution_space(), x_cin, x_cout,
                                    KokkosFFT::Direction::backward,
                                    /*axis=*/2);

  // Check if errors are correctly raised against wrong direction
  // Input Real, Output Complex -> must be forward plan
  EXPECT_THROW(
      {
        KokkosFFT::Plan wrong_plan_r2c_axis_0(execution_space(), x, x_c_axis_0,
                                              KokkosFFT::Direction::backward,
                                              /*axis=*/0);
      },
      std::runtime_error);
  EXPECT_THROW(
      {
        KokkosFFT::Plan wrong_plan_r2c_axis_1(execution_space(), x, x_c_axis_1,
                                              KokkosFFT::Direction::backward,
                                              /*axis=*/1);
      },
      std::runtime_error);

  EXPECT_THROW(
      {
        KokkosFFT::Plan wrong_plan_r2c_axis_2(execution_space(), x, x_c_axis_2,
                                              KokkosFFT::Direction::backward,
                                              /*axis=*/2);
      },
      std::runtime_error);

  // Input Complex, Output Real -> must be backward plan
  EXPECT_THROW(
      {
        KokkosFFT::Plan wrong_plan_c2r_axis_0(execution_space(), x_c_axis_0, x,
                                              KokkosFFT::Direction::forward,
                                              /*axis=*/0);
      },
      std::runtime_error);
  EXPECT_THROW(
      {
        KokkosFFT::Plan wrong_plan_c2r_axis_1(execution_space(), x_c_axis_1, x,
                                              KokkosFFT::Direction::forward,
                                              /*axis=*/1);
      },
      std::runtime_error);

  EXPECT_THROW(
      {
        KokkosFFT::Plan wrong_plan_c2r_axis_2(execution_space(), x_c_axis_2, x,
                                              KokkosFFT::Direction::forward,
                                              /*axis=*/2);
      },
      std::runtime_error);
}

// Tests for 2D FFT Plans
template <typename T, typename LayoutType>
void test_plan_2dfft_2dview() {
  const int n0 = 10, n1 = 6;
  using RealView2DType = Kokkos::View<T**, LayoutType, execution_space>;
  using ComplexView2DType =
      Kokkos::View<Kokkos::complex<T>**, LayoutType, execution_space>;
  RealView2DType x("x", n0, n1);
  ComplexView2DType x_c_axis_0("x_c_axis_0", n0 / 2 + 1, n1),
      x_c_axis_1("x_c_axis_1", n0, n1 / 2 + 1);
  ComplexView2DType x_cin("x_cin", n0, n1), x_cout("x_cout", n0, n1);

  // R2C plan
  KokkosFFT::Plan plan_r2c_axes_0_1(execution_space(), x, x_c_axis_1,
                                    KokkosFFT::Direction::forward,
                                    /*axes=*/axes_type<2>({0, 1}));
  KokkosFFT::Plan plan_r2c_axes_1_0(execution_space(), x, x_c_axis_0,
                                    KokkosFFT::Direction::forward,
                                    /*axes=*/axes_type<2>({1, 0}));

  // C2R plan
  KokkosFFT::Plan plan_c2r_axes_0_1(execution_space(), x_c_axis_1, x,
                                    KokkosFFT::Direction::backward,
                                    /*axes=*/axes_type<2>({0, 1}));
  KokkosFFT::Plan plan_c2r_axes_1_0(execution_space(), x_c_axis_0, x,
                                    KokkosFFT::Direction::backward,
                                    /*axes=*/axes_type<2>({1, 0}));

  // C2C plan
  KokkosFFT::Plan plan_c2c_f_axes_0_1(execution_space(), x_cin, x_cout,
                                      KokkosFFT::Direction::forward,
                                      /*axes=*/axes_type<2>({0, 1}));
  KokkosFFT::Plan plan_c2c_f_axes_1_0(execution_space(), x_cin, x_cout,
                                      KokkosFFT::Direction::forward,
                                      /*axes=*/axes_type<2>({1, 0}));

  // Check if errors are correctly raised against wrong direction
  // Input Real, Output Complex -> must be forward plan
  EXPECT_THROW(
      {
        KokkosFFT::Plan wrong_plan_r2c_axes_0_1(
            execution_space(), x, x_c_axis_1, KokkosFFT::Direction::backward,
            /*axes=*/axes_type<2>({0, 1}));
      },
      std::runtime_error);
  EXPECT_THROW(
      {
        KokkosFFT::Plan wrong_plan_r2c_axes_1_0(
            execution_space(), x, x_c_axis_0, KokkosFFT::Direction::backward,
            /*axes=*/axes_type<2>({1, 0}));
      },
      std::runtime_error);

  // Input Complex, Output Real -> must be backward plan
  EXPECT_THROW(
      {
        KokkosFFT::Plan wrong_plan_c2r_axes_0_1(
            execution_space(), x_c_axis_1, x, KokkosFFT::Direction::forward,
            /*axes=*/axes_type<2>({0, 1}));
      },
      std::runtime_error);
  EXPECT_THROW(
      {
        KokkosFFT::Plan wrong_plan_c2r_axes_1_0(
            execution_space(), x_c_axis_0, x, KokkosFFT::Direction::forward,
            /*axes=*/axes_type<2>({1, 0}));
      },
      std::runtime_error);
}

template <typename T, typename LayoutType>
void test_plan_2dfft_3dview() {
  const int n0 = 10, n1 = 6, n2 = 8;
  using RealView3DType = Kokkos::View<T***, LayoutType, execution_space>;
  using ComplexView3DType =
      Kokkos::View<Kokkos::complex<T>***, LayoutType, execution_space>;

  RealView3DType x("x", n0, n1, n2);
  ComplexView3DType x_c_axis_0("x_c_axis_0", n0 / 2 + 1, n1, n2),
      x_c_axis_1("x_c_axis_1", n0, n1 / 2 + 1, n2),
      x_c_axis_2("x_c_axis_2", n0, n1, n2 / 2 + 1);
  ComplexView3DType x_cin("x_cin", n0, n1, n2), x_cout("x_cout", n0, n1, n2);

  // R2C plan
  KokkosFFT::Plan plan_r2c_axes_0_1(execution_space(), x, x_c_axis_1,
                                    KokkosFFT::Direction::forward,
                                    /*axes=*/axes_type<2>({0, 1}));
  KokkosFFT::Plan plan_r2c_axes_0_2(execution_space(), x, x_c_axis_2,
                                    KokkosFFT::Direction::forward,
                                    /*axes=*/axes_type<2>({0, 2}));
  KokkosFFT::Plan plan_r2c_axes_1_0(execution_space(), x, x_c_axis_0,
                                    KokkosFFT::Direction::forward,
                                    /*axes=*/axes_type<2>({1, 0}));
  KokkosFFT::Plan plan_r2c_axes_1_2(execution_space(), x, x_c_axis_2,
                                    KokkosFFT::Direction::forward,
                                    /*axes=*/axes_type<2>({1, 2}));
  KokkosFFT::Plan plan_r2c_axes_2_0(execution_space(), x, x_c_axis_0,
                                    KokkosFFT::Direction::forward,
                                    /*axes=*/axes_type<2>({2, 0}));
  KokkosFFT::Plan plan_r2c_axes_2_1(execution_space(), x, x_c_axis_1,
                                    KokkosFFT::Direction::forward,
                                    /*axes=*/axes_type<2>({2, 1}));

  // C2R plan
  KokkosFFT::Plan plan_c2r_axes_0_1(execution_space(), x_c_axis_1, x,
                                    KokkosFFT::Direction::backward,
                                    /*axes=*/axes_type<2>({0, 1}));
  KokkosFFT::Plan plan_c2r_axes_0_2(execution_space(), x_c_axis_2, x,
                                    KokkosFFT::Direction::backward,
                                    /*axes=*/axes_type<2>({0, 2}));
  KokkosFFT::Plan plan_c2r_axes_1_0(execution_space(), x_c_axis_0, x,
                                    KokkosFFT::Direction::backward,
                                    /*axes=*/axes_type<2>({1, 0}));
  KokkosFFT::Plan plan_c2r_axes_1_2(execution_space(), x_c_axis_2, x,
                                    KokkosFFT::Direction::backward,
                                    /*axes=*/axes_type<2>({1, 2}));
  KokkosFFT::Plan plan_c2r_axes_2_0(execution_space(), x_c_axis_0, x,
                                    KokkosFFT::Direction::backward,
                                    /*axes=*/axes_type<2>({2, 0}));
  KokkosFFT::Plan plan_c2r_axes_2_1(execution_space(), x_c_axis_1, x,
                                    KokkosFFT::Direction::backward,
                                    /*axes=*/axes_type<2>({2, 1}));

  // C2C plan
  KokkosFFT::Plan plan_c2c_f_axes_0_1(execution_space(), x_cin, x_cout,
                                      KokkosFFT::Direction::forward,
                                      /*axes=*/axes_type<2>({0, 1}));
  KokkosFFT::Plan plan_c2c_f_axes_0_2(execution_space(), x_cin, x_cout,
                                      KokkosFFT::Direction::forward,
                                      /*axes=*/axes_type<2>({0, 2}));
  KokkosFFT::Plan plan_c2c_f_axes_1_0(execution_space(), x_cin, x_cout,
                                      KokkosFFT::Direction::forward,
                                      /*axes=*/axes_type<2>({1, 0}));
  KokkosFFT::Plan plan_c2c_f_axes_1_2(execution_space(), x_cin, x_cout,
                                      KokkosFFT::Direction::forward,
                                      /*axes=*/axes_type<2>({1, 2}));
  KokkosFFT::Plan plan_c2c_f_axes_2_0(execution_space(), x_cin, x_cout,
                                      KokkosFFT::Direction::forward,
                                      /*axes=*/axes_type<2>({2, 0}));
  KokkosFFT::Plan plan_c2c_f_axes_2_1(execution_space(), x_cin, x_cout,
                                      KokkosFFT::Direction::forward,
                                      /*axes=*/axes_type<2>({2, 1}));

  // Check if errors are correctly raised against wrong direction
  // Input Real, Output Complex -> must be forward plan
  EXPECT_THROW(
      {
        KokkosFFT::Plan wrong_plan_r2c_axes_0_1(
            execution_space(), x, x_c_axis_1, KokkosFFT::Direction::backward,
            /*axes=*/axes_type<2>({0, 1}));
      },
      std::runtime_error);
  EXPECT_THROW(
      {
        KokkosFFT::Plan wrong_plan_r2c_axes_0_2(
            execution_space(), x, x_c_axis_2, KokkosFFT::Direction::backward,
            /*axes=*/axes_type<2>({0, 2}));
      },
      std::runtime_error);
  EXPECT_THROW(
      {
        KokkosFFT::Plan wrong_plan_r2c_axes_1_0(
            execution_space(), x, x_c_axis_0, KokkosFFT::Direction::backward,
            /*axes=*/axes_type<2>({1, 0}));
      },
      std::runtime_error);
  EXPECT_THROW(
      {
        KokkosFFT::Plan wrong_plan_r2c_axes_1_2(
            execution_space(), x, x_c_axis_2, KokkosFFT::Direction::backward,
            /*axes=*/axes_type<2>({1, 2}));
      },
      std::runtime_error);
  EXPECT_THROW(
      {
        KokkosFFT::Plan wrong_plan_r2c_axes_2_0(
            execution_space(), x, x_c_axis_0, KokkosFFT::Direction::backward,
            /*axes=*/axes_type<2>({2, 0}));
      },
      std::runtime_error);
  EXPECT_THROW(
      {
        KokkosFFT::Plan wrong_plan_r2c_axes_2_1(
            execution_space(), x, x_c_axis_1, KokkosFFT::Direction::backward,
            /*axes=*/axes_type<2>({2, 1}));
      },
      std::runtime_error);

  // Input Complex, Output Real -> must be backward plan
  EXPECT_THROW(
      {
        KokkosFFT::Plan wrong_plan_c2r_axes_0_1(
            execution_space(), x_c_axis_1, x, KokkosFFT::Direction::forward,
            /*axes=*/axes_type<2>({0, 1}));
      },
      std::runtime_error);
  EXPECT_THROW(
      {
        KokkosFFT::Plan wrong_plan_c2r_axes_0_2(
            execution_space(), x_c_axis_2, x, KokkosFFT::Direction::forward,
            /*axes=*/axes_type<2>({0, 2}));
      },
      std::runtime_error);
  EXPECT_THROW(
      {
        KokkosFFT::Plan wrong_plan_c2r_axes_1_0(
            execution_space(), x_c_axis_0, x, KokkosFFT::Direction::forward,
            /*axes=*/axes_type<2>({1, 0}));
      },
      std::runtime_error);
  EXPECT_THROW(
      {
        KokkosFFT::Plan wrong_plan_c2r_axes_1_2(
            execution_space(), x_c_axis_2, x, KokkosFFT::Direction::forward,
            /*axes=*/axes_type<2>({1, 2}));
      },
      std::runtime_error);
  EXPECT_THROW(
      {
        KokkosFFT::Plan wrong_plan_c2r_axes_2_0(
            execution_space(), x_c_axis_0, x, KokkosFFT::Direction::forward,
            /*axes=*/axes_type<2>({2, 0}));
      },
      std::runtime_error);
  EXPECT_THROW(
      {
        KokkosFFT::Plan wrong_plan_c2r_axes_2_1(
            execution_space(), x_c_axis_1, x, KokkosFFT::Direction::forward,
            /*axes=*/axes_type<2>({2, 1}));
      },
      std::runtime_error);
}

// Tests for 3D FFT Plans
template <typename T, typename LayoutType>
void test_plan_3dfft_3dview() {
  const int n0 = 10, n1 = 6, n2 = 8;
  using RealView3DType = Kokkos::View<T***, LayoutType, execution_space>;
  using ComplexView3DType =
      Kokkos::View<Kokkos::complex<T>***, LayoutType, execution_space>;

  RealView3DType x("x", n0, n1, n2);
  ComplexView3DType x_c_axis_0("x_c_axis_0", n0 / 2 + 1, n1, n2),
      x_c_axis_1("x_c_axis_1", n0, n1 / 2 + 1, n2),
      x_c_axis_2("x_c_axis_2", n0, n1, n2 / 2 + 1);
  ComplexView3DType x_cin("x_cin", n0, n1, n2), x_cout("x_cout", n0, n1, n2);

  // R2C plan
  KokkosFFT::Plan plan_r2c_axes_0_1_2(execution_space(), x, x_c_axis_2,
                                      KokkosFFT::Direction::forward,
                                      /*axes=*/axes_type<3>({0, 1, 2}));
  KokkosFFT::Plan plan_r2c_axes_0_2_1(execution_space(), x, x_c_axis_1,
                                      KokkosFFT::Direction::forward,
                                      /*axes=*/axes_type<3>({0, 2, 1}));
  KokkosFFT::Plan plan_r2c_axes_1_0_2(execution_space(), x, x_c_axis_2,
                                      KokkosFFT::Direction::forward,
                                      /*axes=*/axes_type<3>({1, 0, 2}));
  KokkosFFT::Plan plan_r2c_axes_1_2_0(execution_space(), x, x_c_axis_0,
                                      KokkosFFT::Direction::forward,
                                      /*axes=*/axes_type<3>({1, 2, 0}));
  KokkosFFT::Plan plan_r2c_axes_2_0_1(execution_space(), x, x_c_axis_1,
                                      KokkosFFT::Direction::forward,
                                      /*axes=*/axes_type<3>({2, 0, 1}));
  KokkosFFT::Plan plan_r2c_axes_2_1_0(execution_space(), x, x_c_axis_0,
                                      KokkosFFT::Direction::forward,
                                      /*axes=*/axes_type<3>({2, 1, 0}));

  // C2R plan
  KokkosFFT::Plan plan_c2r_axes_0_1_2(execution_space(), x_c_axis_2, x,
                                      KokkosFFT::Direction::backward,
                                      /*axes=*/axes_type<3>({0, 1, 2}));
  KokkosFFT::Plan plan_c2r_axes_0_2_1(execution_space(), x_c_axis_1, x,
                                      KokkosFFT::Direction::backward,
                                      /*axes=*/axes_type<3>({0, 2, 1}));
  KokkosFFT::Plan plan_c2r_axes_1_0_2(execution_space(), x_c_axis_2, x,
                                      KokkosFFT::Direction::backward,
                                      /*axes=*/axes_type<3>({1, 0, 2}));
  KokkosFFT::Plan plan_c2r_axes_1_2_0(execution_space(), x_c_axis_0, x,
                                      KokkosFFT::Direction::backward,
                                      /*axes=*/axes_type<3>({1, 2, 0}));
  KokkosFFT::Plan plan_c2r_axes_2_0_1(execution_space(), x_c_axis_1, x,
                                      KokkosFFT::Direction::backward,
                                      /*axes=*/axes_type<3>({2, 0, 1}));
  KokkosFFT::Plan plan_c2r_axes_2_1_0(execution_space(), x_c_axis_0, x,
                                      KokkosFFT::Direction::backward,
                                      /*axes=*/axes_type<3>({2, 1, 0}));

  // C2C plan
  KokkosFFT::Plan plan_c2c_f_axes_0_1_2(execution_space(), x_cin, x_cout,
                                        KokkosFFT::Direction::forward,
                                        /*axes=*/axes_type<3>({0, 1, 2}));
  KokkosFFT::Plan plan_c2c_f_axes_0_2_1(execution_space(), x_cin, x_cout,
                                        KokkosFFT::Direction::forward,
                                        /*axes=*/axes_type<3>({0, 2, 1}));
  KokkosFFT::Plan plan_c2c_f_axes_1_0_2(execution_space(), x_cin, x_cout,
                                        KokkosFFT::Direction::forward,
                                        /*axes=*/axes_type<3>({1, 0, 2}));
  KokkosFFT::Plan plan_c2c_f_axes_1_2_0(execution_space(), x_cin, x_cout,
                                        KokkosFFT::Direction::forward,
                                        /*axes=*/axes_type<3>({1, 2, 0}));
  KokkosFFT::Plan plan_c2c_f_axes_2_0_1(execution_space(), x_cin, x_cout,
                                        KokkosFFT::Direction::forward,
                                        /*axes=*/axes_type<3>({2, 0, 1}));
  KokkosFFT::Plan plan_c2c_f_axes_2_1_0(execution_space(), x_cin, x_cout,
                                        KokkosFFT::Direction::forward,
                                        /*axes=*/axes_type<3>({2, 1, 0}));

  // Check if errors are correctly raised against wrong direction
  // Input Real, Output Complex -> must be forward plan
  EXPECT_THROW(
      {
        KokkosFFT::Plan wrong_plan_r2c_axes_0_1_2(
            execution_space(), x, x_c_axis_2, KokkosFFT::Direction::backward,
            /*axes=*/axes_type<3>({0, 1, 2}));
      },
      std::runtime_error);
  EXPECT_THROW(
      {
        KokkosFFT::Plan wrong_plan_r2c_axes_0_2_1(
            execution_space(), x, x_c_axis_1, KokkosFFT::Direction::backward,
            /*axes=*/axes_type<3>({0, 2, 1}));
      },
      std::runtime_error);
  EXPECT_THROW(
      {
        KokkosFFT::Plan wrong_plan_r2c_axes_1_0_2(
            execution_space(), x, x_c_axis_2, KokkosFFT::Direction::backward,
            /*axes=*/axes_type<3>({1, 0, 2}));
      },
      std::runtime_error);
  EXPECT_THROW(
      {
        KokkosFFT::Plan wrong_plan_r2c_axes_1_2_0(
            execution_space(), x, x_c_axis_0, KokkosFFT::Direction::backward,
            /*axes=*/axes_type<3>({1, 2, 0}));
      },
      std::runtime_error);
  EXPECT_THROW(
      {
        KokkosFFT::Plan wrong_plan_r2c_axes_2_0_1(
            execution_space(), x, x_c_axis_1, KokkosFFT::Direction::backward,
            /*axes=*/axes_type<3>({2, 0, 1}));
      },
      std::runtime_error);
  EXPECT_THROW(
      {
        KokkosFFT::Plan wrong_plan_r2c_axes_2_1_0(
            execution_space(), x, x_c_axis_0, KokkosFFT::Direction::backward,
            /*axes=*/axes_type<3>({2, 1, 0}));
      },
      std::runtime_error);

  // Input Complex, Output Real -> must be backward plan
  EXPECT_THROW(
      {
        KokkosFFT::Plan wrong_plan_c2r_axes_0_1_2(
            execution_space(), x_c_axis_2, x, KokkosFFT::Direction::forward,
            /*axes=*/axes_type<3>({0, 1, 2}));
      },
      std::runtime_error);
  EXPECT_THROW(
      {
        KokkosFFT::Plan wrong_plan_c2r_axes_0_2_1(
            execution_space(), x_c_axis_1, x, KokkosFFT::Direction::forward,
            /*axes=*/axes_type<3>({0, 2, 1}));
      },
      std::runtime_error);
  EXPECT_THROW(
      {
        KokkosFFT::Plan wrong_plan_c2r_axes_1_0_2(
            execution_space(), x_c_axis_2, x, KokkosFFT::Direction::forward,
            /*axes=*/axes_type<3>({1, 0, 2}));
      },
      std::runtime_error);
  EXPECT_THROW(
      {
        KokkosFFT::Plan wrong_plan_c2r_axes_1_2_0(
            execution_space(), x_c_axis_0, x, KokkosFFT::Direction::forward,
            /*axes=*/axes_type<3>({1, 2, 0}));
      },
      std::runtime_error);
  EXPECT_THROW(
      {
        KokkosFFT::Plan wrong_plan_c2r_axes_2_0_1(
            execution_space(), x_c_axis_1, x, KokkosFFT::Direction::forward,
            /*axes=*/axes_type<3>({2, 0, 1}));
      },
      std::runtime_error);
  EXPECT_THROW(
      {
        KokkosFFT::Plan wrong_plan_c2r_axes_2_1_0(
            execution_space(), x_c_axis_0, x, KokkosFFT::Direction::forward,
            /*axes=*/axes_type<3>({2, 1, 0}));
      },
      std::runtime_error);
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
template <typename T, typename LayoutType>
void test_plan_const_input() {
  const std::size_t n0 = 4, n1 = 6;
  using RealView2DType = Kokkos::View<T**, LayoutType, execution_space>;
  using ComplexView2DType =
      Kokkos::View<Kokkos::complex<T>**, LayoutType, execution_space>;
  using ConstRealView2DType =
      Kokkos::View<const T**, LayoutType, execution_space>;
  using ConstComplexView2DType =
      Kokkos::View<const Kokkos::complex<T>**, LayoutType, execution_space>;
  execution_space exec;

  // In-place with a const input is rejected, since the input would be
  // overwritten
  const int axis_contiguous = std::is_same_v<LayoutType, Kokkos::LayoutRight>
                                  ? /*axis=*/-1
                                  : /*axis=*/0;
  const std::size_t n_contiguous = axis_contiguous == 0 ? n0 : n1;
  const std::size_t n_half       = n_contiguous / 2 + 1;
  ComplexView2DType a("a", n0, n1);
  ComplexView2DType a_hat = axis_contiguous == 0
                                ? ComplexView2DType("a_hat", n_half, n1)
                                : ComplexView2DType("a_hat", n0, n_half);
  RealView2DType ar(reinterpret_cast<T*>(a_hat.data()), n0, n1);
  ConstComplexView2DType a_const = a, a_hat_const = a_hat;
  ConstRealView2DType ar_const = ar;
  for (int axis : {0, 1}) {
    EXPECT_THROW(
        {
          KokkosFFT::Plan plan(exec, a_const, a, KokkosFFT::Direction::forward,
                               axis);
        },
        std::runtime_error);
  }
  EXPECT_THROW(
      {
        KokkosFFT::Plan plan(exec, ar_const, a_hat,
                             KokkosFFT::Direction::forward, axis_contiguous);
      },
      std::runtime_error);
  EXPECT_THROW(
      {
        KokkosFFT::Plan plan(exec, a_hat_const, ar,
                             KokkosFFT::Direction::backward, axis_contiguous);
      },
      std::runtime_error);

  // A Plan of a const input executed several times, with other Views of the
  // same shape: same results as a Plan of a non-const input, and the inputs
  // are unchanged
  Kokkos::Random_XorShift64_Pool<execution_space> random_pool(/*seed=*/12345);
  const Kokkos::complex<T> z(1.0, 1.0);
  const double atol = std::same_as<T, float> ? 1.0e-5 : 1.0e-12;
  for (int axis : {0, 1}) {
    ComplexView2DType x0("x0", n0, n1), x1("x1", n0, n1);
    ComplexView2DType x0_ref("x0_ref", n0, n1), x1_ref("x1_ref", n0, n1);
    ComplexView2DType y0("y0", n0, n1), y1("y1", n0, n1);
    ComplexView2DType y_ref("y_ref", n0, n1);
    Kokkos::fill_random(exec, x0, random_pool, z);
    Kokkos::fill_random(exec, x1, random_pool, z);
    Kokkos::deep_copy(exec, x0_ref, x0);
    Kokkos::deep_copy(exec, x1_ref, x1);

    ConstComplexView2DType x0_const = x0, x1_const = x1;
    KokkosFFT::Plan plan(exec, x0_const, y0, KokkosFFT::Direction::forward,
                         axis);
    ComplexView2DType x_tmp("x_tmp", n0, n1);
    KokkosFFT::Plan plan_ref(exec, x_tmp, y_ref, KokkosFFT::Direction::forward,
                             axis);
    for (auto norm : {KokkosFFT::Normalization::backward,
                      KokkosFFT::Normalization::ortho}) {
      KokkosFFT::execute(plan, x0_const, y0, norm);
      KokkosFFT::execute(plan, x1_const, y1, norm);
      exec.fence();
      EXPECT_TRUE(allclose(exec, x0, x0_ref, 0.0, 0.0));
      EXPECT_TRUE(allclose(exec, x1, x1_ref, 0.0, 0.0));

      Kokkos::deep_copy(exec, x_tmp, x0_ref);
      KokkosFFT::execute(plan_ref, x_tmp, y_ref, norm);
      exec.fence();
      EXPECT_TRUE(allclose(exec, y0, y_ref, 1.e-5, atol));
      Kokkos::deep_copy(exec, x_tmp, x1_ref);
      KokkosFFT::execute(plan_ref, x_tmp, y_ref, norm);
      exec.fence();
      EXPECT_TRUE(allclose(exec, y1, y_ref, 1.e-5, atol));
    }
  }
}

// Number of allocations through Kokkos, except the internal ones of Kokkos
int allocation_count = 0;
void count_allocation(const Kokkos::Tools::SpaceHandle, const char* label,
                      const void*, const uint64_t) {
  if (!std::string_view(label).starts_with("Kokkos::")) allocation_count++;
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

  auto callbacks   = Kokkos::Tools::Experimental::get_callbacks();
  allocation_count = 0;
  Kokkos::Tools::Experimental::set_allocate_data_callback(count_allocation);
  KokkosFFT::execute(plan, in, out);
  exec.fence();
  Kokkos::Tools::Experimental::set_callbacks(callbacks);
  return allocation_count;
}

// Tests for the number of buffers allocated by the execution of a Plan
template <typename T, typename LayoutType>
void test_plan_buffer_allocations() {
  const std::size_t n0 = 4, n1 = 5, n2 = 6;
  using RealView3DType = Kokkos::View<T***, LayoutType, execution_space>;
  using ComplexView3DType =
      Kokkos::View<Kokkos::complex<T>***, LayoutType, execution_space>;
  using extents_type = std::array<std::size_t, 3>;
  execution_space exec;

  // The contiguous axis needs no transpose, the middle one does
  const int axis_contiguous =
      std::is_same_v<LayoutType, Kokkos::LayoutRight> ? 2 : 0;
  const int axis_transposed = 1;

  auto extents_along = [&](int axis, std::size_t n) {
    extents_type extents = {n0, n1, n2};
    extents.at(axis)     = n;
    return extents;
  };
  auto make_real = [](const std::string& label, const extents_type& e) {
    return RealView3DType(label, e[0], e[1], e[2]);
  };
  auto make_complex = [](const std::string& label, const extents_type& e) {
    return ComplexView3DType(label, e[0], e[1], e[2]);
  };

  // Allocations of the execution of a Plan from in to out along axis with
  // the length n (0: unchanged), with in and with a const View of in
  auto check = [&](const auto& in, const auto& out, int axis, std::size_t n,
                   KokkosFFT::Direction direction, int expected,
                   int expected_const) {
    std::optional<std::size_t> n_opt;
    if (n > 0) n_opt = n;
    SCOPED_TRACE("axis = " + std::to_string(axis) +
                 ", n = " + std::to_string(n));
    KokkosFFT::Plan plan(exec, in, out, direction, axis, n_opt);
    EXPECT_EQ(count_allocations_in_execute(plan, in, out), expected);

    using InViewType      = std::remove_cvref_t<decltype(in)>;
    using ConstInViewType = Kokkos::View<typename InViewType::const_data_type,
                                         LayoutType, execution_space>;
    ConstInViewType in_const = in;
    KokkosFFT::Plan plan_const(exec, in_const, out, direction, axis, n_opt);
    EXPECT_EQ(count_allocations_in_execute(plan_const, in_const, out),
              expected_const);
  };

  for (int axis : {axis_contiguous, axis_transposed}) {
    const int transpose        = axis == axis_transposed ? 1 : 0;
    const std::size_t len      = extents_type{n0, n1, n2}.at(axis);
    const std::size_t len_half = len / 2 + 1;

    // C2C: without transpose nor crop/pad, the const input is copied into out
    auto c  = make_complex("c", extents_along(axis, len));
    auto c2 = make_complex("c2", extents_along(axis, len));
    check(c, c2, axis, 0, KokkosFFT::Direction::forward, transpose, transpose);
    // C2C with crop/pad: one buffer for the crop/pad (merged into the
    // transpose)
    auto c_crop = make_complex("c_crop", extents_along(axis, len - 1));
    auto c_pad  = make_complex("c_pad", extents_along(axis, len + 2));
    check(c, c_crop, axis, len - 1, KokkosFFT::Direction::forward, 1, 1);
    check(c, c_pad, axis, len + 2, KokkosFFT::Direction::forward, 1, 1);

    // R2C: without transpose nor crop/pad, the const input is copied into
    // out
    auto r  = make_real("r", extents_along(axis, len));
    auto rc = make_complex("rc", extents_along(axis, len_half));
    check(r, rc, axis, 0, KokkosFFT::Direction::forward, transpose, transpose);
    auto rc_crop =
        make_complex("rc_crop", extents_along(axis, (len - 2) / 2 + 1));
    check(r, rc_crop, axis, len - 2, KokkosFFT::Direction::forward, 1, 1);

    // C2R: the const input needs a buffer, since out is too small
    check(rc, r, axis, 0, KokkosFFT::Direction::backward, transpose, 1);
    auto r_pad = make_real("r_pad", extents_along(axis, len + 2));
    check(rc, r_pad, axis, len + 2, KokkosFFT::Direction::backward, 1, 1);

    // In-place: one buffer with transpose
    KokkosFFT::Plan plan_inplace(exec, c, c, KokkosFFT::Direction::forward,
                                 axis);
    EXPECT_EQ(count_allocations_in_execute(plan_inplace, c, c), transpose);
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

  test_plan_1dfft_1dview<float_type, layout_type>();
}

// Tests for 1D batched FFT plan on 2D View
TYPED_TEST(Plans1D, 1DFFT_batched_2DView) {
  using float_type  = typename TestFixture::float_type;
  using layout_type = typename TestFixture::layout_type;

  test_plan_1dfft_2dview<float_type, layout_type>();
}

// Tests for 1D batched FFT plan on 3D View
TYPED_TEST(Plans1D, 1DFFT_batched_3DView) {
  using float_type  = typename TestFixture::float_type;
  using layout_type = typename TestFixture::layout_type;

  test_plan_1dfft_3dview<float_type, layout_type>();
}

// Tests for 2D FFT plan on 2D View
TYPED_TEST(Plans2D, 2DFFT_2DView) {
  using float_type  = typename TestFixture::float_type;
  using layout_type = typename TestFixture::layout_type;

  test_plan_2dfft_2dview<float_type, layout_type>();
}

// Tests for 2D batched FFT plan on 3D View
TYPED_TEST(Plans2D, 2DFFT_3DView) {
  using float_type  = typename TestFixture::float_type;
  using layout_type = typename TestFixture::layout_type;

  test_plan_2dfft_3dview<float_type, layout_type>();
}

// Tests for 3D FFT plan on 3D View
TYPED_TEST(Plans3D, 3DFFT_3DView) {
  using float_type  = typename TestFixture::float_type;
  using layout_type = typename TestFixture::layout_type;

  test_plan_3dfft_3dview<float_type, layout_type>();
}

// Tests for 1D FFT plans on overlapping input/output Views
TYPED_TEST(Plans1D, 1DFFT_1DView_overlap) {
  using float_type  = typename TestFixture::float_type;
  using layout_type = typename TestFixture::layout_type;

  test_plan_1dfft_1dview_overlap<float_type, layout_type>();
}

// Tests for Plans of const input Views
TYPED_TEST(Plans2D, Const_2DView) {
  using float_type  = typename TestFixture::float_type;
  using layout_type = typename TestFixture::layout_type;

  test_plan_const_input<float_type, layout_type>();
}

// Tests for the number of buffers allocated by the execution of a Plan
TYPED_TEST(Plans1D, 1DFFT_batched_3DView_buffers) {
  using float_type  = typename TestFixture::float_type;
  using layout_type = typename TestFixture::layout_type;

  test_plan_buffer_allocations<float_type, layout_type>();
}
