// SPDX-FileCopyrightText: (C) The Kokkos-FFT development team, see COPYRIGHT.md file
//
// SPDX-License-Identifier: MIT OR Apache-2.0 WITH LLVM-exception

#include <concepts>
#include <stdexcept>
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
