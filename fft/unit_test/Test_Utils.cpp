// SPDX-FileCopyrightText: (C) The Kokkos-FFT development team, see COPYRIGHT.md file
//
// SPDX-License-Identifier: MIT OR Apache-2.0 WITH LLVM-exception

#include <algorithm>
#include <array>
#include <cstddef>
#include <set>
#include <stdexcept>
#include <type_traits>
#include <vector>
#include <gtest/gtest.h>
#include <gtest/gtest-spi.h>
#include <Kokkos_Core.hpp>
#include <Kokkos_Random.hpp>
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
                                    std::pair<double, Kokkos::LayoutRight>>;

template <typename T>
struct TestUtilsViews : public ::testing::Test {
  using float_type  = typename T::first_type;
  using layout_type = typename T::second_type;
};

TYPED_TEST_SUITE(TestUtilsViews, test_types);

constexpr std::size_t factorial(std::size_t n) {
  return n <= 1 ? 1 : n * factorial(n - 1);
}

template <std::size_t DIM, std::size_t Rank>
void test_ordered_axes() {
  const auto all_axes = ordered_axes<DIM, Rank>();

  // Rank! / (Rank - DIM)! elements
  EXPECT_EQ(all_axes.size(), factorial(Rank) / factorial(Rank - DIM));

  // In lexicographic order, so without duplicates
  for (std::size_t i = 1; i < all_axes.size(); i++) {
    EXPECT_LT(all_axes.at(i - 1), all_axes.at(i));
  }

  // Each element has DIM distinct axes in [0, Rank)
  for (const auto& axes : all_axes) {
    std::set<int> unique_axes(axes.begin(), axes.end());
    EXPECT_EQ(unique_axes.size(), DIM);
    for (auto axis : axes) {
      EXPECT_GE(axis, 0);
      EXPECT_LT(axis, static_cast<int>(Rank));
    }
  }
}

template <std::size_t DIM>
void test_crop_pad_offsets() {
  const auto all_offsets = crop_pad_offsets<DIM>();

  std::size_t expected_size = 1;
  for (std::size_t i = 0; i < DIM; i++) expected_size *= 3;
  ASSERT_EQ(all_offsets.size(), expected_size);

  std::array<int, DIM> first, last;
  first.fill(-1);
  last.fill(1);
  EXPECT_EQ(all_offsets.front(), first);
  EXPECT_EQ(all_offsets.back(), last);

  for (std::size_t i = 1; i < all_offsets.size(); i++) {
    EXPECT_LT(all_offsets.at(i - 1), all_offsets.at(i));
  }
}

template <typename T, typename LayoutType, std::size_t Rank>
void test_reference_fft_along(const std::array<std::size_t, Rank>& extents,
                              T atol) {
  using ComplexViewType =
      decltype(make_view<Kokkos::complex<T>, LayoutType, execution_space>(
          "", extents));
  ComplexViewType x =
      make_view<Kokkos::complex<T>, LayoutType, execution_space>("x", extents);
  ComplexViewType x_tmp =
      make_view<Kokkos::complex<T>, LayoutType, execution_space>("x_tmp",
                                                                 extents);
  ComplexViewType out =
      make_view<Kokkos::complex<T>, LayoutType, execution_space>("out",
                                                                 extents);
  ComplexViewType ref =
      make_view<Kokkos::complex<T>, LayoutType, execution_space>("ref",
                                                                 extents);

  execution_space exec;
  const Kokkos::complex<T> z(1.0, 1.0);
  Kokkos::Random_XorShift64_Pool<execution_space> random_pool(12345);
  Kokkos::fill_random(exec, x, random_pool, z);

  for (int axis = -static_cast<int>(Rank); axis < static_cast<int>(Rank);
       axis++) {
    SCOPED_TRACE(::testing::Message() << "axis = " << axis);

    // Some backends overwrite the input of a transform: use a copy
    reference_fft_along(exec, x, ref, axis, KokkosFFT::Direction::forward);
    Kokkos::deep_copy(exec, x_tmp, x);
    KokkosFFT::fft(exec, x_tmp, out, KokkosFFT::Normalization::none, axis);
    KOKKOSFFT_EXPECT_ALLCLOSE(out, ref, 1.e-5, atol);

    reference_fft_along(exec, x, ref, axis, KokkosFFT::Direction::backward);
    Kokkos::deep_copy(exec, x_tmp, x);
    KokkosFFT::ifft(exec, x_tmp, out, KokkosFFT::Normalization::none, axis);
    KOKKOSFFT_EXPECT_ALLCLOSE(out, ref, 1.e-5, atol);
  }
}

}  // namespace

TEST(TestUtils, OrderedAxes) {
  test_ordered_axes<1, 1>();
  test_ordered_axes<1, 4>();
  test_ordered_axes<2, 2>();
  test_ordered_axes<2, 5>();
  test_ordered_axes<3, 3>();
  test_ordered_axes<3, 8>();

  // The order of the nested loops over axis0, axis1 that skip axis0 == axis1
  using axes_type                   = KokkosFFT::axis_type<2>;
  std::vector<axes_type> ref_axes23 = {{0, 1}, {0, 2}, {1, 0},
                                       {1, 2}, {2, 0}, {2, 1}};
  EXPECT_EQ((ordered_axes<2, 3>()), ref_axes23);
}

TEST(TestUtils, Negative) {
  using axes_type = KokkosFFT::axis_type<2>;
  EXPECT_EQ(negative(axes_type{0, 2}, 3), (axes_type{-3, -1}));
  EXPECT_EQ(negative(axes_type{1, 0}, 2), (axes_type{-1, -2}));
  EXPECT_EQ(negative(KokkosFFT::axis_type<1>{4}, 5),
            (KokkosFFT::axis_type<1>{-1}));
}

TEST(TestUtils, CropPadOffsets) {
  test_crop_pad_offsets<1>();
  test_crop_pad_offsets<2>();
  test_crop_pad_offsets<3>();

  using offsets_type                     = std::array<int, 1>;
  std::vector<offsets_type> ref_offsets1 = {{-1}, {0}, {1}};
  EXPECT_EQ(crop_pad_offsets<1>(), ref_offsets1);
}

TEST(TestUtils, ModifiedExtents) {
  using extents_type = std::array<std::size_t, 3>;
  using axes_type    = KokkosFFT::axis_type<2>;
  using offsets_type = std::array<int, 2>;
  const extents_type extents{10, 6, 8};

  const extents_type ref_extents{9, 6, 9};
  EXPECT_EQ(modified_extents(extents, axes_type{0, 2}, offsets_type{-1, 1}),
            ref_extents);
  // Negative axes give the same extents
  EXPECT_EQ(modified_extents(extents, axes_type{-3, -1}, offsets_type{-1, 1}),
            ref_extents);
  // The order of the axes matters only for the pairing with the offsets
  EXPECT_EQ(modified_extents(extents, axes_type{2, 0}, offsets_type{1, -1}),
            ref_extents);
  // No change
  EXPECT_EQ(modified_extents(extents, axes_type{1, 2}, offsets_type{0, 0}),
            extents);

  // Extents must stay positive; axes must be in [-rank, rank)
  // (KokkosFFT::Impl::convert_negative_axes throws std::runtime_error)
  const std::array<std::size_t, 1> one{1};
  EXPECT_THROW(
      modified_extents(one, KokkosFFT::axis_type<1>{0}, std::array<int, 1>{-1}),
      std::invalid_argument);
  EXPECT_THROW(modified_extents(extents, axes_type{0, 3}, offsets_type{0, 0}),
               std::runtime_error);
  EXPECT_THROW(modified_extents(extents, axes_type{-4, 0}, offsets_type{0, 0}),
               std::runtime_error);
}

TEST(TestUtils, R2CExtents) {
  using extents_type = std::array<std::size_t, 3>;
  using axes_type    = KokkosFFT::axis_type<2>;
  const extents_type extents{10, 6, 9};

  // n / 2 + 1 along the last transformed axis only
  EXPECT_EQ(r2c_extents(extents, axes_type{0, 2}), (extents_type{10, 6, 5}));
  EXPECT_EQ(r2c_extents(extents, axes_type{2, 0}), (extents_type{6, 6, 9}));
  EXPECT_EQ(r2c_extents(extents, axes_type{-1, -2}), (extents_type{10, 4, 9}));
  EXPECT_EQ(r2c_extents(extents, KokkosFFT::axis_type<1>{1}),
            (extents_type{10, 4, 9}));
}

TEST(TestUtils, ExtentsAlong) {
  using extents_type = std::array<std::size_t, 4>;
  const extents_type extents{10, 6, 8, 5};

  EXPECT_EQ(extents_along(extents, KokkosFFT::axis_type<2>{3, 1}),
            (KokkosFFT::shape_type<2>{5, 6}));
  EXPECT_EQ(extents_along(extents, KokkosFFT::axis_type<3>{-4, 2, -1}),
            (KokkosFFT::shape_type<3>{10, 8, 5}));
}

TEST(TestUtils, ScaleFor) {
  using KokkosFFT::Direction;
  using KokkosFFT::Normalization;
  const std::size_t n = 16;

  EXPECT_DOUBLE_EQ(
      scale_for<double>(Normalization::forward, n, Direction::forward), 16.0);
  EXPECT_DOUBLE_EQ(
      scale_for<double>(Normalization::forward, n, Direction::backward), 1.0);
  EXPECT_DOUBLE_EQ(
      scale_for<double>(Normalization::backward, n, Direction::forward), 1.0);
  EXPECT_DOUBLE_EQ(
      scale_for<double>(Normalization::backward, n, Direction::backward), 16.0);
  EXPECT_DOUBLE_EQ(
      scale_for<double>(Normalization::ortho, n, Direction::forward), 4.0);
  EXPECT_DOUBLE_EQ(
      scale_for<double>(Normalization::ortho, n, Direction::backward), 4.0);
  EXPECT_DOUBLE_EQ(
      scale_for<double>(Normalization::none, n, Direction::forward), 1.0);
  EXPECT_DOUBLE_EQ(
      scale_for<double>(Normalization::none, n, Direction::backward), 1.0);
  EXPECT_FLOAT_EQ(scale_for<float>(Normalization::ortho, 2, Direction::forward),
                  Kokkos::sqrt(2.0f));
}

TYPED_TEST(TestUtilsViews, MakeView) {
  using float_type  = typename TestFixture::float_type;
  using layout_type = typename TestFixture::layout_type;

  auto x = make_view<float_type, layout_type, execution_space>(
      "x", std::array<std::size_t, 3>{2, 3, 4});
  using view_type = decltype(x);
  ::testing::StaticAssertTypeEq<
      view_type, Kokkos::View<float_type***, layout_type, execution_space>>();
  EXPECT_EQ(x.label(), "x");
  EXPECT_EQ(x.extent(0), 2u);
  EXPECT_EQ(x.extent(1), 3u);
  EXPECT_EQ(x.extent(2), 4u);
  EXPECT_TRUE(x.span_is_contiguous());

  auto y = make_view<Kokkos::complex<float_type>, layout_type, execution_space>(
      "y", std::array<std::size_t, 1>{5});
  ::testing::StaticAssertTypeEq<decltype(y),
                                Kokkos::View<Kokkos::complex<float_type>*,
                                             layout_type, execution_space>>();
  EXPECT_EQ(y.extent(0), 5u);
}

TYPED_TEST(TestUtilsViews, AsInput) {
  using float_type  = typename TestFixture::float_type;
  using layout_type = typename TestFixture::layout_type;
  using view_type   = Kokkos::View<float_type**, layout_type, execution_space>;
  using const_view_type =
      Kokkos::View<const float_type**, layout_type, execution_space>;

  view_type x("x", 3, 4);
  auto x_non_const = as_input<false>(x);
  auto x_const     = as_input<true>(x);
  ::testing::StaticAssertTypeEq<decltype(x_non_const), view_type>();
  ::testing::StaticAssertTypeEq<decltype(x_const), const_view_type>();

  // The same data, not a copy
  EXPECT_EQ(x_non_const.data(), x.data());
  EXPECT_EQ(x_const.data(), x.data());
  EXPECT_EQ(x_const.extent(0), 3u);
  EXPECT_EQ(x_const.extent(1), 4u);
}

TYPED_TEST(TestUtilsViews, InputGuard) {
  using float_type  = typename TestFixture::float_type;
  using layout_type = typename TestFixture::layout_type;
  using view_type   = Kokkos::View<float_type*, layout_type, execution_space>;

  view_type x("x", 8);
  execution_space exec;
  Kokkos::Random_XorShift64_Pool<execution_space> random_pool(12345);
  Kokkos::fill_random(exec, x, random_pool, 1);
  exec.fence();

  // Const input unchanged: no failure
  {
    auto x_const = as_input<true>(x);
    InputGuard guard(x_const);
    guard.check_unchanged();
  }

  // Const input changed (through the non-const View): one failure
  {
    auto x_const = as_input<true>(x);
    InputGuard guard(x_const);
    Kokkos::deep_copy(x, float_type(2));
    EXPECT_NONFATAL_FAILURE(guard.check_unchanged(), "x_copy");
    // The copy keeps the original values
    auto h_original = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(),
                                                          guard.original());
    EXPECT_NE(h_original(0), float_type(2));
  }

  // Non-const input may be overwritten: no check, but it can be restored
  {
    Kokkos::fill_random(exec, x, random_pool, 1);
    exec.fence();
    auto x_non_const = as_input<false>(x);
    InputGuard guard(x_non_const);
    Kokkos::deep_copy(x, float_type(2));
    guard.check_unchanged();
    guard.restore();
    KOKKOSFFT_EXPECT_ALLCLOSE(x, guard.original(), 0.0, 0.0);
  }
}

TYPED_TEST(TestUtilsViews, ReferenceFFTAlong) {
  using float_type      = typename TestFixture::float_type;
  using layout_type     = typename TestFixture::layout_type;
  const float_type atol = std::is_same_v<float_type, float>
                              ? float_type(1.e-4)
                              : float_type(1.e-10);

  test_reference_fft_along<float_type, layout_type, 1>({12}, atol);
  test_reference_fft_along<float_type, layout_type, 2>({10, 12}, atol);
  test_reference_fft_along<float_type, layout_type, 3>({6, 5, 8}, atol);
  test_reference_fft_along<float_type, layout_type, 4>({4, 3, 5, 6}, atol);
  test_reference_fft_along<float_type, layout_type, 8>({2, 3, 2, 4, 2, 3, 2, 5},
                                                       atol);
}
