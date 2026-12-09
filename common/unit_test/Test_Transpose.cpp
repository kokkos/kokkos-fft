// SPDX-FileCopyrightText: (C) The Kokkos-FFT development team, see COPYRIGHT.md file
//
// SPDX-License-Identifier: MIT OR Apache-2.0 WITH LLVM-exception

#include <algorithm>
#include <array>
#include <numeric>
#include <stdexcept>
#include <utility>
#include <vector>

#include <gtest/gtest.h>
#include <gmock/gmock.h>

#include <Kokkos_Core.hpp>
#include <Kokkos_Random.hpp>

#include "KokkosFFT_Common_Types.hpp"
#include "KokkosFFT_Mapping.hpp"
#include "KokkosFFT_Extents.hpp"
#include "KokkosFFT_Padding.hpp"
#include "KokkosFFT_Transpose.hpp"
#include "KokkosFFT_Testing_Allclose.hpp"

namespace {
using execution_space = Kokkos::DefaultExecutionSpace;

template <std::size_t DIM>
using axes_type = std::array<int, DIM>;

// Int like types
using int_types = ::testing::Types<int, std::size_t>;

using layout_types =
    ::testing::Types<std::pair<Kokkos::LayoutLeft, Kokkos::LayoutLeft>,
                     std::pair<Kokkos::LayoutLeft, Kokkos::LayoutRight>,
                     std::pair<Kokkos::LayoutRight, Kokkos::LayoutLeft>,
                     std::pair<Kokkos::LayoutRight, Kokkos::LayoutRight>>;

// Pairs of View value type and coefficient type, including mixed precisions
using value_scale_types =
    ::testing::Types<std::pair<float, float>, std::pair<float, double>,
                     std::pair<double, float>, std::pair<double, double>,
                     std::pair<Kokkos::complex<float>, float>,
                     std::pair<Kokkos::complex<float>, double>,
                     std::pair<Kokkos::complex<double>, float>,
                     std::pair<Kokkos::complex<double>, double>>;

// Basically the same fixtures, used for labeling tests
template <typename T>
struct TestIsTransposeNeeded : public ::testing::Test {
  using value_type = T;
};

template <typename T>
struct TestTransposeScaleType : public ::testing::Test {
  using value_type = typename T::first_type;
  using scale_type = typename T::second_type;
};

template <typename T>
struct TestTranspose1D : public ::testing::Test {
  using layout_type1 = typename T::first_type;
  using layout_type2 = typename T::second_type;
};

template <typename T>
struct TestTranspose2D : public ::testing::Test {
  using layout_type1 = typename T::first_type;
  using layout_type2 = typename T::second_type;
};

template <typename T>
struct TestTransposeCropOrPad : public ::testing::Test {
  using layout_type1 = typename T::first_type;
  using layout_type2 = typename T::second_type;
};

template <typename T>
struct TestTranspose3D : public ::testing::Test {
  using layout_type1 = typename T::first_type;
  using layout_type2 = typename T::second_type;
};

/// \brief Helper function to test md_unary_operation for 1D-8D
/// \tparam IntType The integer type for extents
/// \tparam DIM The rank of the extents
///
/// \return An extents for a given rank, with values {3, 5, 3, 5, ...}
template <typename IntType, std::size_t DIM>
auto get_extents() {
  std::array<IntType, DIM> extents{};
  for (std::size_t i = 0; i < extents.size(); i++) {
    extents.at(i) = i % 2 == 0 ? 3 : 5;
  }
  return extents;
}

/// \brief Helper function to compute the output extents for transpose based on
/// the input extents and map
/// \tparam ContainerType The type of the map container
/// \tparam IntType The integer type for extents
/// \tparam DIM The rank of the extents
///
/// \param[in] extents The input extents
/// \param[in] map The map for permutation
/// \param[in] bounds_check Whether to perturb the output extents to trigger
/// out-of-bounds access
/// \return A permuted extents based on the input extents and map.
/// If bounds_check is true, the output extents are perturbed by +/- 1
/// to trigger out-of-bounds access
template <typename ContainerType, typename IntType, std::size_t DIM>
auto get_out_extents(const std::array<IntType, DIM>& extents,
                     const ContainerType& map, bool bounds_check) {
  auto out_extents = KokkosFFT::Impl::compute_mapped_extents(extents, map);

  if (bounds_check) {
    for (std::size_t i = 0; i < out_extents.size(); i++) {
      // Perturb the output extents to trigger out-of-bounds access if we
      // accidentally use the input extents instead of the output extents.
      IntType perturbation = i % 2 == 0 ? 1 : -1;
      out_extents.at(i) += perturbation;
    }
  }
  return out_extents;
}

/// \brief Helper function to create a reference after transpose, with given
/// source and destination indices
/// \tparam InViewType The type of the input view
/// \tparam OutViewType The type of the output view
/// \tparam DIM The rank of the Views
/// \tparam Is The index sequence for unpacking
///
/// \param[in] x The input view
/// \param[out] xT The output view
/// \param[in] src_idx The source indices
/// \param[in] dst_idx The destination indices
/// \param[in] coef The coefficient multiplied to the transposed values
template <typename InViewType, typename OutViewType, std::size_t DIM,
          std::size_t... Is>
void make_transposed_internal(const InViewType& x, const OutViewType& xT,
                              const std::array<std::size_t, DIM>& src_idx,
                              const std::array<std::size_t, DIM>& dst_idx,
                              double coef, std::index_sequence<Is...>) {
  xT(dst_idx[Is]...) = x(src_idx[Is]...) * coef;
}

/// \brief Helper function to create a reference after transpose
/// \tparam InViewType The type of the input view
/// \tparam OutViewType The type of the output view
/// \tparam DIM The rank of the Views
///
/// \param[in] x The input view
/// \param[out] xT The output view permuted according to map
/// \param[in] map The map for permutation
/// \param[in] coef The coefficient multiplied to the transposed values
/// (default: 1)
template <typename InViewType, typename OutViewType, std::size_t DIM>
void make_transposed(const InViewType& x, const OutViewType& xT,
                     const KokkosFFT::axis_type<DIM>& map, double coef = 1.0) {
  static_assert(InViewType::rank() == DIM && OutViewType::rank() == DIM,
                "make_transposed: Rank of Views must be equal to Rank of "
                "transpose axes.");
  auto h_x  = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, x);
  auto h_xT = Kokkos::create_mirror_view(xT);

  const std::size_t n0 = InViewType::rank() > 0 ? h_x.extent(0) : 1;
  const std::size_t n1 = InViewType::rank() > 1 ? h_x.extent(1) : 1;
  const std::size_t n2 = InViewType::rank() > 2 ? h_x.extent(2) : 1;
  const std::size_t n3 = InViewType::rank() > 3 ? h_x.extent(3) : 1;
  const std::size_t n4 = InViewType::rank() > 4 ? h_x.extent(4) : 1;
  const std::size_t n5 = InViewType::rank() > 5 ? h_x.extent(5) : 1;
  const std::size_t n6 = InViewType::rank() > 6 ? h_x.extent(6) : 1;
  const std::size_t n7 = InViewType::rank() > 7 ? h_x.extent(7) : 1;

  for (std::size_t i0 = 0; i0 < n0; i0++) {
    for (std::size_t i1 = 0; i1 < n1; i1++) {
      for (std::size_t i2 = 0; i2 < n2; i2++) {
        for (std::size_t i3 = 0; i3 < n3; i3++) {
          for (std::size_t i4 = 0; i4 < n4; i4++) {
            for (std::size_t i5 = 0; i5 < n5; i5++) {
              for (std::size_t i6 = 0; i6 < n6; i6++) {
                for (std::size_t i7 = 0; i7 < n7; i7++) {
                  std::array<std::size_t, 8> indices{i0, i1, i2, i3,
                                                     i4, i5, i6, i7};
                  std::array<std::size_t, DIM> src{}, dst{};
                  bool in_bound = true;
                  for (std::size_t i = 0; i < DIM; ++i) {
                    src.at(i) = indices.at(i);
                  }
                  for (std::size_t i = 0; i < DIM; ++i) {
                    dst.at(i) = src.at(map.at(i));
                    in_bound &= dst.at(i) < h_xT.extent(i);
                  }
                  if (in_bound) {
                    make_transposed_internal(h_x, h_xT, src, dst, coef,
                                             std::make_index_sequence<DIM>{});
                  }
                }
              }
            }
          }
        }
      }
    }
  }
  Kokkos::deep_copy(xT, h_xT);
}

template <typename IndexType>
void test_is_transpose_needed() {
  std::array<IndexType, 1> map1D{0};
  EXPECT_FALSE(KokkosFFT::Impl::is_transpose_needed(map1D));

  std::array<IndexType, 2> map2D{0, 1}, map2D_axis0{1, 0};
  EXPECT_FALSE(KokkosFFT::Impl::is_transpose_needed(map2D));
  EXPECT_TRUE(KokkosFFT::Impl::is_transpose_needed(map2D_axis0));

  std::array<IndexType, 3> map3D{0, 1, 2}, map3D_021{0, 2, 1},
      map3D_102{1, 0, 2}, map3D_120{1, 2, 0}, map3D_201{2, 0, 1},
      map3D_210{2, 1, 0};

  EXPECT_FALSE(KokkosFFT::Impl::is_transpose_needed(map3D));
  EXPECT_TRUE(KokkosFFT::Impl::is_transpose_needed(map3D_021));
  EXPECT_TRUE(KokkosFFT::Impl::is_transpose_needed(map3D_102));
  EXPECT_TRUE(KokkosFFT::Impl::is_transpose_needed(map3D_120));
  EXPECT_TRUE(KokkosFFT::Impl::is_transpose_needed(map3D_201));
  EXPECT_TRUE(KokkosFFT::Impl::is_transpose_needed(map3D_210));
}

/// \brief Helper function to check transpose and its inverse for a given map
/// \tparam OutViewType The type of the transposed view
/// \tparam BoundsCheck Whether to perform bounds checking on the output view
/// \tparam ToScale Whether to scale the transposed values
/// \tparam ScaleType The type of the coefficient
/// \tparam InViewType The type of the input view
/// \tparam DIM The rank of the Views
///
/// \param[in] x The input view
/// \param[in] out_layout The layout of the transposed view
/// \param[in] map The map for permutation
/// \param[in] map_inv The inverse map for permutation
template <typename OutViewType, bool BoundsCheck, bool ToScale,
          typename ScaleType = double, typename InViewType, std::size_t DIM>
void check_transpose(const InViewType& x,
                     const typename OutViewType::array_layout& out_layout,
                     const KokkosFFT::axis_type<DIM>& map,
                     const KokkosFFT::axis_type<DIM>& map_inv) {
  execution_space exec;

  // coef is passed in any case, but should be applied only if ToScale is true
  const ScaleType coef       = 2.5;
  const double expected_coef = ToScale ? static_cast<double>(coef) : 1.0;

  OutViewType xt("xt", out_layout), xt_ref("xt_ref", out_layout);
  make_transposed(x, xt_ref, map, expected_coef);

  KokkosFFT::Impl::transpose<BoundsCheck, ToScale>(exec, x, xt, map, coef);
  exec.fence();
  EXPECT_THAT(xt, KokkosFFT::Testing::allclose(xt_ref, 1.e-5, 1.e-12));

  // Inverse (transpose of transpose is identical to the original)
  InViewType x_inv("x_inv", x.layout()), x_inv_ref("x_inv_ref", x.layout());
  if constexpr (BoundsCheck || ToScale) {
    // With bounds_check, we may discard some of the input data,
    // so the inverse is not identical to the original.
    // With scaling, the inverse is scaled twice.
    make_transposed(xt_ref, x_inv_ref, map_inv, expected_coef);
  } else {
    Kokkos::deep_copy(x_inv_ref, x);
  }

  KokkosFFT::Impl::transpose<BoundsCheck, ToScale>(exec, xt, x_inv, map_inv,
                                                   coef);
  exec.fence();
  EXPECT_THAT(x_inv, KokkosFFT::Testing::allclose(x_inv_ref, 1.e-5, 1.e-12));
}

// Tests for transpose
// 1D Transpose
template <typename LayoutType1, typename LayoutType2, std::size_t DIM,
          bool bounds_check>
void test_transpose_1d() {
  using view_data_type = KokkosFFT::Impl::add_pointer_n_t<double, DIM>;

  using ViewLayout1type =
      Kokkos::View<view_data_type, LayoutType1, execution_space>;
  using ViewLayout2type =
      Kokkos::View<view_data_type, LayoutType2, execution_space>;

  auto in_extents = get_extents<int, DIM>();
  auto in_layout  = KokkosFFT::Impl::create_layout<LayoutType1>(in_extents);

  ViewLayout1type x("x", in_layout);

  execution_space exec;
  Kokkos::Random_XorShift64_Pool<execution_space> random_pool(12345);
  Kokkos::fill_random(exec, x, random_pool, 1.0);
  exec.fence();

  for (std::size_t axis0 = 0; axis0 < DIM; axis0++) {
    KokkosFFT::axis_type<1> axes{static_cast<int>(axis0)};
    auto [map, map_inv] = KokkosFFT::Impl::get_map_axes(x, axes);
    auto out_extents    = get_out_extents(in_extents, map, bounds_check);
    auto out_layout = KokkosFFT::Impl::create_layout<LayoutType2>(out_extents);
    check_transpose<ViewLayout2type, bounds_check, false>(x, out_layout, map,
                                                          map_inv);
    check_transpose<ViewLayout2type, bounds_check, true>(x, out_layout, map,
                                                         map_inv);
  }
}

// 2D Transpose
template <typename LayoutType1, typename LayoutType2, std::size_t DIM,
          bool bounds_check>
void test_transpose_2d() {
  using view_data_type = KokkosFFT::Impl::add_pointer_n_t<double, DIM>;

  using ViewLayout1type =
      Kokkos::View<view_data_type, LayoutType1, execution_space>;
  using ViewLayout2type =
      Kokkos::View<view_data_type, LayoutType2, execution_space>;

  auto in_extents = get_extents<int, DIM>();
  auto in_layout  = KokkosFFT::Impl::create_layout<LayoutType1>(in_extents);

  ViewLayout1type x("x", in_layout);

  execution_space exec;
  Kokkos::Random_XorShift64_Pool<execution_space> random_pool(12345);
  Kokkos::fill_random(exec, x, random_pool, 1.0);
  exec.fence();

  for (std::size_t axis0 = 0; axis0 < DIM; axis0++) {
    for (std::size_t axis1 = 0; axis1 < DIM; axis1++) {
      if (axis0 == axis1) continue;
      KokkosFFT::axis_type<2> axes{static_cast<int>(axis0),
                                   static_cast<int>(axis1)};

      auto [map, map_inv] = KokkosFFT::Impl::get_map_axes(x, axes);
      auto out_extents    = get_out_extents(in_extents, map, bounds_check);
      auto out_layout =
          KokkosFFT::Impl::create_layout<LayoutType2>(out_extents);
      check_transpose<ViewLayout2type, bounds_check, false>(x, out_layout, map,
                                                            map_inv);
      check_transpose<ViewLayout2type, bounds_check, true>(x, out_layout, map,
                                                           map_inv);
    }
  }
}

// 3D Transpose
template <typename LayoutType1, typename LayoutType2, std::size_t DIM,
          bool bounds_check>
void test_transpose_3d() {
  using view_data_type = KokkosFFT::Impl::add_pointer_n_t<double, DIM>;

  using ViewLayout1type =
      Kokkos::View<view_data_type, LayoutType1, execution_space>;
  using ViewLayout2type =
      Kokkos::View<view_data_type, LayoutType2, execution_space>;

  auto in_extents = get_extents<int, DIM>();
  auto in_layout  = KokkosFFT::Impl::create_layout<LayoutType1>(in_extents);

  ViewLayout1type x("x", in_layout);

  execution_space exec;
  Kokkos::Random_XorShift64_Pool<execution_space> random_pool(12345);
  Kokkos::fill_random(exec, x, random_pool, 1.0);
  exec.fence();

  for (std::size_t axis0 = 0; axis0 < DIM; axis0++) {
    for (std::size_t axis1 = 0; axis1 < DIM; axis1++) {
      for (std::size_t axis2 = 0; axis2 < DIM; axis2++) {
        if (axis0 == axis1 || axis0 == axis2 || axis1 == axis2) continue;
        KokkosFFT::axis_type<3> axes{static_cast<int>(axis0),
                                     static_cast<int>(axis1),
                                     static_cast<int>(axis2)};

        auto [map, map_inv] = KokkosFFT::Impl::get_map_axes(x, axes);
        auto out_extents    = get_out_extents(in_extents, map, bounds_check);
        auto out_layout =
            KokkosFFT::Impl::create_layout<LayoutType2>(out_extents);
        check_transpose<ViewLayout2type, bounds_check, false>(x, out_layout,
                                                              map, map_inv);
        check_transpose<ViewLayout2type, bounds_check, true>(x, out_layout, map,
                                                             map_inv);
      }
    }
  }
}

// Scaled transpose with any combination of View precision and coefficient
// precision, for all the 3D maps (including the identity, which does not
// transpose)
template <typename ValueType, typename ScaleType, bool bounds_check>
void test_transpose_scale_type() {
  constexpr std::size_t DIM = 3;
  using ViewLayout1type =
      Kokkos::View<ValueType***, Kokkos::LayoutRight, execution_space>;
  using ViewLayout2type =
      Kokkos::View<ValueType***, Kokkos::LayoutLeft, execution_space>;

  auto in_extents = get_extents<int, DIM>();
  auto in_layout =
      KokkosFFT::Impl::create_layout<Kokkos::LayoutRight>(in_extents);
  ViewLayout1type x("x", in_layout);

  execution_space exec;
  Kokkos::Random_XorShift64_Pool<execution_space> random_pool(12345);
  Kokkos::fill_random(exec, x, random_pool, ValueType(1.0));
  exec.fence();

  for (int axis0 = 0; axis0 < int(DIM); axis0++) {
    for (int axis1 = 0; axis1 < int(DIM); axis1++) {
      for (int axis2 = 0; axis2 < int(DIM); axis2++) {
        if (axis0 == axis1 || axis0 == axis2 || axis1 == axis2) continue;
        KokkosFFT::axis_type<DIM> axes{axis0, axis1, axis2};
        auto [map, map_inv] = KokkosFFT::Impl::get_map_axes(x, axes);
        auto out_extents    = get_out_extents(in_extents, map, bounds_check);
        auto out_layout =
            KokkosFFT::Impl::create_layout<Kokkos::LayoutLeft>(out_extents);
        check_transpose<ViewLayout2type, bounds_check, true, ScaleType>(
            x, out_layout, map, map_inv);
      }
    }
  }
}

/// \brief Check transpose_crop_or_pad against crop_or_pad followed by
/// transpose, for a given map and perturbation of the output extents
/// \tparam LayoutType1 The layout of the input view
/// \tparam LayoutType2 The layout of the output view
/// \tparam InViewType The type of the input view
/// \tparam DIM The rank of the Views
///
/// \param[in] x The input view
/// \param[in] map The map for permutation
/// \param[in] deltas The perturbations of the transposed extents: negative
/// crops, positive pads
template <typename LayoutType1, typename LayoutType2, typename InViewType,
          std::size_t DIM>
void check_transpose_crop_or_pad(const InViewType& x,
                                 const KokkosFFT::axis_type<DIM>& map,
                                 const std::array<int, DIM>& deltas) {
  using view_data_type = KokkosFFT::Impl::add_pointer_n_t<double, DIM>;
  using ViewLayout1type =
      Kokkos::View<view_data_type, LayoutType1, execution_space>;
  using ViewLayout2type =
      Kokkos::View<view_data_type, LayoutType2, execution_space>;

  // out(j) = in(i) with j[k] = i[map[k]]: the extent k of out corresponds
  // to the extent map[k] of in
  std::array<std::size_t, DIM> out_extents{}, cropped_extents{};
  for (std::size_t k = 0; k < DIM; ++k) {
    out_extents.at(k) = static_cast<std::size_t>(
        static_cast<int>(x.extent(map.at(k))) + deltas.at(k));
    cropped_extents.at(map.at(k)) = out_extents.at(k);
  }

  // Reference: crop or pad (zeros), then transpose
  execution_space exec;
  ViewLayout1type x_cropped(
      "x_cropped",
      KokkosFFT::Impl::create_layout<LayoutType1>(cropped_extents));
  auto out_layout = KokkosFFT::Impl::create_layout<LayoutType2>(out_extents);
  ViewLayout2type xt("xt", out_layout), xt_ref("xt_ref", out_layout);
  KokkosFFT::Impl::crop_or_pad(exec, x, x_cropped);
  KokkosFFT::Impl::transpose(exec, x_cropped, xt_ref, map);

  // Every element of xt must be written, including the zeros of the padding
  Kokkos::deep_copy(exec, xt, 7.0);
  KokkosFFT::Impl::transpose_crop_or_pad(exec, x, xt, map);
  exec.fence();
  EXPECT_THAT(xt, KokkosFFT::Testing::allclose(xt_ref, 1.e-5, 1.e-12));
}

/// \brief Test transpose_crop_or_pad. Up to 3D, all the maps and all the
/// combinations of cropping, keeping and padding each axis by one. Above,
/// the identity and the reversed maps, without and with alternating crop
/// and pad.
template <typename LayoutType1, typename LayoutType2, std::size_t DIM>
void test_transpose_crop_or_pad() {
  using view_data_type = KokkosFFT::Impl::add_pointer_n_t<double, DIM>;
  using ViewLayout1type =
      Kokkos::View<view_data_type, LayoutType1, execution_space>;

  auto in_extents = get_extents<int, DIM>();
  ViewLayout1type x("x",
                    KokkosFFT::Impl::create_layout<LayoutType1>(in_extents));

  execution_space exec;
  Kokkos::Random_XorShift64_Pool<execution_space> random_pool(12345);
  Kokkos::fill_random(exec, x, random_pool, 1.0);
  exec.fence();

  KokkosFFT::axis_type<DIM> map{};
  std::iota(map.begin(), map.end(), 0);
  if constexpr (DIM <= 3) {
    // All the perturbations in {-1, 0, 1}^DIM
    std::size_t nb_deltas = 1;
    for (std::size_t i = 0; i < DIM; ++i) nb_deltas *= 3;
    do {
      for (std::size_t n = 0; n < nb_deltas; ++n) {
        std::array<int, DIM> deltas{};
        std::size_t code = n;
        for (std::size_t i = 0; i < DIM; ++i) {
          deltas.at(i) = static_cast<int>(code % 3) - 1;
          code /= 3;
        }
        check_transpose_crop_or_pad<LayoutType1, LayoutType2>(x, map, deltas);
      }
    } while (std::next_permutation(map.begin(), map.end()));
  } else {
    std::array<int, DIM> no_deltas{}, alternating_deltas{};
    for (std::size_t i = 0; i < DIM; ++i) {
      alternating_deltas.at(i) = i % 2 == 0 ? 1 : -1;
    }
    KokkosFFT::axis_type<DIM> reversed_map = map;
    std::reverse(reversed_map.begin(), reversed_map.end());
    for (const auto& m : {map, reversed_map}) {
      check_transpose_crop_or_pad<LayoutType1, LayoutType2>(x, m, no_deltas);
      check_transpose_crop_or_pad<LayoutType1, LayoutType2>(x, m,
                                                            alternating_deltas);
    }
  }
}

template <typename LayoutType1, typename LayoutType2>
void test_transpose_crop_or_pad_overlap() {
  using ViewLayout1type = Kokkos::View<double**, LayoutType1, execution_space>;
  using ViewLayout2type = Kokkos::View<double**, LayoutType2, execution_space>;
  const KokkosFFT::axis_type<2> map{1, 0};

  execution_space exec;
  ViewLayout1type x("x", 3, 5);
  ViewLayout2type xT_alias(x.data(), 5, 3);
  EXPECT_THROW(KokkosFFT::Impl::transpose_crop_or_pad(exec, x, xT_alias, map),
               std::runtime_error);
}

template <typename LayoutType1, typename LayoutType2>
void test_transpose_overlap() {
  using ViewLayout1type = Kokkos::View<double**, LayoutType1, execution_space>;
  using ViewLayout2type = Kokkos::View<double**, LayoutType2, execution_space>;
  using BufferType      = Kokkos::View<double*, execution_space>;

  constexpr std::size_t n0 = 3, n1 = 5, n = n0 * n1;
  const KokkosFFT::axis_type<2> map{1, 0}, identity_map{0, 1};

  execution_space exec;
  Kokkos::Random_XorShift64_Pool<execution_space> random_pool(12345);

  // The same View, or another View on the same data: in-place transpose is
  // not supported, with or without permutation (the identity map is
  // implemented by a deep_copy)
  ViewLayout1type x("x", n0, n1);
  ViewLayout2type xT_alias(x.data(), n1, n0), x_alias(x.data(), n0, n1);
  EXPECT_THROW(KokkosFFT::Impl::transpose(exec, x, x, identity_map),
               std::runtime_error);
  EXPECT_THROW(KokkosFFT::Impl::transpose(exec, x, xT_alias, map),
               std::runtime_error);
  EXPECT_THROW(KokkosFFT::Impl::transpose(exec, x, x_alias, identity_map),
               std::runtime_error);

  // Partial overlap: out starts inside in
  BufferType buffer("buffer", 2 * n);
  ViewLayout1type in(buffer.data(), n0, n1);
  ViewLayout2type out_partial(buffer.data() + 2, n1, n0),
      out_partial_identity(buffer.data() + 2, n0, n1);
  EXPECT_THROW(KokkosFFT::Impl::transpose(exec, in, out_partial, map),
               std::runtime_error);
  EXPECT_THROW(
      KokkosFFT::Impl::transpose(exec, in, out_partial_identity, identity_map),
      std::runtime_error);
  EXPECT_THROW(KokkosFFT::Impl::transpose(exec, out_partial, in, map),
               std::runtime_error);

  // Adjacent Views do not overlap: the transpose is performed
  Kokkos::fill_random(exec, in, random_pool, 1.0);
  exec.fence();
  ViewLayout2type out_adjacent(buffer.data() + n, n1, n0),
      out_ref("out_ref", n1, n0);
  make_transposed(in, out_ref, map);
  EXPECT_NO_THROW(KokkosFFT::Impl::transpose(exec, in, out_adjacent, map));
  exec.fence();
  EXPECT_THAT(out_adjacent,
              KokkosFFT::Testing::allclose(out_ref, 1.e-5, 1.e-12));
}

}  // namespace

TYPED_TEST_SUITE(TestIsTransposeNeeded, int_types);

TYPED_TEST_SUITE(TestTransposeScaleType, value_scale_types);
TYPED_TEST_SUITE(TestTranspose1D, layout_types);
TYPED_TEST_SUITE(TestTranspose2D, layout_types);
TYPED_TEST_SUITE(TestTranspose3D, layout_types);
TYPED_TEST_SUITE(TestTransposeCropOrPad, layout_types);

TYPED_TEST(TestIsTransposeNeeded, is_transpose_needed) {
  using value_type = typename TestFixture::value_type;
  test_is_transpose_needed<value_type>();
}

TYPED_TEST(TestTranspose1D, 1DView) {
  using layout_type1 = typename TestFixture::layout_type1;
  using layout_type2 = typename TestFixture::layout_type2;

  test_transpose_1d<layout_type1, layout_type2, 1, false>();
}

TYPED_TEST(TestTranspose1D, 1DView_with_bounds_check) {
  using layout_type1 = typename TestFixture::layout_type1;
  using layout_type2 = typename TestFixture::layout_type2;

  test_transpose_1d<layout_type1, layout_type2, 1, true>();
}

TYPED_TEST(TestTranspose1D, 2DView) {
  using layout_type1 = typename TestFixture::layout_type1;
  using layout_type2 = typename TestFixture::layout_type2;

  test_transpose_1d<layout_type1, layout_type2, 2, false>();
}

TYPED_TEST(TestTranspose1D, 2DView_with_bounds_check) {
  using layout_type1 = typename TestFixture::layout_type1;
  using layout_type2 = typename TestFixture::layout_type2;

  test_transpose_1d<layout_type1, layout_type2, 2, true>();
}

TYPED_TEST(TestTranspose1D, 3DView) {
  using layout_type1 = typename TestFixture::layout_type1;
  using layout_type2 = typename TestFixture::layout_type2;

  test_transpose_1d<layout_type1, layout_type2, 3, false>();
}

TYPED_TEST(TestTranspose1D, 3DView_with_bounds_check) {
  using layout_type1 = typename TestFixture::layout_type1;
  using layout_type2 = typename TestFixture::layout_type2;

  test_transpose_1d<layout_type1, layout_type2, 3, true>();
}

TYPED_TEST(TestTranspose1D, 4DView) {
  using layout_type1 = typename TestFixture::layout_type1;
  using layout_type2 = typename TestFixture::layout_type2;

  test_transpose_1d<layout_type1, layout_type2, 4, false>();
}

TYPED_TEST(TestTranspose1D, 4DView_with_bounds_check) {
  using layout_type1 = typename TestFixture::layout_type1;
  using layout_type2 = typename TestFixture::layout_type2;

  test_transpose_1d<layout_type1, layout_type2, 4, true>();
}

TYPED_TEST(TestTranspose1D, 5DView) {
  using layout_type1 = typename TestFixture::layout_type1;
  using layout_type2 = typename TestFixture::layout_type2;

  test_transpose_1d<layout_type1, layout_type2, 5, false>();
}

TYPED_TEST(TestTranspose1D, 5DView_with_bounds_check) {
  using layout_type1 = typename TestFixture::layout_type1;
  using layout_type2 = typename TestFixture::layout_type2;

  test_transpose_1d<layout_type1, layout_type2, 5, true>();
}

TYPED_TEST(TestTranspose1D, 6DView) {
  using layout_type1 = typename TestFixture::layout_type1;
  using layout_type2 = typename TestFixture::layout_type2;

  test_transpose_1d<layout_type1, layout_type2, 6, false>();
}

TYPED_TEST(TestTranspose1D, 6DView_with_bounds_check) {
  using layout_type1 = typename TestFixture::layout_type1;
  using layout_type2 = typename TestFixture::layout_type2;

  test_transpose_1d<layout_type1, layout_type2, 6, true>();
}

TYPED_TEST(TestTranspose1D, 7DView) {
  using layout_type1 = typename TestFixture::layout_type1;
  using layout_type2 = typename TestFixture::layout_type2;

  test_transpose_1d<layout_type1, layout_type2, 7, false>();
}

TYPED_TEST(TestTranspose1D, 7DView_with_bounds_check) {
  using layout_type1 = typename TestFixture::layout_type1;
  using layout_type2 = typename TestFixture::layout_type2;

  test_transpose_1d<layout_type1, layout_type2, 7, true>();
}

TYPED_TEST(TestTranspose1D, 8DView) {
  using layout_type1 = typename TestFixture::layout_type1;
  using layout_type2 = typename TestFixture::layout_type2;

  test_transpose_1d<layout_type1, layout_type2, 8, false>();
}

TYPED_TEST(TestTranspose1D, 8DView_with_bounds_check) {
  using layout_type1 = typename TestFixture::layout_type1;
  using layout_type2 = typename TestFixture::layout_type2;

  test_transpose_1d<layout_type1, layout_type2, 8, true>();
}

TYPED_TEST(TestTranspose2D, 2DView) {
  using layout_type1 = typename TestFixture::layout_type1;
  using layout_type2 = typename TestFixture::layout_type2;

  test_transpose_2d<layout_type1, layout_type2, 2, false>();
}

TYPED_TEST(TestTranspose2D, 2DView_with_bounds_check) {
  using layout_type1 = typename TestFixture::layout_type1;
  using layout_type2 = typename TestFixture::layout_type2;

  test_transpose_2d<layout_type1, layout_type2, 2, true>();
}

TYPED_TEST(TestTranspose2D, 3DView) {
  using layout_type1 = typename TestFixture::layout_type1;
  using layout_type2 = typename TestFixture::layout_type2;

  test_transpose_2d<layout_type1, layout_type2, 3, false>();
}

TYPED_TEST(TestTranspose2D, 3DView_with_bounds_check) {
  using layout_type1 = typename TestFixture::layout_type1;
  using layout_type2 = typename TestFixture::layout_type2;

  test_transpose_2d<layout_type1, layout_type2, 3, true>();
}

TYPED_TEST(TestTranspose2D, 4DView) {
  using layout_type1 = typename TestFixture::layout_type1;
  using layout_type2 = typename TestFixture::layout_type2;

  test_transpose_2d<layout_type1, layout_type2, 4, false>();
}

TYPED_TEST(TestTranspose2D, 4DView_with_bounds_check) {
  using layout_type1 = typename TestFixture::layout_type1;
  using layout_type2 = typename TestFixture::layout_type2;

  test_transpose_2d<layout_type1, layout_type2, 4, true>();
}

TYPED_TEST(TestTranspose2D, 5DView) {
  using layout_type1 = typename TestFixture::layout_type1;
  using layout_type2 = typename TestFixture::layout_type2;

  test_transpose_2d<layout_type1, layout_type2, 5, false>();
}

TYPED_TEST(TestTranspose2D, 5DView_with_bounds_check) {
  using layout_type1 = typename TestFixture::layout_type1;
  using layout_type2 = typename TestFixture::layout_type2;

  test_transpose_2d<layout_type1, layout_type2, 5, true>();
}

TYPED_TEST(TestTranspose2D, 6DView) {
  using layout_type1 = typename TestFixture::layout_type1;
  using layout_type2 = typename TestFixture::layout_type2;

  test_transpose_2d<layout_type1, layout_type2, 6, false>();
}

TYPED_TEST(TestTranspose2D, 6DView_with_bounds_check) {
  using layout_type1 = typename TestFixture::layout_type1;
  using layout_type2 = typename TestFixture::layout_type2;

  test_transpose_2d<layout_type1, layout_type2, 6, true>();
}

TYPED_TEST(TestTranspose2D, 7DView) {
  using layout_type1 = typename TestFixture::layout_type1;
  using layout_type2 = typename TestFixture::layout_type2;

  test_transpose_2d<layout_type1, layout_type2, 7, false>();
}

TYPED_TEST(TestTranspose2D, 7DView_with_bounds_check) {
  using layout_type1 = typename TestFixture::layout_type1;
  using layout_type2 = typename TestFixture::layout_type2;

  test_transpose_2d<layout_type1, layout_type2, 7, true>();
}

TYPED_TEST(TestTranspose2D, 8DView) {
  using layout_type1 = typename TestFixture::layout_type1;
  using layout_type2 = typename TestFixture::layout_type2;

  test_transpose_2d<layout_type1, layout_type2, 8, false>();
}

TYPED_TEST(TestTranspose2D, 8DView_with_bounds_check) {
  using layout_type1 = typename TestFixture::layout_type1;
  using layout_type2 = typename TestFixture::layout_type2;

  test_transpose_2d<layout_type1, layout_type2, 8, true>();
}

TYPED_TEST(TestTranspose3D, 3DView) {
  using layout_type1 = typename TestFixture::layout_type1;
  using layout_type2 = typename TestFixture::layout_type2;

  test_transpose_3d<layout_type1, layout_type2, 3, false>();
}

TYPED_TEST(TestTranspose3D, 3DView_with_bounds_check) {
  using layout_type1 = typename TestFixture::layout_type1;
  using layout_type2 = typename TestFixture::layout_type2;

  test_transpose_3d<layout_type1, layout_type2, 3, true>();
}

TYPED_TEST(TestTranspose3D, 4DView) {
  using layout_type1 = typename TestFixture::layout_type1;
  using layout_type2 = typename TestFixture::layout_type2;

  test_transpose_3d<layout_type1, layout_type2, 4, false>();
}

TYPED_TEST(TestTranspose3D, 4DView_with_bounds_check) {
  using layout_type1 = typename TestFixture::layout_type1;
  using layout_type2 = typename TestFixture::layout_type2;

  test_transpose_3d<layout_type1, layout_type2, 4, true>();
}

TYPED_TEST(TestTranspose3D, 5DView) {
  using layout_type1 = typename TestFixture::layout_type1;
  using layout_type2 = typename TestFixture::layout_type2;

  test_transpose_3d<layout_type1, layout_type2, 5, false>();
}

TYPED_TEST(TestTranspose3D, 5DView_with_bounds_check) {
  using layout_type1 = typename TestFixture::layout_type1;
  using layout_type2 = typename TestFixture::layout_type2;

  test_transpose_3d<layout_type1, layout_type2, 5, true>();
}

TYPED_TEST(TestTranspose3D, 6DView) {
  using layout_type1 = typename TestFixture::layout_type1;
  using layout_type2 = typename TestFixture::layout_type2;

  test_transpose_3d<layout_type1, layout_type2, 6, false>();
}

TYPED_TEST(TestTranspose3D, 6DView_with_bounds_check) {
  using layout_type1 = typename TestFixture::layout_type1;
  using layout_type2 = typename TestFixture::layout_type2;

  test_transpose_3d<layout_type1, layout_type2, 6, true>();
}

TYPED_TEST(TestTranspose3D, 7DView) {
  using layout_type1 = typename TestFixture::layout_type1;
  using layout_type2 = typename TestFixture::layout_type2;

  test_transpose_3d<layout_type1, layout_type2, 7, false>();
}

TYPED_TEST(TestTranspose3D, 7DView_with_bounds_check) {
  using layout_type1 = typename TestFixture::layout_type1;
  using layout_type2 = typename TestFixture::layout_type2;

  test_transpose_3d<layout_type1, layout_type2, 7, true>();
}

TYPED_TEST(TestTranspose3D, 8DView) {
  using layout_type1 = typename TestFixture::layout_type1;
  using layout_type2 = typename TestFixture::layout_type2;

  test_transpose_3d<layout_type1, layout_type2, 8, false>();
}

TYPED_TEST(TestTranspose3D, 8DView_with_bounds_check) {
  using layout_type1 = typename TestFixture::layout_type1;
  using layout_type2 = typename TestFixture::layout_type2;

  test_transpose_3d<layout_type1, layout_type2, 8, true>();
}

TYPED_TEST(TestTranspose2D, overlap) {
  using layout_type1 = typename TestFixture::layout_type1;
  using layout_type2 = typename TestFixture::layout_type2;

  test_transpose_overlap<layout_type1, layout_type2>();
}

TYPED_TEST(TestTransposeScaleType, 3DView) {
  using value_type = typename TestFixture::value_type;
  using scale_type = typename TestFixture::scale_type;

  test_transpose_scale_type<value_type, scale_type, false>();
}

TYPED_TEST(TestTransposeScaleType, 3DView_with_bounds_check) {
  using value_type = typename TestFixture::value_type;
  using scale_type = typename TestFixture::scale_type;

  test_transpose_scale_type<value_type, scale_type, true>();
}

TYPED_TEST(TestTransposeCropOrPad, 1Dto3DView) {
  using layout_type1 = typename TestFixture::layout_type1;
  using layout_type2 = typename TestFixture::layout_type2;

  test_transpose_crop_or_pad<layout_type1, layout_type2, 1>();
  test_transpose_crop_or_pad<layout_type1, layout_type2, 2>();
  test_transpose_crop_or_pad<layout_type1, layout_type2, 3>();
}

TYPED_TEST(TestTransposeCropOrPad, 4Dto8DView) {
  using layout_type1 = typename TestFixture::layout_type1;
  using layout_type2 = typename TestFixture::layout_type2;

  test_transpose_crop_or_pad<layout_type1, layout_type2, 4>();
  test_transpose_crop_or_pad<layout_type1, layout_type2, 5>();
  test_transpose_crop_or_pad<layout_type1, layout_type2, 6>();
  test_transpose_crop_or_pad<layout_type1, layout_type2, 7>();
  test_transpose_crop_or_pad<layout_type1, layout_type2, 8>();
}

TYPED_TEST(TestTransposeCropOrPad, Overlap) {
  using layout_type1 = typename TestFixture::layout_type1;
  using layout_type2 = typename TestFixture::layout_type2;

  test_transpose_crop_or_pad_overlap<layout_type1, layout_type2>();
}
