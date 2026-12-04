// SPDX-FileCopyrightText: (C) The Kokkos-FFT development team, see COPYRIGHT.md file
//
// SPDX-License-Identifier: MIT OR Apache-2.0 WITH LLVM-exception

#ifndef KOKKOSFFT_PADDING_HPP
#define KOKKOSFFT_PADDING_HPP

#include <algorithm>
#include <array>
#include <concepts>
#include <cstdint>
#include <limits>
#include <utility>
#include <tuple>
#include <type_traits>
#include <Kokkos_Core.hpp>
#include "KokkosFFT_Asserts.hpp"
#include "KokkosFFT_CheckConditions.hpp"
#include "KokkosFFT_Common_Types.hpp"
#include "KokkosFFT_MDOperations.hpp"
#include "KokkosFFT_Traits.hpp"

namespace KokkosFFT {
namespace Impl {
/// \brief Functor for a scaled copy between Views of the same extents:
/// dst(i...) = coef * src(i...).
///
/// \tparam SrcViewType The source view type
/// \tparam DstViewType The destination view type
/// \tparam ScaleType The real type of the coefficient
///
/// All the template arguments are deduced from the constructor arguments,
/// e.g. ScaledCopy(src, dst, coef). The index type of the loops is the one
/// of the policy, deduced from the indices.
template <typename SrcViewType, typename DstViewType, typename ScaleType>
struct ScaledCopy {
  SrcViewType m_src;
  DstViewType m_dst;
  ScaleType m_coef;

  using dst_value_type = typename DstViewType::non_const_value_type;

  ScaledCopy(const SrcViewType& src, const DstViewType& dst, ScaleType coef)
      : m_src(src), m_dst(dst), m_coef(coef) {}

  template <typename... IndicesType>
  KOKKOS_INLINE_FUNCTION void operator()(const IndicesType... indices) const {
    if constexpr (DstViewType::rank() <= 6) {
      m_dst(indices...) =
          static_cast<dst_value_type>(m_src(indices...) * m_coef);
    } else if constexpr (DstViewType::rank() == 7) {
      using IndexType = std::common_type_t<IndicesType...>;
      for (IndexType i6 = 0; i6 < IndexType(m_dst.extent(6)); i6++) {
        m_dst(indices..., i6) =
            static_cast<dst_value_type>(m_src(indices..., i6) * m_coef);
      }
    } else if constexpr (DstViewType::rank() == 8) {
      using IndexType = std::common_type_t<IndicesType...>;
      for (IndexType i6 = 0; i6 < IndexType(m_dst.extent(6)); i6++) {
        for (IndexType i7 = 0; i7 < IndexType(m_dst.extent(7)); i7++) {
          m_dst(indices..., i6, i7) =
              static_cast<dst_value_type>(m_src(indices..., i6, i7) * m_coef);
        }
      }
    }
  }
};

/// \brief Crop or pad the input view into the output view by copying the
/// overlapping region (the per-dimension minimum of both extents).
///
/// For every dimension \c i the copied range is
/// <tt>[0, min(src.extent(i), dst.extent(i)))</tt>.
/// If \p dst is larger than \p src in some dimension the extra elements retain
/// their previous values (typically zero after construction).
///
/// \tparam ToScale        If true, the copied values are multiplied by \p coef
/// (default: false)
/// \tparam ExecutionSpace Kokkos execution space type
/// \tparam SrcViewType    Type of the source Kokkos::View
/// \tparam DstViewType    Type of the destination Kokkos::View
/// \tparam ScaleType      Real type of the coefficient, float or double
/// (default: the base floating point type of DstViewType)
/// \tparam Is             Non-type parameter pack of \c std::size_t indices
/// (<tt>0, 1, …, rank-1</tt>), deduced from the \c std::index_sequence tag
/// argument and used to expand per-dimension subview ranges at compile time
///
/// \param[in]     exec_space Kokkos execution space instance
/// \param[in]     src        Source view to copy from
/// \param[in,out] dst        Destination view to copy into
/// \param[in]     (unnamed)  \c std::index_sequence<Is...> tag that carries the
/// index pack; pass \c std::make_index_sequence<rank>{}
/// \param[in]     coef       Coefficient multiplied to the copied values if
/// \p ToScale is true, ignored otherwise (default: 1)
template <bool ToScale = false, typename ExecutionSpace, typename SrcViewType,
          typename DstViewType,
          typename ScaleType = base_floating_point_type<
              typename DstViewType::non_const_value_type>,
          std::size_t... Is>
void crop_or_pad_impl(const ExecutionSpace& exec_space, const SrcViewType& src,
                      const DstViewType& dst, std::index_sequence<Is...>,
                      [[maybe_unused]] const ScaleType coef = ScaleType(1)) {
  static_assert(is_real_v<ScaleType>,
                "crop_or_pad_impl: ScaleType must be float or double.");

  constexpr std::size_t rank = SrcViewType::rank();
  using extents_type         = std::array<std::size_t, rank>;

  extents_type extents{};
  for (std::size_t i = 0; i < rank; i++) {
    extents[i] = std::min(src.extent(i), dst.extent(i));
  }

  auto sub_src = Kokkos::subview(
      src, std::make_pair(std::size_t(0), std::get<Is>(extents))...);
  auto sub_dst = Kokkos::subview(
      dst, std::make_pair(std::size_t(0), std::get<Is>(extents))...);
  if constexpr (ToScale) {
    // The subviews may be LayoutStride (e.g. for rank 3 or higher): iterate
    // in the order of the layout of dst, which is written
    using LayoutType = typename DstViewType::array_layout;
    constexpr auto int_max =
        static_cast<std::size_t>(std::numeric_limits<int>::max());
    if (src.span() >= int_max || dst.span() >= int_max) {
      Kokkos::parallel_for(
          "KokkosFFT::crop_or_pad",
          get_mdpolicy<std::int64_t, LayoutType>(exec_space, sub_dst),
          ScaledCopy(sub_src, sub_dst, coef));
    } else {
      Kokkos::parallel_for("KokkosFFT::crop_or_pad",
                           get_mdpolicy<int, LayoutType>(exec_space, sub_dst),
                           ScaledCopy(sub_src, sub_dst, coef));
    }
  } else {
    Kokkos::deep_copy(exec_space, sub_dst, sub_src);
  }
}

/// \brief Crop or pad the input view into the output view.
///
/// Delegates to \c crop_or_pad_impl by automatically generating the index
/// sequence from the view rank. For every dimension \c i the copied range is
/// <tt>[0, min(src.extent(i), dst.extent(i)))</tt>.
///
/// \tparam ExecutionSpace Kokkos execution space type
/// \tparam SrcViewType    Type of the source Kokkos::View
/// \tparam DstViewType    Type of the destination Kokkos::View
///
/// \param[in]     exec_space Kokkos execution space instance
/// \param[in]     src        Source view to copy from
/// \param[in,out] dst        Destination view to copy into
template <typename ExecutionSpace, typename SrcViewType, typename DstViewType>
void crop_or_pad(const ExecutionSpace& exec_space, const SrcViewType& src,
                 const DstViewType& dst) {
  static_assert(
      is_operatable_view_v<ExecutionSpace, SrcViewType>,
      "crop_or_pad: Src View value type must be float, double, "
      "Kokkos::Complex<float>, or Kokkos::Complex<double>. "
      "Layout must be either LayoutLeft or LayoutRight. "
      "The data in SrcViewType must be accessible from ExecutionSpace.");

  static_assert(
      is_operatable_view_v<ExecutionSpace, DstViewType>,
      "crop_or_pad: Dst View value type must be float, double, "
      "Kokkos::Complex<float>, or Kokkos::Complex<double>. "
      "Layout must be either LayoutLeft or LayoutRight. "
      "The data in DstViewType must be accessible from ExecutionSpace.");

  static_assert(have_same_rank_v<SrcViewType, DstViewType>,
                "crop_or_pad: Src and Dst View must have the same rank.");

  static_assert(
      have_same_base_floating_point_type_v<SrcViewType, DstViewType>,
      "crop_or_pad: Src and Dst View must have the same base floating point "
      "type.");

  // Identical Views (same data, value type, extents and strides): nothing to
  // copy
  if constexpr (std::same_as<typename SrcViewType::non_const_value_type,
                             typename DstViewType::non_const_value_type>) {
    if (are_aliasing(src.data(), dst.data())) {
      bool is_identical = true;
      for (std::size_t i = 0; i < SrcViewType::rank(); i++) {
        is_identical = is_identical && src.extent(i) == dst.extent(i) &&
                       src.stride(i) == dst.stride(i);
      }
      if (is_identical) return;
    }
  }

  // Otherwise the parallel copy races if src and dst overlap
  KOKKOSFFT_THROW_IF(are_overlapping(src, dst),
                     "crop_or_pad: the source and destination Views must not "
                     "overlap");

  crop_or_pad_impl(exec_space, src, dst,
                   std::make_index_sequence<SrcViewType::rank()>{});
}
}  // namespace Impl
}  // namespace KokkosFFT

#endif
