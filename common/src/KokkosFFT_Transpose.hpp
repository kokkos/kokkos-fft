// SPDX-FileCopyrightText: (C) The Kokkos-FFT development team, see COPYRIGHT.md file
//
// SPDX-License-Identifier: MIT OR Apache-2.0 WITH LLVM-exception

#ifndef KOKKOSFFT_TRANSPOSE_HPP
#define KOKKOSFFT_TRANSPOSE_HPP

#include <array>
#include <limits>
#include <numeric>
#include <utility>
#include <type_traits>
#include <Kokkos_Core.hpp>

#include "KokkosFFT_Asserts.hpp"
#include "KokkosFFT_CheckConditions.hpp"
#include "KokkosFFT_Common_Types.hpp"
#include "KokkosFFT_Convert_Types.hpp"
#include "KokkosFFT_Layout.hpp"
#include "KokkosFFT_MDOperations.hpp"
#include "KokkosFFT_Padding.hpp"

namespace KokkosFFT {
namespace Impl {
/// \brief Check if transpose is needed or not
/// If a map is contiguous and in ascending order (e.g. {0, 1, 2}),
/// we do not need transpose
/// \tparam IndexType The integer type used for map
/// \tparam DIM The dimensionality of the axes
///
/// \param[in] map The map used for permutation
/// \return true if transpose is needed, false otherwise
template <typename IndexType, std::size_t DIM>
bool is_transpose_needed(const std::array<IndexType, DIM>& map) {
  static_assert(std::is_integral_v<IndexType>,
                "is_transpose_needed: IndexType must be an integral type.");
  std::array<IndexType, DIM> contiguous_map;
  std::iota(contiguous_map.begin(), contiguous_map.end(), 0);
  return map != contiguous_map;
}

/// \brief Transpose functor for out-of-place transpose operations.
/// This struct implements a functor that applies a transpose on a Kokkos view.
/// Before FFT, the input view is transposed into the order which is expected by
/// the FFT plan. After FFT, the input view is transposed back into the original
/// order.
///
/// Only the index type and the flags are given explicitly; the View, map,
/// coefficient and execution space types are deduced by the constructor, e.g.
/// Transpose<int, BoundsCheck, ToScale>(in, out, map, coef, exec_space).
///
/// \tparam IndexType The index type used for the loops
/// \tparam BoundsCheck If true, the indices out of the bounds of the output
/// view are skipped (default: false)
/// \tparam ToScale If true, the transposed values are multiplied by a
/// coefficient (default: false)
template <typename IndexType, bool BoundsCheck = false, bool ToScale = false>
struct Transpose {
  /// \brief Helper functor to perform the transpose operation
  /// \tparam InViewType The input view type
  /// \tparam OutViewType The output view type
  /// \tparam MapType The type of the map, Kokkos::Array
  /// \tparam ScaleType The real type of the coefficient
  template <typename InViewType, typename OutViewType, typename MapType,
            typename ScaleType>
  struct TransposeInternal {
    using out_value_type = typename OutViewType::non_const_value_type;

    InViewType m_in;
    OutViewType m_out;
    MapType m_map;
    ScaleType m_coef;

    TransposeInternal(const InViewType& in, const OutViewType& out,
                      const MapType& map, const ScaleType coef)
        : m_in(in), m_out(out), m_map(map), m_coef(coef) {}

    template <typename... IndicesType>
    KOKKOS_INLINE_FUNCTION void operator()(const IndicesType... indices) const {
      if constexpr (InViewType::rank() <= 6) {
        IndexType src_indices[InViewType::rank()] = {
            static_cast<IndexType>(indices)...};
        transpose_internal(src_indices,
                           std::make_index_sequence<InViewType::rank()>{});
      } else if constexpr (InViewType::rank() == 7) {
        for (IndexType i6 = 0; i6 < IndexType(m_in.extent(6)); i6++) {
          IndexType src_indices[InViewType::rank()] = {
              static_cast<IndexType>(indices)..., i6};
          transpose_internal(src_indices,
                             std::make_index_sequence<InViewType::rank()>{});
        }
      } else if constexpr (InViewType::rank() == 8) {
        for (IndexType i6 = 0; i6 < IndexType(m_in.extent(6)); i6++) {
          for (IndexType i7 = 0; i7 < IndexType(m_in.extent(7)); i7++) {
            IndexType src_indices[InViewType::rank()] = {
                static_cast<IndexType>(indices)..., i6, i7};
            transpose_internal(src_indices,
                               std::make_index_sequence<InViewType::rank()>{});
          }
        }
      }
    }

    template <std::size_t... Is>
    KOKKOS_INLINE_FUNCTION void transpose_internal(
        IndexType src_idx[], std::index_sequence<Is...>) const {
      if constexpr (BoundsCheck) {
        // Bounds check
        for (std::size_t i = 0; i < InViewType::rank(); ++i) {
          if (src_idx[m_map[i]] >= IndexType(m_out.extent(i))) {
            // Quick return for out-of-bounds
            return;
          }
        }
      }
      if constexpr (ToScale) {
        m_out(src_idx[m_map[Is]]...) =
            static_cast<out_value_type>(m_in(src_idx[Is]...) * m_coef);
      } else {
        m_out(src_idx[m_map[Is]]...) = m_in(src_idx[Is]...);
      }
    }
  };

  /// \brief Constructor for the Transpose functor, which launches the
  /// transpose.
  ///
  /// \tparam InViewType The input view type
  /// \tparam OutViewType The output view type
  /// \tparam MapIndexType The integer type of the map
  /// \tparam ScaleType The real type of the coefficient
  /// \tparam ExecutionSpace The type of Kokkos execution space (default: the
  /// execution space of InViewType)
  ///
  /// \param[in] in The input Kokkos view to be transposed.
  /// \param[out] out The output Kokkos view after transpose.
  /// \param[in] map The indices mapping of transpose
  /// \param[in] coef The coefficient multiplied to the transposed values if
  /// ToScale is true, ignored otherwise
  /// \param[in] exec_space The Kokkos execution space to be used (defaults
  /// to ExecutionSpace()).
  template <typename InViewType, typename OutViewType, typename MapIndexType,
            typename ScaleType,
            typename ExecutionSpace = typename InViewType::execution_space>
  Transpose(const InViewType& in, const OutViewType& out,
            const Kokkos::Array<MapIndexType, InViewType::rank()>& map,
            const ScaleType coef,
            const ExecutionSpace& exec_space = ExecutionSpace()) {
    static_assert(is_real_v<ScaleType>,
                  "Transpose: ScaleType must be float or double.");
    using MapType = Kokkos::Array<MapIndexType, InViewType::rank()>;
    Kokkos::parallel_for(
        "KokkosFFT::transpose",
        KokkosFFT::Impl::get_mdpolicy<IndexType>(exec_space, in),
        TransposeInternal<InViewType, OutViewType, MapType, ScaleType>(
            in, out, map, coef));
  }
};

/// \brief Functor of a transpose combined with crop or pad, iterating over the
/// output view. With the same map as Transpose, out(j...) = in(i...) where
/// j[k] = i[map[k]], i.e. i[m] = j[map_inv[m]]. The elements of out whose
/// source index is out of the bounds of in are set to zero, so that every
/// element of out is written: in is cropped where it is larger than the
/// transposed out, and padded with zeros where it is smaller.
///
/// Only the index type is given explicitly; the other types are deduced by
/// the constructor, e.g. TransposeCropOrPad<int>(in, out, map_inv, exec_space).
///
/// \tparam IndexType The index type used for the loops
template <typename IndexType>
struct TransposeCropOrPad {
  /// \brief Helper functor to perform the operation
  /// \tparam InViewType The input view type
  /// \tparam OutViewType The output view type
  /// \tparam MapType The type of the inverse map, Kokkos::Array
  template <typename InViewType, typename OutViewType, typename MapType>
  struct TransposeCropOrPadInternal {
    using out_value_type = typename OutViewType::non_const_value_type;
    static constexpr std::size_t rank = OutViewType::rank();

    InViewType m_in;
    OutViewType m_out;
    MapType m_map_inv;

    TransposeCropOrPadInternal(const InViewType& in, const OutViewType& out,
                               const MapType& map_inv)
        : m_in(in), m_out(out), m_map_inv(map_inv) {}

    template <typename... IndicesType>
    KOKKOS_INLINE_FUNCTION void operator()(const IndicesType... indices) const {
      if constexpr (rank <= 6) {
        IndexType dst_indices[rank] = {static_cast<IndexType>(indices)...};
        apply(dst_indices, std::make_index_sequence<rank>{});
      } else if constexpr (rank == 7) {
        for (IndexType i6 = 0; i6 < IndexType(m_out.extent(6)); i6++) {
          IndexType dst_indices[rank] = {static_cast<IndexType>(indices)...,
                                         i6};
          apply(dst_indices, std::make_index_sequence<rank>{});
        }
      } else if constexpr (rank == 8) {
        for (IndexType i6 = 0; i6 < IndexType(m_out.extent(6)); i6++) {
          for (IndexType i7 = 0; i7 < IndexType(m_out.extent(7)); i7++) {
            IndexType dst_indices[rank] = {static_cast<IndexType>(indices)...,
                                           i6, i7};
            apply(dst_indices, std::make_index_sequence<rank>{});
          }
        }
      }
    }

    template <std::size_t... Is>
    KOKKOS_INLINE_FUNCTION void apply(IndexType dst_idx[],
                                      std::index_sequence<Is...>) const {
      for (std::size_t m = 0; m < rank; ++m) {
        if (dst_idx[m_map_inv[m]] >= IndexType(m_in.extent(m))) {
          // Out of the bounds of in: pad with zero
          m_out(dst_idx[Is]...) = out_value_type(0);
          return;
        }
      }
      m_out(dst_idx[Is]...) =
          static_cast<out_value_type>(m_in(dst_idx[m_map_inv[Is]]...));
    }
  };

  /// \brief Constructor, which launches the operation over out.
  ///
  /// \tparam InViewType The input view type
  /// \tparam OutViewType The output view type
  /// \tparam MapIndexType The integer type of the inverse map
  /// \tparam ExecutionSpace The type of Kokkos execution space (default: the
  /// execution space of OutViewType)
  ///
  /// \param[in] in The input Kokkos view
  /// \param[out] out The output Kokkos view, every element of which is
  /// written
  /// \param[in] map_inv The inverse of the map of the transpose
  /// \param[in] exec_space The Kokkos execution space to be used (defaults
  /// to ExecutionSpace()).
  template <typename InViewType, typename OutViewType, typename MapIndexType,
            typename ExecutionSpace = typename OutViewType::execution_space>
  TransposeCropOrPad(
      const InViewType& in, const OutViewType& out,
      const Kokkos::Array<MapIndexType, OutViewType::rank()>& map_inv,
      const ExecutionSpace& exec_space = ExecutionSpace()) {
    using MapType = Kokkos::Array<MapIndexType, OutViewType::rank()>;
    Kokkos::parallel_for(
        "KokkosFFT::transpose_crop_or_pad",
        KokkosFFT::Impl::get_mdpolicy<IndexType>(exec_space, out),
        TransposeCropOrPadInternal<InViewType, OutViewType, MapType>(in, out,
                                                                     map_inv));
  }
};

/// \brief Make the axis direction to the inner most direction
/// axis should be the range in [-(rank-1), rank-1], where
/// negative number is interpreted as rank + axis.
/// E.g. axis = -1 for rank 3 matrix is interpreted as axis = 2
///
/// E.g.
///      Layout Left
///      A (3, 4, 2) and axis = 1 -> A' (4, 3, 2)
///      B (2, 4, 3, 5) and axis = 2 -> B' (3, 2, 4, 5)
///      C (8, 6, 3) and axis = 0 -> C' (8, 6, 3)
///      D (7, 5) and axis = -1 -> D' (5, 7)
///
///      Layout Right
///      A (3, 4, 2) and axis = 1 -> A' (3, 2, 4)
///      B (2, 4, 3, 5) and axis = 2 -> B' (2, 4, 5, 3)
///      C (8, 6, 3) and axis = 0 -> C' (6, 3, 8)
///      D (5, 7) and axis = -1 -> D' (5, 7)
///
/// \tparam BoundsCheck Perform bounds checking on the output view (default:
/// false)
/// \tparam ToScale If true, the transposed values are multiplied by \p coef
/// (default: false)
/// \tparam ExecutionSpace Kokkos execution space type
/// \tparam InViewType The input view type
/// \tparam OutViewType The output view type
/// \tparam IndexType The index type used for the view
/// \tparam ScaleType The real type of the coefficient, float or double, which
/// may differ from the precision of the Views (default: the base floating
/// point type of OutViewType)
///
/// \param[in] exec_space execution space instance
/// \param[in] in The input view
/// \param[out] out The output view
/// \param[in] map The axis map for transpose
/// \param[in] coef The coefficient multiplied to the transposed values if
/// \p ToScale is true, ignored otherwise (default: 1)
template <
    bool BoundsCheck = false, bool ToScale = false, typename ExecutionSpace,
    typename InViewType, typename OutViewType, typename IndexType,
    typename ScaleType =
        base_floating_point_type<typename OutViewType::non_const_value_type>>
void transpose(const ExecutionSpace& exec_space, const InViewType& in,
               const OutViewType& out,
               std::array<IndexType, InViewType::rank()> map,
               const ScaleType coef = ScaleType(1)) {
  static_assert(is_real_v<ScaleType>,
                "transpose: ScaleType must be float or double.");

  static_assert(
      is_operatable_view_v<ExecutionSpace, InViewType>,
      "transpose: In View value type must be float, double, "
      "Kokkos::Complex<float>, or Kokkos::Complex<double>. "
      "Layout must be either LayoutLeft or LayoutRight. "
      "The data in InViewType must be accessible from ExecutionSpace.");

  static_assert(
      is_operatable_view_v<ExecutionSpace, OutViewType>,
      "transpose: Out View value type must be float, double, "
      "Kokkos::Complex<float>, or Kokkos::Complex<double>. "
      "Layout must be either LayoutLeft or LayoutRight. "
      "The data in OutViewType must be accessible from ExecutionSpace.");

  static_assert(have_same_rank_v<InViewType, OutViewType>,
                "transpose: In and Out View must have the same rank.");

  static_assert(
      have_same_base_floating_point_type_v<InViewType, OutViewType>,
      "transpose: In and Out View must have the same base floating point "
      "type.");

  // Reading in and writing out in one parallel_for races if they overlap.
  // Checked before the deep_copy shortcut below, which has the same problem.
  KOKKOSFFT_THROW_IF(are_overlapping(in, out),
                     "transpose: the input and output Views must not overlap");

  if (!is_transpose_needed(map)) {
    // Just perform deep_copy (Layout may change)
    KokkosFFT::Impl::crop_or_pad_impl<ToScale>(
        exec_space, in, out, std::make_index_sequence<InViewType::rank()>{},
        coef);
    return;
  }

  Kokkos::Array<IndexType, InViewType::rank()> map_array = to_array(map);
  if ((in.span() >= std::size_t(std::numeric_limits<int>::max())) ||
      (out.span() >= std::size_t(std::numeric_limits<int>::max()))) {
    Transpose<int64_t, BoundsCheck, ToScale>(in, out, map_array, coef,
                                             exec_space);
  } else {
    Transpose<int, BoundsCheck, ToScale>(in, out, map_array, coef, exec_space);
  }
}

/// \brief Transpose combined with crop or pad: out(j...) = in(i...) with
/// j[k] = i[map[k]] (the same correspondence as transpose), for every element
/// of out. Where the source index is out of the bounds of in, the element of
/// out is set to zero. Along each axis, in is thus cropped where it is
/// larger than the transposed out, and padded with zeros where it is smaller,
/// in any combination of axes. Every element of out is written, in a single
/// pass over out.
///
/// E.g. with in (4, 6), map {1, 0} and out (7, 3): out(j0, j1) = in(j1, j0)
/// for j0 < 6 and out(6, j1) = 0 (the second axis of in is padded from 6 to
/// 7), while in(3, :) is not read (the first axis is cropped from 4 to 3).
///
/// \tparam ExecutionSpace Kokkos execution space type
/// \tparam InViewType The input view type
/// \tparam OutViewType The output view type
/// \tparam IndexType The index type used for the map
///
/// \param[in] exec_space execution space instance
/// \param[in] in The input view
/// \param[out] out The output view
/// \param[in] map The axis map for transpose
template <typename ExecutionSpace, typename InViewType, typename OutViewType,
          typename IndexType>
void transpose_crop_or_pad(const ExecutionSpace& exec_space,
                           const InViewType& in, const OutViewType& out,
                           std::array<IndexType, InViewType::rank()> map) {
  static_assert(
      is_operatable_view_v<ExecutionSpace, InViewType>,
      "transpose_crop_or_pad: In View value type must be float, double, "
      "Kokkos::Complex<float>, or Kokkos::Complex<double>. "
      "Layout must be either LayoutLeft or LayoutRight. "
      "The data in InViewType must be accessible from ExecutionSpace.");

  static_assert(
      is_operatable_view_v<ExecutionSpace, OutViewType>,
      "transpose_crop_or_pad: Out View value type must be float, double, "
      "Kokkos::Complex<float>, or Kokkos::Complex<double>. "
      "Layout must be either LayoutLeft or LayoutRight. "
      "The data in OutViewType must be accessible from ExecutionSpace.");

  static_assert(
      have_same_rank_v<InViewType, OutViewType>,
      "transpose_crop_or_pad: In and Out View must have the same rank.");

  static_assert(
      have_same_base_floating_point_type_v<InViewType, OutViewType>,
      "transpose_crop_or_pad: In and Out View must have the same base "
      "floating point type.");

  static_assert(std::is_integral_v<IndexType>,
                "transpose_crop_or_pad: IndexType must be an integral type.");

  // Reading in and writing out in one parallel_for races if they overlap
  KOKKOSFFT_THROW_IF(
      are_overlapping(in, out),
      "transpose_crop_or_pad: the input and output Views must not overlap");

  constexpr std::size_t rank = InViewType::rank();
  Kokkos::Array<IndexType, rank> map_inv{};
  for (std::size_t k = 0; k < rank; ++k) {
    map_inv[static_cast<std::size_t>(map[k])] = static_cast<IndexType>(k);
  }

  if ((in.span() >= std::size_t(std::numeric_limits<int>::max())) ||
      (out.span() >= std::size_t(std::numeric_limits<int>::max()))) {
    TransposeCropOrPad<int64_t>(in, out, map_inv, exec_space);
  } else {
    TransposeCropOrPad<int>(in, out, map_inv, exec_space);
  }
}

}  // namespace Impl
}  // namespace KokkosFFT

#endif
