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
 private:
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

 public:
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

}  // namespace Impl
}  // namespace KokkosFFT

#endif
