// SPDX-FileCopyrightText: (C) The Kokkos-FFT development team, see COPYRIGHT.md file
//
// SPDX-License-Identifier: MIT OR Apache-2.0 WITH LLVM-exception

#ifndef TEST_UTILS_HPP
#define TEST_UTILS_HPP

#include <array>
#include <cmath>
#include <cstddef>
#include <iomanip>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>
#include <gtest/gtest.h>
#include <Kokkos_Core.hpp>
#include "KokkosFFT_Common_Types.hpp"
#include "KokkosFFT_Layout.hpp"
#include "KokkosFFT_Traits.hpp"
#include "KokkosFFT_Testing_Allclose.hpp"

// Internal linkage: nvcc keeps the host-side state of an extended
// __host__ __device__ lambda per translation unit, so these helpers must not
// be shared (COMDAT-merged) between the test sources of one executable.
namespace {

template <typename ExecutionSpace, typename ViewType, typename T>
void multiply(const ExecutionSpace& exec, ViewType& x, T a) {
  const auto n = x.size();
  auto* ptr_x  = x.data();

  Kokkos::parallel_for(
      "KokkosFFT::Test::multiply",
      Kokkos::RangePolicy<ExecutionSpace, Kokkos::IndexType<std::size_t>>(exec,
                                                                          0, n),
      KOKKOS_LAMBDA(const std::size_t& i) { ptr_x[i] = ptr_x[i] * a; });
}

template <typename ViewType>
void display(ViewType& a) {
  auto label   = a.label();
  const auto n = a.size();

  auto h_a = Kokkos::create_mirror_view(a);
  Kokkos::deep_copy(h_a, a);
  auto* data = h_a.data();

  std::cout << std::scientific << std::setprecision(16) << std::flush;
  for (std::size_t i = 0; i < n; i++) {
    std::cout << label + "[" << i << "]: " << i << ", " << data[i] << std::endl;
  }
  std::cout << std::resetiosflags(std::ios_base::floatfield);
}

/// \brief A View of any rank from its extents
///
/// \tparam ValueType: The value type of the View (e.g. double)
/// \tparam LayoutType: Kokkos::LayoutLeft or Kokkos::LayoutRight
/// \tparam ExecutionSpace: The execution space of the View
///
/// \param label [in]: Label of the View
/// \param extents [in]: Extents of the View; its size is the rank
template <typename ValueType, typename LayoutType, typename ExecutionSpace,
          std::size_t Rank>
auto make_view(const std::string& label,
               const std::array<std::size_t, Rank>& extents) {
  using data_type = KokkosFFT::Impl::add_pointer_n_t<ValueType, Rank>;
  using view_type = Kokkos::View<data_type, LayoutType, ExecutionSpace>;
  return view_type(label, KokkosFFT::Impl::create_layout<LayoutType>(extents));
}

/// \brief All the axes of a DIM-dimensional FFT on a View of rank Rank
///
/// Each element has DIM distinct axes in [0, Rank). The elements are in
/// lexicographic order, which is the order of nested loops over the axes
/// that skip repeated axes. There are Rank! / (Rank - DIM)! elements.
template <std::size_t DIM, std::size_t Rank>
std::vector<KokkosFFT::axis_type<DIM>> ordered_axes() {
  static_assert(DIM >= 1 && DIM <= Rank,
                "ordered_axes: DIM must be in [1, Rank]");
  std::vector<KokkosFFT::axis_type<DIM>> all_axes;
  KokkosFFT::axis_type<DIM> axes = {};
  // Odometer over [0, Rank)^DIM, the last axis running fastest
  while (true) {
    bool distinct = true;
    for (std::size_t i = 0; i < DIM; i++) {
      for (std::size_t j = 0; j < i; j++) {
        if (axes.at(i) == axes.at(j)) distinct = false;
      }
    }
    if (distinct) all_axes.push_back(axes);

    std::size_t pos = DIM;
    while (pos > 0) {
      --pos;
      if (++axes.at(pos) < static_cast<int>(Rank)) break;
      axes.at(pos) = 0;
      if (pos == 0) return all_axes;
    }
  }
}

/// \brief The same axes counted from the end, e.g. {0, 2} -> {-3, -1} for
/// a View of rank 3
///
/// \param axes [in]: Axes in [0, rank)
/// \param rank [in]: Rank of the View
template <std::size_t DIM>
KokkosFFT::axis_type<DIM> negative(const KokkosFFT::axis_type<DIM>& axes,
                                   std::size_t rank) {
  KokkosFFT::axis_type<DIM> negative_axes = {};
  for (std::size_t i = 0; i < DIM; i++) {
    negative_axes.at(i) = axes.at(i) - static_cast<int>(rank);
  }
  return negative_axes;
}

/// \brief An axis in [-rank, rank) as an index in [0, rank)
inline std::size_t non_negative_axis(int axis, std::size_t rank) {
  const int irank = static_cast<int>(rank);
  if (axis < -irank || axis >= irank) {
    throw std::invalid_argument("non_negative_axis: axis out of range");
  }
  return static_cast<std::size_t>(axis < 0 ? axis + irank : axis);
}

/// \brief All the crop/pad offsets in {-1, 0, 1}^DIM, the last one running
/// fastest (the order of the nested loops over i0, i1, ...)
template <std::size_t DIM>
std::vector<std::array<int, DIM>> crop_pad_offsets() {
  std::vector<std::array<int, DIM>> all_offsets;
  std::array<int, DIM> offsets;
  offsets.fill(-1);
  while (true) {
    all_offsets.push_back(offsets);
    std::size_t pos = DIM;
    while (pos > 0) {
      --pos;
      if (++offsets.at(pos) <= 1) break;
      offsets.at(pos) = -1;
      if (pos == 0) return all_offsets;
    }
  }
}

/// \brief Extents after crop (offset < 0) or pad (offset > 0) along axes
///
/// \param extents [in]: Extents of the View
/// \param axes [in]: Axes in [-Rank, Rank)
/// \param offsets [in]: Change of the extent along each axis
template <std::size_t Rank, std::size_t DIM>
std::array<std::size_t, Rank> modified_extents(
    std::array<std::size_t, Rank> extents,
    const KokkosFFT::axis_type<DIM>& axes,
    const std::array<int, DIM>& offsets) {
  for (std::size_t i = 0; i < DIM; i++) {
    const auto axis = non_negative_axis(axes.at(i), Rank);
    const auto new_extent =
        static_cast<long long>(extents.at(axis)) + offsets.at(i);
    if (new_extent <= 0) {
      throw std::invalid_argument("modified_extents: extent must be positive");
    }
    extents.at(axis) = static_cast<std::size_t>(new_extent);
  }
  return extents;
}

/// \brief Extents of the complex side of an R2C/C2R transform: n / 2 + 1
/// along the last transformed axis
///
/// \param extents [in]: Extents of the real View
/// \param axes [in]: Axes in [-Rank, Rank)
template <std::size_t Rank, std::size_t DIM>
std::array<std::size_t, Rank> r2c_extents(
    std::array<std::size_t, Rank> extents,
    const KokkosFFT::axis_type<DIM>& axes) {
  const auto axis  = non_negative_axis(axes.back(), Rank);
  extents.at(axis) = extents.at(axis) / 2 + 1;
  return extents;
}

/// \brief The extents along axes, i.e. the shape argument (s) of the
/// transforms
template <std::size_t Rank, std::size_t DIM>
KokkosFFT::shape_type<DIM> extents_along(
    const std::array<std::size_t, Rank>& extents,
    const KokkosFFT::axis_type<DIM>& axes) {
  KokkosFFT::shape_type<DIM> shape = {};
  for (std::size_t i = 0; i < DIM; i++) {
    shape.at(i) = extents.at(non_negative_axis(axes.at(i), Rank));
  }
  return shape;
}

/// \brief The View type with the same template arguments as ViewType but
/// const values (ViewType::const_type spells them differently)
template <typename ViewType>
struct with_const_values;

template <typename DataType, typename... Properties>
struct with_const_values<Kokkos::View<DataType, Properties...>> {
  using type = Kokkos::View<
      typename Kokkos::View<DataType, Properties...>::const_data_type,
      Properties...>;
};

/// \brief The View itself, or the same View with const values
///
/// This is the only place where the constness of the input of a test is
/// decided.
template <bool IsConst, typename ViewType>
auto as_input(const ViewType& view) {
  if constexpr (IsConst) {
    return typename with_const_values<ViewType>::type(view);
  } else {
    return view;
  }
}

/// \brief Keeps a copy of an input View to check that a transform with const
/// input does not change it
///
/// For non-const input, the transform may overwrite the input, so
/// check_unchanged does nothing; restore copies the original values back.
template <typename ViewType>
class InputGuard {
  using copy_type = typename ViewType::non_const_type;
  static constexpr bool is_const_input =
      std::is_const_v<typename ViewType::value_type>;

  ViewType m_in;
  copy_type m_copy;

 public:
  explicit InputGuard(const ViewType& in)
      : m_in(in),
        m_copy(Kokkos::view_alloc(std::string(in.label()) + "_copy",
                                  Kokkos::WithoutInitializing),
               in.layout()) {
    Kokkos::deep_copy(m_copy, m_in);
  }

  /// \brief For const input, expect the input to be unchanged
  void check_unchanged() const {
    if constexpr (is_const_input) {
      KOKKOSFFT_EXPECT_ALLCLOSE(m_in, m_copy, 0.0, 0.0);
    }
  }

  /// \brief For non-const input, copy the original values back
  void restore() const {
    if constexpr (!is_const_input) {
      Kokkos::deep_copy(m_in, m_copy);
    }
  }

  /// \brief The original values of the input
  const copy_type& original() const { return m_copy; }
};

/// \brief The factor that turns the result of a transform with
/// normalization norm into the unnormalized result
///
/// \param norm [in]: Normalization given to the transform
/// \param n [in]: Number of points of the transform (the product of the
/// logical extents along the transformed axes)
/// \param direction [in]: Direction of the transform
template <typename T>
T scale_for(KokkosFFT::Normalization norm, std::size_t n,
            KokkosFFT::Direction direction) {
  const T tn = static_cast<T>(n);
  switch (norm) {
    case KokkosFFT::Normalization::forward:
      return direction == KokkosFFT::Direction::forward ? tn : T(1);
    case KokkosFFT::Normalization::backward:
      return direction == KokkosFFT::Direction::backward ? tn : T(1);
    case KokkosFFT::Normalization::ortho: return Kokkos::sqrt(tn);
    case KokkosFFT::Normalization::none: return T(1);
  }
  throw std::invalid_argument("scale_for: unknown normalization");
}

/// \brief Kokkos equivalent of fft1 with numpy
/// def fft1(x):
///    L = len(x)
///    phase = -2j * np.pi * (np.arange(L) / L)
///    phase = np.arange(L).reshape(-1, 1) * phase
///    return np.sum(x*np.exp(phase), axis=1)
///
/// \tparam ViewType: Input and output view type
///
/// \param in [in]: Input rank 1 view
/// \param out [out]: Output rank 1 view
template <typename ExecutionSpace, typename ViewType>
void fft1(const ExecutionSpace& exec, const ViewType& in, const ViewType& out) {
  using value_type      = typename ViewType::non_const_value_type;
  using real_value_type = KokkosFFT::Impl::base_floating_point_type<value_type>;

  static_assert(KokkosFFT::Impl::is_complex_v<value_type>,
                "fft1: ViewType must be complex");

  constexpr auto pi = Kokkos::numbers::pi_v<double>;
  const value_type I(0.0, 1.0);
  std::size_t L = in.size();

  Kokkos::parallel_for(
      "KokkosFFT::Test::fft1",
      Kokkos::TeamPolicy<ExecutionSpace>(exec, L, Kokkos::AUTO),
      KOKKOS_LAMBDA(
          const typename Kokkos::TeamPolicy<ExecutionSpace>::member_type&
              team_member) {
        const int j = team_member.league_rank();

        value_type sum = 0;
        Kokkos::parallel_reduce(
            Kokkos::TeamThreadRange(team_member, L),
            [&](const int i, value_type& lsum) {
              auto phase = -2 * I * pi * static_cast<real_value_type>(i) /
                           static_cast<real_value_type>(L);

              auto tmp_in = in(i);
              lsum +=
                  tmp_in * Kokkos::exp(static_cast<real_value_type>(j) * phase);
            },
            sum);

        out(j) = sum;
      });
}

/// \brief Kokkos equivalent of ifft1 with numpy
/// def ifft1(x):
///    L = len(x)
///    phase = 2j * np.pi * (np.arange(L) / L)
///    phase = np.arange(L).reshape(-1, 1) * phase
///    return np.sum(x*np.exp(phase), axis=1)
///
/// \tparam ViewType: Input and output view type
///
/// \param in [in]: Input rank 1 view
/// \param out [out]: Output rank 1 view
template <typename ExecutionSpace, typename ViewType>
void ifft1(const ExecutionSpace& exec, const ViewType& in,
           const ViewType& out) {
  using value_type      = typename ViewType::non_const_value_type;
  using real_value_type = KokkosFFT::Impl::base_floating_point_type<value_type>;

  static_assert(KokkosFFT::Impl::is_complex_v<value_type>,
                "ifft1: ViewType must be complex");

  constexpr auto pi = Kokkos::numbers::pi_v<double>;
  const value_type I(0.0, 1.0);
  std::size_t L = in.size();

  Kokkos::parallel_for(
      "KokkosFFT::Test::ifft1",
      Kokkos::TeamPolicy<ExecutionSpace>(exec, L, Kokkos::AUTO),
      KOKKOS_LAMBDA(
          const typename Kokkos::TeamPolicy<ExecutionSpace>::member_type&
              team_member) {
        const int j = team_member.league_rank();

        value_type sum = 0;
        Kokkos::parallel_reduce(
            Kokkos::TeamThreadRange(team_member, L),
            [&](const int i, value_type& lsum) {
              auto phase = 2 * I * pi * static_cast<real_value_type>(i) /
                           static_cast<real_value_type>(L);

              auto tmp_in = in(i);
              lsum +=
                  tmp_in * Kokkos::exp(static_cast<real_value_type>(j) * phase);
            },
            sum);

        out(j) = sum;
      });
}

/// \brief Kokkos::ALL at position Axis, the index idx[I] elsewhere
template <std::size_t I, std::size_t Axis, std::size_t Rank>
auto index_or_all(const std::array<std::size_t, Rank>& idx) {
  if constexpr (I == Axis) {
    return Kokkos::ALL;
  } else {
    return idx[I];
  }
}

/// \brief The 1D subview of view along Axis through the point idx
template <std::size_t Axis, typename ViewType, std::size_t... Is>
auto line_along(const ViewType& view,
                const std::array<std::size_t, ViewType::rank()>& idx,
                std::index_sequence<Is...>) {
  return Kokkos::subview(view, index_or_all<Is, Axis>(idx)...);
}

/// \brief Calls f(std::integral_constant<std::size_t, axis>{})
template <typename F, std::size_t... Axes>
void with_static_axis(std::size_t axis, F&& f, std::index_sequence<Axes...>) {
  ((axis == Axes ? (f(std::integral_constant<std::size_t, Axes>{}), 0) : 0),
   ...);
}

/// \brief Unnormalized reference DFT of in along axis, with fft1 or ifft1 on
/// each 1D subview along axis
///
/// \tparam ViewType: Complex View of rank 1 to 8; in and out have the same
/// type and extents
///
/// \param in [in]: Input View
/// \param out [out]: Output View
/// \param axis [in]: Axis in [-rank, rank)
/// \param direction [in]: forward (fft1) or backward (ifft1)
template <typename ExecutionSpace, typename ViewType>
void reference_fft_along(const ExecutionSpace& exec, const ViewType& in,
                         const ViewType& out, int axis,
                         KokkosFFT::Direction direction) {
  constexpr std::size_t rank = ViewType::rank();
  static_assert(rank >= 1 && rank <= 8,
                "reference_fft_along: rank must be in [1, 8]");
  for (std::size_t r = 0; r < rank; r++) {
    if (in.extent(r) != out.extent(r)) {
      throw std::invalid_argument(
          "reference_fft_along: in and out must have the same extents");
    }
  }

  using indices = std::make_index_sequence<rank>;
  with_static_axis(
      non_negative_axis(axis, rank),
      [&](auto static_axis) {
        constexpr std::size_t a = decltype(static_axis)::value;
        // Odometer over the indices of the other axes; idx[a] stays 0
        std::array<std::size_t, rank> idx = {};
        for (std::size_t r = 0; r < rank; r++) {
          if (r != a && in.extent(r) == 0) return;
        }
        while (true) {
          auto sub_in  = line_along<a>(in, idx, indices{});
          auto sub_out = line_along<a>(out, idx, indices{});
          if (direction == KokkosFFT::Direction::forward) {
            fft1(exec, sub_in, sub_out);
          } else {
            ifft1(exec, sub_in, sub_out);
          }

          std::size_t pos = rank;
          bool done       = true;
          while (pos > 0) {
            --pos;
            if (pos == a) continue;
            if (++idx[pos] < in.extent(pos)) {
              done = false;
              break;
            }
            idx[pos] = 0;
          }
          if (done) return;
        }
      },
      indices{});
}

}  // namespace

#endif
