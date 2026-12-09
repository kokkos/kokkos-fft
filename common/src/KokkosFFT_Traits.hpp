// SPDX-FileCopyrightText: (C) The Kokkos-FFT development team, see COPYRIGHT.md file
//
// SPDX-License-Identifier: MIT OR Apache-2.0 WITH LLVM-exception

#ifndef KOKKOSFFT_TRAITS_HPP
#define KOKKOSFFT_TRAITS_HPP

#include <type_traits>
#include <array>
#include <vector>
#include <Kokkos_Core.hpp>
#include "KokkosFFT_Common_Types.hpp"

namespace KokkosFFT {
namespace Impl {

// Traits for unary operation

template <typename T>
struct base_floating_point {
  using value_type = T;
};

template <typename T>
struct base_floating_point<Kokkos::complex<T>> {
  using value_type = T;
};

/// \brief Helper to extract the base floating point type from a complex type
template <typename T>
using base_floating_point_type = typename base_floating_point<T>::value_type;

template <typename T, typename Enable = void>
struct is_real : std::false_type {};

template <typename T>
struct is_real<
    T, std::enable_if_t<std::is_same_v<T, float> || std::is_same_v<T, double>>>
    : std::true_type {};

/// \brief Helper to check if a type is an acceptable real type (float/double)
/// for Kokkos-FFT
template <typename T>
inline constexpr bool is_real_v = is_real<T>::value;

template <typename T, typename Enable = void>
struct is_complex : std::false_type {};

template <typename T>
struct is_complex<
    Kokkos::complex<T>,
    std::enable_if_t<std::is_same_v<T, float> || std::is_same_v<T, double>>>
    : std::true_type {};

/// \brief Helper to check if a type is an acceptable complex type
/// (Kokkos::complex<float>/Kokkos::complex<double>) for Kokkos-FFT
template <typename T>
inline constexpr bool is_complex_v = is_complex<T>::value;

// is value type admissible for KokkosFFT
template <typename T, typename Enable = void>
struct is_admissible_value_type : std::false_type {};

template <typename T>
struct is_admissible_value_type<
    T, std::enable_if_t<is_real_v<T> || is_complex_v<T>>> : std::true_type {};

template <typename T>
struct is_admissible_value_type<
    T, std::enable_if_t<Kokkos::is_view_v<T> &&
                        (is_real_v<typename T::non_const_value_type> ||
                         is_complex_v<typename T::non_const_value_type>)>>
    : std::true_type {};

/// \brief Helper to check if a type is an acceptable value type
/// (float/double/Kokkos::complex<float>/Kokkos::complex<double>) for Kokkos-FFT
/// When applied to Kokkos::View, then check if a value type is an acceptable
/// real/complex type.
template <typename T>
inline constexpr bool is_admissible_value_type_v =
    is_admissible_value_type<T>::value;

template <typename ViewType, typename Enable = void>
struct is_layout_left_or_right : std::false_type {};

template <typename ViewType>
struct is_layout_left_or_right<
    ViewType,
    std::enable_if_t<
        Kokkos::is_view_v<ViewType> &&
        (std::is_same_v<typename ViewType::array_layout, Kokkos::LayoutLeft> ||
         std::is_same_v<typename ViewType::array_layout, Kokkos::LayoutRight>)>>
    : std::true_type {};

/// \brief Helper to check if a View layout is an acceptable layout type
/// (Kokkos::LayoutLeft/Kokkos::LayoutRight) for Kokkos-FFT
template <typename ViewType>
inline constexpr bool is_layout_left_or_right_v =
    is_layout_left_or_right<ViewType>::value;

template <typename ViewType, typename Enable = void>
struct is_admissible_view : std::false_type {};

template <typename ViewType>
struct is_admissible_view<
    ViewType, std::enable_if_t<Kokkos::is_view_v<ViewType> &&
                               is_layout_left_or_right_v<ViewType> &&
                               is_admissible_value_type_v<ViewType>>>
    : std::true_type {};

/// \brief Helper to check if a View is an acceptable for Kokkos-FFT. Values and
/// layout are checked
template <typename ViewType>
inline constexpr bool is_admissible_view_v =
    is_admissible_view<ViewType>::value;

template <typename ExecutionSpace, typename ViewType, typename Enable = void>
struct is_operatable_view : std::false_type {};

template <typename ExecutionSpace, typename ViewType>
struct is_operatable_view<
    ExecutionSpace, ViewType,
    std::enable_if_t<
        Kokkos::is_execution_space_v<ExecutionSpace> &&
        is_admissible_view_v<ViewType> &&
        Kokkos::SpaceAccessibility<
            ExecutionSpace, typename ViewType::memory_space>::accessible>>
    : std::true_type {};

/// \brief Helper to check if a View is an acceptable View for Kokkos-FFT and
/// memory space is accessible from the ExecutionSpace
template <typename ExecutionSpace, typename ViewType>
inline constexpr bool is_operatable_view_v =
    is_operatable_view<ExecutionSpace, ViewType>::value;

// Traits for binary operations
template <typename T1, typename T2, typename Enable = void>
struct have_same_base_floating_point_type : std::false_type {};

template <typename T1, typename T2>
struct have_same_base_floating_point_type<
    T1, T2,
    std::enable_if_t<!Kokkos::is_view_v<T1> && !Kokkos::is_view_v<T2> &&
                     std::is_same_v<base_floating_point_type<T1>,
                                    base_floating_point_type<T2>>>>
    : std::true_type {};

template <typename InViewType, typename OutViewType>
struct have_same_base_floating_point_type<
    InViewType, OutViewType,
    std::enable_if_t<
        Kokkos::is_view_v<InViewType> && Kokkos::is_view_v<OutViewType> &&
        std::is_same_v<
            base_floating_point_type<typename InViewType::non_const_value_type>,
            base_floating_point_type<
                typename OutViewType::non_const_value_type>>>>
    : std::true_type {};

/// \brief Helper to check if two value have the same base floating point type.
/// When applied to Kokkos::View, then check if values of views have the same
/// base floating point type.
template <typename T1, typename T2>
inline constexpr bool have_same_base_floating_point_type_v =
    have_same_base_floating_point_type<T1, T2>::value;

template <typename InViewType, typename OutViewType, typename Enable = void>
struct have_same_layout : std::false_type {};

template <typename InViewType, typename OutViewType>
struct have_same_layout<
    InViewType, OutViewType,
    std::enable_if_t<Kokkos::is_view_v<InViewType> &&
                     Kokkos::is_view_v<OutViewType> &&
                     std::is_same_v<typename InViewType::array_layout,
                                    typename OutViewType::array_layout>>>
    : std::true_type {};

/// \brief Helper to check if two views have the same layout type.
template <typename InViewType, typename OutViewType>
inline constexpr bool have_same_layout_v =
    have_same_layout<InViewType, OutViewType>::value;

template <typename InViewType, typename OutViewType, typename Enable = void>
struct have_same_rank : std::false_type {};

template <typename InViewType, typename OutViewType>
struct have_same_rank<
    InViewType, OutViewType,
    std::enable_if_t<Kokkos::is_view_v<InViewType> &&
                     Kokkos::is_view_v<OutViewType> &&
                     InViewType::rank() == OutViewType::rank()>>
    : std::true_type {};

/// \brief Helper to check if two views have the same rank.
template <typename InViewType, typename OutViewType>
inline constexpr bool have_same_rank_v =
    have_same_rank<InViewType, OutViewType>::value;

template <typename ExecutionSpace, typename InViewType, typename OutViewType,
          typename Enable = void>
struct are_operatable_views : std::false_type {};

template <typename ExecutionSpace, typename InViewType, typename OutViewType>
struct are_operatable_views<
    ExecutionSpace, InViewType, OutViewType,
    std::enable_if_t<
        is_operatable_view_v<ExecutionSpace, InViewType> &&
        is_operatable_view_v<ExecutionSpace, OutViewType> &&
        have_same_base_floating_point_type_v<InViewType, OutViewType> &&
        have_same_layout_v<InViewType, OutViewType> &&
        have_same_rank_v<InViewType, OutViewType>>> : std::true_type {};

/// \brief Helper to check if Views are acceptable View for Kokkos-FFT and
/// memory space are accessible from the ExecutionSpace.
/// In addition, precisions, layout and rank are checked to be identical.
template <typename ExecutionSpace, typename InViewType, typename OutViewType>
inline constexpr bool are_operatable_views_v =
    are_operatable_views<ExecutionSpace, InViewType, OutViewType>::value;

// Other traits

template <typename ContainerType>
struct base_container_value;

template <template <typename, typename...> class ContainerType,
          typename ValueType, typename... Args>
struct base_container_value<ContainerType<ValueType, Args...>> {
  using value_type = ValueType;
};

// Specialization for std::array
template <typename ValueType, std::size_t N>
struct base_container_value<std::array<ValueType, N>> {
  using value_type = ValueType;
};

// Specialization for Kokkos::Array
template <typename ValueType, std::size_t N>
struct base_container_value<Kokkos::Array<ValueType, N>> {
  using value_type = ValueType;
};

/// \brief Helper to extract the base value type from a container
template <typename T>
using base_container_value_type = typename base_container_value<T>::value_type;

/// \brief Helper to define a managed View type from a managed or unmanaged
/// View type. The value type is non-const, so that a View of this type can
/// be allocated and written (e.g. a buffer for a View of const values).
template <typename T>
struct manageable_view_type {
  using type = Kokkos::View<typename T::non_const_data_type,
                            typename T::array_layout, typename T::memory_space>;
};

/// \brief Primary template: recurse by adding one pointer and decreasing Rank.
template <typename T, std::size_t Rank>
struct add_pointer_n {
  using type = typename add_pointer_n<T*, Rank - 1>::type;
};

/// Base case: Rank == 0, just yield T.
template <typename T>
struct add_pointer_n<T, 0> {
  using type = T;
};

/// Convenience alias:
template <typename T, std::size_t Rank>
using add_pointer_n_t = typename add_pointer_n<T, Rank>::type;

/// \brief Helper to define a new View type with different value type
/// while keeping rank, layout and memory space
template <typename ViewType, typename T>
struct ConvertedViewType {
  using data_type = add_pointer_n_t<T, ViewType::rank()>;
  using type      = Kokkos::View<data_type, typename ViewType::array_layout,
                            typename ViewType::execution_space>;
};

/// \brief Helper to define a complex 1D View type from a real/complex 1D View
/// type, while keeping other properties
template <typename ExecutionSpace, typename ViewType,
          std::enable_if_t<ViewType::rank() == 1, std::nullptr_t> = nullptr>
struct complex_view_type {
  using value_type   = typename ViewType::non_const_value_type;
  using float_type   = KokkosFFT::Impl::base_floating_point_type<value_type>;
  using complex_type = Kokkos::complex<float_type>;
  using array_layout_type = typename ViewType::array_layout;
  using type = Kokkos::View<complex_type*, array_layout_type, ExecutionSpace>;
};

#if defined(KOKKOS_ENABLE_SERIAL)
template <typename ExecutionSpace>
struct is_AnyHostSpace
    : std::integral_constant<
          bool, std::is_same_v<ExecutionSpace, Kokkos::Serial> ||
                    std::is_same_v<ExecutionSpace,
                                   Kokkos::DefaultHostExecutionSpace>> {};
#else
template <typename ExecutionSpace>
struct is_AnyHostSpace
    : std::integral_constant<
          bool,
          std::is_same_v<ExecutionSpace, Kokkos::DefaultHostExecutionSpace>> {};
#endif

/// \brief Helper to check if the ExecutionSpace is one of the enabled
/// HostExecutionSpaces
template <typename ExecutionSpace>
inline constexpr bool is_AnyHostSpace_v =
    is_AnyHostSpace<ExecutionSpace>::value;

template <typename T>
struct is_std_vector : std::false_type {};

template <typename T, typename Alloc>
struct is_std_vector<std::vector<T, Alloc>> : std::true_type {};

/// \brief Helper to check if a type is std::vector
template <typename T>
inline constexpr bool is_std_vector_v = is_std_vector<T>::value;

template <typename T>
struct is_std_array : std::false_type {};

template <typename T, std::size_t N>
struct is_std_array<std::array<T, N>> : std::true_type {};

/// \brief Helper to check if a type is std::array
template <typename T>
inline constexpr bool is_std_array_v = is_std_array<T>::value;

/// \brief Helper for a static_assert that must only fire when the enclosing
/// template is instantiated
template <typename... Ts>
inline constexpr bool always_false_v = false;

/// \brief Deduce the transform kind from the in/out value types.
/// real -> real is not a valid FFT and is rejected at compile time.
template <typename InValueType, typename OutValueType>
consteval TransformKind deduce_transform_kind() {
  if constexpr (is_complex_v<InValueType> && is_complex_v<OutValueType>) {
    return TransformKind::C2C;
  } else if constexpr (is_real_v<InValueType> && is_complex_v<OutValueType>) {
    return TransformKind::R2C;
  } else if constexpr (is_complex_v<InValueType> && is_real_v<OutValueType>) {
    return TransformKind::C2R;
  } else {
    static_assert(
        always_false_v<InValueType, OutValueType>,
        "deduce_transform_kind: in/out value types must be complex->complex "
        "(C2C), real->complex (R2C) or complex->real (C2R) of float or double");
    return TransformKind::C2C;
  }
}

/// \brief Helper to get the transform kind from the in/out value types
template <typename InValueType, typename OutValueType>
inline constexpr TransformKind transform_kind_v =
    deduce_transform_kind<InValueType, OutValueType>();

}  // namespace Impl
}  // namespace KokkosFFT

#endif
