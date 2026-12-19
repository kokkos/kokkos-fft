// SPDX-FileCopyrightText: (C) The Kokkos-FFT development team, see COPYRIGHT.md file
//
// SPDX-License-Identifier: MIT OR Apache-2.0 WITH LLVM-exception

#ifndef KOKKOSFFT_TESTING_PRINTVIEW_HPP
#define KOKKOSFFT_TESTING_PRINTVIEW_HPP

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <ostream>
#include <string>
#include <type_traits>
#include <typeinfo>
#include <Kokkos_Core.hpp>
#include "KokkosFFT_Testing_Concepts.hpp"

#if __has_include(<cxxabi.h>)
#include <cxxabi.h>
#define KOKKOSFFT_TESTING_HAS_CXXABI
#endif

namespace KokkosFFT {
namespace Testing {
namespace Impl {

/// \brief The name of the type T as written in source, for the types used in
/// the tests. Other types fall back to the (demangled where possible) name
/// given by typeid, whose spelling depends on the compiler.
///
/// \tparam T The type to name, without const
template <typename T>
std::string type_name() {
  if constexpr (std::is_same_v<T, float>) {
    return "float";
  } else if constexpr (std::is_same_v<T, double>) {
    return "double";
  } else if constexpr (std::is_same_v<T, Kokkos::complex<float>>) {
    return "Kokkos::complex<float>";
  } else if constexpr (std::is_same_v<T, Kokkos::complex<double>>) {
    return "Kokkos::complex<double>";
  } else if constexpr (std::is_same_v<T, int>) {
    return "int";
  } else if constexpr (std::is_same_v<T, std::size_t>) {
    return "std::size_t";
  } else if constexpr (std::is_same_v<T, std::int64_t>) {
    return "std::int64_t";
  } else {
    const char* name = typeid(T).name();
#if defined(KOKKOSFFT_TESTING_HAS_CXXABI)
    int status = 0;
    std::unique_ptr<char, void (*)(void*)> demangled(
        abi::__cxa_demangle(name, nullptr, nullptr, &status), std::free);
    if (status == 0 && demangled) return std::string(demangled.get());
#endif
    return std::string(name);
  }
}

/// \brief The DataType template argument of a View as written in source, e.g.
/// "const double**" or "double*[3]": const if the values are const, the
/// value type, one '*' per runtime extent and "[N]" per compile-time extent.
///
/// \tparam ViewType The type of the Kokkos View
template <typename ViewType>
std::string data_type_name() {
  using value_type = typename ViewType::value_type;
  std::string name = std::is_const_v<value_type> ? "const " : "";
  name += type_name<std::remove_const_t<value_type>>();
  constexpr std::size_t rank         = ViewType::rank();
  constexpr std::size_t rank_dynamic = ViewType::rank_dynamic();
  // if constexpr: nvcc warns on i < 0 for a bound that is 0 (#186-D)
  if constexpr (rank_dynamic > 0) name += std::string(rank_dynamic, '*');
  if constexpr (rank > rank_dynamic) {
    for (std::size_t i = rank_dynamic; i < rank; ++i) {
      name += "[" + std::to_string(ViewType::static_extent(i)) + "]";
    }
  }
  return name;
}

/// \brief The name of the layout of a View, with the strides for LayoutStride
///
/// \tparam ViewType The type of the Kokkos View
/// \param[in] view The Kokkos View
template <typename ViewType>
std::string layout_name(const ViewType& view) {
  using layout_type = typename ViewType::array_layout;
  if constexpr (std::is_same_v<layout_type, Kokkos::LayoutLeft>) {
    return "LayoutLeft";
  } else if constexpr (std::is_same_v<layout_type, Kokkos::LayoutRight>) {
    return "LayoutRight";
  } else if constexpr (std::is_same_v<layout_type, Kokkos::LayoutStride>) {
    std::string name = "LayoutStride [";
    for (std::size_t i = 0; i < ViewType::rank(); ++i) {
      if (i > 0) name += ", ";
      name += std::to_string(view.stride(i));
    }
    return name + "]";
  } else {
    return "unknown layout";
  }
}

/// \brief A description of a View: data type, label, extents, layout and
/// memory space, e.g.
/// Kokkos::View<const double**> "x" (4, 8) LayoutRight HostSpace
///
/// The data are not printed: they may be on device and large, and the
/// allclose matcher lists the mismatching elements.
///
/// \tparam ViewType The type of the Kokkos View
/// \param[in] view The Kokkos View
template <KokkosView ViewType>
std::string describe_view(const ViewType& view) {
  using memory_space = typename ViewType::memory_space;
  std::string str    = "Kokkos::View<" + data_type_name<ViewType>() + "> \"" +
                    view.label() + "\" (";
  if constexpr (ViewType::rank() > 0) {
    for (std::size_t i = 0; i < ViewType::rank(); ++i) {
      if (i > 0) str += ", ";
      str += std::to_string(view.extent(i));
    }
  }
  return str + ") " + layout_name(view) + " " + memory_space::name();
}

}  // namespace Impl

/// \brief A View as Google Test prints it: a wrapper with an operator<<
/// that writes the description of Impl::describe_view instead of the bytes
/// of the View object.
///
/// Google Test prints a type without a printer as its bytes. The wrapper
/// gives the View a printer in this namespace, so nothing is added to the
/// namespace Kokkos. The allclose matcher wraps its expected View, and
/// KOKKOSFFT_EXPECT_ALLCLOSE / KOKKOSFFT_ASSERT_ALLCLOSE wrap the actual one.
///
/// \tparam ViewType The type of the Kokkos View
template <KokkosView ViewType>
struct ViewRef {
  ViewType view;
};

/// \brief Wraps view in a ViewRef
///
/// \tparam ViewType The type of the Kokkos View
/// \param[in] view The Kokkos View
template <KokkosView ViewType>
ViewRef<ViewType> view_ref(const ViewType& view) {
  return ViewRef<ViewType>{view};
}

/// \brief Writes the description of the wrapped View, found by Google Test
/// through argument-dependent lookup
///
/// \tparam ViewType The type of the Kokkos View
/// \param[out] os The output stream
/// \param[in] ref The wrapped Kokkos View
template <KokkosView ViewType>
std::ostream& operator<<(std::ostream& os, const ViewRef<ViewType>& ref) {
  return os << Impl::describe_view(ref.view);
}

}  // namespace Testing
}  // namespace KokkosFFT

#undef KOKKOSFFT_TESTING_HAS_CXXABI

#endif
