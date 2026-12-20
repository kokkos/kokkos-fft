// SPDX-FileCopyrightText: (C) The Kokkos-FFT development team, see COPYRIGHT.md file
//
// SPDX-License-Identifier: MIT OR Apache-2.0 WITH LLVM-exception

#include <gtest/gtest.h>
#include <gtest/gtest-spi.h>
#include <gmock/gmock.h>
#include <string>
#include <type_traits>
#include <Kokkos_Core.hpp>
#include "KokkosFFT_Testing_Allclose.hpp"
#include "KokkosFFT_Testing_PrintView.hpp"

namespace {
using execution_space = Kokkos::DefaultExecutionSpace;
using value_types     = ::testing::Types<float, double, Kokkos::complex<float>,
                                     Kokkos::complex<double>>;

template <typename T>
struct TestPrintView : public ::testing::Test {
  using value_type = T;
};

// A value type without a fixed name in type_name
struct CustomValue {
  double m_x;
};

// The names expected for the value types of the tests
template <typename T>
std::string expected_value_name() {
  if constexpr (std::is_same_v<T, float>) {
    return "float";
  } else if constexpr (std::is_same_v<T, double>) {
    return "double";
  } else if constexpr (std::is_same_v<T, Kokkos::complex<float>>) {
    return "Kokkos::complex<float>";
  } else {
    return "Kokkos::complex<double>";
  }
}

// The name of the memory space of a View, which depends on the build
template <typename ViewType>
std::string space_name() {
  return ViewType::memory_space::name();
}

// A View as Google Test prints it, through the ViewRef wrapper
template <typename ViewType>
std::string print(const ViewType& view) {
  return ::testing::PrintToString(KokkosFFT::Testing::view_ref(view));
}

// The message of the one failure reported by f
template <typename F>
std::string failure_message(F&& f) {
  // Capture the failure instead of reporting it, to check its message
  ::testing::TestPartResultArray results;
  {
    ::testing::ScopedFakeTestPartResultReporter reporter(
        ::testing::ScopedFakeTestPartResultReporter::
            INTERCEPT_ONLY_CURRENT_THREAD,
        &results);
    f();
  }
  EXPECT_EQ(results.size(), 1);
  return results.size() == 1 ? results.GetTestPartResult(0).message() : "";
}

template <typename T>
void test_print_view_value_types() {
  using View1DType = Kokkos::View<T*, Kokkos::LayoutRight, execution_space>;
  using View3DType = Kokkos::View<T***, Kokkos::LayoutLeft, execution_space>;
  const std::string value_name = expected_value_name<T>();

  View1DType x("x", 5);
  EXPECT_EQ(print(x), "Kokkos::View<" + value_name +
                          "*> \"x\" (5) LayoutRight " +
                          space_name<View1DType>());

  View3DType y("y", 2, 3, 4);
  EXPECT_EQ(print(y), "Kokkos::View<" + value_name +
                          "***> \"y\" (2, 3, 4) LayoutLeft " +
                          space_name<View3DType>());
}
}  // namespace

TYPED_TEST_SUITE(TestPrintView, value_types);

TYPED_TEST(TestPrintView, ValueTypes) {
  using value_type = typename TestFixture::value_type;
  test_print_view_value_types<value_type>();
}

TEST(PrintView, ConstValues) {
  using ViewType = Kokkos::View<double**, Kokkos::LayoutRight, execution_space>;
  using ConstViewType =
      Kokkos::View<const double**, Kokkos::LayoutRight, execution_space>;
  ViewType x("x", 4, 8);
  ConstViewType x_const = x;
  EXPECT_EQ(print(x_const),
            "Kokkos::View<const double**> \"x\" (4, 8) LayoutRight " +
                space_name<ConstViewType>());
}

TEST(PrintView, CompileTimeExtents) {
  using ViewType =
      Kokkos::View<double* [3], Kokkos::LayoutRight, execution_space>;
  ViewType x("x", 5);
  EXPECT_EQ(print(x), "Kokkos::View<double*[3]> \"x\" (5, 3) LayoutRight " +
                          space_name<ViewType>());
}

TEST(PrintView, CustomValueType) {
  // The spelling of the fallback name depends on the compiler: only check
  // that it is there
  using ViewType = Kokkos::View<CustomValue*, execution_space>;
  ViewType x("x", 2);
  const std::string str = print(x);
  EXPECT_THAT(str, ::testing::StartsWith("Kokkos::View<"));
  EXPECT_THAT(str, ::testing::HasSubstr("CustomValue"));
  EXPECT_THAT(str, ::testing::HasSubstr("*> \"x\" (2)"));
}

TEST(PrintView, Subview) {
  using ViewType =
      Kokkos::View<double***, Kokkos::LayoutRight, execution_space>;
  ViewType x("x", 2, 3, 4);
  // The innermost stride is 4: only LayoutStride can describe it
  auto sub_x        = Kokkos::subview(x, Kokkos::ALL, Kokkos::ALL, 1);
  using SubViewType = decltype(sub_x);
  ::testing::StaticAssertTypeEq<Kokkos::LayoutStride,
                                typename SubViewType::array_layout>();
  EXPECT_EQ(print(sub_x),
            "Kokkos::View<double**> \"x\" (2, 3) LayoutStride [12, 4] " +
                space_name<SubViewType>());
}

TEST(PrintView, Unmanaged) {
  using ViewType = Kokkos::View<double*, Kokkos::LayoutRight, execution_space>;
  using UnmanagedViewType =
      Kokkos::View<double*, Kokkos::LayoutRight, execution_space,
                   Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
  ViewType x("x", 6);
  UnmanagedViewType x_unmanaged(x.data(), 3);
  EXPECT_EQ(print(x_unmanaged), "Kokkos::View<double*> \"\" (3) LayoutRight " +
                                    space_name<UnmanagedViewType>());
}

TEST(PrintView, Rank0) {
  using ViewType = Kokkos::View<double, Kokkos::LayoutRight, execution_space>;
  ViewType x("x");
  EXPECT_EQ(print(x), "Kokkos::View<double> \"x\" () LayoutRight " +
                          space_name<ViewType>());
}

TEST(PrintView, Rank8) {
  using ViewType =
      Kokkos::View<int********, Kokkos::LayoutLeft, execution_space>;
  ViewType x("x", 1, 2, 3, 4, 5, 6, 7, 8);
  EXPECT_EQ(print(x),
            "Kokkos::View<int********> \"x\" (1, 2, 3, 4, 5, 6, 7, 8) "
            "LayoutLeft " +
                space_name<ViewType>());
}

TEST(PrintView, AllcloseFailureMessage) {
  using ViewType = Kokkos::View<double*, Kokkos::LayoutRight, execution_space>;
  ViewType a("a", 3), b("b", 3);
  Kokkos::deep_copy(a, 3.0);
  Kokkos::deep_copy(b, 4.0);

  const std::string message = failure_message(
      [&]() { KOKKOSFFT_EXPECT_ALLCLOSE(b, a, 1.0e-5, 1.0e-8); });
  const std::string space = space_name<ViewType>();

  // Both the actual View (wrapped by the macro) and the expected one (in the
  // description of the matcher) are described, not printed as bytes
  EXPECT_THAT(message,
              ::testing::HasSubstr("Actual: Kokkos::View<double*> \"b\" (3) "
                                   "LayoutRight " +
                                   space));
  EXPECT_THAT(message,
              ::testing::HasSubstr("expected: Kokkos::View<double*> \"a\" (3) "
                                   "LayoutRight " +
                                   space));
  EXPECT_THAT(message, ::testing::Not(::testing::HasSubstr("byte object")));
}

TEST(PrintView, AllcloseMatcherExpected) {
  using ViewType = Kokkos::View<double*, Kokkos::LayoutRight, execution_space>;
  ViewType a("a", 3), b("b", 3);
  Kokkos::deep_copy(a, 3.0);
  Kokkos::deep_copy(b, 4.0);

  // The matcher accepts a View or a ViewRef as the actual value
  EXPECT_THAT(a, KokkosFFT::Testing::allclose(a));
  EXPECT_THAT(KokkosFFT::Testing::view_ref(a), KokkosFFT::Testing::allclose(a));

  // Without the macro, the expected View is still described
  const std::string message = failure_message(
      [&]() { EXPECT_THAT(b, KokkosFFT::Testing::allclose(a)); });
  EXPECT_THAT(message,
              ::testing::HasSubstr("expected: Kokkos::View<double*> \"a\" (3) "
                                   "LayoutRight " +
                                   space_name<ViewType>()));
}
