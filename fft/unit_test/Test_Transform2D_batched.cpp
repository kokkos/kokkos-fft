// SPDX-FileCopyrightText: (C) The Kokkos-FFT development team, see COPYRIGHT.md file
//
// SPDX-License-Identifier: MIT OR Apache-2.0 WITH LLVM-exception

#include "Test_Transform.hpp"

TYPED_TEST_SUITE(FFT2D, test_types);

// Batched transforms on Views of rank 4 to 8 (non-const input only, see
// max_const_input_rank)
TYPED_TEST(FFT2D, FFT_batched_4DView) {
  using float_type        = typename TestFixture::float_type;
  using layout_type       = typename TestFixture::layout_type;
  constexpr bool is_const = TestFixture::is_const_input;

  float_type atol = std::same_as<float_type, float> ? 1.0e-6 : 1.0e-12;
  test_round_trip<is_const, FFT2Api, float_type, layout_type, 4>({10, 6, 8, 5},
                                                                 atol);
}

TYPED_TEST(FFT2D, FFT_batched_5DView) {
  using float_type        = typename TestFixture::float_type;
  using layout_type       = typename TestFixture::layout_type;
  constexpr bool is_const = TestFixture::is_const_input;

  float_type atol = std::same_as<float_type, float> ? 1.0e-6 : 1.0e-12;
  test_round_trip<is_const, FFT2Api, float_type, layout_type, 5>(
      {10, 6, 8, 5, 4}, atol);
}

TYPED_TEST(FFT2D, FFT_batched_6DView) {
  using float_type        = typename TestFixture::float_type;
  using layout_type       = typename TestFixture::layout_type;
  constexpr bool is_const = TestFixture::is_const_input;

  float_type atol = std::same_as<float_type, float> ? 1.0e-6 : 1.0e-12;
  test_round_trip<is_const, FFT2Api, float_type, layout_type, 6>(
      {10, 6, 8, 5, 4, 3}, atol);
}

TYPED_TEST(FFT2D, FFT_batched_7DView) {
  using float_type        = typename TestFixture::float_type;
  using layout_type       = typename TestFixture::layout_type;
  constexpr bool is_const = TestFixture::is_const_input;

  float_type atol = std::same_as<float_type, float> ? 1.0e-6 : 1.0e-12;
  test_round_trip<is_const, FFT2Api, float_type, layout_type, 7>(
      {2, 6, 8, 5, 4, 3, 4}, atol);
}

TYPED_TEST(FFT2D, FFT_batched_8DView) {
  using float_type        = typename TestFixture::float_type;
  using layout_type       = typename TestFixture::layout_type;
  constexpr bool is_const = TestFixture::is_const_input;

  float_type atol = std::same_as<float_type, float> ? 1.0e-6 : 1.0e-12;
  test_round_trip<is_const, FFT2Api, float_type, layout_type, 8>(
      {2, 6, 8, 5, 4, 3, 4, 3}, atol);
}
