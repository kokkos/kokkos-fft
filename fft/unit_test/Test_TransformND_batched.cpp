// SPDX-FileCopyrightText: (C) The Kokkos-FFT development team, see COPYRIGHT.md file
//
// SPDX-License-Identifier: MIT OR Apache-2.0 WITH LLVM-exception

#include "Test_Transform.hpp"

TYPED_TEST_SUITE(FFTND, test_types);

// Batched transforms on Views of rank 4 to 8 (non-const input only, see
// max_const_input_rank)
TYPED_TEST(FFTND, 3DFFT_batched_4DView) {
  using float_type        = typename TestFixture::float_type;
  using layout_type       = typename TestFixture::layout_type;
  constexpr bool is_const = TestFixture::is_const_input;

  float_type atol = std::same_as<float_type, float> ? 1.0e-5 : 1.0e-10;
  test_fftn_round_trip<is_const, float_type, layout_type, 4>(
      {10, 6, 8, 5}, ordered_axes<3, 4>(), atol);
}

TYPED_TEST(FFTND, 3DFFT_batched_5DView) {
  using float_type        = typename TestFixture::float_type;
  using layout_type       = typename TestFixture::layout_type;
  constexpr bool is_const = TestFixture::is_const_input;

  // Too many combinations, choose axes randomly
  float_type atol = std::same_as<float_type, float> ? 1.0e-5 : 1.0e-10;
  test_fftn_round_trip<is_const, float_type, layout_type, 5>(
      {10, 6, 8, 5, 4}, random_axes<3, 5>(), atol);
}

TYPED_TEST(FFTND, 3DFFT_batched_6DView) {
  using float_type        = typename TestFixture::float_type;
  using layout_type       = typename TestFixture::layout_type;
  constexpr bool is_const = TestFixture::is_const_input;

  float_type atol = std::same_as<float_type, float> ? 1.0e-5 : 1.0e-10;
  test_fftn_round_trip<is_const, float_type, layout_type, 6>(
      {2, 3, 4, 5, 6, 7}, random_axes<3, 6>(), atol);
}

TYPED_TEST(FFTND, 3DFFT_batched_7DView) {
  using float_type        = typename TestFixture::float_type;
  using layout_type       = typename TestFixture::layout_type;
  constexpr bool is_const = TestFixture::is_const_input;

  float_type atol = std::same_as<float_type, float> ? 1.0e-5 : 1.0e-10;
  test_fftn_round_trip<is_const, float_type, layout_type, 7>(
      {2, 3, 4, 5, 6, 7, 8}, random_axes<3, 7>(), atol);
}

TYPED_TEST(FFTND, 3DFFT_batched_8DView) {
  using float_type        = typename TestFixture::float_type;
  using layout_type       = typename TestFixture::layout_type;
  constexpr bool is_const = TestFixture::is_const_input;

  float_type atol = std::same_as<float_type, float> ? 1.0e-5 : 1.0e-10;
  test_fftn_round_trip<is_const, float_type, layout_type, 8>(
      {2, 3, 4, 5, 6, 7, 8, 9}, random_axes<3, 8>(), atol);
}
