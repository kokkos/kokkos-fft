// SPDX-FileCopyrightText: (C) The Kokkos-FFT development team, see COPYRIGHT.md file
//
// SPDX-License-Identifier: MIT OR Apache-2.0 WITH LLVM-exception

#include "Test_Transform.hpp"

TYPED_TEST_SUITE(FFT1D, test_types);

// Tests for 1D FFT
TYPED_TEST(FFT1D, Identity_1DView) {
  using float_type  = typename TestFixture::float_type;
  using layout_type = typename TestFixture::layout_type;

  float_type atol = std::same_as<float_type, float> ? 1.0e-6 : 1.0e-12;
  test_fft1_identity<float_type, layout_type>(atol);
}

TYPED_TEST(FFT1D, Identity_1DView_inplace) {
  using float_type  = typename TestFixture::float_type;
  using layout_type = typename TestFixture::layout_type;

  float_type atol = std::same_as<float_type, float> ? 1.0e-6 : 1.0e-12;
  test_fft1_identity_inplace<float_type, layout_type>(atol);
}

TYPED_TEST(FFT1D, Identity_1DView_reuse_plans) {
  using float_type  = typename TestFixture::float_type;
  using layout_type = typename TestFixture::layout_type;

  float_type atol = std::same_as<float_type, float> ? 1.0e-6 : 1.0e-12;
  test_fft1_identity_reuse_plan<float_type, layout_type>(atol);
}

TYPED_TEST(FFT1D, FFT_1DView) {
  using float_type        = typename TestFixture::float_type;
  using layout_type       = typename TestFixture::layout_type;
  constexpr bool is_const = TestFixture::is_const_input;

  test_fft1_1dfft_1dview<is_const, float_type, layout_type>();
}

TYPED_TEST(FFT1D, IFFT_1DView) {
  using float_type        = typename TestFixture::float_type;
  using layout_type       = typename TestFixture::layout_type;
  constexpr bool is_const = TestFixture::is_const_input;

  test_fft1_1difft_1dview<is_const, float_type, layout_type>();
}

TYPED_TEST(FFT1D, HFFT_1DView) {
  using float_type  = typename TestFixture::float_type;
  using layout_type = typename TestFixture::layout_type;

  test_fft1_1dhfft_1dview<float_type, layout_type>();
}

TYPED_TEST(FFT1D, IHFFT_1DView) {
  using float_type  = typename TestFixture::float_type;
  using layout_type = typename TestFixture::layout_type;

  test_fft1_1dihfft_1dview<float_type, layout_type>();
}

TYPED_TEST(FFT1D, FFT_1DView_shape) {
  using float_type        = typename TestFixture::float_type;
  using layout_type       = typename TestFixture::layout_type;
  constexpr bool is_const = TestFixture::is_const_input;

  float_type atol = std::same_as<float_type, float> ? 1.0e-6 : 1.0e-12;
  check_shapes<is_const, FFT1Api, float_type, layout_type, 1>({32}, {-1}, atol);
}

TYPED_TEST(FFT1D, FFT_batched_2DView) {
  using float_type        = typename TestFixture::float_type;
  using layout_type       = typename TestFixture::layout_type;
  constexpr bool is_const = TestFixture::is_const_input;

  float_type atol = std::same_as<float_type, float> ? 1.0e-6 : 1.0e-12;
  test_fft1_reference<is_const, float_type, layout_type, 2>({10, 12}, atol);
}

TYPED_TEST(FFT1D, FFT_batched_3DView) {
  using float_type        = typename TestFixture::float_type;
  using layout_type       = typename TestFixture::layout_type;
  constexpr bool is_const = TestFixture::is_const_input;

  float_type atol = std::same_as<float_type, float> ? 1.0e-6 : 1.0e-12;
  test_fft1_reference<is_const, float_type, layout_type, 3>({10, 12, 8}, atol);
}

TYPED_TEST(FFT1D, 1DFFT_1DView_hfft_overlap) {
  using float_type  = typename TestFixture::float_type;
  using layout_type = typename TestFixture::layout_type;

  float_type atol = std::same_as<float_type, float> ? 1.0e-6 : 1.0e-12;
  test_fft1_hfft_overlap<float_type, layout_type>(atol);
}
