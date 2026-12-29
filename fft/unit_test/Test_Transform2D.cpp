// SPDX-FileCopyrightText: (C) The Kokkos-FFT development team, see COPYRIGHT.md file
//
// SPDX-License-Identifier: MIT OR Apache-2.0 WITH LLVM-exception

#include "Test_Transform.hpp"

TYPED_TEST_SUITE(FFT2D, test_types);

// Tests for FFT2
TYPED_TEST(FFT2D, FFT2_2DView) {
  using float_type        = typename TestFixture::float_type;
  using layout_type       = typename TestFixture::layout_type;
  constexpr bool is_const = TestFixture::is_const_input;

  for (axis_type<2> axes : {axis_type<2>{-2, -1}, axis_type<2>{-1, -2}}) {
    check_reference<is_const, FFT2Api, TransformKind::c2c_forward, float_type,
                    layout_type, 2>({4, 6}, axes, 1.e-6);
  }
}

TYPED_TEST(FFT2D, IFFT2_2DView) {
  using float_type        = typename TestFixture::float_type;
  using layout_type       = typename TestFixture::layout_type;
  constexpr bool is_const = TestFixture::is_const_input;

  for (axis_type<2> axes : {axis_type<2>{-2, -1}, axis_type<2>{-1, -2}}) {
    check_reference<is_const, FFT2Api, TransformKind::c2c_backward, float_type,
                    layout_type, 2>({4, 6}, axes, 1.e-6);
  }
}

TYPED_TEST(FFT2D, RFFT2_2DView) {
  using float_type        = typename TestFixture::float_type;
  using layout_type       = typename TestFixture::layout_type;
  constexpr bool is_const = TestFixture::is_const_input;

  check_reference<is_const, FFT2Api, TransformKind::r2c, float_type,
                  layout_type, 2>({4, 6}, {-2, -1}, 1.e-6);
}

TYPED_TEST(FFT2D, IRFFT2_2DView) {
  using float_type        = typename TestFixture::float_type;
  using layout_type       = typename TestFixture::layout_type;
  constexpr bool is_const = TestFixture::is_const_input;

  check_reference<is_const, FFT2Api, TransformKind::c2r, float_type,
                  layout_type, 2>({4, 6}, {-2, -1}, 1.e-6);
}

TYPED_TEST(FFT2D, 2DFFT_2DView_shape) {
  using float_type        = typename TestFixture::float_type;
  using layout_type       = typename TestFixture::layout_type;
  constexpr bool is_const = TestFixture::is_const_input;

  check_shapes<is_const, FFT2Api, float_type, layout_type, 2>(
      {4, 6}, {-2, -1}, float_type(1.0e-12));
}

TYPED_TEST(FFT2D, 2DFFT_2DView_inplace) {
  using float_type  = typename TestFixture::float_type;
  using layout_type = typename TestFixture::layout_type;

  float_type atol = std::same_as<float_type, float> ? 1.0e-5 : 1.0e-12;
  test_fft2_2dfft_2dview_inplace<float_type, layout_type>(atol);
}

TYPED_TEST(FFT2D, FFT_batched_3DView) {
  using float_type        = typename TestFixture::float_type;
  using layout_type       = typename TestFixture::layout_type;
  constexpr bool is_const = TestFixture::is_const_input;

  float_type atol = std::same_as<float_type, float> ? 1.0e-6 : 1.0e-12;
  test_round_trip<is_const, FFT2Api, float_type, layout_type, 3>({10, 6, 8},
                                                                 atol);
}
