// SPDX-FileCopyrightText: (C) The Kokkos-FFT development team, see COPYRIGHT.md file
//
// SPDX-License-Identifier: MIT OR Apache-2.0 WITH LLVM-exception

#include "Test_Transform.hpp"

TYPED_TEST_SUITE(FFTND, test_types);

// Tests for FFTN
TYPED_TEST(FFTND, 2DFFT_2DView) {
  using float_type        = typename TestFixture::float_type;
  using layout_type       = typename TestFixture::layout_type;
  constexpr bool is_const = TestFixture::is_const_input;

  check_reference<is_const, FFTNApi<2>, TransformKind::c2c_forward, float_type,
                  layout_type, 2>({4, 6}, {-2, -1}, 1.e-6);
}

TYPED_TEST(FFTND, 2DIFFT_2DView) {
  using float_type        = typename TestFixture::float_type;
  using layout_type       = typename TestFixture::layout_type;
  constexpr bool is_const = TestFixture::is_const_input;

  check_reference<is_const, FFTNApi<2>, TransformKind::c2c_backward, float_type,
                  layout_type, 2>({4, 6}, {-2, -1}, 1.e-6);
}

TYPED_TEST(FFTND, 2DRFFT_2DView) {
  using float_type        = typename TestFixture::float_type;
  using layout_type       = typename TestFixture::layout_type;
  constexpr bool is_const = TestFixture::is_const_input;

  check_reference<is_const, FFTNApi<2>, TransformKind::r2c, float_type,
                  layout_type, 2>({4, 6}, {-2, -1}, 1.e-6);
}

TYPED_TEST(FFTND, 2DIRFFT_2DView) {
  using float_type        = typename TestFixture::float_type;
  using layout_type       = typename TestFixture::layout_type;
  constexpr bool is_const = TestFixture::is_const_input;

  check_reference<is_const, FFTNApi<2>, TransformKind::c2r, float_type,
                  layout_type, 2>({4, 6}, {-2, -1}, 1.e-6);
}

TYPED_TEST(FFTND, 2DFFT_2DView_shape) {
  using float_type        = typename TestFixture::float_type;
  using layout_type       = typename TestFixture::layout_type;
  constexpr bool is_const = TestFixture::is_const_input;

  check_shapes<is_const, FFTNApi<2>, float_type, layout_type, 2>(
      {4, 6}, {-2, -1}, float_type(1.0e-12));
}

TYPED_TEST(FFTND, 3DFFT_3DView) {
  using float_type        = typename TestFixture::float_type;
  using layout_type       = typename TestFixture::layout_type;
  constexpr bool is_const = TestFixture::is_const_input;

  float_type atol = std::same_as<float_type, float> ? 5.0e-5 : 1.0e-10;
  check_reference<is_const, FFTNApi<3>, TransformKind::c2c_forward, float_type,
                  layout_type, 3>({4, 6, 8}, {-3, -2, -1}, atol);
}

TYPED_TEST(FFTND, 3DIFFT_3DView) {
  using float_type        = typename TestFixture::float_type;
  using layout_type       = typename TestFixture::layout_type;
  constexpr bool is_const = TestFixture::is_const_input;

  check_reference<is_const, FFTNApi<3>, TransformKind::c2c_backward, float_type,
                  layout_type, 3>({4, 6, 8}, {-3, -2, -1}, 1.e-6);
}

TYPED_TEST(FFTND, 3DRFFT_3DView) {
  using float_type        = typename TestFixture::float_type;
  using layout_type       = typename TestFixture::layout_type;
  constexpr bool is_const = TestFixture::is_const_input;

  check_reference<is_const, FFTNApi<3>, TransformKind::r2c, float_type,
                  layout_type, 3>({4, 6, 8}, {-3, -2, -1}, 1.e-6);
}

TYPED_TEST(FFTND, 3DIRFFT_3DView) {
  using float_type        = typename TestFixture::float_type;
  using layout_type       = typename TestFixture::layout_type;
  constexpr bool is_const = TestFixture::is_const_input;

  check_reference<is_const, FFTNApi<3>, TransformKind::c2r, float_type,
                  layout_type, 3>({4, 6, 8}, {-3, -2, -1}, 1.e-6);
}

TYPED_TEST(FFTND, 3DFFT_3DView_shape) {
  using float_type        = typename TestFixture::float_type;
  using layout_type       = typename TestFixture::layout_type;
  constexpr bool is_const = TestFixture::is_const_input;

  check_shapes<is_const, FFTNApi<3>, float_type, layout_type, 3>(
      {4, 6, 8}, {-3, -2, -1}, float_type(1.0e-12));
}
