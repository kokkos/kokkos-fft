# SPDX-FileCopyrightText: (C) The Kokkos-FFT development team, see COPYRIGHT.md file
#
# SPDX-License-Identifier: MIT OR Apache-2.0 WITH LLVM-exception

add_executable(
  unit-tests-kokkos-fft-core
  Test_Main.cpp
  Test_Plans.cpp
  Test_Transform1D.cpp
  Test_Transform1D_batched.cpp
  Test_Transform2D.cpp
  Test_Transform2D_batched.cpp
  Test_TransformND.cpp
  Test_TransformND_batched.cpp
  Test_Utils.cpp
)
kokkosfft_set_language(unit-tests-kokkos-fft-core)
target_link_libraries(unit-tests-kokkos-fft-core PUBLIC KokkosFFT::fft KokkosFFT::testing GTest::gtest GTest::gmock)

# Enable GoogleTest
include(GoogleTest)
gtest_discover_tests(unit-tests-kokkos-fft-core PROPERTIES DISCOVERY_TIMEOUT 600 DISCOVERY_MODE PRE_TEST)

add_executable(unit-tests-kokkos-dynfft Test_Main.cpp Test_DynPlans.cpp)
kokkosfft_set_language(unit-tests-kokkos-dynfft)
target_link_libraries(unit-tests-kokkos-dynfft PUBLIC KokkosFFT::fft KokkosFFT::testing GTest::gtest GTest::gmock)
gtest_discover_tests(unit-tests-kokkos-dynfft PROPERTIES DISCOVERY_TIMEOUT 600 DISCOVERY_MODE PRE_TEST)

if(KokkosFFT_ENABLE_CALLBACK)
  add_executable(unit-tests-kokkos-fft-callback Test_Main.cpp Test_Callback.cpp)
  kokkosfft_set_language(unit-tests-kokkos-fft-callback)
  target_link_libraries(
    unit-tests-kokkos-fft-callback PUBLIC KokkosFFT::fft KokkosFFT::testing GTest::gtest GTest::gmock
  )
  gtest_discover_tests(unit-tests-kokkos-fft-callback PROPERTIES DISCOVERY_TIMEOUT 600 DISCOVERY_MODE PRE_TEST)
endif()

if(KokkosFFT_ENABLE_FFTW)
  add_executable(unit-tests-kokkos-fft-fftw-alignment Test_Main.cpp Test_FFTWAlignment.cpp)
  kokkosfft_set_language(unit-tests-kokkos-fft-fftw-alignment)
  target_link_libraries(unit-tests-kokkos-fft-fftw-alignment PUBLIC KokkosFFT::fft GTest::gtest)
  gtest_discover_tests(unit-tests-kokkos-fft-fftw-alignment PROPERTIES DISCOVERY_TIMEOUT 600 DISCOVERY_MODE PRE_TEST)
endif()
