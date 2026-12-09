// SPDX-FileCopyrightText: (C) The Kokkos-FFT development team, see COPYRIGHT.md file
//
// SPDX-License-Identifier: MIT OR Apache-2.0 WITH LLVM-exception

/// \file KokkosFFT_Plans.hpp
/// \brief Wrapping fft plans of different fft libraries
///
/// This file provides KokkosFFT::Plan.
/// This implements a local (no MPI) interface for fft plans

#ifndef KOKKOSFFT_PLANS_HPP
#define KOKKOSFFT_PLANS_HPP

#include <memory>
#include <optional>
#include <vector>
#include <Kokkos_Core.hpp>

#include "KokkosFFT_Asserts.hpp"
#include "KokkosFFT_CheckConditions.hpp"
#include "KokkosFFT_Common_Types.hpp"
#include "KokkosFFT_Container_Helpers.hpp"
#include "KokkosFFT_Convert_Types.hpp"
#include "KokkosFFT_default_types.hpp"
#include "KokkosFFT_Extents.hpp"
#include "KokkosFFT_Layout.hpp"
#include "KokkosFFT_Normalization.hpp"
#include "KokkosFFT_Padding.hpp"
#include "KokkosFFT_Traits.hpp"
#include "KokkosFFT_Transpose.hpp"

#if defined(KOKKOSFFT_ENABLE_TPL_CUFFT)
#include "KokkosFFT_Cuda_plans.hpp"
#include "KokkosFFT_Cuda_transform.hpp"
#endif

#if defined(KOKKOSFFT_ENABLE_TPL_ROCFFT)
#include "KokkosFFT_ROCM_plans.hpp"
#include "KokkosFFT_ROCM_transform.hpp"
#endif

#if defined(KOKKOSFFT_ENABLE_TPL_HIPFFT)
#include "KokkosFFT_HIP_plans.hpp"
#include "KokkosFFT_HIP_transform.hpp"
#endif

#if defined(KOKKOSFFT_ENABLE_TPL_ONEMKL)
#include "KokkosFFT_SYCL_plans.hpp"
#include "KokkosFFT_SYCL_transform.hpp"
#endif

#if defined(KOKKOSFFT_ENABLE_TPL_FFTW)
#include "KokkosFFT_Host_plans.hpp"
#include "KokkosFFT_Host_transform.hpp"
#endif

namespace KokkosFFT {
/// \brief A class that manages a FFT plan of backend FFT library.
///
/// This class is used to manage the FFT plan of backend FFT library.
/// Depending on the input and output Views and axes, appropriate FFT plans are
/// created. If there are inconsistency in input and output views, the
/// compilation would fail.
///
/// \tparam ExecutionSpace: The type of Kokkos execution space
/// \tparam InViewType: Input View type for the FFT
/// \tparam OutViewType: Output View type for the FFT
/// \tparam DIM: The dimensionality of the FFT
template <typename ExecutionSpace, typename InViewType, typename OutViewType,
          std::size_t DIM = 1>
class Plan {
 private:
  static_assert(
      Impl::is_allowed_space_v<ExecutionSpace>,
      "Plan: Backend FFT library is not available for the ExecutionSpace");
  KOKKOSFFT_STATIC_ASSERT_VIEWS_ARE_OPERATABLE(
      (Impl::are_operatable_views_v<ExecutionSpace, InViewType, OutViewType>),
      "Plan");
  static_assert(DIM >= 1 && DIM <= KokkosFFT::MAX_FFT_DIM,
                "Plan: the Rank of FFT axes must be between 1 and MAX_FFT_DIM");
  static_assert(!std::is_const_v<typename OutViewType::value_type>,
                "Plan: the value type of OutViewType must not be const");
  static_assert(InViewType::rank() >= DIM,
                "Plan: View rank must be larger than or equal to the "
                "Rank of FFT axes");

  //! The type of Kokkos execution pace
  using execSpace = ExecutionSpace;

  //! The value type of input view
  using in_value_type = typename InViewType::non_const_value_type;

  //! The value type of output view
  using out_value_type = typename OutViewType::non_const_value_type;

  //! The real value type of input/output views
  using float_type = Impl::base_floating_point_type<in_value_type>;

  //! The layout type of input/output views
  using layout_type = typename InViewType::array_layout;

  //! The type of FFT plan
  using fft_plan_type =
      typename Impl::FFTPlanType<ExecutionSpace, in_value_type, out_value_type>;

  //! The type of extents of FFT
  using fft_extents_type = std::vector<std::size_t>;

  //! The real value type for normalization
  using normalization_float_type = float_type;

  //! The type of map for transpose
  using map_type = axis_type<InViewType::rank()>;

  //! The type of extents of input/output views
  using extents_type = shape_type<InViewType::rank()>;

  //! Whether the input View has const values. Its data is then never passed
  //! to the backend library, which may modify its input: the FFT is
  //! performed on a copy (or a crop/pad or a transpose) of it.
  static constexpr bool is_const_input =
      std::is_const_v<typename InViewType::value_type>;

  ///@{
  //! Types of the internal buffers (allocatable, with non-const values)
  using ManageableInViewType =
      typename Impl::manageable_view_type<InViewType>::type;
  using ManageableOutViewType =
      typename Impl::manageable_view_type<OutViewType>::type;
  ///@}

  ///@{
  //! Types of the unmanaged views, with non-const values, on the data used
  //! for the FFT (null when the plan is created, the output or a buffer)
  using UnmanagedInViewType =
      Kokkos::View<typename InViewType::non_const_data_type, layout_type,
                   typename InViewType::memory_space, Kokkos::MemoryUnmanaged>;
  using UnmanagedOutViewType =
      Kokkos::View<typename OutViewType::non_const_data_type, layout_type,
                   typename OutViewType::memory_space, Kokkos::MemoryUnmanaged>;
  ///@}

 private:
  //! Execution space
  execSpace m_exec_space;

  //! Dynamically allocatable FFT plan.
  std::unique_ptr<fft_plan_type> m_plan;

  //! FFT extents
  fft_extents_type m_fft_extents;

  //! maps for forward and backward transpose
  map_type m_map, m_map_inv;

  //! whether transpose is needed or not
  bool m_is_transpose_needed = false;

  //! whether crop or pad is needed or not
  bool m_is_crop_or_pad_needed = false;

  //! in-place transform or not
  bool m_is_inplace = false;

  //! axes for FFT
  axis_type<DIM> m_axes;

  //! Shape of the transformed axis of the output
  extents_type m_shape;

  //! directions of FFT
  KokkosFFT::Direction m_direction;

  ///@{
  //! extents of input/output views
  extents_type m_in_extents, m_out_extents;
  ///@}

  ///@{
  //! extents of the input/output views of the in-place FFT on an internal
  //! buffer or on the output, in the transposed order (used only if
  //! transpose is needed, or if the input is const without crop or pad). The
  //! data holds the complex side of the transform; for R2C (C2R), the input
  //! (output) is a real view on the same data with padded extents
  extents_type m_in_mapped_extents, m_out_mapped_extents;
  ///@}

 public:
  /// \brief Constructor for one-dimensional FFT
  ///
  /// \param[in] exec_space Kokkos execution space for this plan
  /// \param[in] in Input data
  /// \param[in] out Output data
  /// \param[in] direction Direction of FFT (forward/backward)
  /// \param[in] axis Axis over which FFT is performed
  /// \param[in] n Length of the transformed axis of the output (default,
  /// nullopt)
  //
  explicit Plan(const ExecutionSpace& exec_space, const InViewType& in,
                const OutViewType& out, KokkosFFT::Direction direction,
                int axis, std::optional<std::size_t> n = std::nullopt)
      : Plan(exec_space, in, out, direction, axis_type<DIM>({axis}),
             shape_type<DIM>{n.value_or(0)}) {}

  /// \brief Constructor for multidimensional FFT
  ///
  /// \param[in] exec_space Kokkos execution space for this plan
  /// \param[in] in Input data
  /// \param[in] out Output data
  /// \param[in] direction Direction of FFT (forward/backward)
  /// \param[in] axes Axes over which FFT is performed
  /// \param[in] s Shape of the transformed axis of the output (default, {})
  //
  explicit Plan(const ExecutionSpace& exec_space, const InViewType& in,
                const OutViewType& out, KokkosFFT::Direction direction,
                axis_type<DIM> axes, shape_type<DIM> s = {})
      : m_exec_space(exec_space),
        m_axes(axes),
        m_direction(direction),
        m_in_extents(Impl::extract_extents(in)),
        m_out_extents(Impl::extract_extents(out)) {
    KOKKOSFFT_THROW_IF(!Impl::are_valid_axes(in, m_axes),
                       "axes are invalid for in/out views");
    if constexpr (Impl::is_real_v<in_value_type>) {
      KOKKOSFFT_THROW_IF(m_direction != KokkosFFT::Direction::forward,
                         "real to complex transform is constructed "
                         "with backward direction.");
    }

    if constexpr (Impl::is_real_v<out_value_type>) {
      KOKKOSFFT_THROW_IF(m_direction != KokkosFFT::Direction::backward,
                         "complex to real transform is constructed "
                         "with forward direction.");
    }

    // In-place if in and out start at the same address (also if both are
    // null, so that a plan can be made before the data is allocated)
    m_is_inplace = Impl::are_aliasing(in.data(), out.data());
    KOKKOSFFT_THROW_IF(!m_is_inplace && Impl::are_overlapping(in, out),
                       "the input and output Views overlap partially: they "
                       "must either point to the same data (in-place) or not "
                       "overlap (out-of-place)");
    KOKKOSFFT_THROW_IF(is_const_input && m_is_inplace,
                       "In-place transform is not supported with an input "
                       "View of const values, which would be overwritten. "
                       "Please use out-of-place transform.");

    std::tie(m_map, m_map_inv) = Impl::get_map_axes(in, axes);
    m_is_transpose_needed      = Impl::is_transpose_needed(m_map);
    m_shape                    = Impl::get_modified_shape(in, out, s, m_axes);
    m_is_crop_or_pad_needed    = m_in_extents != m_shape;
    KOKKOSFFT_THROW_IF(m_is_inplace && m_is_crop_or_pad_needed,
                       "In-place transform is not supported with reshape. "
                       "Please use out-of-place transform.");

    Impl::setup<ExecutionSpace, float_type>();
    const bool is_inplace_on_buffer =
        m_is_transpose_needed || (is_const_input && !m_is_crop_or_pad_needed);
    if (is_inplace_on_buffer) {
      // The FFT is performed in-place on data which holds the complex side of
      // the transform, in the transposed order: an internal buffer, or the
      // output for a const input of C2C or R2C without transpose. Without
      // transpose, m_map is the identity.
      constexpr std::size_t rank = InViewType::rank();
      auto non_negative_axes     = Impl::convert_base_int_type<std::size_t>(
          Impl::convert_negative_axes(m_axes, rank));
      if constexpr (Impl::is_real_v<in_value_type>) {
        // R2C: the real input is padded to the size of the complex output
        m_in_mapped_extents = Impl::compute_mapped_extents(
            Impl::compute_padded_extents<in_value_type>(m_out_extents,
                                                        non_negative_axes),
            m_map);
        m_out_mapped_extents =
            Impl::compute_mapped_extents(m_out_extents, m_map);
      } else if constexpr (Impl::is_real_v<out_value_type>) {
        // C2R: the real output is padded to the size of the complex input
        m_in_mapped_extents  = Impl::compute_mapped_extents(m_shape, m_map);
        m_out_mapped_extents = Impl::compute_mapped_extents(
            Impl::compute_padded_extents<out_value_type>(m_shape,
                                                         non_negative_axes),
            m_map);
      } else {
        m_in_mapped_extents  = Impl::compute_mapped_extents(m_shape, m_map);
        m_out_mapped_extents = m_in_mapped_extents;
      }
    }

    if (is_inplace_on_buffer || is_const_input) {
      // Check the extents of in and out as for an out-of-place transform,
      // since the plan below is made on other views
      [[maybe_unused]] auto checked_extents =
          Impl::get_extents(in, out, axes, s, false);

      // FFTW reads the placement from the pointers and records their
      // alignment, which must be matched by the data at execution. A null
      // pointer stands for an internal buffer, allocated at execution and
      // aligned like the null pointer.
      UnmanagedInViewType in_null(
          static_cast<typename UnmanagedInViewType::pointer_type>(nullptr),
          Impl::create_layout<layout_type>(m_in_extents));
      UnmanagedOutViewType out_null(
          static_cast<typename UnmanagedOutViewType::pointer_type>(nullptr),
          Impl::create_layout<layout_type>(m_out_extents));
      if (!is_inplace_on_buffer) {
        // Const input with crop or pad: out-of-place from the internal buffer
        // of the crop or pad to out
        m_fft_extents = Impl::create_plan(exec_space, m_plan, in_null, out,
                                          direction, axes, s, false);
      } else if (m_is_transpose_needed || Impl::is_real_v<out_value_type>) {
        // In-place on an internal buffer: transpose, or const input of C2R
        // without crop or pad
        m_fft_extents = Impl::create_plan(exec_space, m_plan, in_null, out_null,
                                          direction, axes, s, true);
      } else {
        // Const input of C2C or R2C: in-place on out, where the input is
        // copied
        UnmanagedInViewType in_on_out(
            reinterpret_cast<in_value_type*>(out.data()),
            Impl::create_layout<layout_type>(m_in_extents));
        m_fft_extents = Impl::create_plan(exec_space, m_plan, in_on_out, out,
                                          direction, axes, s, true);
      }
    } else {
      if constexpr (!is_const_input) {
        m_fft_extents = Impl::create_plan(exec_space, m_plan, in, out,
                                          direction, axes, s, m_is_inplace);
      }
    }
  }

  ~Plan() noexcept = default;

  Plan()                       = delete;
  Plan(const Plan&)            = delete;
  Plan& operator=(const Plan&) = delete;
  Plan& operator=(Plan&&)      = delete;
  Plan(Plan&&)                 = delete;

  void execute_impl(const InViewType& in, const OutViewType& out,
                    KokkosFFT::Normalization norm =
                        KokkosFFT::Normalization::backward) const {
    // sanity check that the plan is consistent with the input/output views
    good(in, out);

    if (m_is_transpose_needed) {
      using LayoutType = typename ManageableInViewType::array_layout;

      // A single buffer for the complex side of the transform, on which the
      // FFT is performed in-place. For R2C (C2R), the input (output) of the
      // FFT is a real view on it with padded extents.
      using ComplexBufferType =
          std::conditional_t<Impl::is_complex_v<in_value_type>,
                             ManageableInViewType, ManageableOutViewType>;
      const auto& buffer_extents = Impl::is_complex_v<in_value_type>
                                       ? m_in_mapped_extents
                                       : m_out_mapped_extents;
      ComplexBufferType const buffer(
          Kokkos::view_alloc(m_exec_space, Kokkos::WithoutInitializing,
                             "buffer"),
          Impl::create_layout<LayoutType>(buffer_extents));
      ManageableInViewType const in_T(
          reinterpret_cast<in_value_type*>(buffer.data()),
          Impl::create_layout<LayoutType>(m_in_mapped_extents));
      ManageableOutViewType const out_T(
          reinterpret_cast<out_value_type*>(buffer.data()),
          Impl::create_layout<LayoutType>(m_out_mapped_extents));

      InViewType in_padded   = in;
      OutViewType out_padded = out;
      if (m_is_inplace) {
        // It is ensured that both in_value_type and out_value_type cannot be
        // real at the same time
        constexpr std::size_t rank = InViewType::rank();
        auto non_negative_axes     = Impl::convert_base_int_type<std::size_t>(
            Impl::convert_negative_axes(m_axes, rank));

        if constexpr (Impl::is_real_v<in_value_type>) {
          auto in_padded_extents = Impl::compute_padded_extents<in_value_type>(
              m_out_extents, non_negative_axes);
          in_padded = InViewType(
              in.data(), Impl::create_layout<LayoutType>(in_padded_extents));
        } else if constexpr (Impl::is_real_v<out_value_type>) {
          auto out_padded_extents =
              Impl::compute_padded_extents<out_value_type>(m_in_extents,
                                                           non_negative_axes);
          out_padded = OutViewType(
              out.data(), Impl::create_layout<LayoutType>(out_padded_extents));
        }
      }
      if (m_is_crop_or_pad_needed) {
        // Crop or pad in into in_T in the same pass as the transpose: every
        // element of in_T is written, the ones out of the bounds of in with
        // zero (in-place transforms are not allowed with crop or pad)
        Impl::transpose_crop_or_pad(m_exec_space, in, in_T, m_map);
      } else {
        // in_T is at least as large as in_padded in every direction (R2C: the
        // padded real input), so that no bounds check is needed
        Impl::transpose(m_exec_space, in_padded, in_T, m_map);
      }
      execute_fft(in_T, out_T);

      // Normalization is fused into the transpose back to the original order.
      // For out-of-place C2R, the padded real output out_T is larger than out
      // along the transformed axis: the padding is skipped by the bounds check
      auto [coef, to_normalize] =
          Impl::get_coefficients<normalization_float_type>(m_direction, norm,
                                                           m_fft_extents);
      if constexpr (Impl::is_real_v<out_value_type>) {
        if (!m_is_inplace) {
          if (to_normalize) {
            Impl::transpose<true, true>(m_exec_space, out_T, out_padded,
                                        m_map_inv, coef);
          } else {
            Impl::transpose<true>(m_exec_space, out_T, out_padded, m_map_inv);
          }
          return;
        }
      }
      if (to_normalize) {
        Impl::transpose<false, true>(m_exec_space, out_T, out_padded, m_map_inv,
                                     coef);
      } else {
        Impl::transpose(m_exec_space, out_T, out_padded, m_map_inv);
      }
    } else if (m_is_crop_or_pad_needed) {
      // The crop or pad is merged into the transpose above if needed
      ManageableInViewType const in_s(
          "in_s", Impl::create_layout<layout_type>(m_shape));
      Impl::crop_or_pad(m_exec_space, in, in_s);
      execute_fft(in_s, out);
      normalize_output(in_s, out, norm);
    } else {
      if constexpr (is_const_input) {
        execute_const_input(in, out, norm);
      } else {
        execute_fft(in, out);
        normalize_output(in, out, norm);
      }
    }
  }

  /// \brief Attach a load or store callback to this plan.
  ///
  /// \tparam CallbackSymbol The type of the callback symbol
  /// \tparam CallbackParamsType The type of the caller-provided params
  /// \param d_callback_symbol The __device__ global holding the callback
  /// function pointer
  /// \param params The callback parameters, copied into a device allocation
  /// owned by the plan
  template <typename CallbackSymbol, typename CallbackParamsType>
  void set_callback(const CallbackSymbol& d_callback_symbol,
                    const CallbackParamsType& params) {
    m_plan->set_callback(d_callback_symbol, params);
  }

 private:
  /// \brief Execute the FFT of a const input without transpose, crop or pad.
  /// The input is copied into the data of the in-place FFT, since the
  /// backend may modify its input: into out for C2C and R2C (its real view
  /// with padded extents for R2C), and into an internal buffer for C2R, whose
  /// real output is copied into out with the normalization.
  ///
  /// \param[in] in Input data, not modified
  /// \param[out] out Output data
  /// \param[in] norm How the output is normalized
  void execute_const_input(const InViewType& in, const OutViewType& out,
                           KokkosFFT::Normalization norm) const {
    if constexpr (Impl::is_real_v<out_value_type>) {
      // C2R: the real output does not fit the complex input
      ManageableInViewType const buffer(
          Kokkos::view_alloc(m_exec_space, Kokkos::WithoutInitializing,
                             "buffer"),
          Impl::create_layout<layout_type>(m_in_mapped_extents));
      UnmanagedOutViewType const out_on_buffer(
          reinterpret_cast<out_value_type*>(buffer.data()),
          Impl::create_layout<layout_type>(m_out_mapped_extents));
      Kokkos::deep_copy(m_exec_space, buffer, in);
      execute_fft(buffer, out_on_buffer);

      // Copy the real output into out, without the padding, with the
      // normalization
      constexpr auto indices = std::make_index_sequence<OutViewType::rank()>{};
      auto [coef, to_normalize] =
          Impl::get_coefficients<normalization_float_type>(m_direction, norm,
                                                           m_fft_extents);
      if (to_normalize) {
        Impl::crop_or_pad_impl<true>(m_exec_space, out_on_buffer, out, indices,
                                     coef);
      } else {
        Impl::crop_or_pad_impl(m_exec_space, out_on_buffer, out, indices);
      }
    } else {
      // C2C and R2C: the complex output can hold the input (padded for R2C)
      UnmanagedInViewType const in_on_out(
          reinterpret_cast<in_value_type*>(out.data()),
          Impl::create_layout<layout_type>(m_in_mapped_extents));
      Impl::crop_or_pad(m_exec_space, in, in_on_out);
      execute_fft(in_on_out, out);
      Impl::normalize<normalization_float_type>(m_exec_space, out, m_direction,
                                                norm, m_fft_extents);
    }
  }

  /// \brief Execute the FFT plan, without normalization
  ///
  /// The views passed by execute_impl and execute_const_input are
  /// - InViewType and OutViewType: the user's views, when neither transpose
  ///   nor crop/pad is needed and the input is not const
  /// - ManageableInViewType and ManageableOutViewType: the internal buffers
  ///   (in_T and out_T on a single buffer with transpose, in_s with crop/pad,
  ///   the buffer of a const C2R input)
  /// - UnmanagedInViewType and UnmanagedOutViewType: views on the data of out
  ///   (const C2C and R2C input) or of the buffer (const C2R input)
  ///
  /// All of them have the value types in_value_type and out_value_type, up to
  /// const, and the memory spaces of InViewType and OutViewType, so that their
  /// data can be passed to the plan as they are. Their extents and layouts
  /// already match the plan: the user's views are checked by good(), and the
  /// other views are made from the extents of the plan. Only the constness of
  /// the input remains to be checked: InViewType may have const values, which
  /// must not reach the backend since it may modify its input. A const
  /// OutViewType is rejected when the Plan is instantiated, and the other
  /// types are non-const by definition.
  ///
  /// \tparam FFTInViewType The type of the input view of the FFT
  /// \tparam FFTOutViewType The type of the output view of the FFT
  ///
  /// \param[in] in Input data, which the backend may modify
  /// \param[out] out Output data
  template <typename FFTInViewType, typename FFTOutViewType>
  void execute_fft(const FFTInViewType& in, const FFTOutViewType& out) const {
    static_assert(!std::is_const_v<typename FFTInViewType::value_type>,
                  "execute_fft: the data of a const input must not be passed "
                  "to the backend, which may modify it");
    auto* idata = reinterpret_cast<
        typename Impl::fft_data_type<execSpace, in_value_type>::type*>(
        in.data());
    auto* odata = reinterpret_cast<
        typename Impl::fft_data_type<execSpace, out_value_type>::type*>(
        out.data());
    Impl::exec_plan(*m_plan, idata, odata, m_direction);
  }

  /// \brief Normalize the output of the FFT when no transpose is needed
  /// (otherwise the normalization is fused into the transpose)
  ///
  /// \param[in] in Input data
  /// \param[in,out] out Output data
  /// \param[in] norm How the output is normalized
  void normalize_output(const InViewType& in, const OutViewType& out,
                        KokkosFFT::Normalization norm) const {
    if constexpr (Impl::is_complex_v<in_value_type> &&
                  Impl::is_real_v<out_value_type>) {
      if (m_is_inplace) {
        // For the in-place Complex to Real transform, the output must be
        // reshaped to fit the original size (in.size() * 2) for correct
        // normalization
        Kokkos::View<out_value_type*, execSpace> out_tmp(out.data(),
                                                         in.size() * 2);
        Impl::normalize<normalization_float_type>(
            m_exec_space, out_tmp, m_direction, norm, m_fft_extents);
        return;
      }
    }
    Impl::normalize<normalization_float_type>(m_exec_space, out, m_direction,
                                              norm, m_fft_extents);
  }

  /// \brief Sanity check of the plan used to call FFT interface with
  ///        pre-defined FFT plan. This raises an error if there is an
  ///        inconsistency between FFT function and plan
  ///
  /// \param[in] in Input data
  /// \param[in] out Output data
  void good(const InViewType& in, const OutViewType& out) const {
    auto in_extents  = Impl::extract_extents(in);
    auto out_extents = Impl::extract_extents(out);

    KOKKOSFFT_THROW_IF(in_extents != m_in_extents,
                       "extents of input View for plan and "
                       "execution are not identical.");

    KOKKOSFFT_THROW_IF(out_extents != m_out_extents,
                       "extents of output View for plan and "
                       "execution are not identical.");

    const bool is_inplace = Impl::are_aliasing(in.data(), out.data());
    KOKKOSFFT_THROW_IF(!is_inplace && Impl::are_overlapping(in, out),
                       "the input and output Views overlap partially: they "
                       "must either point to the same data (in-place) or not "
                       "overlap (out-of-place)");
    KOKKOSFFT_THROW_IF(is_inplace != m_is_inplace,
                       "If the plan is in-place, the input and output Views "
                       "must be identical; if the plan is out-of-place, they "
                       "must not overlap.");
  }
};
}  // namespace KokkosFFT

#endif
