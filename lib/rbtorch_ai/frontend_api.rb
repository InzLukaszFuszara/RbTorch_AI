# frozen_string_literal: true

# Sygnatury C++ generowane przez tools/frontend.py.
# rubocop:disable Lint/EmptyClass
# Metody natywne i ich odpowiedniki w LibTorch.
module RbTorchAI
  # Interfejs Stable w LibTorch.
  module Stable
    # Interfejs Generator w LibTorch.
    class Generator
      ##
      # :method: clone
      #
      # Odpowiednik at::Generator::clone.
      #   Generator () const

      ##
      # :method: current_seed
      #
      # Odpowiednik at::Generator::current_seed.
      #   uint64_t () const

      ##
      # :method: defined
      #
      # Odpowiednik at::Generator::defined.
      #   bool () const

      ##
      # :method: get_offset
      #
      # Odpowiednik at::Generator::get_offset.
      #   uint64_t () const

      ##
      # :method: get_state
      #
      # Odpowiednik at::Generator::get_state.
      #   at::Tensor () const

      ##
      # :method: ==
      #
      # Odpowiednik at::Generator::operator==.
      #   bool (const Generator &) const

      ##
      # :method: seed
      #
      # Odpowiednik at::Generator::seed.
      #   uint64_t ()

      ##
      # :method: set_current_seed
      #
      # Odpowiednik at::Generator::set_current_seed.
      #   void (uint64_t)

      ##
      # :method: set_offset
      #
      # Odpowiednik at::Generator::set_offset.
      #   void (uint64_t)

      ##
      # :method: set_state
      #
      # Odpowiednik at::Generator::set_state.
      #   void (const at::Tensor &)
    end
  end

  # Interfejs Tensor w LibTorch.
  class Tensor
    ##
    # :method: const_data_ptr
    #
    # Odpowiednik at::TensorBase::const_data_ptr.
    #   const T *() const
    #   const std::remove_const_t<T> *() const
    #   const void *() const

    ##
    # :method: defined
    #
    # Odpowiednik at::TensorBase::defined.
    #   bool () const

    ##
    # :method: element_size
    #
    # Odpowiednik at::TensorBase::element_size.
    #   int64_t () const

    ##
    # :method: has_storage
    #
    # Odpowiednik at::TensorBase::has_storage.
    #   bool () const

    ##
    # :method: is_complex
    #
    # Odpowiednik at::TensorBase::is_complex.
    #   bool () const

    ##
    # :method: is_conj
    #
    # Odpowiednik at::TensorBase::is_conj.
    #   bool () const

    ##
    # :method: is_contiguous
    #
    # Odpowiednik at::TensorBase::is_contiguous.
    #   bool (at::MemoryFormat) const

    ##
    # :method: is_floating_point
    #
    # Odpowiednik at::TensorBase::is_floating_point.
    #   bool () const

    ##
    # :method: is_hip
    #
    # Odpowiednik at::TensorBase::is_hip.
    #   bool () const

    ##
    # :method: is_hpu
    #
    # Odpowiednik at::TensorBase::is_hpu.
    #   bool () const

    ##
    # :method: is_inference
    #
    # Odpowiednik at::TensorBase::is_inference.
    #   bool () const

    ##
    # :method: is_ipu
    #
    # Odpowiednik at::TensorBase::is_ipu.
    #   bool () const

    ##
    # :method: is_lazy
    #
    # Odpowiednik at::TensorBase::is_lazy.
    #   bool () const

    ##
    # :method: is_maia
    #
    # Odpowiednik at::TensorBase::is_maia.
    #   bool () const

    ##
    # :method: is_meta
    #
    # Odpowiednik at::TensorBase::is_meta.
    #   bool () const

    ##
    # :method: is_metal
    #
    # Odpowiednik at::TensorBase::is_metal.
    #   bool () const

    ##
    # :method: is_mkldnn
    #
    # Odpowiednik at::TensorBase::is_mkldnn.
    #   bool () const

    ##
    # :method: is_mps
    #
    # Odpowiednik at::TensorBase::is_mps.
    #   bool () const

    ##
    # :method: is_mtia
    #
    # Odpowiednik at::TensorBase::is_mtia.
    #   bool () const

    ##
    # :method: is_neg
    #
    # Odpowiednik at::TensorBase::is_neg.
    #   bool () const

    ##
    # :method: is_nested
    #
    # Odpowiednik at::TensorBase::is_nested.
    #   bool () const

    ##
    # :method: is_non_overlapping_and_dense
    #
    # Odpowiednik at::TensorBase::is_non_overlapping_and_dense.
    #   bool () const

    ##
    # :method: is_privateuseone
    #
    # Odpowiednik at::TensorBase::is_privateuseone.
    #   bool () const

    ##
    # :method: is_quantized
    #
    # Odpowiednik at::TensorBase::is_quantized.
    #   bool () const

    ##
    # :method: is_signed
    #
    # Odpowiednik at::TensorBase::is_signed.
    #   bool () const

    ##
    # :method: is_sparse
    #
    # Odpowiednik at::TensorBase::is_sparse.
    #   bool () const

    ##
    # :method: is_sparse_csr
    #
    # Odpowiednik at::TensorBase::is_sparse_csr.
    #   bool () const

    ##
    # :method: is_ve
    #
    # Odpowiednik at::TensorBase::is_ve.
    #   bool () const

    ##
    # :method: is_view
    #
    # Odpowiednik at::TensorBase::is_view.
    #   bool () const

    ##
    # :method: is_vulkan
    #
    # Odpowiednik at::TensorBase::is_vulkan.
    #   bool () const

    ##
    # :method: is_xla
    #
    # Odpowiednik at::TensorBase::is_xla.
    #   bool () const

    ##
    # :method: is_xpu
    #
    # Odpowiednik at::TensorBase::is_xpu.
    #   bool () const

    ##
    # :method: mutable_data_ptr
    #
    # Odpowiednik at::TensorBase::mutable_data_ptr.
    #   T *() const
    #   void *() const

    ##
    # :method: nbytes
    #
    # Odpowiednik at::TensorBase::nbytes.
    #   size_t () const

    ##
    # :method: numel
    #
    # Odpowiednik at::TensorBase::numel.
    #   int64_t () const

    ##
    # :method: storage
    #
    # Odpowiednik at::TensorBase::storage.
    #   const Storage &() const

    ##
    # :method: storage_offset
    #
    # Odpowiednik at::TensorBase::storage_offset.
    #   int64_t () const
  end

  # Interfejs C10 w LibTorch.
  module C10
    # Interfejs Storage w LibTorch.
    class Storage
      ##
      # :method: data
      #
      # Odpowiednik c10::Storage::data.
      #   const void *() const

      ##
      # :method: device
      #
      # Odpowiednik c10::Storage::device.
      #   at::Device () const

      ##
      # :method: is_alias_of
      #
      # Odpowiednik c10::Storage::is_alias_of.
      #   bool (const Storage &) const

      ##
      # :method: nbytes
      #
      # Odpowiednik c10::Storage::nbytes.
      #   size_t () const

      ##
      # :method: resizable
      #
      # Odpowiednik c10::Storage::resizable.
      #   bool () const

      ##
      # :method: unique
      #
      # Odpowiednik c10::Storage::unique.
      #   bool () const
    end
  end

  # Interfejs Fft w LibTorch.
  module Fft
    ##
    # :singleton-method: fft
    #
    # Odpowiednik torch::fft::fft.
    #   Tensor (const Tensor &, std::optional<SymInt>, int64_t, std::optional<std::string_view>)

    ##
    # :singleton-method: fft2
    #
    # Odpowiednik torch::fft::fft2.
    #   Tensor (const Tensor &, OptionalIntArrayRef, IntArrayRef, std::optional<std::string_view>)

    ##
    # :singleton-method: fftfreq
    #
    # Odpowiednik torch::fft::fftfreq.
    #   Tensor (int64_t, const TensorOptions &)
    #   Tensor (int64_t, double, const TensorOptions &)

    ##
    # :singleton-method: fftn
    #
    # Odpowiednik torch::fft::fftn.
    #   Tensor (const Tensor &, at::OptionalIntArrayRef, at::OptionalIntArrayRef, std::optional<std::string_view>)

    ##
    # :singleton-method: fftshift
    #
    # Odpowiednik torch::fft::fftshift.
    #   Tensor (const Tensor &, at::OptionalIntArrayRef)

    ##
    # :singleton-method: hfft
    #
    # Odpowiednik torch::fft::hfft.
    #   Tensor (const Tensor &, std::optional<SymInt>, int64_t, std::optional<std::string_view>)

    ##
    # :singleton-method: hfft2
    #
    # Odpowiednik torch::fft::hfft2.
    #   Tensor (const Tensor &, at::OptionalIntArrayRef, IntArrayRef, std::optional<std::string_view>)

    ##
    # :singleton-method: hfftn
    #
    # Odpowiednik torch::fft::hfftn.
    #   Tensor (const Tensor &, at::OptionalIntArrayRef, IntArrayRef, std::optional<std::string_view>)

    ##
    # :singleton-method: ifft
    #
    # Odpowiednik torch::fft::ifft.
    #   Tensor (const Tensor &, std::optional<SymInt>, int64_t, std::optional<std::string_view>)

    ##
    # :singleton-method: ifft2
    #
    # Odpowiednik torch::fft::ifft2.
    #   Tensor (const Tensor &, at::OptionalIntArrayRef, IntArrayRef, std::optional<std::string_view>)

    ##
    # :singleton-method: ifftn
    #
    # Odpowiednik torch::fft::ifftn.
    #   Tensor (const Tensor &, at::OptionalIntArrayRef, at::OptionalIntArrayRef, std::optional<std::string_view>)

    ##
    # :singleton-method: ifftshift
    #
    # Odpowiednik torch::fft::ifftshift.
    #   Tensor (const Tensor &, at::OptionalIntArrayRef)

    ##
    # :singleton-method: ihfft
    #
    # Odpowiednik torch::fft::ihfft.
    #   Tensor (const Tensor &, std::optional<SymInt>, int64_t, std::optional<std::string_view>)

    ##
    # :singleton-method: ihfft2
    #
    # Odpowiednik torch::fft::ihfft2.
    #   Tensor (const Tensor &, at::OptionalIntArrayRef, IntArrayRef, std::optional<std::string_view>)

    ##
    # :singleton-method: ihfftn
    #
    # Odpowiednik torch::fft::ihfftn.
    #   Tensor (const Tensor &, at::OptionalIntArrayRef, IntArrayRef, std::optional<std::string_view>)

    ##
    # :singleton-method: irfft
    #
    # Odpowiednik torch::fft::irfft.
    #   Tensor (const Tensor &, std::optional<SymInt>, int64_t, std::optional<std::string_view>)

    ##
    # :singleton-method: irfft2
    #
    # Odpowiednik torch::fft::irfft2.
    #   Tensor (const Tensor &, at::OptionalIntArrayRef, IntArrayRef, std::optional<std::string_view>)

    ##
    # :singleton-method: irfftn
    #
    # Odpowiednik torch::fft::irfftn.
    #   Tensor (const Tensor &, at::OptionalIntArrayRef, at::OptionalIntArrayRef, std::optional<std::string_view>)

    ##
    # :singleton-method: rfft
    #
    # Odpowiednik torch::fft::rfft.
    #   Tensor (const Tensor &, std::optional<SymInt>, int64_t, std::optional<std::string_view>)

    ##
    # :singleton-method: rfft2
    #
    # Odpowiednik torch::fft::rfft2.
    #   Tensor (const Tensor &, at::OptionalIntArrayRef, IntArrayRef, std::optional<std::string_view>)

    ##
    # :singleton-method: rfftfreq
    #
    # Odpowiednik torch::fft::rfftfreq.
    #   Tensor (int64_t, const TensorOptions &)
    #   Tensor (int64_t, double, const TensorOptions &)

    ##
    # :singleton-method: rfftn
    #
    # Odpowiednik torch::fft::rfftn.
    #   Tensor (const Tensor &, at::OptionalIntArrayRef, at::OptionalIntArrayRef, std::optional<std::string_view>)
  end

  # Interfejs Nested w LibTorch.
  module Nested
    ##
    # :singleton-method: as_nested_tensor
    #
    # Odpowiednik torch::nested::as_nested_tensor.
    #   at::Tensor (at::TensorList, std::optional<at::ScalarType>, std::optional<at::Device>)

    ##
    # :singleton-method: nested_tensor
    #
    # Odpowiednik torch::nested::nested_tensor.
    #   at::Tensor (at::ArrayRef<detail::TensorDataContainer>, const at::TensorOptions &)
    #   at::Tensor (at::TensorList, const at::TensorOptions &)

    ##
    # :singleton-method: to_padded_tensor
    #
    # Odpowiednik torch::nested::to_padded_tensor.
    #   at::Tensor (const at::Tensor &, double, at::OptionalIntArrayRef)
  end

  # Interfejs Nn w LibTorch.
  module Nn
    # Interfejs Init w LibTorch.
    module Init
      ##
      # :singleton-method: calculate_gain
      #
      # Odpowiednik torch::nn::init::calculate_gain.
      #   double (NonlinearityType, double)

      ##
      # :singleton-method: constant_
      #
      # Odpowiednik torch::nn::init::constant_.
      #   Tensor (Tensor, Scalar)

      ##
      # :singleton-method: dirac_
      #
      # Odpowiednik torch::nn::init::dirac_.
      #   Tensor (Tensor)

      ##
      # :singleton-method: eye_
      #
      # Odpowiednik torch::nn::init::eye_.
      #   Tensor (Tensor)

      ##
      # :singleton-method: kaiming_normal_
      #
      # Odpowiednik torch::nn::init::kaiming_normal_.
      #   Tensor (Tensor, double, FanModeType, NonlinearityType)

      ##
      # :singleton-method: kaiming_uniform_
      #
      # Odpowiednik torch::nn::init::kaiming_uniform_.
      #   Tensor (Tensor, double, FanModeType, NonlinearityType)

      ##
      # :singleton-method: normal_
      #
      # Odpowiednik torch::nn::init::normal_.
      #   Tensor (Tensor, double, double)

      ##
      # :singleton-method: ones_
      #
      # Odpowiednik torch::nn::init::ones_.
      #   Tensor (Tensor)

      ##
      # :singleton-method: orthogonal_
      #
      # Odpowiednik torch::nn::init::orthogonal_.
      #   Tensor (Tensor, double)

      ##
      # :singleton-method: sparse_
      #
      # Odpowiednik torch::nn::init::sparse_.
      #   Tensor (Tensor, double, double)

      ##
      # :singleton-method: uniform_
      #
      # Odpowiednik torch::nn::init::uniform_.
      #   Tensor (Tensor, double, double)

      ##
      # :singleton-method: xavier_normal_
      #
      # Odpowiednik torch::nn::init::xavier_normal_.
      #   Tensor (Tensor, double)

      ##
      # :singleton-method: xavier_uniform_
      #
      # Odpowiednik torch::nn::init::xavier_uniform_.
      #   Tensor (Tensor, double)

      ##
      # :singleton-method: zeros_
      #
      # Odpowiednik torch::nn::init::zeros_.
      #   Tensor (Tensor)
    end

    # Interfejs Utils w LibTorch.
    module Utils
      ##
      # :singleton-method: clip_grad_norm_
      #
      # Odpowiednik torch::nn::utils::clip_grad_norm_.
      #   double (Tensor, double, double, bool)
      #   double (const std::vector<Tensor> &, double, double, bool)
      #   double (std::initializer_list<Tensor>, double, double, bool)

      ##
      # :singleton-method: clip_grad_value_
      #
      # Odpowiednik torch::nn::utils::clip_grad_value_.
      #   void (Tensor, double)
      #   void (const std::vector<Tensor> &, double)
      #   void (std::initializer_list<Tensor>, double)

      ##
      # :singleton-method: parameters_to_vector
      #
      # Odpowiednik torch::nn::utils::parameters_to_vector.
      #   torch::Tensor (const std::vector<torch::Tensor> &)

      ##
      # :singleton-method: vector_to_parameters
      #
      # Odpowiednik torch::nn::utils::vector_to_parameters.
      #   void (const torch::Tensor &, const std::vector<torch::Tensor> &)

      # Interfejs Rnn w LibTorch.
      module Rnn
        ##
        # :singleton-method: invert_permutation
        #
        # Odpowiednik torch::nn::utils::rnn::invert_permutation.
        #   Tensor (const Tensor &)

        ##
        # :singleton-method: pack_sequence
        #
        # Odpowiednik torch::nn::utils::rnn::pack_sequence.
        #   PackedSequence (ArrayRef<Tensor>, bool)

        ##
        # :singleton-method: pad_packed_sequence
        #
        # Odpowiednik torch::nn::utils::rnn::pad_packed_sequence.
        #   std::tuple<Tensor, Tensor> (const PackedSequence &, bool, double, std::optional<int64_t>)

        ##
        # :singleton-method: pad_sequence
        #
        # Odpowiednik torch::nn::utils::rnn::pad_sequence.
        #   Tensor (ArrayRef<Tensor>, bool, double, std::string_view)

        # Interfejs PackedSequence w LibTorch.
        class PackedSequence
          ##
          # :method: cpu
          #
          # Odpowiednik torch::nn::utils::rnn::PackedSequence::cpu.
          #   PackedSequence () const

          ##
          # :method: cuda
          #
          # Odpowiednik torch::nn::utils::rnn::PackedSequence::cuda.
          #   PackedSequence () const

          ##
          # :method: is_cuda
          #
          # Odpowiednik torch::nn::utils::rnn::PackedSequence::is_cuda.
          #   bool () const

          ##
          # :method: is_pinned
          #
          # Odpowiednik torch::nn::utils::rnn::PackedSequence::is_pinned.
          #   bool () const

          ##
          # :method: pin_memory
          #
          # Odpowiednik torch::nn::utils::rnn::PackedSequence::pin_memory.
          #   PackedSequence () const
        end
      end
    end
  end

  # Interfejs Special w LibTorch.
  module Special
    ##
    # :singleton-method: airy_ai
    #
    # Odpowiednik torch::special::airy_ai.
    #   Tensor (const Tensor &)

    ##
    # :singleton-method: airy_ai_out
    #
    # Odpowiednik torch::special::airy_ai_out.
    #   Tensor &(Tensor &, const Tensor &)

    ##
    # :singleton-method: bessel_j0
    #
    # Odpowiednik torch::special::bessel_j0.
    #   Tensor (const Tensor &)

    ##
    # :singleton-method: bessel_j0_out
    #
    # Odpowiednik torch::special::bessel_j0_out.
    #   Tensor &(Tensor &, const Tensor &)

    ##
    # :singleton-method: bessel_j1
    #
    # Odpowiednik torch::special::bessel_j1.
    #   Tensor (const Tensor &)

    ##
    # :singleton-method: bessel_j1_out
    #
    # Odpowiednik torch::special::bessel_j1_out.
    #   Tensor &(Tensor &, const Tensor &)

    ##
    # :singleton-method: bessel_y0
    #
    # Odpowiednik torch::special::bessel_y0.
    #   Tensor (const Tensor &)

    ##
    # :singleton-method: bessel_y0_out
    #
    # Odpowiednik torch::special::bessel_y0_out.
    #   Tensor &(Tensor &, const Tensor &)

    ##
    # :singleton-method: bessel_y1
    #
    # Odpowiednik torch::special::bessel_y1.
    #   Tensor (const Tensor &)

    ##
    # :singleton-method: bessel_y1_out
    #
    # Odpowiednik torch::special::bessel_y1_out.
    #   Tensor &(Tensor &, const Tensor &)

    ##
    # :singleton-method: chebyshev_polynomial_t
    #
    # Odpowiednik torch::special::chebyshev_polynomial_t.
    #   Tensor (const Scalar &, const Tensor &)
    #   Tensor (const Tensor &, const Scalar &)
    #   Tensor (const Tensor &, const Tensor &)

    ##
    # :singleton-method: chebyshev_polynomial_t_out
    #
    # Odpowiednik torch::special::chebyshev_polynomial_t_out.
    #   Tensor &(Tensor &, const Scalar &, const Tensor &)
    #   Tensor &(Tensor &, const Tensor &, const Scalar &)
    #   Tensor &(Tensor &, const Tensor &, const Tensor &)

    ##
    # :singleton-method: chebyshev_polynomial_u
    #
    # Odpowiednik torch::special::chebyshev_polynomial_u.
    #   Tensor (const Scalar &, const Tensor &)
    #   Tensor (const Tensor &, const Scalar &)
    #   Tensor (const Tensor &, const Tensor &)

    ##
    # :singleton-method: chebyshev_polynomial_u_out
    #
    # Odpowiednik torch::special::chebyshev_polynomial_u_out.
    #   Tensor &(Tensor &, const Scalar &, const Tensor &)
    #   Tensor &(Tensor &, const Tensor &, const Scalar &)
    #   Tensor &(Tensor &, const Tensor &, const Tensor &)

    ##
    # :singleton-method: chebyshev_polynomial_v
    #
    # Odpowiednik torch::special::chebyshev_polynomial_v.
    #   Tensor (const Scalar &, const Tensor &)
    #   Tensor (const Tensor &, const Scalar &)
    #   Tensor (const Tensor &, const Tensor &)

    ##
    # :singleton-method: chebyshev_polynomial_v_out
    #
    # Odpowiednik torch::special::chebyshev_polynomial_v_out.
    #   Tensor &(Tensor &, const Scalar &, const Tensor &)
    #   Tensor &(Tensor &, const Tensor &, const Scalar &)
    #   Tensor &(Tensor &, const Tensor &, const Tensor &)

    ##
    # :singleton-method: chebyshev_polynomial_w
    #
    # Odpowiednik torch::special::chebyshev_polynomial_w.
    #   Tensor (const Scalar &, const Tensor &)
    #   Tensor (const Tensor &, const Scalar &)
    #   Tensor (const Tensor &, const Tensor &)

    ##
    # :singleton-method: chebyshev_polynomial_w_out
    #
    # Odpowiednik torch::special::chebyshev_polynomial_w_out.
    #   Tensor &(Tensor &, const Scalar &, const Tensor &)
    #   Tensor &(Tensor &, const Tensor &, const Scalar &)
    #   Tensor &(Tensor &, const Tensor &, const Tensor &)

    ##
    # :singleton-method: digamma
    #
    # Odpowiednik torch::special::digamma.
    #   Tensor (const Tensor &)

    ##
    # :singleton-method: digamma_out
    #
    # Odpowiednik torch::special::digamma_out.
    #   Tensor &(Tensor &, const Tensor &)

    ##
    # :singleton-method: entr
    #
    # Odpowiednik torch::special::entr.
    #   Tensor (const Tensor &)

    ##
    # :singleton-method: entr_out
    #
    # Odpowiednik torch::special::entr_out.
    #   Tensor &(Tensor &, const Tensor &)

    ##
    # :singleton-method: erf
    #
    # Odpowiednik torch::special::erf.
    #   Tensor (const Tensor &)

    ##
    # :singleton-method: erf_out
    #
    # Odpowiednik torch::special::erf_out.
    #   Tensor &(Tensor &, const Tensor &)

    ##
    # :singleton-method: erfc
    #
    # Odpowiednik torch::special::erfc.
    #   Tensor (const Tensor &)

    ##
    # :singleton-method: erfc_out
    #
    # Odpowiednik torch::special::erfc_out.
    #   Tensor &(Tensor &, const Tensor &)

    ##
    # :singleton-method: erfcx
    #
    # Odpowiednik torch::special::erfcx.
    #   Tensor (const Tensor &)

    ##
    # :singleton-method: erfcx_out
    #
    # Odpowiednik torch::special::erfcx_out.
    #   Tensor &(Tensor &, const Tensor &)

    ##
    # :singleton-method: erfinv
    #
    # Odpowiednik torch::special::erfinv.
    #   Tensor (const Tensor &)

    ##
    # :singleton-method: erfinv_out
    #
    # Odpowiednik torch::special::erfinv_out.
    #   Tensor &(Tensor &, const Tensor &)

    ##
    # :singleton-method: exp2
    #
    # Odpowiednik torch::special::exp2.
    #   Tensor (const Tensor &)

    ##
    # :singleton-method: exp2_out
    #
    # Odpowiednik torch::special::exp2_out.
    #   Tensor &(Tensor &, const Tensor &)

    ##
    # :singleton-method: expit
    #
    # Odpowiednik torch::special::expit.
    #   Tensor (const Tensor &)

    ##
    # :singleton-method: expit_out
    #
    # Odpowiednik torch::special::expit_out.
    #   Tensor &(Tensor &, const Tensor &)

    ##
    # :singleton-method: expm1
    #
    # Odpowiednik torch::special::expm1.
    #   Tensor (const Tensor &)

    ##
    # :singleton-method: expm1_out
    #
    # Odpowiednik torch::special::expm1_out.
    #   Tensor &(Tensor &, const Tensor &)

    ##
    # :singleton-method: gammainc
    #
    # Odpowiednik torch::special::gammainc.
    #   Tensor (const Tensor &, const Tensor &)

    ##
    # :singleton-method: gammainc_out
    #
    # Odpowiednik torch::special::gammainc_out.
    #   Tensor &(Tensor &, const Tensor &, const Tensor &)

    ##
    # :singleton-method: gammaincc
    #
    # Odpowiednik torch::special::gammaincc.
    #   Tensor (const Tensor &, const Tensor &)

    ##
    # :singleton-method: gammaincc_out
    #
    # Odpowiednik torch::special::gammaincc_out.
    #   Tensor &(Tensor &, const Tensor &, const Tensor &)

    ##
    # :singleton-method: gammaln
    #
    # Odpowiednik torch::special::gammaln.
    #   Tensor (const Tensor &)

    ##
    # :singleton-method: gammaln_out
    #
    # Odpowiednik torch::special::gammaln_out.
    #   Tensor &(Tensor &, const Tensor &)

    ##
    # :singleton-method: hermite_polynomial_h
    #
    # Odpowiednik torch::special::hermite_polynomial_h.
    #   Tensor (const Scalar &, const Tensor &)
    #   Tensor (const Tensor &, const Scalar &)
    #   Tensor (const Tensor &, const Tensor &)

    ##
    # :singleton-method: hermite_polynomial_h_out
    #
    # Odpowiednik torch::special::hermite_polynomial_h_out.
    #   Tensor &(Tensor &, const Scalar &, const Tensor &)
    #   Tensor &(Tensor &, const Tensor &, const Scalar &)
    #   Tensor &(Tensor &, const Tensor &, const Tensor &)

    ##
    # :singleton-method: hermite_polynomial_he
    #
    # Odpowiednik torch::special::hermite_polynomial_he.
    #   Tensor (const Scalar &, const Tensor &)
    #   Tensor (const Tensor &, const Scalar &)
    #   Tensor (const Tensor &, const Tensor &)

    ##
    # :singleton-method: hermite_polynomial_he_out
    #
    # Odpowiednik torch::special::hermite_polynomial_he_out.
    #   Tensor &(Tensor &, const Scalar &, const Tensor &)
    #   Tensor &(Tensor &, const Tensor &, const Scalar &)
    #   Tensor &(Tensor &, const Tensor &, const Tensor &)

    ##
    # :singleton-method: i0
    #
    # Odpowiednik torch::special::i0.
    #   Tensor (const Tensor &)

    ##
    # :singleton-method: i0_out
    #
    # Odpowiednik torch::special::i0_out.
    #   Tensor &(Tensor &, const Tensor &)

    ##
    # :singleton-method: i0e
    #
    # Odpowiednik torch::special::i0e.
    #   Tensor (const Tensor &)

    ##
    # :singleton-method: i0e_out
    #
    # Odpowiednik torch::special::i0e_out.
    #   Tensor &(Tensor &, const Tensor &)

    ##
    # :singleton-method: i1
    #
    # Odpowiednik torch::special::i1.
    #   Tensor (const Tensor &)

    ##
    # :singleton-method: i1_out
    #
    # Odpowiednik torch::special::i1_out.
    #   Tensor &(Tensor &, const Tensor &)

    ##
    # :singleton-method: i1e
    #
    # Odpowiednik torch::special::i1e.
    #   Tensor (const Tensor &)

    ##
    # :singleton-method: i1e_out
    #
    # Odpowiednik torch::special::i1e_out.
    #   Tensor &(Tensor &, const Tensor &)

    ##
    # :singleton-method: laguerre_polynomial_l
    #
    # Odpowiednik torch::special::laguerre_polynomial_l.
    #   Tensor (const Scalar &, const Tensor &)
    #   Tensor (const Tensor &, const Scalar &)
    #   Tensor (const Tensor &, const Tensor &)

    ##
    # :singleton-method: laguerre_polynomial_l_out
    #
    # Odpowiednik torch::special::laguerre_polynomial_l_out.
    #   Tensor &(Tensor &, const Scalar &, const Tensor &)
    #   Tensor &(Tensor &, const Tensor &, const Scalar &)
    #   Tensor &(Tensor &, const Tensor &, const Tensor &)

    ##
    # :singleton-method: legendre_polynomial_p
    #
    # Odpowiednik torch::special::legendre_polynomial_p.
    #   Tensor (const Scalar &, const Tensor &)
    #   Tensor (const Tensor &, const Scalar &)
    #   Tensor (const Tensor &, const Tensor &)

    ##
    # :singleton-method: legendre_polynomial_p_out
    #
    # Odpowiednik torch::special::legendre_polynomial_p_out.
    #   Tensor &(Tensor &, const Scalar &, const Tensor &)
    #   Tensor &(Tensor &, const Tensor &, const Scalar &)
    #   Tensor &(Tensor &, const Tensor &, const Tensor &)

    ##
    # :singleton-method: log1p
    #
    # Odpowiednik torch::special::log1p.
    #   Tensor (const Tensor &)

    ##
    # :singleton-method: log1p_out
    #
    # Odpowiednik torch::special::log1p_out.
    #   Tensor &(Tensor &, const Tensor &)

    ##
    # :singleton-method: log_ndtr
    #
    # Odpowiednik torch::special::log_ndtr.
    #   Tensor (const Tensor &)

    ##
    # :singleton-method: log_ndtr_out
    #
    # Odpowiednik torch::special::log_ndtr_out.
    #   Tensor &(Tensor &, const Tensor &)

    ##
    # :singleton-method: log_softmax
    #
    # Odpowiednik torch::special::log_softmax.
    #   Tensor (const Tensor &, int64_t, std::optional<ScalarType>)

    ##
    # :singleton-method: logit
    #
    # Odpowiednik torch::special::logit.
    #   Tensor (const Tensor &)

    ##
    # :singleton-method: logit_out
    #
    # Odpowiednik torch::special::logit_out.
    #   Tensor &(Tensor &, const Tensor &)

    ##
    # :singleton-method: logsumexp
    #
    # Odpowiednik torch::special::logsumexp.
    #   Tensor (const Tensor &, IntArrayRef, bool)

    ##
    # :singleton-method: logsumexp_out
    #
    # Odpowiednik torch::special::logsumexp_out.
    #   Tensor &(Tensor &, const Tensor &, IntArrayRef, bool)

    ##
    # :singleton-method: modified_bessel_i0
    #
    # Odpowiednik torch::special::modified_bessel_i0.
    #   Tensor (const Tensor &)

    ##
    # :singleton-method: modified_bessel_i0_out
    #
    # Odpowiednik torch::special::modified_bessel_i0_out.
    #   Tensor &(Tensor &, const Tensor &)

    ##
    # :singleton-method: modified_bessel_i1
    #
    # Odpowiednik torch::special::modified_bessel_i1.
    #   Tensor (const Tensor &)

    ##
    # :singleton-method: modified_bessel_i1_out
    #
    # Odpowiednik torch::special::modified_bessel_i1_out.
    #   Tensor &(Tensor &, const Tensor &)

    ##
    # :singleton-method: modified_bessel_k0
    #
    # Odpowiednik torch::special::modified_bessel_k0.
    #   Tensor (const Tensor &)

    ##
    # :singleton-method: modified_bessel_k0_out
    #
    # Odpowiednik torch::special::modified_bessel_k0_out.
    #   Tensor &(Tensor &, const Tensor &)

    ##
    # :singleton-method: modified_bessel_k1
    #
    # Odpowiednik torch::special::modified_bessel_k1.
    #   Tensor (const Tensor &)

    ##
    # :singleton-method: modified_bessel_k1_out
    #
    # Odpowiednik torch::special::modified_bessel_k1_out.
    #   Tensor &(Tensor &, const Tensor &)

    ##
    # :singleton-method: multigammaln
    #
    # Odpowiednik torch::special::multigammaln.
    #   Tensor (const Tensor &, int64_t)

    ##
    # :singleton-method: multigammaln_out
    #
    # Odpowiednik torch::special::multigammaln_out.
    #   Tensor &(Tensor &, const Tensor &, int64_t)

    ##
    # :singleton-method: ndtr
    #
    # Odpowiednik torch::special::ndtr.
    #   Tensor (const Tensor &)

    ##
    # :singleton-method: ndtr_out
    #
    # Odpowiednik torch::special::ndtr_out.
    #   Tensor &(Tensor &, const Tensor &)

    ##
    # :singleton-method: ndtri
    #
    # Odpowiednik torch::special::ndtri.
    #   Tensor (const Tensor &)

    ##
    # :singleton-method: ndtri_out
    #
    # Odpowiednik torch::special::ndtri_out.
    #   Tensor &(Tensor &, const Tensor &)

    ##
    # :singleton-method: polygamma
    #
    # Odpowiednik torch::special::polygamma.
    #   Tensor (int64_t, const Tensor &)

    ##
    # :singleton-method: polygamma_out
    #
    # Odpowiednik torch::special::polygamma_out.
    #   Tensor &(Tensor &, int64_t, const Tensor &)

    ##
    # :singleton-method: psi
    #
    # Odpowiednik torch::special::psi.
    #   Tensor (const Tensor &)

    ##
    # :singleton-method: psi_out
    #
    # Odpowiednik torch::special::psi_out.
    #   Tensor &(Tensor &, const Tensor &)

    ##
    # :singleton-method: round
    #
    # Odpowiednik torch::special::round.
    #   Tensor (const Tensor &)

    ##
    # :singleton-method: round_out
    #
    # Odpowiednik torch::special::round_out.
    #   Tensor &(Tensor &, const Tensor &)

    ##
    # :singleton-method: scaled_modified_bessel_k0
    #
    # Odpowiednik torch::special::scaled_modified_bessel_k0.
    #   Tensor (const Tensor &)

    ##
    # :singleton-method: scaled_modified_bessel_k0_out
    #
    # Odpowiednik torch::special::scaled_modified_bessel_k0_out.
    #   Tensor &(Tensor &, const Tensor &)

    ##
    # :singleton-method: scaled_modified_bessel_k1
    #
    # Odpowiednik torch::special::scaled_modified_bessel_k1.
    #   Tensor (const Tensor &)

    ##
    # :singleton-method: scaled_modified_bessel_k1_out
    #
    # Odpowiednik torch::special::scaled_modified_bessel_k1_out.
    #   Tensor &(Tensor &, const Tensor &)

    ##
    # :singleton-method: shifted_chebyshev_polynomial_t
    #
    # Odpowiednik torch::special::shifted_chebyshev_polynomial_t.
    #   Tensor (const Scalar &, const Tensor &)
    #   Tensor (const Tensor &, const Scalar &)
    #   Tensor (const Tensor &, const Tensor &)

    ##
    # :singleton-method: shifted_chebyshev_polynomial_t_out
    #
    # Odpowiednik torch::special::shifted_chebyshev_polynomial_t_out.
    #   Tensor &(Tensor &, const Scalar &, const Tensor &)
    #   Tensor &(Tensor &, const Tensor &, const Scalar &)
    #   Tensor &(Tensor &, const Tensor &, const Tensor &)

    ##
    # :singleton-method: shifted_chebyshev_polynomial_u
    #
    # Odpowiednik torch::special::shifted_chebyshev_polynomial_u.
    #   Tensor (const Scalar &, const Tensor &)
    #   Tensor (const Tensor &, const Scalar &)
    #   Tensor (const Tensor &, const Tensor &)

    ##
    # :singleton-method: shifted_chebyshev_polynomial_u_out
    #
    # Odpowiednik torch::special::shifted_chebyshev_polynomial_u_out.
    #   Tensor &(Tensor &, const Scalar &, const Tensor &)
    #   Tensor &(Tensor &, const Tensor &, const Scalar &)
    #   Tensor &(Tensor &, const Tensor &, const Tensor &)

    ##
    # :singleton-method: shifted_chebyshev_polynomial_v
    #
    # Odpowiednik torch::special::shifted_chebyshev_polynomial_v.
    #   Tensor (const Scalar &, const Tensor &)
    #   Tensor (const Tensor &, const Scalar &)
    #   Tensor (const Tensor &, const Tensor &)

    ##
    # :singleton-method: shifted_chebyshev_polynomial_v_out
    #
    # Odpowiednik torch::special::shifted_chebyshev_polynomial_v_out.
    #   Tensor &(Tensor &, const Scalar &, const Tensor &)
    #   Tensor &(Tensor &, const Tensor &, const Scalar &)
    #   Tensor &(Tensor &, const Tensor &, const Tensor &)

    ##
    # :singleton-method: shifted_chebyshev_polynomial_w
    #
    # Odpowiednik torch::special::shifted_chebyshev_polynomial_w.
    #   Tensor (const Scalar &, const Tensor &)
    #   Tensor (const Tensor &, const Scalar &)
    #   Tensor (const Tensor &, const Tensor &)

    ##
    # :singleton-method: shifted_chebyshev_polynomial_w_out
    #
    # Odpowiednik torch::special::shifted_chebyshev_polynomial_w_out.
    #   Tensor &(Tensor &, const Scalar &, const Tensor &)
    #   Tensor &(Tensor &, const Tensor &, const Scalar &)
    #   Tensor &(Tensor &, const Tensor &, const Tensor &)

    ##
    # :singleton-method: sinc
    #
    # Odpowiednik torch::special::sinc.
    #   Tensor (const Tensor &)

    ##
    # :singleton-method: sinc_out
    #
    # Odpowiednik torch::special::sinc_out.
    #   Tensor &(Tensor &, const Tensor &)

    ##
    # :singleton-method: softmax
    #
    # Odpowiednik torch::special::softmax.
    #   Tensor (const Tensor &, int64_t, std::optional<ScalarType>)

    ##
    # :singleton-method: spherical_bessel_j0
    #
    # Odpowiednik torch::special::spherical_bessel_j0.
    #   Tensor (const Tensor &)

    ##
    # :singleton-method: spherical_bessel_j0_out
    #
    # Odpowiednik torch::special::spherical_bessel_j0_out.
    #   Tensor &(Tensor &, const Tensor &)

    ##
    # :singleton-method: xlog1py
    #
    # Odpowiednik torch::special::xlog1py.
    #   Tensor (const Scalar &, const Tensor &)
    #   Tensor (const Tensor &, const Scalar &)
    #   Tensor (const Tensor &, const Tensor &)

    ##
    # :singleton-method: xlog1py_out
    #
    # Odpowiednik torch::special::xlog1py_out.
    #   Tensor &(Tensor &, const Scalar &, const Tensor &)
    #   Tensor &(Tensor &, const Tensor &, const Scalar &)
    #   Tensor &(Tensor &, const Tensor &, const Tensor &)

    ##
    # :singleton-method: xlogy
    #
    # Odpowiednik torch::special::xlogy.
    #   Tensor (const Scalar &, const Tensor &)
    #   Tensor (const Tensor &, const Scalar &)
    #   Tensor (const Tensor &, const Tensor &)

    ##
    # :singleton-method: xlogy_out
    #
    # Odpowiednik torch::special::xlogy_out.
    #   Tensor &(Tensor &, const Scalar &, const Tensor &)
    #   Tensor &(Tensor &, const Tensor &, const Scalar &)
    #   Tensor &(Tensor &, const Tensor &, const Tensor &)

    ##
    # :singleton-method: zeta
    #
    # Odpowiednik torch::special::zeta.
    #   Tensor (const Scalar &, const Tensor &)
    #   Tensor (const Tensor &, const Scalar &)
    #   Tensor (const Tensor &, const Tensor &)

    ##
    # :singleton-method: zeta_out
    #
    # Odpowiednik torch::special::zeta_out.
    #   Tensor &(Tensor &, const Scalar &, const Tensor &)
    #   Tensor &(Tensor &, const Tensor &, const Scalar &)
    #   Tensor &(Tensor &, const Tensor &, const Tensor &)
  end
end
# rubocop:enable Lint/EmptyClass
