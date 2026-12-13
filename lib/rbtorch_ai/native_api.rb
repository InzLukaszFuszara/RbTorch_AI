# frozen_string_literal: true

# Deklaracje RDoc klas zaimplementowanych w C++.
# rubocop:disable Lint/EmptyClass
# RbTorchAI w LibTorch.
module RbTorchAI
  # C10 w LibTorch.
  module C10
    # Device w LibTorch.
    class Device
      ##
      # :singleton-method: new
      #
      # Odpowiednik c10::Device::Device.

      ##
      # :method: has_index
      #
      # Odpowiednik c10::Device::has_index.

      ##
      # :method: index
      #
      # Odpowiednik c10::Device::index.

      ##
      # :method: is_cpu
      #
      # Odpowiednik c10::Device::is_cpu.

      ##
      # :method: is_hip
      #
      # Odpowiednik c10::Device::is_hip.

      ##
      # :method: is_hpu
      #
      # Odpowiednik c10::Device::is_hpu.

      ##
      # :method: is_ipu
      #
      # Odpowiednik c10::Device::is_ipu.

      ##
      # :method: is_lazy
      #
      # Odpowiednik c10::Device::is_lazy.

      ##
      # :method: is_maia
      #
      # Odpowiednik c10::Device::is_maia.

      ##
      # :method: is_meta
      #
      # Odpowiednik c10::Device::is_meta.

      ##
      # :method: is_metal
      #
      # Odpowiednik c10::Device::is_metal.

      ##
      # :method: is_mps
      #
      # Odpowiednik c10::Device::is_mps.

      ##
      # :method: is_mtia
      #
      # Odpowiednik c10::Device::is_mtia.

      ##
      # :method: is_privateuseone
      #
      # Odpowiednik c10::Device::is_privateuseone.

      ##
      # :method: is_ve
      #
      # Odpowiednik c10::Device::is_ve.

      ##
      # :method: is_vulkan
      #
      # Odpowiednik c10::Device::is_vulkan.

      ##
      # :method: is_xla
      #
      # Odpowiednik c10::Device::is_xla.

      ##
      # :method: !=
      #
      # Odpowiednik c10::Device::operator!=.

      ##
      # :method: ==
      #
      # Odpowiednik c10::Device::operator==.

      ##
      # :method: set_index
      #
      # Odpowiednik c10::Device::set_index.

      ##
      # :method: str
      #
      # Odpowiednik c10::Device::str.

      ##
      # :method: supports_as_strided
      #
      # Odpowiednik c10::Device::supports_as_strided.

      ##
      # :method: type
      #
      # Odpowiednik c10::Device::type.

      ##
      # :method: is_cuda
      #
      # Sprawdza typ CUDA bez inicjalizowania akceleratora.
    end

    # DeviceGuard w LibTorch.
    class DeviceGuard
      ##
      # :singleton-method: new
      #
      # Wykonuje blok w tym trybie i przywraca poprzedni stan także po wyjątku.

      ##
      # :method: current_device
      #
      # Odpowiednik c10::DeviceGuard::current_device.

      ##
      # :method: original_device
      #
      # Odpowiednik c10::DeviceGuard::original_device.

      ##
      # :method: reset_device
      #
      # Odpowiednik c10::DeviceGuard::reset_device.

      ##
      # :method: set_index
      #
      # Odpowiednik c10::DeviceGuard::set_index.

      ##
      # :method: close
      #
      # Kończy działanie obiektu w bieżącym zakresie.
    end

    # OptionalDeviceGuard w LibTorch.
    class OptionalDeviceGuard
      ##
      # :singleton-method: new
      #
      # Wykonuje blok w tym trybie i przywraca poprzedni stan także po wyjątku.

      ##
      # :method: current_device
      #
      # Odpowiednik c10::OptionalDeviceGuard::current_device.

      ##
      # :method: original_device
      #
      # Odpowiednik c10::OptionalDeviceGuard::original_device.

      ##
      # :method: reset_device
      #
      # Odpowiednik c10::OptionalDeviceGuard::reset_device.

      ##
      # :method: close
      #
      # Kończy działanie obiektu w bieżącym zakresie.
    end

    # Cuda w LibTorch.
    module Cuda
      ##
      # :singleton-method: get_default_cuda_stream
      #
      # Zwraca domyślny strumień dla indeksu urządzenia CUDA.

      # CUDAGuard w LibTorch.
      class CUDAGuard
        ##
        # :singleton-method: new
        #
        # Wykonuje blok w tym trybie i przywraca poprzedni stan także po wyjątku.

        ##
        # :method: current_device
        #
        # Odpowiednik c10::cuda::CUDAGuard::current_device.

        ##
        # :method: original_device
        #
        # Odpowiednik c10::cuda::CUDAGuard::original_device.

        ##
        # :method: reset_device
        #
        # Odpowiednik c10::cuda::CUDAGuard::reset_device.

        ##
        # :method: set_device
        #
        # Odpowiednik c10::cuda::CUDAGuard::set_device.

        ##
        # :method: set_index
        #
        # Odpowiednik c10::cuda::CUDAGuard::set_index.

        ##
        # :method: close
        #
        # Kończy działanie obiektu w bieżącym zakresie.
      end

      # CUDAMultiStreamGuard w LibTorch.
      class CUDAMultiStreamGuard
        ##
        # :singleton-method: new
        #
        # Wykonuje blok w tym trybie i przywraca poprzedni stan także po wyjątku.

        ##
        # :method: close
        #
        # Kończy działanie obiektu w bieżącym zakresie.
      end

      # CUDAStreamGuard w LibTorch.
      class CUDAStreamGuard
        ##
        # :singleton-method: new
        #
        # Wykonuje blok w tym trybie i przywraca poprzedni stan także po wyjątku.

        ##
        # :method: current_device
        #
        # Odpowiednik c10::cuda::CUDAStreamGuard::current_device.

        ##
        # :method: current_stream
        #
        # Odpowiednik c10::cuda::CUDAStreamGuard::current_stream.

        ##
        # :method: original_device
        #
        # Odpowiednik c10::cuda::CUDAStreamGuard::original_device.

        ##
        # :method: original_stream
        #
        # Odpowiednik c10::cuda::CUDAStreamGuard::original_stream.

        ##
        # :method: reset_stream
        #
        # Odpowiednik c10::cuda::CUDAStreamGuard::reset_stream.

        ##
        # :method: close
        #
        # Kończy działanie obiektu w bieżącym zakresie.
      end

      # OptionalCUDAGuard w LibTorch.
      class OptionalCUDAGuard
        ##
        # :singleton-method: new
        #
        # Wykonuje blok w tym trybie i przywraca poprzedni stan także po wyjątku.

        ##
        # :method: current_device
        #
        # Odpowiednik c10::cuda::OptionalCUDAGuard::current_device.

        ##
        # :method: original_device
        #
        # Odpowiednik c10::cuda::OptionalCUDAGuard::original_device.

        ##
        # :method: reset
        #
        # Odpowiednik c10::cuda::OptionalCUDAGuard::reset.

        ##
        # :method: reset_device
        #
        # Odpowiednik c10::cuda::OptionalCUDAGuard::reset_device.

        ##
        # :method: set_device
        #
        # Odpowiednik c10::cuda::OptionalCUDAGuard::set_device.

        ##
        # :method: set_index
        #
        # Odpowiednik c10::cuda::OptionalCUDAGuard::set_index.

        ##
        # :method: close
        #
        # Kończy działanie obiektu w bieżącym zakresie.
      end

      # OptionalCUDAStreamGuard w LibTorch.
      class OptionalCUDAStreamGuard
        ##
        # :singleton-method: new
        #
        # Wykonuje blok w tym trybie i przywraca poprzedni stan także po wyjątku.

        ##
        # :method: current_stream
        #
        # Odpowiednik c10::cuda::OptionalCUDAStreamGuard::current_stream.

        ##
        # :method: original_stream
        #
        # Odpowiednik c10::cuda::OptionalCUDAStreamGuard::original_stream.

        ##
        # :method: reset
        #
        # Odpowiednik c10::cuda::OptionalCUDAStreamGuard::reset.

        ##
        # :method: reset_stream
        #
        # Odpowiednik c10::cuda::OptionalCUDAStreamGuard::reset_stream.

        ##
        # :method: close
        #
        # Kończy działanie obiektu w bieżącym zakresie.
      end
    end
  end

  # InferenceMode w LibTorch.
  class InferenceMode
    ##
    # :singleton-method: new
    #
    # Wykonuje blok w tym trybie i przywraca poprzedni stan także po wyjątku.

    ##
    # :singleton-method: is_enabled
    #
    # Sprawdza tryb wnioskowania w bieżącym wątku.

    ##
    # :method: close
    #
    # Przywraca poprzedni tryb w bieżącym bloku.
  end

  # NoGradGuard w LibTorch.
  class NoGradGuard
    ##
    # :singleton-method: new
    #
    # Wykonuje blok w tym trybie i przywraca poprzedni stan także po wyjątku.

    ##
    # :method: close
    #
    # Kończy działanie obiektu w bieżącym zakresie.
  end

  # Autograd w LibTorch.
  module Autograd
    # AutogradContext w LibTorch.
    class AutogradContext
      ##
      # :singleton-method: new
      #
      # Odpowiednik torch::autograd::AutogradContext::AutogradContext.

      ##
      # :method: get_and_bump_dirty
      #
      # Odpowiednik torch::autograd::AutogradContext::get_and_bump_dirty.
      # Zwraca adresy TensorImpl jako liczby całkowite.

      ##
      # :method: get_non_differentiable
      #
      # Odpowiednik torch::autograd::AutogradContext::get_non_differentiable.
      # Zwraca adresy TensorImpl jako liczby całkowite.

      ##
      # :method: get_saved_variables
      #
      # Odpowiednik torch::autograd::AutogradContext::get_saved_variables.

      ##
      # :method: mark_dirty
      #
      # Odpowiednik torch::autograd::AutogradContext::mark_dirty.

      ##
      # :method: mark_non_differentiable
      #
      # Odpowiednik torch::autograd::AutogradContext::mark_non_differentiable.

      ##
      # :method: needs_input_grad
      #
      # Sprawdza, czy wejście o podanym indeksie wymaga gradientu.

      ##
      # :method: save_for_backward
      #
      # Odpowiednik torch::autograd::AutogradContext::save_for_backward.

      ##
      # :method: set_materialize_grads
      #
      # Odpowiednik torch::autograd::AutogradContext::set_materialize_grads.

      ##
      # :method: close
      #
      # Kończy działanie obiektu w bieżącym zakresie.
    end

    # Function w LibTorch.
    class Function
      ##
      # :singleton-method: apply
      #
      # Wywołuje forward(ctx, inputs) i zwraca tablicę wyników. Podklasa definiuje także backward(ctx, grads).
    end
  end
end

# rubocop:enable Lint/EmptyClass
