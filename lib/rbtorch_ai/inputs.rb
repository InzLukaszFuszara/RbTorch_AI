# frozen_string_literal: true

# Tworzenie tensorów i obsługa modeli TorchScript.
module RbTorchAI
  # Tworzy tensor ze skalara lub prostokątnej tablicy jednego typu.
  # Dopuszczalne elementy to Integer, Float, Complex i wartości logiczne.
  #
  #   RbTorchAI.tensor([[1, 2], [3, 4]], dtype: :float64)
  def self.tensor(data, dtype: nil, device: nil, requires_grad: false)
    _tensor(data, dtype, device, requires_grad)
  end

  # Operacje z lewym argumentem liczbowym.
  class Tensor
    # Protokół Ruby dla działań z liczbą po lewej stronie, np. 3 - tensor.
    def coerce(number)
      [Scalar.new(number), self]
    end
  end

  # Obsługa archiwów TorchScript.
  module Jit
    # Wczytuje zaufany model z pliku lub strumienia binarnego.
    # Archiwa obcego pochodzenia mogą zawierać niebezpieczny kod.
    def self.load(source, device: nil, load_debug_files: true)
      stream = source.respond_to?(:read)
      data = stream ? source.read : source
      raise TypeError, 'Expected a path or binary stream' unless data.is_a?(String)

      _load_script(data, device, stream, load_debug_files)
    end

    # Moduł TorchScript z metodami zdefiniowanymi w jit.cpp.
    class Module # rubocop:disable Lint/EmptyClass
      ##
      # :method: forward
      # :call-seq:
      #   forward(*inputs)
      #
      # Odpowiednik torch::jit::Module::forward.

      ##
      # :method: train
      # :call-seq:
      #   train(enabled = true)
      #
      # Odpowiednik torch::jit::Module::train.

      ##
      # :method: eval
      # :call-seq:
      #   eval()
      #
      # Odpowiednik torch::jit::Module::eval.

      ##
      # :method: is_training
      # :call-seq:
      #   is_training()
      #
      # Odpowiednik torch::jit::Module::is_training.

      ##
      # :method: parameters
      # :call-seq:
      #   parameters(recurse = true)
      #
      # Odpowiednik torch::jit::Module::parameters.

      ##
      # :method: buffers
      # :call-seq:
      #   buffers(recurse = true)
      #
      # Odpowiednik torch::jit::Module::buffers.

      ##
      # :method: save
      # :call-seq:
      #   save(path)
      #
      # Odpowiednik torch::jit::Module::save.
    end
  end

  # Operatory natywne zdefiniowane w inputs.cpp.
  class Scalar # rubocop:disable Lint/EmptyClass
    ##
    # :method: +
    # :call-seq:
    #   +(tensor)
    #
    # Odpowiednik at::operator+.

    ##
    # :method: -
    # :call-seq:
    #   -(tensor)
    #
    # Odpowiednik at::operator-.

    ##
    # :method: *
    # :call-seq:
    #   *(tensor)
    #
    # Odpowiednik at::operator*.

    ##
    # :method: /
    # :call-seq:
    #   /(tensor)
    #
    # Odpowiednik at::operator/.

    ##
    # :method: %
    # :call-seq:
    #   %(tensor)
    #
    # Odpowiednik at::operator%.

    ##
    # :method: &
    # :call-seq:
    #   &(tensor)
    #
    # Odpowiednik at::operator&.

    ##
    # :method: |
    # :call-seq:
    #   |(tensor)
    #
    # Odpowiednik at::operator|.

    ##
    # :method: ^
    # :call-seq:
    #   ^(tensor)
    #
    # Odpowiednik at::operator^.

    ##
    # :method: <
    # :call-seq:
    #   <(tensor)
    #
    # Odpowiednik at::operator<.

    ##
    # :method: >
    # :call-seq:
    #   >(tensor)
    #
    # Odpowiednik at::operator>.

    ##
    # :method: <=
    # :call-seq:
    #   <=(tensor)
    #
    # Odpowiednik at::operator<=.

    ##
    # :method: >=
    # :call-seq:
    #   >=(tensor)
    #
    # Odpowiednik at::operator>=.

    ##
    # :method: eq
    # :call-seq:
    #   eq(tensor)
    #
    # Odpowiednik at::operator==.

    ##
    # :method: ne
    # :call-seq:
    #   ne(tensor)
    #
    # Odpowiednik at::operator!=.
  end

  # Funkcje torch::cuda.
  module Cuda
    ##
    # :singleton-method: is_available
    # :call-seq:
    #   is_available()
    #
    # Odpowiednik torch::cuda::is_available.

    ##
    # :singleton-method: cudnn_is_available
    # :call-seq:
    #   cudnn_is_available()
    #
    # Odpowiednik torch::cuda::cudnn_is_available.

    ##
    # :singleton-method: manual_seed
    # :call-seq:
    #   manual_seed(seed)
    #
    # Odpowiednik torch::cuda::manual_seed.

    ##
    # :singleton-method: manual_seed_all
    # :call-seq:
    #   manual_seed_all(seed)
    #
    # Odpowiednik torch::cuda::manual_seed_all.

    ##
    # :singleton-method: synchronize
    # :call-seq:
    #   synchronize(device_index = -1)
    #
    # Odpowiednik torch::cuda::synchronize.
  end
end
