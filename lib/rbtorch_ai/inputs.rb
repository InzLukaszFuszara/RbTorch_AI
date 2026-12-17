# frozen_string_literal: true

# Tworzenie tensorów.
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
