# frozen_string_literal: true

require_relative '../rbtorch_ai'

# Wymiana danych w postaci bajtów, np. z biblioteką C, plikiem albo wiadomością ROS 2.
# Obsługę włącza require 'rbtorch_ai/bytes'. To rozszerzenie gema, a nie część PyTorch C++ API.
module RbTorchAI
  # Tworzy tensor o kształcie +shape+ z kopią elementów typu +source+ zapisanych w napisie +data+:
  # wierszami, bez przerw, w kolejności bajtów procesora. +dtype+ zmienia typ, a +device+ urządzenie
  # wyniku. Inna długość napisu niż wynikająca z kształtu i typu zgłasza RuntimeError.
  #
  # Z <tt>share: true</tt> tensor korzysta z pamięci napisu, bez kopiowania. Napis zostaje zamrożony i żyje tak długo
  # jak tensor. Taki tensor służy do odczytu: zmiana w miejscu zmieni też napis i jego kopie (+dup+ współdzieli bajty).
  # Fragment dłuższego napisu może nie mieć wyrównania wymaganego przez typ, co zgłasza RuntimeError.
  # Jeśli +dtype+ lub +device+ wymaga konwersji, wynik jest zwykłą kopią.
  #
  #   RbTorchAI.from_bytes([1.0, 2.0].pack('d*'), [2], :float64, dtype: :float32)
  #   RbTorchAI.from_bytes(File.binread('obrazy.bin'), [1000, 784], :uint8, share: true)
  def self.from_bytes(data, shape, source = :float32, dtype: nil, device: nil, share: false) # rubocop:disable Metrics/ParameterLists
    if share
      tensor = _tensor_from_shared_bytes(data, shape, source)
      return dtype || device ? tensor.to(device || 'cpu', dtype || tensor.scalar_type) : tensor
    end

    _tensor_from_bytes(data, shape, source, dtype, device)
  end

  # Eksport do bajtów.
  class Tensor
    # Zwraca kopię elementów jako napis binarny w układzie opisanym przy RbTorchAI.from_bytes.
    # Wymaga gęstego tensora CPU bez śledzenia gradientu. +dtype+ zmienia typ elementów.
    #
    #   RbTorchAI.ones([2]).to_bytes.unpack('f*') # => [1.0, 1.0]
    def to_bytes(dtype: nil)
      raise ArgumentError, 'Tensor requires grad; call detach first' if requires_grad
      raise ArgumentError, "Expected a strided tensor, got #{layout}; call to_dense first" unless layout == :strided
      raise ArgumentError, "Expected a CPU tensor, got #{device}; call cpu first" unless is_cpu

      RbTorchAI.send(:_tensor_to_bytes, dtype ? to(dtype) : self)
    end
  end
end
