# frozen_string_literal: true

require_relative '../rbtorch_ai'

begin
  require 'numo/narray'
rescue LoadError => e
  raise unless e.path == 'numo/narray'

  raise LoadError, 'rbtorch_ai/numo requires Numo::NArray: gem install numo-narray-alt', cause: e
end

# Wymiana danych z Numo::NArray. Obsługę włącza require 'rbtorch_ai/numo'.
# To rozszerzenie gema, a nie część PyTorch C++ API.
module RbTorchAI
  # Odpowiedniki typów Numo i Tensor.
  module NumoTypes # :nodoc:
    DTYPES = {
      Numo::SFloat => :float32, Numo::DFloat => :float64,
      Numo::Int8 => :int8, Numo::Int16 => :int16, Numo::Int32 => :int32, Numo::Int64 => :int64,
      Numo::UInt8 => :uint8, Numo::UInt16 => :uint16, Numo::UInt32 => :uint32, Numo::UInt64 => :uint64,
      Numo::SComplex => :complex64, Numo::DComplex => :complex128, Numo::Bit => :bool
    }.freeze
    CLASSES = DTYPES.invert.freeze

    def self.dtype(narray)
      raise TypeError, "Expected Numo::NArray, got #{narray.class}" unless narray.is_a?(Numo::NArray)

      _, dtype = DTYPES.find { |type, _| narray.is_a?(type) }
      dtype || raise(TypeError, "#{narray.class} has no tensor dtype; cast it first, e.g. Numo::DFloat.cast(narray)")
    end

    def self.narray_class(tensor)
      dtype = tensor.scalar_type
      CLASSES[dtype] || raise(TypeError, "Numo has no type for #{dtype}; pass dtype:, e.g. dtype: :float32")
    end
  end
  private_constant :NumoTypes

  # RbTorchAI.tensor przyjmuje też Numo::NArray.
  module NumoFactory # :nodoc:
    def tensor(data, dtype: nil, device: nil, requires_grad: false)
      return super unless data.is_a?(Numo::NArray)

      from_numo(data, dtype: dtype, device: device).requires_grad_(requires_grad)
    end
  end
  private_constant :NumoFactory

  class << self
    prepend NumoFactory

    # Tworzy tensor z kopią danych Numo::NArray, o tym samym kształcie i typie.
    # +dtype+ zmienia typ, a +device+ urządzenie wyniku. Widoki Numo są kopiowane
    # w kolejności wierszowej. Numo::RObject zgłasza TypeError.
    #
    #   RbTorchAI.from_numo(Numo::SFloat[[1, 2], [3, 4]], dtype: :float64)
    def from_numo(narray, dtype: nil, device: nil)
      source = NumoTypes.dtype(narray)
      narray = narray.to_host unless narray.host_order?
      # Kopia widoku: numo-narray 0.9.2 gubi przesunięcie bitowe w Bit#to_binary.
      return _tensor_from_bits(narray.dup.to_binary, narray.shape, dtype, device) if source == :bool

      _tensor_from_bytes(narray.to_binary, narray.shape, source, dtype, device)
    end

    private

    # Napis nie jest zamrożony, więc Numo kopiuje dane i nie wskazuje pamięci napisu.
    def _tensor_to_numo(tensor)
      type = NumoTypes.narray_class(tensor)
      type.from_binary(type == Numo::Bit ? _tensor_to_bits(tensor) : _tensor_to_bytes(tensor), tensor.sizes)
    end
  end

  # Eksport do Numo.
  class Tensor
    # Zwraca kopię danych jako Numo::NArray o tym samym kształcie i typie.
    # Wymaga gęstego tensora CPU bez śledzenia gradientu. Typy bez odpowiednika
    # w Numo (np. float16 i bfloat16) wymagają +dtype+.
    #
    #   RbTorchAI.ones([2, 3]).to_numo # Numo::SFloat, kształt [2, 3]
    def to_numo(dtype: nil)
      raise ArgumentError, 'Tensor requires grad; call detach first' if requires_grad
      raise ArgumentError, "Expected a strided tensor, got #{layout}; call to_dense first" unless layout == :strided
      raise ArgumentError, "Expected a CPU tensor, got #{device}; call cpu first" unless is_cpu

      RbTorchAI.send(:_tensor_to_numo, dtype ? to(dtype) : self)
    end
  end
end
