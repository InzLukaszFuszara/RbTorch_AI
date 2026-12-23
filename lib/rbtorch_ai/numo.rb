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

    # Powód, dla którego tablica nie może współdzielić pamięci z tensorem, albo nil.
    def self.import_obstacle(narray)
      if narray.is_a?(Numo::Bit) then 'Numo::Bit is packed'
      elsif narray.frozen? then 'the array is frozen'
      elsif !narray.host_order? then 'the array is byte-swapped'
      elsif !narray.contiguous? then 'the view is not contiguous'
      end
    end

    def self.export_obstacle(tensor)
      if tensor.scalar_type == :bool then 'Numo::Bit is packed'
      elsif tensor.is_conj || tensor.is_neg then 'the tensor is a lazy conjugate or negative view'
      elsif !tensor.is_contiguous then 'the tensor is not contiguous'
      end
    end

    def self.check_sharing(obstacle)
      raise ArgumentError, "Cannot share memory: #{obstacle}; use share: false to copy" if obstacle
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
    #
    # Z <tt>share: true</tt> tensor korzysta z pamięci tablicy: zapis po jednej stronie
    # widać po drugiej, a tablica żyje co najmniej tak długo jak tensor. Wymaga ciągłej,
    # niezamrożonej tablicy innej niż Numo::Bit, bez +dtype+ i +device+; w innym przypadku
    # zgłasza ArgumentError. Dopóki tensor istnieje, nie wywołuj na tablicy +free+ ani
    # +store_binary+: zwalniają one pamięć, z której korzysta tensor.
    def from_numo(narray, dtype: nil, device: nil, share: false)
      source = NumoTypes.dtype(narray)
      return _share_numo(narray, source, dtype || device) if share

      narray = narray.to_host unless narray.host_order?
      # Kopia widoku: numo-narray 0.9.2 gubi przesunięcie bitowe w Bit#to_binary.
      return _tensor_from_bits(narray.dup.to_binary, narray.shape, dtype, device) if source == :bool

      _tensor_from_bytes(narray.to_binary, narray.shape, source, dtype, device)
    end

    private

    def _share_numo(narray, source, conversion)
      NumoTypes.check_sharing('dtype: and device: convert the data') if conversion
      NumoTypes.check_sharing(NumoTypes.import_obstacle(narray))
      _tensor_from_numo_memory(narray, narray.shape, source)
    end

    # Numo nie jest właścicielem pamięci zamrożonego napisu i kopiuje ją przed zapisem.
    def _tensor_share_numo(tensor)
      type = NumoTypes.narray_class(tensor)
      NumoTypes.check_sharing(NumoTypes.export_obstacle(tensor))
      narray = type.from_binary(_tensor_memory(tensor), tensor.sizes)
      shared = narray.empty? || _numo_shares?(narray, tensor)
      NumoTypes.check_sharing('this Numo version copies the data') unless shared
      narray
    end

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
    #
    # Z <tt>share: true</tt> tablica czyta pamięć tensora bez kopii i widzi jego zmiany
    # do pierwszego zapisu w tablicy, który tworzy jej własną kopię. Wymaga ciągłego tensora
    # innego niż :bool, bez +dtype+; w innym przypadku zgłasza ArgumentError. Pamięci
    # takiego tensora nie można już powiększyć (resize_), jak po Tensor.numpy() w PyTorch.
    def to_numo(dtype: nil, share: false)
      raise ArgumentError, 'Tensor requires grad; call detach first' if requires_grad
      raise ArgumentError, "Expected a strided tensor, got #{layout}; call to_dense first" unless layout == :strided
      raise ArgumentError, "Expected a CPU tensor, got #{device}; call cpu first" unless is_cpu

      if share
        NumoTypes.check_sharing('dtype: converts the data') if dtype
        return RbTorchAI.send(:_tensor_share_numo, self)
      end
      RbTorchAI.send(:_tensor_to_numo, dtype ? to(dtype) : self)
    end
  end

  module Data
    module Datasets
      # Zbiór przykładów z tablic Numo::NArray (albo tensorów). Wiersz +features+ i element
      # +target+ o tym samym indeksie tworzą Example; bez +target+ powstaje TensorExample.
      # Dane są kopiowane raz, przy tworzeniu zbioru. Z <tt>share: true</tt> zbiór korzysta
      # z pamięci tablic na zasadach RbTorchAI.from_numo.
      #
      #   dataset = RbTorchAI::Data::Datasets::NumoDataset.new(x, y).map(RbTorchAI::Data::Transforms::Stack.new)
      class NumoDataset < Dataset
        # Tensory z danymi; target może być nil.
        attr_reader :features, :target

        # Oba argumenty muszą mieć ten sam pierwszy wymiar.
        def initialize(features, target = nil, share: false)
          super()
          @features, @target = [features, target].map do |data|
            data.is_a?(Numo::NArray) ? RbTorchAI.from_numo(data, share: share) : data
          end
          sizes = [@features, @target].compact.map { |tensor| tensor.sizes.first }
          raise ArgumentError, 'Expected at least one dimension' if sizes.include?(nil)
          raise ArgumentError, "Different numbers of examples: #{sizes.join(' and ')}" if sizes.uniq.size > 1
        end

        # Przykład o indeksie index. Tensory są widokami danych zbioru.
        def get(index)
          raise IndexError, "index #{index} outside of 0...#{size}" unless (0...size).cover?(index)
          return TensorExample.new(features.select(0, index)) if target.nil?

          Example.new(features.select(0, index), target.select(0, index))
        end

        # Wiersze partii.
        def stacked_batch(indices)
          select_rows(indices, features, target) if original_reads?(NumoDataset)
        end

        # Liczba przykładów.
        def size
          features.sizes.first
        end
      end
    end
  end

  $LOADED_FEATURES.grep(%r{/numo/.*narray\.\w+\z}).any? { |path| _numo_library(path) }
end
