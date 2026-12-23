# frozen_string_literal: true

# Ruby MSVC ładuje native.so przez LoadLibraryW. Zachowaj katalog DLL
# w PATH również dla opóźnionego ładowania zależności LibTorch.
if RUBY_PLATFORM.include?('mswin') && ENV.key?('LIBTORCH')
  dll_dir = File.realpath(File.join(ENV.fetch('LIBTORCH'), 'lib'))
  ENV['PATH'] = ([dll_dir] + ENV.fetch('PATH', '').split(';')).uniq.join(';')
end

require 'rbtorch_ai/native'
require_relative 'rbtorch_ai/autograd'
require_relative 'rbtorch_ai/types'
require_relative 'rbtorch_ai/numbers'
require_relative 'rbtorch_ai/float32'
require_relative 'rbtorch_ai/value_types'
require_relative 'rbtorch_ai/lifetime'
require_relative 'rbtorch_ai/registry'
require_relative 'rbtorch_ai/tuple'
require_relative 'rbtorch_ai/complex_coercion'
require_relative 'rbtorch_ai/utilities'
require_relative 'rbtorch_ai/references'
require_relative 'rbtorch_ai/functions'
require_relative 'rbtorch_ai/accounting'
require_relative 'rbtorch_ai/ownership'
require_relative 'rbtorch_ai/synchronization'
require_relative 'rbtorch_ai/implemented'
require_relative 'rbtorch_ai/c10_additions'
require_relative 'rbtorch_ai/dispatch_adapters'
require_relative 'rbtorch_ai/sequence_adapters'
require_relative 'rbtorch_ai/list_positions'
require_relative 'rbtorch_ai/tensor_impl'
require_relative 'rbtorch_ai/c10_values'
require_relative 'rbtorch_ai/modules'
require_relative 'rbtorch_ai/optim'
require_relative 'rbtorch_ai/data'
require_relative 'rbtorch_ai/serialize'
require_relative 'rbtorch_ai/nn'
require_relative 'rbtorch_ai/ordered_dict'
require_relative 'rbtorch_ai/library'
require_relative 'rbtorch_ai/operator_registration'
require_relative 'rbtorch_ai/value_adapters'
require_relative 'rbtorch_ai/stable'
require_relative 'rbtorch_ai/meta'
require_relative 'rbtorch_ai/frontend'
require_relative 'rbtorch_ai/tensor_access'
require_relative 'rbtorch_ai/inputs'
require_relative 'rbtorch_ai/jit'
require_relative 'rbtorch_ai/extensions'
require_relative 'rbtorch_ai/tidy'

# Wiązania LibTorch. Rozmiary podaj jako tablicę liczb całkowitych.
#
#   RbTorchAI.ones([2, 3]).sum.item # => 6.0
module RbTorchAI
  ##
  # :singleton-method: from_blob
  # :call-seq:
  #   from_blob(values, shape) -> Tensor
  #
  # Tworzy tensor CPU z kopii płaskiej tablicy liczb w buforze float32.

  ##
  # :singleton-method: for_blob
  # :call-seq:
  #   for_blob(values, shape) -> TensorMaker
  #
  # Kopiuje liczby do bufora float32 zachowywanego przez TensorMaker i tensory.

  ##
  # :singleton-method: gvl_threshold
  # :call-seq:
  #   gvl_threshold -> Integer lub nil
  #
  # Liczba elementów tensorów, od której operacje LibTorch zwalniają GVL. nil oznacza, że nigdy.

  ##
  # :singleton-method: gvl_threshold=
  # :call-seq:
  #   gvl_threshold = elements
  #
  # Ustawia próg zwalniania GVL dla całego procesu: Integer nie mniejszy niż 0 albo nil.

  # Odpowiednik at::TensorMaker dla bufora utworzonego przez RbTorchAI.for_blob.
  class TensorMaker
    ##
    # :method: make_tensor
    # :call-seq:
    #   make_tensor -> Tensor
    #
    # Zwraca tensor współdzielący pamięć bufora.
  end

  # Tensor przechowywany przez LibTorch. Utwórz go przez RbTorchAI.ones lub RbTorchAI.zeros.
  class Tensor
    ##
    # :method: sizes
    # :call-seq:
    #   sizes() -> Array
    #
    # Wywołuje at::Tensor::sizes().

    ##
    # :method: item
    # :call-seq:
    #   item() -> Integer, Float, Complex lub true/false
    #
    # Wywołuje at::Tensor::item().

    ##
    # :singleton-method: new
    # :call-seq:
    #   new() -> Tensor
    #   new(other) -> Tensor
    #
    # Bez argumentu tworzy niezdefiniowany tensor. Kopia współdzieli dane z other.

    ##
    # :method: dim
    # :call-seq:
    #   dim
    #
    # Liczba wymiarów tensora.

    ##
    # :method: strides
    # :call-seq:
    #   strides
    #
    # Kroki w elementach dla kolejnych wymiarów.

    ##
    # :method: contiguous
    # :call-seq:
    #   contiguous(format = :contiguous)
    #
    # Zwraca tensor o zadanym formacie pamięci.

    ##
    # :method: device
    # :call-seq:
    #   device
    #
    # Nazwa urządzenia, np. "cpu".

    ##
    # :method: is_cpu
    # :call-seq:
    #   is_cpu
    #
    # Czy tensor znajduje się na CPU?

    ##
    # :method: scalar_type
    # :call-seq:
    #   scalar_type
    #
    # Typ elementów jako symbol, np. :float32.

    ##
    # :method: layout
    # :call-seq:
    #   layout
    #
    # Układ danych jako symbol, np. :strided.

    ##
    # :method: data_ptr
    # :call-seq:
    #   data_ptr
    #
    # Adres pierwszego elementu w pamięci. Zmiana bufora może go unieważnić.

    ##
    # :method: requires_grad
    # :call-seq:
    #   requires_grad
    #
    # Czy autograd śledzi operacje na tensorze?

    ##
    # :method: requires_grad_
    # :call-seq:
    #   requires_grad_(enabled = true)
    #
    # Zmienia flagę śledzenia gradientów i zwraca ten sam tensor.

    ##
    # :method: register_hook
    # :call-seq:
    #   register_hook { |gradient| ... }
    #
    # Rejestruje blok zwracający tensor lub nil. Zwraca identyfikator. Blok wymaga GVL i żywego obiektu Ruby.
  end
end
require_relative 'rbtorch_ai/completion'
require_relative 'rbtorch_ai/runtime_adapters'
require_relative 'rbtorch_ai/notifications'
require_relative 'rbtorch_ai/registration_listener'
require_relative 'rbtorch_ai/aten_adapters'
require_relative 'rbtorch_ai/dispatch_rules'
