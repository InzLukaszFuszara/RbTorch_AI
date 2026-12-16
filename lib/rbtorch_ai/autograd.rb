# frozen_string_literal: true

module RbTorchAI
  # Różniczkowanie przez silnik LibTorch. Listy tensorów są tablicami Ruby.
  module Autograd
    # rubocop:disable Metrics/ParameterLists
    # Zwraca pochodne względem inputs bez akumulacji w Tensor#grad.
    # Dla nieużywanego wejścia allow_unused: true pozwala zwrócić nil.
    def self.grad(outputs, inputs, grad_outputs: [], retain_graph: nil, create_graph: false, allow_unused: false)
      _grad(outputs, inputs, grad_outputs, retain_graph, create_graph, allow_unused)
    end

    # rubocop:enable Metrics/ParameterLists

    # Akumuluje gradienty w liściach grafu lub we wskazanych inputs.
    def self.backward(tensors, grad_tensors: [], retain_graph: nil, create_graph: false, inputs: [])
      _backward(tensors, grad_tensors, retain_graph, create_graph, inputs)
    end

    private_class_method :_grad, :_backward
  end

  # Gradient tensora i propagacja wsteczna.
  class Tensor
    ##
    # :method: grad
    #
    # Zwraca zakumulowany gradient lub nil.

    ##
    # :method: register_hook
    # :call-seq:
    #   register_hook { |grad| ... } -> Integer
    #
    # Odpowiednik at::TensorBase::register_hook. Tensor zwrócony z bloku zastępuje gradient,
    # nil go zachowuje. Zwraca klucz dla remove_hook; usunięty hook nie jest wywoływany.
    # Blok może zamykać ten sam tensor: GC zwalnia go razem z tensorem, gdy graf C++
    # nie trzyma już tensora ani jego grad_fn. Graf przed backward trzyma zapisane tensory, więc blok
    # zamykający taki graf żyje do backward, remove_hook lub zwolnienia grafu.

    ##
    # :method: grad_fn
    #
    # Węzeł grafu (RbTorchAI::Autograd::Node lub podklasa) albo nil dla liścia.
    # Ten sam węzeł daje zawsze ten sam obiekt Ruby.

    # Odpowiednik at::Tensor::backward(gradient, retain_graph, create_graph, inputs).
    # inputs: nil oznacza std::nullopt, a tablica tensorów ogranicza akumulację do nich.
    # Silnik działa bez GVL; bloki hooków i funkcji Ruby odzyskują GVL.
    def backward(gradient = nil, retain_graph: nil, create_graph: false, inputs: nil)
      _backward_native(gradient, retain_graph, create_graph, inputs)
    end
  end
end
