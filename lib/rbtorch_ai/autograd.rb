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

    # Uruchamia propagację wsteczną od tego tensora.
    def backward(gradient = nil, retain_graph: nil, create_graph: false, inputs: [])
      seeds = gradient.nil? ? [] : [gradient]
      Autograd.backward([self], grad_tensors: seeds, retain_graph: retain_graph, create_graph: create_graph,
                                inputs: inputs)
    end
  end
end
