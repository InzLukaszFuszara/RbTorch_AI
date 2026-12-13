# frozen_string_literal: true

require 'rbtorch_ai/native'

# Wiązania LibTorch. Rozmiary podaj jako tablicę liczb całkowitych.
#
#   RbTorchAI.ones([2, 3]).sum.item # => 6.0
module RbTorchAI
  ##
  # :singleton-method: ones
  # :call-seq:
  #   ones(shape) -> Tensor
  #
  # Tworzy tensor wypełniony jedynkami.

  ##
  # :singleton-method: zeros
  # :call-seq:
  #   zeros(shape) -> Tensor
  #
  # Tworzy tensor wypełniony zerami.

  # Tensor przechowywany przez LibTorch. Utwórz go przez RbTorchAI.ones lub RbTorchAI.zeros.
  class Tensor
