# frozen_string_literal: true

require 'rbtorch_ai/native'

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
    # :method: sum
    # :call-seq:
    #   sum() -> Tensor
    #
    # Wywołuje at::Tensor::sum().

    ##
    # :method: mean
    # :call-seq:
    #   mean() -> Tensor
    #
    # Wywołuje at::Tensor::mean().

    ##
    # :method: abs
    # :call-seq:
    #   abs() -> Tensor
    #
    # Wywołuje at::Tensor::abs().

    ##
    # :method: neg
    # :call-seq:
    #   neg() -> Tensor
    #
    # Wywołuje at::Tensor::neg().

    ##
    # :method: sqrt
    # :call-seq:
    #   sqrt() -> Tensor
    #
    # Wywołuje at::Tensor::sqrt().

    ##
    # :method: square
    # :call-seq:
    #   square() -> Tensor
    #
    # Wywołuje at::Tensor::square().

    ##
    # :method: exp
    # :call-seq:
    #   exp() -> Tensor
    #
    # Wywołuje at::Tensor::exp().

    ##
    # :method: log
    # :call-seq:
    #   log() -> Tensor
    #
    # Wywołuje at::Tensor::log().

    ##
    # :method: sin
    # :call-seq:
    #   sin() -> Tensor
    #
    # Wywołuje at::Tensor::sin().

    ##
    # :method: cos
    # :call-seq:
    #   cos() -> Tensor
    #
    # Wywołuje at::Tensor::cos().

    ##
    # :method: tan
    # :call-seq:
    #   tan() -> Tensor
    #
    # Wywołuje at::Tensor::tan().

    ##
    # :method: tanh
    # :call-seq:
    #   tanh() -> Tensor
    #
    # Wywołuje at::Tensor::tanh().

    ##
    # :method: sigmoid
    # :call-seq:
    #   sigmoid() -> Tensor
    #
    # Wywołuje at::Tensor::sigmoid().

    ##
    # :method: relu
    # :call-seq:
    #   relu() -> Tensor
    #
    # Wywołuje at::Tensor::relu().

    ##
    # :method: floor
    # :call-seq:
    #   floor() -> Tensor
    #
    # Wywołuje at::Tensor::floor().

    ##
    # :method: ceil
    # :call-seq:
    #   ceil() -> Tensor
    #
    # Wywołuje at::Tensor::ceil().

    ##
    # :method: round
    # :call-seq:
    #   round() -> Tensor
    #
    # Wywołuje at::Tensor::round().

    ##
    # :method: reciprocal
    # :call-seq:
    #   reciprocal() -> Tensor
    #
    # Wywołuje at::Tensor::reciprocal().

    ##
    # :method: rsqrt
    # :call-seq:
    #   rsqrt() -> Tensor
    #
    # Wywołuje at::Tensor::rsqrt().

    ##
    # :method: sign
    # :call-seq:
    #   sign() -> Tensor
    #
    # Wywołuje at::Tensor::sign().

    ##
    # :method: clone
    # :call-seq:
    #   clone() -> Tensor
    #
    # Wywołuje at::Tensor::clone().

    ##
    # :method: detach
    # :call-seq:
    #   detach() -> Tensor
    #
    # Wywołuje at::Tensor::detach().

    ##
    # :method: squeeze
    # :call-seq:
    #   squeeze() -> Tensor
    #
    # Wywołuje at::Tensor::squeeze().

    ##
    # :method: flatten
    # :call-seq:
    #   flatten() -> Tensor
    #
    # Wywołuje at::Tensor::flatten().

    ##
    # :method: prod
    # :call-seq:
    #   prod() -> Tensor
    #
    # Wywołuje at::Tensor::prod().

    ##
    # :method: max
    # :call-seq:
    #   max() -> Tensor
    #
    # Wywołuje at::Tensor::max().

    ##
    # :method: min
    # :call-seq:
    #   min() -> Tensor
    #
    # Wywołuje at::Tensor::min().

    ##
    # :method: add
    # :call-seq:
    #   add(other) -> Tensor
    #
    # Wywołuje at::Tensor::add(other).

    ##
    # :method: sub
    # :call-seq:
    #   sub(other) -> Tensor
    #
    # Wywołuje at::Tensor::sub(other).

    ##
    # :method: mul
    # :call-seq:
    #   mul(other) -> Tensor
    #
    # Wywołuje at::Tensor::mul(other).

    ##
    # :method: div
    # :call-seq:
    #   div(other) -> Tensor
    #
    # Wywołuje at::Tensor::div(other).

    ##
    # :method: matmul
    # :call-seq:
    #   matmul(other) -> Tensor
    #
    # Wywołuje at::Tensor::matmul(other).

    ##
    # :method: pow
    # :call-seq:
    #   pow(other) -> Tensor
    #
    # Wywołuje at::Tensor::pow(other).

    ##
    # :method: maximum
    # :call-seq:
    #   maximum(other) -> Tensor
    #
    # Wywołuje at::Tensor::maximum(other).

    ##
    # :method: minimum
    # :call-seq:
    #   minimum(other) -> Tensor
    #
    # Wywołuje at::Tensor::minimum(other).
  end
end
