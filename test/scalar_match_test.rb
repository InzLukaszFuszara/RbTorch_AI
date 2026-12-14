# frozen_string_literal: true

require 'minitest/autorun'
require 'rbtorch_ai'

# Wybór przeciążenia Scalar::equal i predykaty widoku Ruby.
class ScalarMatchTest < Minitest::Test
  Ref = RbTorchAI::C10::ArrayRef
  Scalar = RbTorchAI::Scalar

  def test_boolean
    assert Scalar.new(true).equal(true)
    refute Scalar.new(1).equal(true)
  end

  def test_numbers
    assert Scalar.new(2.0).equal(2)
    assert Scalar.new(2).equal(2.0)
    assert Scalar.new(Complex(2, 1)).equal(Complex(2, 1))
    refute Scalar.new(Complex(2, 1)).equal(2)
  end

  def test_short_circuit
    values = Ref.new([2, 3, nil])
    refute values.all_match(&:even?)
    assert_equal 3, values[1]
    assert_raises(IndexError) { values[-1] }
    assert_raises(ArgumentError) { values.all_match }
    assert(Ref.new.all_match { flunk })
  end
end
