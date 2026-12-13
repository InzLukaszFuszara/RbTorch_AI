# frozen_string_literal: true

require 'minitest/autorun'
require 'rbtorch_ai'

# Wymaga wariantu z --enable-python i odpowiadającego mu pakietu torch.
class PythonTest < Minitest::Test
  S = RbTorchAI::Stable

  def setup
    skip 'requires --enable-python' unless S.const_defined?(:PyObject, false)
  end

  { bool: false, int64: 2**59, double: 0.125, string: "Łódź\0test", layout: :strided,
    memory_format: :channels_last, dtype: :float32, device: S::Device.new(:cpu) }.each do |kind, value|
    define_method("test_#{kind}") do
      object = S.public_send("#{kind}_to_pyobject", value)
      assert_instance_of S::PyObject, object
      assert_equal value, S.public_send("#{kind}_from_pyobject", object)
    end
  end

  def test_tensor
    tensor = S.full([2], 7)
    object = S.tensor_to_pyobject(tensor)
    assert S.is_tensor_pyobject(object)
    assert_equal tensor.data_ptr, S.tensor_from_pyobject(object).data_ptr
    refute S.is_tensor_pyobject(S.bool_to_pyobject(true))
  end

  def test_generator
    generator = S::Generator.new(7)
    object = S.generator_to_pyobject(generator)
    assert_equal generator.get, S.generator_from_pyobject(object).get
  end

  def test_mismatch
    assert_raises(TypeError) { S.bool_from_pyobject(S.string_to_pyobject('true')) }
  end
end
