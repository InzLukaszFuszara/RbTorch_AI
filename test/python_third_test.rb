# frozen_string_literal: true

require 'minitest/autorun'
require 'rbtorch_ai'

# Przekazanie obiektu pomiędzy interpreterem a IValue.
class PythonThirdTest < Minitest::Test
  C = RbTorchAI::C10
  S = RbTorchAI::Stable

  def test_python_ownership # rubocop:disable Metrics/AbcSize
    skip unless C.const_defined?(:PyObjectHolder, false)

    value = S.int64_to_pyobject(23)
    owner = C::SafePyObject.new(value)
    assert_raises(ArgumentError) { owner.ptr(value.interpreter_id + 1) }
    holder = C::PyObjectHolder.new(owner.release)
    refute owner.to_bool
    assert_equal '23', holder.to_str
    assert_equal 23, S.int64_from_pyobject(holder.boxed.to_py_object)
    assert_equal '23', holder.boxed.to_py_object_holder.to_str
  end
end
