# frozen_string_literal: true

require 'minitest/autorun'
require 'rbtorch_ai'

# Wymagania LibTorch 2.8 dla istniejących pól modułu.
class ModuleSlotsTest < Minitest::Test
  C = RbTorchAI::C10

  def test_module_reuses_slot
    mod = C::ClassType.create('example.Layer', nil, true)
    index = mod.add_or_check_attribute('weight', C::TensorType.get, true)
    assert mod.is_parameter(index)
    refute mod.is_buffer(index)
    assert_equal index, mod.add_or_check_attribute('weight', C::TensorType.get, true)
    assert_raises(RuntimeError) { mod.add_or_check_attribute('weight', C::TensorType.get, false) }
  end

  def test_plain_class_rejects_parameter_queries
    klass = C::ClassType.create('example.Config')
    slot = klass.add_or_check_attribute('enabled', C::BoolType.get)
    assert_raises(RuntimeError) { klass.is_buffer(slot) }
    assert_raises(RuntimeError) { klass.is_parameter(slot) }
    error = assert_raises(RuntimeError) { klass.add_or_check_attribute('enabled', C::StringType.get) }
    assert_includes error.message, 'requires a module'
    assert_equal C::BoolType.get, klass.get_attribute(slot)
  end
end
