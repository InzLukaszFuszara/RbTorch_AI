# frozen_string_literal: true

require 'minitest/autorun'
require 'rbtorch_ai'

# Stos, schemat i wybór implementacji na CPU.
class DispatchBindingsTest < Minitest::Test
  C = RbTorchAI::C10
  Keys = C::DispatchKeySet

  def test_key_masks
    keys = Keys.from_raw_repr(Keys.keys_to_repr([:CPU]))
    assert_equal Keys.new(:CPU), keys
    assert keys.has_backend(:CPU)
    refute keys.remove_backend(:CPU).has_backend(:CPU)
    assert_equal :CPU, keys.begin.deref
    assert_equal keys.end, keys.begin.increment
  end

  def test_backend
    assert_equal :cpu, C.backend_to_device_type(:CPU)
    assert_equal :CPU, C.backend_to_dispatch_key(:CPU)
    assert_equal :strided, C.layout_from_backend(:CPU)
    refute C.is_sparse(:CPU)
    assert_equal 'CPU', C.format_value(:key, :CPU)
  end

  def test_boxed_call
    stack = [C::IValue.new(RbTorchAI.ones([2]))]
    assert_same stack, operator.call_boxed(stack)
    assert_equal(-2, stack.first.to_tensor.sum.item)
  end

  def test_typed_call
    typed = operator.typed
    copy = C::TypedOperatorHandle.new(typed, move: true)
    arg = C::IValue.new(RbTorchAI.ones([3]))
    assert_equal(-3, copy.call(arg).to_tensor.sum.item)
    assert_raises(RuntimeError) { typed.call(arg) }
  end

  def test_schema_defaults
    schema = C::Dispatcher.singleton.find_schema_or_throw('aten::add', 'Tensor').schema
    values = Array.new(2) { C::IValue.new(RbTorchAI.ones([1])) }
    schema.check_and_normalize_inputs(values, [])
    assert_equal 1, values.last.to_int
    assert_equal 3, values.size
  end

  def test_schema_alias
    schema = C::Dispatcher.singleton.find_schema_or_throw('aten::add_', 'Tensor').schema
    argument = C::SchemaArgument.new(:input, 0)
    assert schema.is_mutable(argument)
    assert schema.is_aliasing(argument)
    assert_equal 'self', schema.get_correct_list(argument).first.name
    assert_raises(RuntimeError) { schema.is_aliasing(C::SchemaArgument.new(:input, 99)) }
  end

  def test_kernel
    boxed = C::BoxedKernel.make_fallthrough
    assert boxed.is_fallthrough
    assert C::KernelFunction.make_from_boxed_kernel(boxed).is_valid
    refute C::KernelFunction.new.is_valid
  end

  def test_extractor
    schema = operator.schema
    extractor = C::DispatchKeyExtractor.make(schema)
    tensor = RbTorchAI.ones([1])
    assert_equal extractor.get_dispatch_key_set_unboxed(tensor),
                 extractor.get_dispatch_key_set_boxed([C::IValue.new(tensor)])
  end

  private

  def operator
    C::Dispatcher.real_singleton.find_schema_or_throw('aten::neg', '')
  end
end
