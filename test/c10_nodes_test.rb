# frozen_string_literal: true

require 'minitest/autorun'
require 'rbtorch_ai'

# Węzły c10 i ich typy po konwersji do IValue.
class C10NodesTest < Minitest::Test
  C = RbTorchAI::C10
  Box = C::IValue

  def test_nested_dimension
    node = C::NestedIntSymNodeImpl.new(12, 3)
    dim = C::SymInt.new(node)
    assert dim.is_symbolic
    assert_nil dim.maybe_as_int
    assert_raises(RuntimeError) { dim.expect_int }
    restored = Box.new(dim).to_sym_int.to_sym_node
    check_nested(restored)
  end

  def check_nested(restored)
    assert restored.is_nested_int
    assert_equal 12, restored.nested_int
    assert_equal 3, restored.nested_int_coeff
  end

  def test_constants
    node = C::NestedIntSymNodeImpl.new(4, 1).wrap_int(-7)
    assert node.is_constant
    assert_nil node.constant_bool
    assert_equal(-7, C::SymInt.new(node).maybe_as_int)
    flag = C::SymBool.new(C::ConstantSymNodeImpl.new(false))
    assert_equal false, flag.maybe_as_bool
    assert_equal false, flag.to_sym_node_impl.constant_bool
  end

  def test_invalid_nodes
    assert_raises(TypeError) { C::SymInt.new(C::ConstantSymNodeImpl.new(true)) }
    assert_raises(RuntimeError) { C::SymInt.new(2).to_sym_node }
    assert_raises(RuntimeError) { C::NestedIntSymNodeImpl.new(1, 0) }
  end

  def test_symbolic_vector
    box = Box.new([3, -5])
    assert_equal [3, -5], box.to_sym_int_vector.map(&:expect_int)
    assert_equal [3, -5], box.to_dim_vector
    assert_equal 0.125, Box.new(0.125).to_sym_float.expect_float
    assert Box.new(true).to_sym_bool.expect_bool
  end

  def test_optional_tensors
    box = Box.new([nil, RbTorchAI.ones([3]), nil])
    assert box.is_optional_tensor_list
    assert_equal([nil, 3, nil], box.to_optional_tensor_vector.map { |t| t&.numel })
    assert_nil Box.new.to_optional_string_ref
    assert_equal 'None', Box.new.to_none
  end

  def test_string_and_scalar
    box = Box.new("c\0d")
    assert_equal box.to_string_ref, box.to_string_view
    assert_equal 1.25, Box.new(1.25).to_scalar.to_double
    assert_raises(TypeError) { box.to_optional_tensor_list }
  end

  def test_memory_format
    opts = RbTorchAI::TensorOptions.new.memory_format(:channels_last)
    assert opts.has_memory_format
    assert_equal :channels_last, opts.merge_memory_format(nil).memory_format_opt
    assert_nil opts.memory_format(nil).memory_format_opt
    assert_equal [60, 1, 15, 3], RbTorchAI.empty([2, 3, 4, 5], opts).strides
    assert_raises(TypeError) { opts.memory_format(:bad) }
  end

  def test_dispatch
    opts = RbTorchAI::TensorOptions.new(:float32).device(:cpu)
    assert_equal :CPU, opts.compute_dispatch_key
    assert_equal :CPU, opts.backend
    assert opts.type_equal(opts.requires_grad(true))
    refute opts.type_equal(opts.dtype(:int64))
    assert opts.layout(:sparse).is_sparse
  end
end
