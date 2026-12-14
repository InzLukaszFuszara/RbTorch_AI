# frozen_string_literal: true

require 'minitest/autorun'
require 'rbtorch_ai'

# Weryfikacja schematów zapisanych w LibTorch i ich kopii.
class RegistryTest < Minitest::Test
  C = RbTorchAI::C10
  Registry = C::Dispatcher.singleton

  def test_interned_symbol
    symbol = C::Symbol.aten('add')
    assert symbol.is_aten
    refute symbol.is_prim
    assert_equal 'aten::add', symbol.to_qual_string
    assert_equal symbol.to_i, C::Symbol.from_qual_string('aten::add').to_i
    assert_equal 'add', symbol.to_unqual_string
    assert_raises(RuntimeError) { C::Symbol.aten("x\0y") }
  end

  def test_namespace
    name = C::OperatorName.new('add', 'Tensor')
    assert_nil name.get_namespace
    assert name.set_namespace_if_not_set('aten')
    refute name.set_namespace_if_not_set('custom')
    assert_equal 'aten', name.get_namespace
    assert Registry.find_op(name).has_schema
  end

  def test_missing_operator
    assert_nil Registry.find_schema(C::OperatorName.new('aten::add', 'Missing'))
    assert_raises(RuntimeError) { Registry.find_schema_or_throw('aten::add', 'Missing') }
  end

  def test_kernel
    handle = Registry.find_schema_or_throw('aten::add', 'Tensor')
    assert handle.has_kernel_for_dispatch_key(:CPU)
    assert handle.has_kernel_for_any_dispatch_key(C::DispatchKeySet.new([:CPU]))
    assert_equal 'aten', handle.operator_name.get_namespace
  end

  def test_schema_copy
    schema = Registry.find_schema_or_throw('aten::add', 'Tensor').schema
    copy = schema.clone_with_name('test::sum', '')
    assert_equal 'aten::add', schema.name
    assert_equal 'test::sum', copy.name
    assert_equal 'Tensor', schema.overload_name
    assert_equal %w[self other alpha], copy.arguments.map(&:name)
    assert_nil copy.argument_index_with_name('absent')
    assert_equal 2, copy.argument_index_with_name('alpha')
  end

  def test_keyword_default
    args = Registry.find_schema_or_throw('aten::add', 'Tensor').schema.arguments
    GC.start
    assert_nil args.first.default_value
    assert args.last.kwarg_only
    assert_equal 1, args.last.default_value.to_int
  end

  def test_mutation
    schema = Registry.find_schema_or_throw('aten::add_', 'Tensor').schema
    assert schema.is_mutable
    assert schema.is_mutable('self')
    assert schema.arguments.first.alias_info.is_write
    refute schema.is_mutable('other')
  end

  def test_alias_copy
    info = C::AliasInfo.new
    info.add_before_set(C::AliasInfo.wildcard_set)
    assert info.is_wildcard_before
    info.set_is_write(true)
    assert info.is_write
    assert_raises(FrozenError) { info.freeze.set_is_write(false) }
  end

  def test_constructor
    arg = C::Argument.new('index', C::IntType.get)
    schema = C::FunctionSchema.new('example::id', '', [arg], [arg])
    assert_equal arg.name, schema.returns.first.name
    assert schema.is_backward_compatible_with(schema)
    assert schema.is_forward_compatible_with(schema)
  end

  def test_clone_type
    arg = C::Argument.new('index', C::IntType.get)
    float = C::FloatType.get
    assert_equal float, arg.clone_with_type(float).type
  end
end
