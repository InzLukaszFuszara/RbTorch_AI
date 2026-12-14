# frozen_string_literal: true

require 'minitest/autorun'
require 'rbtorch_ai'

# Weryfikacja czasu życia, rejestracji i obsługi wyników.
class RuntimeThirdTest < Minitest::Test
  C = RbTorchAI::C10

  def test_continuations # rubocop:disable Metrics/AbcSize
    type = C::IntType.get
    source = C::Future.new(type)
    child = C::Future.new(type)
    result = source.then(type) { |parent| C::IValue.new(parent.value.to_int + 1) }
    async = source.then_async(type) { child }
    source.mark_completed(C::IValue.new(3))
    assert_equal 4, result.value.to_int
    refute async.completed
    child.mark_completed(C::IValue.new(7))
    assert_equal 7, async.value.to_int
  end

  def test_lazy
    pending = C::Await.new(C::IntType.get)
    calls = 0
    pending.set_fn { C::IValue.new(calls += 1) }
    assert_equal 1, pending.wait.to_int
    assert_equal 1, pending.wait.to_int
  end

  def test_register
    dispatcher = C::Dispatcher.singleton
    reg = C::RegisterOperators.new.op('rbthird::identity(Tensor x) -> Tensor') { |x| x }
    handle = dispatcher.find_schema_or_throw('rbthird::identity', '')
    assert_equal 'rbthird::identity', handle.schema.name
    reg.close
    assert_nil dispatcher.find_schema(C::OperatorName.new('rbthird::identity', ''))
  ensure
    reg&.close
  end

  def test_scalar
    scalar = RbTorchAI::Scalar.new((2**64) - 1)
    assert_equal (2**64) - 1, scalar.to_uint64
    assert_operator scalar.data_ptr, :positive?
    scalar.assign(RbTorchAI::Scalar.new(C::SymInt.new(17)))
    assert_equal 17, scalar.to(:long)
  end

  def test_warning_guard
    messages = []
    handler = C::WarningHandler.new { |w| messages << w.msg }
    guard = C::WarningUtils::WarningHandlerGuard.new(handler)
    C.warn(C::Warning.new(:user, ['test', 'file.rb', 42], 'third', true))
    assert_equal ['third'], messages
    guard.close
    assert_nil C::WarningUtils.get_warning_handler
  ensure
    guard&.close
  end

  def test_compilation
    unit = C::CompilationUnit.compile("def identity(x: Tensor) -> Tensor:\n    return x\n")
    function = unit.find_function('identity')
    assert_equal 'identity', function.name
    assert_equal 'identity', C::FunctionType.create(function).function.name
  end

  def test_metadata
    tensor = RbTorchAI.ones([2])
    meta = C::AutogradMetaInterface.new(tensor)
    meta.set_requires_grad(true)
    assert meta.requires_grad
    assert_nil meta.grad
    meta.close
    assert_raises(RuntimeError) { meta.requires_grad }
  end

  def test_parser
    assert C::C10FlagParser.new('123').success
    assert_kind_of Array, C.c10_flags_registry
  end
end
