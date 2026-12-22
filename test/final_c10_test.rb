# frozen_string_literal: true

require 'minitest/autorun'
require 'rbtorch_ai'
require_relative 'c10_profile'
require 'set'

# Zachowanie ostatnich specjalizacji 1.3.
class FinalC10Test < Minitest::Test
  C = RbTorchAI::C10

  def test_inventory
    inventory = rows('overloads')
    assert_equal 3639, inventory.size
    assert_equal({ 'candidate' => 3385, 'unmapped' => 254 }, inventory.map(&:last).tally)
    check_manifest(inventory.reject { |row| row.last == 'unmapped' })
  end

  def check_manifest(inventory)
    index = inventory.to_h { |row| [row.first, row.values_at(1, 2, 4)] }
    added = rows('implemented-4')
    assert_equal 34, added.map(&:first).uniq.size
    added.each { |row| check_entry(index, row) }
  end

  def rows(name)
    file = File.expand_path("../audit/c10-#{name}.tsv", __dir__)
    File.readlines(file, chomp: true, encoding: 'UTF-8').drop(1).map { |line| line.split("\t") }
  end

  def check_entry(index, row)
    id, cpp, sig, path = row
    assert_equal [cpp, sig, path], index.fetch(id)
    return if C10Profile.optional?(path)

    name, separator, method = path.partition(/[.#]/)
    owner = Object.const_get(name)
    assert separator == '.' ? owner.respond_to?(method) : owner.public_method_defined?(method), path
  end
end

# Konwersje i własność wartości.
class FinalValuesTest < Minitest::Test
  C = RbTorchAI::C10

  def test_union
    number = C::NumberType.get
    list = [number, C::IntType.get, C::OptionalType.create(C::IntType.get)]
    result = C.standardize_vector_for_union(list)
    assert_same list, result
    assert_equal [C::ComplexType, C::FloatType, C::IntType, C::NoneType].to_set, result.to_set(&:class)
    out = [C::IntType.get]
    assert_same out, C.standardize_vector_for_union([number], out)
    assert_equal 3, out.size
  end

  def test_storage
    assert C.check_tensor_impl_sizes
    assert C::DataPtr.new.unsafe_reset_data_and_ctx(nil)
    refute buffer.unsafe_reset_data_and_ctx(nil)
    assert_instance_of C::Storage::UnsafeBorrowT, C::Storage::UnsafeBorrowT.new
    assert_raises(RuntimeError) { C.set_storage_impl_create('cpu', 'standard') }
  end

  def test_contexts
    [C::PlacementDeleteContext, C::InefficientStdFunctionContext].each do |context|
      source = buffer
      address = source.get
      result = context.make_data_ptr(source)
      GC.start
      assert_equal address, result.get
      assert_nil context.new(result).close
    end
  end

  def test_move
    context = C::InefficientStdFunctionContext
    first = context.new(buffer)
    moved = context.new(first)
    assert_same first, first.assign(moved)
    assert_nil moved.close
    assert_nil first.close
  end

  def test_stack
    value = C::IValue.new(53)
    copy = C::IntrusivePtr.unsafe_adapt_non_heap_allocated(value)
    GC.start
    assert_equal 53, copy.to_int
  end

  def test_local_owner
    ref = C::RRefInterface.new(C::IntType.get, 7, 'worker')
    assert_equal 7, ref.owner
    assert_equal 'worker', ref.owner_name
    assert ref.is_owner
    assert ref.confirmed_by_owner
    assert_instance_of C::IntType, ref.type
    assert_nil ref.close
  end

  def test_named
    assert_instance_of C::ClassType, C::NamedType.new(:class, 'example.Point')
    assert_equal C::Symbol.aten('add').domain_string, "#{C.domain_prefix}aten"
    assert_nil C::GatheredContext.new.close
    assert_nil C::OperatorKernel.new.close
  end

  def test_dispatch
    dispatcher = C::Dispatcher.singleton
    op = dispatcher.find_schema_or_throw('aten::neg', '')
    result = dispatcher.call_with_dispatch_key_slow_path(op, RbTorchAI.ones([3]))
    assert_equal(-3, result.sum.item)
    assert_raises(RuntimeError) { C.fallthrough_kernel(op, C::DispatchKeySet.new([:CPU]), []) }
  end

  private

  def buffer
    C.get_allocator(:cpu).allocate(16)
  end
end

# Rejestr i opcjonalne obiekty Pythona.
class FinalRegistryTest < Minitest::Test
  C = RbTorchAI::C10

  def listener_for(events)
    C::OpRegistrationListener.new do |event, op|
      events << event if op.operator_name.get_namespace == 'rbfinal'
    end
  end

  def test_events
    events = []
    listener = listener_for(events)
    subscription = C::Dispatcher.singleton.add_registration_listener(listener)
    registry = C::RegisterOperators.new.op('rbfinal::test(Tensor x) -> Tensor') { |x| x }
    registry.close
    subscription.poll
    assert_equal %i[registered deregistered], events
  ensure
    registry&.close
    subscription&.close
  end

  def test_python
    stable = RbTorchAI::Stable
    skip unless stable.const_defined?(:PyObject, false)

    gen = stable::Generator.new(26)
    object = stable.generator_to_pyobject(gen)
    assert_nil gen.set_pyobj(object)
    op = C::Dispatcher.singleton.find_schema_or_throw('aten::neg', '')
    assert_instance_of stable::PyObject, op.get_python_op
    assert_raises(RuntimeError) { op.set_report_error_callback_(object) }
  end
end
