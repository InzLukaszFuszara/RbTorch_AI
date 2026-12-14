# frozen_string_literal: true

require 'minitest/autorun'
require 'rbtorch_ai'

# Specjalizacje typów, operacje na kolekcjach oraz diagnostyka.
class TypeBindingsTest < Minitest::Test
  C = RbTorchAI::C10

  def test_type_metadata
    meta = C.scalar_type_to_type_meta(:float32)
    assert C.dtype_equal(meta, :float32)
    assert C.dtype_not_equal(:int64, meta)
    assert_equal C::IntType.get, C.get_type_ptr(:int)
    assert_equal C::IntType.get, C::TypeFactoryBase.get(true).fallback
  end

  def test_named_tuple
    types = [C::IntType.get, C::BoolType.get]
    tuple = C::TupleType.create_named('example.Pair', %w[number valid], types)
    assert_equal %w[number valid], tuple.names
    assert_equal types, tuple.elements
    assert_equal %w[number valid], tuple.schema.arguments.map(&:name)
    assert_raises(TypeError) { C::TupleType.create_named('Bad', [], types) }
  end

  def test_tensor_type
    type = C::TensorType.create_contiguous(:float32, :cpu, [2, 3])
    assert_equal :float32, type.scalar_type
    assert_equal 2, type.stride_properties.size
    assert C::Stride.new(0, true, 1).is_complete
    refute C::Stride.new.is_complete
  end

  def test_packed
    assert_equal 255, C::QUInt8.new(255).val_
    assert_equal(-128, C::QInt8.new(-128).val_)
    assert_equal 0, C::Bits16.new.val_
    assert_raises(RuntimeError) { C::Bits8.new(256) }
  end

  def test_list
    list = C::List.new(C::ArrayRef.new([1, 3]))
    assert_equal [0, 2], [list.begin, list.end]
    assert_equal [1, 3], list.vec
    assert_raises(RuntimeError) { list.unsafe_set_element_type(C::StringType.get) }
  end

  def test_dict
    dict = C::Dict.new
    dict.insert('first', 10)
    dict.insert('second', 11)
    dict.erase_at(dict.begin)
    assert_equal 11, dict.at('second')
    assert_equal 1, dict.end
  end

  def test_positions
    data = [1, 3, 5]
    assert_equal [3, 5], C.array_ref_from_buffer(data, 1...3).vec
    assert_equal [3], C::OptionalArrayRef.in_place(data, 1, 1).value.vec
    assert_equal [3, 5], C::Guts.tuple_take(data, -2)
    assert_empty C.irange(3, 2).to_a
    assert_raises(IndexError) { C.array_ref_from_buffer(data, 2, 2) }
  end

  def test_concrete_dimensions
    values = C.from_int_array_ref_slow([2, 3, 4])
    assert_equal [2, 3, 4], C.as_int_array_ref_slow_alloc(values)
    assert_equal 12, C.multiply_sym_ints(values, 1, 3).expect_int
    assert_raises(RangeError) { C.from_int_array_ref_known_non_negative([-1]) }
  end

  def test_diagnostics
    error = C::Error.new('invalid')
    error.add_context('input')
    assert_equal ['input'], error.context
    assert_includes error.what_without_backtrace, 'input'
    warning = C::Warning.new(:user, ['test', 'file.rb', 42], 'warning', true)
    assert_equal ['test', 'file.rb', 42], warning.source_location
    assert_equal 'warning', warning.msg
  end

  def test_hash
    digest = C::Sha1.new('abc')
    assert_equal 'a9993e364706816aba3e25717850c26c9cd0d89d', digest.str
    digest.reset
    assert_equal 'da39a3ee5e6b4b0d3255bfef95601890afd80709', digest.str
    assert_equal C.hash_value(:tuple, [1, 2]), C.hash_value(:pair, [1, 2])
  end

  def test_release
    events = []
    first = C::RegistrationHandleRAII.new { events << :done }
    second = C::RegistrationHandleRAII.new(first)
    first.close
    second.close
    second.close
    assert_equal [:done], events
  end
end
