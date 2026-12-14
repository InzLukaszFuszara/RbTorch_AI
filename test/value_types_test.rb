# frozen_string_literal: true

require 'minitest/autorun'
require 'rbtorch_ai'

# Typy zagnieżdżone oraz jawna własność kontenerów.
class ValueTypesTest < Minitest::Test
  C = RbTorchAI::C10
  Box = C::IValue
  Int = C::IntType

  def test_descriptors
    ints = C::ListType.of_ints
    assert_equal Int.get, ints.get_element_type
    assert_equal C::ListType.create(Int.get), ints
    assert Int.get.is_subtype_of(C::NumberType.get)
    refute Int.get.is_subtype_of(C::StringType.get)
  end

  def test_integer_type
    assert_equal 'int', Int.get.str
    assert_equal :IntType, Int.get.kind
  end

  def test_tuple
    types = [Int.get, C::BoolType.get]
    tuple = C::TupleType.create(types)
    assert_equal types, tuple.elements
    assert_equal 2, tuple.contained_type_size
    assert_equal types.last, tuple.contained_type(1)
    assert_equal tuple, C::Tuple.create([2, true]).type
    assert_raises(RuntimeError) { tuple.contained_type(-1) }
  end

  def test_optional
    optional = C::OptionalType.create(Int.get)
    assert_equal Int.get, optional.get_element_type
    assert C::NoneType.get.is_subtype_of(optional)
    assert_equal C::ListType.of_strings, C::ListType.of_ints.with_contained([C::StringType.get])
  end

  def test_tensor_type
    x = RbTorchAI.ones([2, 4], dtype: :float64)
    type = C::TensorType.create(x)
    assert_equal 2, type.dim
    assert_equal 8, type.numel
    assert type.device.is_cpu
    assert type.match_tensor(x)
    refute type.with_scalar_type(:int64).match_tensor(x)
  end

  def test_unranked_tensor
    assert_nil C::TensorType.get.numel
  end

  def test_empty_list
    list = C::List.new(Int.get)
    assert Box.new(list).is_int_list
    assert_equal C::ListType.of_ints, Box.new(list).type
    assert_raises(TypeError) { list.push_back(1.5) }
    assert_raises(RuntimeError) { list.pop_back }
    assert list.empty
  end

  def test_list_alias
    list = C::List.new(Int.get)
    list.push_back(3)
    shared = C::List.new(list)
    copy = list.copy
    shared.set(0, 5)
    assert list.is(shared)
    refute list.is(copy)
    assert_equal 5, list[0]
    assert_equal [3], copy.vec
  end

  def test_nested_list
    list = C::List.new(C::ListType.of_ints)
    list.push_back([1, 2])
    list.append(list)
    assert_equal [[1, 2], [1, 2]], list.vec
    assert_raises(RuntimeError) { list.get(list.size) }
  end

  def test_cycles
    outer = C::List.new(C::AnyType.get)
    inner = C::List.new(C::AnyType.get)
    outer.push_back(inner)
    assert_raises(RuntimeError) { inner.push_back(outer) }
    assert inner.empty
  end

  def test_dict_entries
    dict = C::Dict.new(C::StringType.get, Int.get)
    entry, inserted = dict.insert('x', 2)
    assert inserted
    refute dict.insert('x', 3).last
    assert_equal 2, entry.value
    refute dict.insert_or_assign('x', 4).last
    assert_equal 4, entry.value
    check_removed(dict, entry)
  end

  def check_removed(dict, entry)
    assert_equal 1, dict.erase('x')
    assert_raises(RuntimeError) { entry.value }
  end

  def test_dict_alias
    dict = C::Dict.new(Int.get, C::ListType.of_ints)
    dict.insert(1, [4, 5])
    box = Box.new(dict)
    copy = dict.copy
    C::Dict.new(dict).clear
    GC.start
    assert_empty box.to_generic_dict
    assert_equal [4, 5], copy.at(1)
  end
end
