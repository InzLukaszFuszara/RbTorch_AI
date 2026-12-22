# frozen_string_literal: true

require 'minitest/autorun'
require 'rbtorch_ai'

# Własność wartości i obsługa wyjątków po przekroczeniu granicy C++.
class LifetimeTest < Minitest::Test
  C = RbTorchAI::C10
  Box = C::IValue

  def test_completed_on_another_thread
    result = C::Future.new(C::IntType.get)
    producer = Thread.new { result.mark_completed(Box.new(-17)) }
    result.wait_and_throw
    producer.value
    assert result.has_value
    assert_equal(-17, result.const_value.to_int)
  end

  def test_invalid_completion
    result = C::Future.new(C::IntType.get)
    assert_raises(TypeError) { result.mark_completed(Box.new(false)) }
    refute result.completed
    result.mark_completed(Box.new(11))
    assert_raises(RuntimeError) { result.mark_completed(Box.new(9)) }
  end

  def test_error
    result = C::Future.new(C::IntType.get)
    result.set_error('problem')
    result.wait
    assert result.has_error
    assert_equal 'problem', result.try_retrieve_error_message
    assert_raises(RuntimeError) { result.wait_and_throw }
  end

  def test_deepcopy
    original = Box.new([1, 7])
    copy = original.deepcopy
    assert original.equals(copy).to_bool
    refute original.is(copy)
    refute original.overlaps(copy)
    assert original.is_intrusive_ptr
  end

  def test_swap
    first = Box.new(42)
    second = Box.new(false)
    first.swap(second)
    refute first.to_bool
    assert_equal 42, second.to_int
    assert_kind_of Integer, Box.hash
    assert_raises(FrozenError) { first.swap(second.freeze) }
  end

  # Metoda obiektu zwraca wynik ze znakiem, a metoda klasy bez znaku.
  def test_hash
    value = Box.new(42)
    assert_equal Box.hash(value), value.hash % (2**64)
  end

  def test_weak_reference
    storage = C::Storage.create_legacy(:cpu)
    weak = storage.get_weak_storage_impl
    assert weak.lock.to_bool
    refute weak.expired
    weak.reset
    assert weak.expired
    assert_nil weak.lock
    assert storage.to_bool
  end

  def test_symbolic_product
    dimension = C::NestedIntSymNodeImpl.new(7, 3)
    assert_equal 6, dimension.mul(C::ConstantSymNodeImpl.new(2)).nested_int_coeff
    assert_raises(RuntimeError) { dimension.mul(C::ConstantSymNodeImpl.new(2**62)) }
  end

  def test_guards
    size = C::SymInt.new(23)
    assert_equal 23, size.clone.guard_int(__FILE__, __LINE__)
    assert_in_delta 23.0, size.to_sym_float.guard_float(__FILE__, __LINE__)
    assert C::SymBool.new(true).guard_bool(__FILE__, __LINE__)
  end

  def test_layouts
    options = RbTorchAI::TensorOptions.new
    %i[sparse_csr sparse_csc sparse_bsr sparse_bsc mkldnn jagged].each do |layout|
      assert_equal layout, options.layout(layout).layout_opt
    end
    assert_nil options.layout(:sparse_csr).layout(nil).layout_opt
    assert_nil options.requires_grad(false).requires_grad(nil).requires_grad_opt
  end

  def test_dtypes
    options = RbTorchAI::TensorOptions.new
    %i[uint16 uint32 uint64 complex32 float8_e4m3fn float8_e5m2 float8_e4m3fnuz float8_e5m2fnuz].each do |dtype|
      assert_equal dtype, options.dtype(dtype).dtype_opt
    end
  end
end
