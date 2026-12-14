# frozen_string_literal: true

require 'minitest/autorun'
require 'rbtorch_ai'

# Własność i granice pamięci zarządzanej przez LibTorch.
class BufferBindingsTest < Minitest::Test
  C = RbTorchAI::C10

  def test_cpu_buffer
    allocator = C.get_allocator(:cpu)
    source = allocator.allocate(16)
    copy = allocator.clone(source, 16)
    refute_equal source.get, copy.get
    assert_nil allocator.copy_data(copy, source, 8)
    assert_raises(RuntimeError) { allocator.copy_data(copy, source, 17) }
    assert_raises(RuntimeError) { allocator.allocate(-1) }
  end

  def test_raw_release
    allocator = C.get_allocator(:cpu)
    pointer = allocator.raw_allocate(8)
    assert pointer.to_bool
    allocator.raw_deallocate(pointer)
    assert_nil pointer.get
    refute pointer.to_bool
  end

  def test_transfer
    pointer = C.get_allocator(:cpu).allocate(16)
    original = pointer.get
    storage = C::Storage.new(16, pointer)
    assert_nil pointer.get
    assert_equal original, storage.data_ptr.get
    view = storage.unsafe_get_storage_impl
    assert view.is_alias_of(storage)
    assert_raises(RuntimeError) { view.reset }
  end

  def test_shrink
    storage = C::StorageImpl.new(32)
    storage.set_nbytes(C::SymInt.new(12))
    assert_equal 12, storage.nbytes
    assert_raises(RuntimeError) { storage.set_nbytes(13) }
    storage.close
    assert_raises(RuntimeError) { storage.nbytes }
  end

  def test_borrow
    storage = C::Storage.new(8)
    view = C::DataPtr.new(storage.data_ptr, :cpu)
    assert_equal storage.data_ptr.get, view.get
    assert_raises(RuntimeError) { view.clear }
    assert_raises(RuntimeError) { view.mutable_get }
  end

  def test_strided_metadata
    impl = C::TensorImpl.new(C::Storage.new(24), :CPU, :float32)
    impl.set_sizes_and_strides([2, 3], [3, 1])
    assert_equal [[2, 3], [3, 1]], impl.sizes_and_strides
    assert_equal [2, 3], impl.generic_sizes(:sym_int).map(&:expect_int)
    assert_raises(RuntimeError) { impl.set_stride(0, 4) }
    assert_raises(RuntimeError) { impl.set_storage_offset(1) }
    assert_equal impl.data, impl.data_ptr_impl
  end

  def test_tensor_owner
    tensor = RbTorchAI.ones([2])
    impl = tensor.get_intrusive_ptr
    assert_raises(RuntimeError) { impl.set_size(0, 1) }
    assert_equal [2], tensor.sizes
  end
end
