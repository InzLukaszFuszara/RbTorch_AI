# frozen_string_literal: true

require 'minitest/autorun'
require 'rbtorch_ai'

# Własność referencji TensorImpl i semantyka zbiorów kluczy.
class TensorImplTest < Minitest::Test
  Keys = RbTorchAI::C10::DispatchKeySet

  def test_reference_after_gc
    impl = sliced_impl
    GC.start
    assert_equal [2, 3], impl.sizes
    assert_equal [3, 1], impl.strides
    assert_equal 3, impl.storage_offset
    assert_equal 6, impl.numel
    assert_equal 8, impl.itemsize
    assert_equal 96, impl.storage.nbytes
  end

  def test_dimension_queries
    impl = sliced_impl
    assert_equal 3, impl.size(-1)
    assert_equal 3, impl.stride(0)
    assert_equal 2, impl.sym_size(0).expect_int
    assert_equal [2, 3], impl.sym_sizes.map(&:expect_int)
    assert_equal [3, 1], impl.sym_strides.map(&:expect_int)
  end

  def test_invalid_dimension
    impl = sliced_impl
    assert_raises(RuntimeError) { impl.size(2) }
    assert_raises(RuntimeError) { impl.stride(-3) }
  end

  def test_device
    impl = sliced_impl
    assert impl.has_storage
    assert impl.storage_initialized
    assert impl.is_cpu
    assert_equal :cpu, impl.device_type
    assert_equal :cpu, impl.storage.device_type
    assert impl.is_contiguous(:contiguous)
  end

  def test_key_sets
    cpu = Keys.new(:CPU)
    meta = Keys.new(:Meta)
    keys = Keys.new(%i[CPU Meta])
    assert_equal keys, cpu | meta
    assert_equal cpu, keys & cpu
    assert keys.has_all(meta)
    assert keys.is_superset_of(cpu)
    assert_equal :CPU, cpu.highest_priority_type_id
  end

  def test_empty_keys
    assert sliced_impl.key_set.has(:CPU)
    empty = Keys.new
    assert empty.empty
    assert_equal 0, empty.raw_repr
    assert_raises(RuntimeError) { empty.has(:Undefined) }
    assert_raises(RuntimeError) { empty.add(:InvalidKey) }
    assert_raises(RuntimeError) { RbTorchAI::Tensor.new.get_intrusive_ptr }
  end

  private

  def sliced_impl
    RbTorchAI.ones([4, 3], dtype: :int64).narrow(0, 1, 2).get_intrusive_ptr
  end
end
