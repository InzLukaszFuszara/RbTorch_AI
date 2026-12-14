# frozen_string_literal: true

require 'minitest/autorun'
require 'rbtorch_ai'

# Wspólny TensorType mimo różnych metadanych elementów.
class C10TensorListTest < Minitest::Test
  Box = RbTorchAI::C10::IValue

  def test_offset_view_after_collection
    list = offset_list
    GC.start
    assert list.is_tensor_list
    whole, part = list.to_tensor_list
    assert_equal 2, part.storage_offset
    assert Box.new(part).is_alias_of(Box.new(whole))
    verify_buffer(whole, part)
    part.fill_(7)
    assert_equal 18, whole.sum.item
  end

  def test_mixed_tensor_types
    list = Box.new([RbTorchAI.ones([], dtype: :int32), RbTorchAI.zeros([3], dtype: :float64)])
    assert_equal %i[int32 float64], list.to_tensor_list.map(&:scalar_type)
  end

  private

  def offset_list
    tensor = RbTorchAI.ones([6], dtype: :int64)
    Box.new([tensor, tensor.narrow(0, 2, 2)])
  end

  def verify_buffer(whole, part)
    storage = whole.storage
    assert_operator storage.use_count, :>=, 2
    assert_equal 48, storage.sym_nbytes
    assert Box.new(storage).to_storage.is_alias_of(part.storage)
  end
end
