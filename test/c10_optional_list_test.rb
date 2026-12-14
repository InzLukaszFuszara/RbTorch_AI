# frozen_string_literal: true

require 'minitest/autorun'
require 'rbtorch_ai'

# Weryfikacja typu Tensor?[] z wieloma tensorami po wyjściu poza zakres źródła.
class C10OptionalListTest < Minitest::Test
  def test_optional_buffer_lifetime
    box = build_list
    GC.start
    assert box.is_optional_tensor_list
    first, missing, last = box.to_optional_tensor_vector
    assert_nil missing
    assert_equal [2], last.sizes
    assert first.storage.is_alias_of(last.storage)
    assert_equal 1, box.to_optional_tensor_list.last.storage_offset
  end

  def test_distinct_empty_values
    assert_nil RbTorchAI::C10::IValue.new.to_optional_string_ref
    assert_equal '', RbTorchAI::C10::IValue.new('').to_optional_string_ref
    assert_equal 'None', RbTorchAI::C10::IValue.new.to_none
  end

  private

  def build_list
    source = RbTorchAI.ones([5])
    RbTorchAI::C10::IValue.new([source, nil, source.narrow(0, 1, 2)])
  end
end
