# frozen_string_literal: true

require 'minitest/autorun'
require 'rbtorch_ai/bytes'

class BytesTest < Minitest::Test
  FORMATS = { float32: 'f*', float64: 'd*', int8: 'c*', int16: 's*', int32: 'l*', int64: 'q*', uint8: 'C*' }.freeze

  def test_round_trip_of_every_type
    FORMATS.each do |dtype, format|
      data = [1, 2, 3, 4, 5, 6].pack(format)
      tensor = RbTorchAI.from_bytes(data, [2, 3], dtype)
      assert_equal [dtype, [2, 3], data], [tensor.scalar_type, tensor.sizes, tensor.to_bytes]
    end
  end

  def test_conversion_on_both_sides
    tensor = RbTorchAI.from_bytes([0.5, 2.0].pack('d*'), [2], :float64, dtype: :float32)
    assert_equal :float32, tensor.scalar_type
    assert_equal [0.5, 2.0], tensor.to_bytes(dtype: :float64).unpack('d*')
  end

  def test_rows_of_a_view
    tensor = RbTorchAI.from_bytes([1, 2, 3, 4, 5, 6].pack('f*'), [2, 3])
    assert_equal [1.0, 4.0, 2.0, 5.0, 3.0, 6.0], tensor.transpose(0, 1).to_bytes.unpack('f*')
  end

  def test_tensor_owns_its_data
    data = [1.0].pack('f*')
    tensor = RbTorchAI.from_bytes(data, [1])
    data.setbyte(3, 0)
    assert_in_delta 1.0, tensor.item
  end

  def test_empty_tensor
    assert_equal '', RbTorchAI.from_bytes('', [0, 4]).to_bytes
  end

  def test_errors
    error = assert_raises(RuntimeError) { RbTorchAI.from_bytes('abc', [1]) }
    assert_match(/Expected 4 bytes of data, got 3/, error.message)
    assert_raises(ArgumentError) { RbTorchAI.ones([1]).requires_grad_(true).to_bytes }
  end
end
