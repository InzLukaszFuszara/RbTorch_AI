# frozen_string_literal: true

require 'minitest/autorun'
require 'rbtorch_ai'

class TypesTest < Minitest::Test
  Torch = RbTorchAI
  Core = Torch::C10

  def test_device
    cpu = Core::Device.new(:cpu)
    assert cpu.is_cpu
    refute cpu.has_index
    assert_equal :cpu, cpu.type
    cpu.set_index(0)
    assert_equal 'cpu:0', cpu.str
    assert_equal cpu, Core::Device.new(:cpu, 0)
  end

  def test_device_argument
    cpu = Core::Device.new(:cpu)
    assert_equal 'cpu', Torch.ones([], device: cpu).device
    assert_raises(RuntimeError) { cpu.set_index(128) }
  end

  def test_cuda_metadata_without_allocation
    device = Core::Device.new('cuda:1')
    assert_equal 1, device.index
    assert device.is_cuda
    refute device.is_cpu
  end

  def test_device_scope
    expired = Core::DeviceGuard.new(:cpu) do |guard|
      assert guard.original_device.is_cpu
      guard.reset_device(:cpu)
      assert guard.current_device.is_cpu
      guard
    end
    assert_raises(RuntimeError) { expired.current_device }
  end

  def test_optional_device
    Core::OptionalDeviceGuard.new do |guard|
      assert_nil guard.current_device
      guard.reset_device(:cpu)
      assert guard.current_device.is_cpu
    end
  end

  def test_empty_cuda_guards
    Core::Cuda::OptionalCUDAGuard.new do |guard|
      assert_nil guard.current_device
      guard.reset
      assert_nil guard.original_device
    end
    Core::Cuda::OptionalCUDAStreamGuard.new do |guard|
      assert_nil guard.current_stream
      guard.reset
      assert_nil guard.original_stream
    end
  end

  def test_scalars
    x = Torch::Scalar.new(3)
    assert x.is_integral
    refute Torch::Scalar.new(true).is_integral(false)
    assert Torch::Scalar.new(1.0).is_floating_point
    assert_equal 3, Torch.ones([]).mul(x).item
    assert_equal 1.0, Core::Half.new(1.0001).to_float
  end

  def test_options
    options = Torch::TensorOptions.new(:int32)
    assert_equal :int32, Torch.ones([], dtype: options).scalar_type
    assert_equal :float64, options.dtype(:float64).dtype
    assert_equal :int32, options.dtype
  end

  def test_array_ref
    shape = Core::ArrayRef.new([2, 3])
    assert_equal 2, shape.front
    assert_equal 3, shape.back
    assert_equal [3], Torch.zeros(shape.slice(1)).sizes
    assert_raises(IndexError) { shape.at(-1) }
    assert_raises(IndexError) { shape.slice(1, 2) }
  end

  def test_optional_array
    dims = Core::OptionalArrayRef.new
    other = Core::OptionalArrayRef.new([1])
    assert_raises(RuntimeError) { dims.value }
    dims.swap(other)
    assert_equal [2], Torch.ones([2, 3]).sum(dims).sizes
    refute other.has_value
    dims.close
    assert_equal dims, other
    assert_equal false, Core::Optional.value_or(false, true)
  end
end
