# frozen_string_literal: true

require 'minitest/autorun'
require 'rbtorch_ai'

class AcceleratorsTest < Minitest::Test
  T = RbTorchAI
  C = T::C10

  def setup
    @stream = C::Stream.new(:cpu)
  end

  def test_mapping
    plan = File.read(File.expand_path('../ROADMAP.md', __dir__), encoding: 'UTF-8')
    section = plan.split('## 0.8').fetch(1).split('## 0.9').first
    entries = section.scan(/`(RbTorchAI[\w:]*)([.#])([^`]+)`/)
    assert_equal 95, entries.size
    entries.each do |name, separator, method|
      klass = Object.const_get(name)
      assert separator == '.' ? klass.respond_to?(method) : klass.method_defined?(method), "#{name}#{method}"
    end
  end

  def test_devices
    refute T.ones([1]).is_cuda
    assert C::Device.new('cuda:0').is_cuda
    assert C::Device.new('xpu:0').is_xpu
    refute C::Device.new(:cpu).is_xpu
  end

  def test_cpu_stream
    assert_equal :cpu, @stream.device_type
    assert_equal C::Device.new(:cpu), @stream.device
    assert_equal(-1, @stream.device_index)
    assert_equal 0, @stream.id
    assert @stream.query
    assert_nil @stream.synchronize
  end

  def test_pack
    assert_equal [0, -1, :cpu], @stream.pack3
    copy = C::Stream.unpack3(*@stream.pack3)
    assert_equal @stream, copy
    assert_equal :found, { @stream => :found }.fetch(copy)
    refute_equal @stream, C::Stream.new('cpu:0')
    refute_equal @stream, Object.new
  end

  def test_wait
    event = Struct.new(:received) do
      def block(stream)
        self.received = stream
      end
    end.new
    @stream.wait(event)
    assert_same @stream, event.received
    assert_raises(NoMethodError) { @stream.wait(Object.new) }
  end

  def test_type_checks
    assert_raises(RuntimeError) { C::Cuda::CUDAStream.new(@stream) }
    assert_raises(RuntimeError) { C::Xpu::XPUStream.unpack3(*@stream.pack3) }
    assert_raises(RuntimeError) { C::Stream.unpack3(0, 256, :cpu) }
  end

  def test_cuda_metadata
    cuda = C::Cuda::CUDAStream.new(C::Stream.new('cuda:0'))
    assert_equal :cuda, cuda.device_type
    assert_equal cuda, C::Cuda::CUDAStream.unpack3(*cuda.pack3)
    assert_instance_of C::Stream, cuda.to_stream
  end

  def test_xpu_metadata
    xpu = C::Xpu::XPUStream.new(C::Stream.new('xpu:0'))
    assert_equal :xpu, xpu.unwrap.device_type
    assert_equal xpu, C::Xpu::XPUStream.unpack3(*xpu.pack3)
  end

  def test_cuda_backend
    assert_operator T::Cuda.device_count, :>=, 0
    if T::Cuda.device_count.zero?
      assert_raises(RuntimeError) { C::Cuda.get_default_cuda_stream(0) }
    else
      assert_equal :cuda, C::Cuda.get_current_cudastream.device_type
      assert_operator T::Cuda.warp_size, :>, 0
    end
  end

  def test_xpu_backend
    assert_equal T::Xpu.device_count.positive?, T::Xpu.is_available
    if T::Xpu.is_available
      assert_equal :xpu, C::Xpu.get_current_xpustream.device_type
    else
      assert_raises(RuntimeError) { C::Xpu.get_stream_from_pool }
    end
  end
end
