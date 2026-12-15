# frozen_string_literal: true

require 'minitest/autorun'
require 'rbtorch_ai'

class StableTest < Minitest::Test
  T = RbTorchAI
  S = T::Stable

  def setup
    @input = T.ones([2, 3])
    @x = S::Tensor.new(@input)
  end

  def test_mapping
    plan = File.read(File.expand_path('../ROADMAP.md', __dir__), encoding: 'UTF-8')
    section = plan.split('## 0.9').fetch(1).split('## 1.1').first
    api = section.scan(/`(RbTorchAI::[\w:]+)([.#])([^`]+)`/)
    assert_equal 184, api.size
    api.each do |name, separator, method|
      klass = Object.const_get(name)
      assert separator == '.' ? klass.respond_to?(method) : klass.method_defined?(method), "#{name}#{method}"
    end
  end

  def test_handle
    assert_same @input, @x.get
    assert_equal @input.data_ptr, @x.const_data_ptr
    assert_equal @x.data_ptr, @x.mutable_data_ptr
  end

  def test_flags
    assert @x.defined
    assert @x.has_storage
    assert @x.is_contiguous
    refute @x.is_conj
    refute @x.is_neg
  end

  def test_dimensions
    assert_equal 2, @x.dim
    assert_equal 6, @x.numel
    assert_equal 3, @x.size(-1)
    assert_equal 3, @x.stride(0)
    assert_equal [2, 3], @x.sizes
    assert_equal [3, 1], @x.strides
    assert_raises(RuntimeError) { @x.size(2) }
  end

  def test_device
    assert @x.is_cpu
    refute @x.is_cuda
    assert_equal S::Device.new(:cpu), @x.device
    assert_equal(-1, @x.get_device_index)
    assert_equal :strided, @x.layout
    assert_equal :float32, @x.scalar_type
    assert_equal 4, @x.element_size
  end

  def test_gradients
    @x.set_requires_grad(true)
    S.sum(S.add(@x, @x)).get.backward
    assert_equal 12, @input.grad.sum.item
  end

  def test_view
    view = S.narrow(@x, 0, 1, 1)
    assert_equal 3, view.storage_offset
    assert_same view, S.fill_(view, 4)
    assert_equal 15, @input.sum.item
    assert_same @x, S.zero_(@x)
    assert_equal 0, @input.sum.item
  end

  def test_out
    out = S.empty([2, 2])
    assert_same out, S.mm_out(out, @x, S.transpose(@x, 0, 1))
    assert_equal 12, out.get.sum.item
  end

  def test_sort
    values, indices = S.sort(@x)
    assert S.equal(@x, values)
    assert_equal :int64, indices.scalar_type
    assert_equal [3, 2], S.reshape(@x, [3, 2]).sizes
  end

  def test_symint
    size = S::SymInt.new(6)
    assert_equal [6], S.view(@x, [size]).sizes
    moved = S::SymInt.reclaim(size.release)
    assert_equal 0, size.raw_word
    assert_equal 6, moved.guard_int
    assert_equal 6, size.assign(moved).maybe_as_int
    size.close
    assert_raises(IOError) { size.raw_word }
  end

  def test_parallel_ranges
    ranges = []
    S.parallel_for(2, 27, 3) { |first, last| ranges.concat((first...last).to_a) }
    assert_equal (2...27).to_a, ranges.sort
    assert_operator S.get_num_threads, :>, 0
    refute_empty S::Cpu.get_cpu_capability
  end

  def test_dispatcher
    result = S.call_dispatcher('aten::add', 'Tensor', [@x, @x, 2])
    assert_equal 18, result.get.sum.item
    assert_raises(RuntimeError) { S.call_dispatcher('aten::add', 'Tensor', []) }
    assert_raises(TypeError) { S.call_dispatcher('aten::add', 'Tensor', [1, 2]) }
  end

  def test_inference
    S::InferenceMode.new do
      assert S::InferenceMode.is_enabled
      assert S.clone(@x).is_inference
    end
    refute S::InferenceMode.is_enabled
  end
end

class StableOperationsTest < Minitest::Test
  S = RbTorchAI::Stable

  def test_matrix
    x = S.full([2, 1, 3], 2.0)
    out = S.empty([2, 1, 1])
    assert_same out, S.bmm_out(out, x, S.transpose(x, 1, 2))
    assert_equal 24, out.get.sum.item
  end

  def test_bits
    x = S.full([2], 3, dtype: :int64)
    assert_equal 2, S.bitwise_and(x, 1).get.sum.item
    assert_equal 14, S.bitwise_or(x, 4).get.sum.item
  end

  def test_shifts
    x = S.full([2], 3, dtype: :int64)
    assert_equal 12, S.bitwise_left_shift(x, 1).get.sum.item
    assert_equal 2, S.bitwise_right_shift(x, 1).get.sum.item
  end

  def test_strides
    x = S.empty_strided([2, 3], [1, 2])
    refute x.is_contiguous
    assert S.contiguous(x).is_contiguous
    assert_equal [3, 2], S.permute(x, [1, 0]).sizes
  end

  def test_copy
    x = S.from_blob([1, 2, 3], [3])
    dest = S.new_zeros(x, [3])
    assert_same dest, S.copy_(dest, x)
    assert S.equal(dest, x)
    refute_equal x.data_ptr, dest.data_ptr
  end

  def test_default_python_configuration
    skip 'CPython enabled' if S.const_defined?(:PyObject, false)

    assert_raises(NotImplementedError) { S.int64_to_pyobject(7) }
  end

  def test_cpu_generator
    generator = S::Generator.new(42)
    assert generator.device.is_cpu
    assert_operator generator.get, :>, 0
  end
end
