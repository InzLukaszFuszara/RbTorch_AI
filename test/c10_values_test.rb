# frozen_string_literal: true

require 'minitest/autorun'
require 'rbtorch_ai'
require_relative 'c10_profile'

# Wartości c10 oraz konwersje zagnieżdżone.
class C10ValuesTest < Minitest::Test
  T = RbTorchAI
  C = T::C10
  Box = C::IValue

  def test_mapping
    file = File.expand_path('../audit/c10-1.3.tsv', __dir__)
    File.readlines(file, chomp: true, encoding: 'UTF-8').drop(1).each do |row|
      path = row.split("\t").last
      next if C10Profile.optional?(path)

      owner, separator, method = path.split(/([.#])/, 2)
      klass = Object.const_get(owner)
      assert separator == '.' ? klass.respond_to?(method) : klass.method_defined?(method), row
    end
  end

  def test_integer_limits
    [-(2**63), (2**63) - 1].each do |n|
      assert_equal n, Box.new(n).to_int
      assert_equal n, C::SymInt.new(n).expect_int
    end
  end

  def test_integer_overflow
    assert_raises(RangeError) { Box.new(2**63) }
    assert_raises(RangeError) { Box.new(-(2**63) - 1) }
  end

  def test_nested_values
    items = C::Tuple.create([nil, true, "ab\0c", Complex(1, -3), [1, 2.5]])
    assert items.is_tuple
    assert_equal [nil, true, "ab\0c", Complex(1, -3), [1, 2.5]], items.to_tuple
    box = Box.new({ 'a' => [items], 'b' => { 1 => false } })
    assert_equal({ 'a' => [items.to_tuple], 'b' => { 1 => false } }, box.to_generic_dict)
    assert Box.new(box).is_same_identity(box)
    assert_raises(TypeError) { box.to_list }
  end

  def test_invalid_containers
    cycle = []
    cycle << cycle
    assert_raises(RuntimeError) { Box.new(cycle) }
    assert_raises(TypeError) { Box.new({ 1 => 2, 'k' => 3 }) }
    assert_raises(TypeError) { Box.new([Object.new]) }
    assert_equal({}, Box.new({}).to_generic_dict)
    assert_equal [], Box.new([]).to_list
  end

  def test_lists
    [[1, 3], [1.5, 2.0], [false, true], [Complex(0, 3)]].zip(%i[int double bool complex_double]) do |values, type|
      box = Box.new(values)
      assert box.public_send("is_#{type}_list")
      assert_equal values, box.public_send("to_#{type}_list")
    end
    assert_raises(TypeError) { Box.new([1]).to_double_list }
    assert Box.new.is_none
    refute Box.new(false).to_bool
  end

  def test_alias_lifetime
    boxes = tensor_boxes
    GC.start
    base, view = boxes.to_tensor_list
    assert Box.new(base).is_alias_of(Box.new(view))
    check_storage(base, view)
    view.fill_(5)
    assert_equal 20, base.sum.item
  end

  def test_resources
    device = C::Device.new('cpu:0')
    stream = C::Stream.new(device)
    generator = T::Generator.new(45)
    assert_equal device, Box.new(device).to_device
    assert_equal stream, Box.new(stream).to_stream
    assert_equal generator, Box.new(generator).to_generator
    assert generator.device.is_cpu
  end

  private

  def check_storage(base, view)
    assert_operator base.storage.use_count, :>=, 2
    assert_equal base.storage.nbytes, base.storage.sym_nbytes
    assert Box.new(base.storage).to_storage.is_alias_of(view.storage)
  end

  def tensor_boxes
    base = T.ones([4])
    Box.new([base, base.view([2, 2])])
  end
end

# Konwersje skalarów i opcje fabryk.
class C10OptionsTest < Minitest::Test
  T = RbTorchAI
  C = T::C10

  def test_constant_symbols
    small = C::SymInt.new(2)
    large = C::SymInt.new(3)
    refute small.is_symbolic
    assert small.has_hint
    assert small.sym_lt(large).sym_and(C::SymBool.new(true)).expect_bool
    assert_equal [2, 3], T.ones([small, large]).sizes
    assert_raises(TypeError) { small.sym_lt(0.25) }
  end

  def test_symbolic_float
    f = C::SymFloat.new(0.25)
    assert_equal 0.25, f.expect_float
    assert f.sym_eq(f).sym_not.sym_or(C::SymBool.new(true)).expect_bool
  end

  def test_scalar_conversions
    assert T::Scalar.new(false).is_boolean
    assert_equal 7, T::Scalar.new(7).to_long
    assert_equal(-3.5, (-T::Scalar.new(3.5)).to_double)
  end

  def test_complex
    z = T::Scalar.new(Complex(1, 2))
    assert z.is_complex
    assert_equal Complex(1, -2), z.conj.to_complex_double
  end

  def test_options
    empty = T::TensorOptions.new
    assert_nil empty.dtype_opt
    assert_nil empty.device_opt
    opts = empty.device(:cpu).layout(:strided).requires_grad(true).pinned_memory(false)
    refute opts.pinned_memory_opt
    assert opts.has_pinned_memory
    check_factory(opts)
  end

  def check_factory(opts)
    merged = opts.merge_in(T::TensorOptions.new(:float64))
    refute opts.has_dtype
    tensor = T.ones([2], merged)
    assert tensor.requires_grad
    assert_equal :float64, tensor.scalar_type
    assert_raises(ArgumentError) { T.ones([1], merged, device: :cpu) }
  end

  def test_optional_views
    ref = C::OptionalArrayRef.new([]).value
    assert ref.empty
    assert_equal 0, ref.size
    ref.assign([1, 2])
    ref.vec.clear
    assert ref.equals(C::ArrayRef.new([1, 2]))
  end
end
