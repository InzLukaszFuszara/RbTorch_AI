# frozen_string_literal: true

require 'minitest/autorun'
require 'rbtorch_ai'

# Wartości graniczne nowych adapterów i własność danych poza Ruby.
class UtilitiesTest < Minitest::Test
  C = RbTorchAI::C10
  View = C::StringView
  Vec = C::SmallVector
  Z = C::Complex

  def test_bytes
    input = +"ab\0cd"
    text = View.new(input)
    input.clear
    assert_equal 5, text.size
    assert_equal 0, text[2]
    assert_equal 2, text.find("\0c")
    assert_equal 'cd', text.substr(3).to_s
    assert_nil text.find('xyz')
    assert_raises(RuntimeError) { text.find('a', 0, 3) }
  end

  def test_slice_ownership
    left = View.new('a.b.c')
    right = View.new(left)
    left.remove_suffix(2)
    assert_equal 'a.b', left.data
    assert_equal 3, right.rfind('.')
    assert_equal 0, right.compare(2, 1, 'b')
    assert_raises(FrozenError) { left.swap(right.freeze) }
  end

  def test_patterns
    text = View.new('x--xx')
    assert text.starts_with(120)
    assert text.ends_with('xx')
    assert_equal 1, text.find_first_not_of('x')
    assert_equal 2, text.find_last_of('-')
    assert_nil View.new.find_first_of('a')
    assert_raises(RuntimeError) { View.new.back }
  end

  def test_vector
    v = Vec.new([1, 4])
    v.insert(1, [2, 3])
    v.append(v)
    assert_equal 8, v.size
    assert_equal 64, v.size_in_bytes
    v.erase(2, 6)
    assert_equal [1, 2, 3, 4], v.data
    assert_equal 4, v.pop_back_val
    assert_raises(RuntimeError) { v.pop_back_n(4) }
  end

  def test_vector_copy
    original = Vec.new(2, -4)
    copy = Vec.new(original)
    assert_equal original, copy
    copy.resize(5, 1)
    assert_equal [-4, -4], original.data
    assert_equal 1, copy.back
    assert_raises(RuntimeError) { copy.at(5) }
    assert_raises(FrozenError) { original.freeze.push_back(1) }
  end

  def test_complex
    z = Z.new(2, -3)
    assert_equal Complex(6, -9), (3 * z).to_c
    assert_equal Complex(3, 3), (5 - z).to_c
    assert_equal Complex(-5, -12), (z * z).to_c
  end

  def test_complex_update
    z = Z.new(2, -3)
    z.add!(Z.new(0, 3))
    assert_equal 2, z.real
    assert_equal 0, z.imag
    assert_raises(FrozenError) { z.freeze.imag(2) }
  end
end

# Arytmetyka 64-bitowa i operacje na bitach.
class WordOperationsTest < Minitest::Test
  C = RbTorchAI::C10
  Bits = C::LLVM
  MAX = (2**64) - 1

  def test_masks
    assert_equal 64, Bits.count_leading_zeros(0)
    assert_equal 64, Bits.count_population(MAX)
    assert_equal MAX, Bits.mask_trailing_ones(64)
    assert_equal 1 << 63, Bits.reverse_bits(1)
    assert_equal(-1, Bits.sign_extend32(255, 8))
    assert_raises(RuntimeError) { Bits.sign_extend64(0, 65) }
  end

  def test_alignment
    assert_equal 17, Bits.align_to(17, 8, 1)
    assert_equal 16, Bits.align_down(17, 8)
    assert_equal 7, Bits.offset_to_alignment(17, 8)
    assert_equal 3, Bits.divide_ceil(17, 8)
    assert_raises(RuntimeError) { Bits.align_to(10, 0) }
  end

  def test_unsigned_limits
    assert_equal MAX, Bits.saturating_multiply(MAX, 3)
    assert_equal MAX, Bits.saturating_add(MAX, 1)
    assert_equal MAX, Bits.make_64((2**32) - 1, (2**32) - 1)
    assert_raises(RangeError) { Bits.hi_32(-1) }
    assert_raises(RangeError) { Bits.lo_32(MAX + 1) }
  end

  def test_ieee
    assert_equal 0x3f80_0000, Bits.float_to_bits(1.0)
    assert_equal 1 << 63, Bits.double_to_bits(-0.0)
    assert_in_delta 1.5, Bits.bits_to_float(0x3fc0_0000)
    assert Bits.bits_to_double(0x7ff8_0000_0000_0000).nan?
  end

  def test_bitset_copy
    bits = C::Bitset.new
    bits.set(1)
    bits.set(5)
    copy = C::Bitset.new(bits)
    assert_equal [1, 5], copy.for_each_set_bit.to_a
    bits.for_each_set_bit { |i| bits.unset(i) }
    assert bits.is_entirely_unset
    assert copy.get(1)
    assert_raises(RuntimeError) { bits.set(C::Bitset.num_bits) }
  end
end

# Kształty, typy dynamiczne i słabe referencje.
class ShapeValuesTest < Minitest::Test
  C = RbTorchAI::C10
  Box = C::IValue

  def test_dynamic
    traits = C::DynamicTypeTrait
    type = traits.get_base_type(:IntType)
    assert_equal traits.tag_value(:IntType), type.tag
    assert_equal :IntType, type.dynamic_kind
    assert_equal C::IntType.get, type.fallback
    assert_raises(TypeError) { traits.get_base_type(:ListType) }
  end

  def test_qualified_name
    prefix = C::QualifiedName.new(%w[model layers])
    name = C::QualifiedName.new(prefix, 'output')
    assert prefix.is_prefix_of(name)
    assert_equal 'model.layers.output', name.qualified_name
    assert_equal 'model.layers', name.prefix
    assert_equal %w[model layers output], name.atoms
  end

  def test_autograd_copy
    state = C::AutogradState.get_tls_state
    previous = state.get_grad_mode
    state.set_grad_mode(!previous)
    refute_equal previous, state.get_grad_mode
    assert_equal previous, C::AutogradState.get_tls_state.get_grad_mode
  end

  def test_ranks
    shape = C::SymbolicShape.new([nil, 4, 5])
    assert_nil C::SymbolicShape.new.rank
    assert_equal [true, false, false], shape.symbolic_dims
    assert_equal 4, shape[1].static_size
    refute shape.is_complete
    assert_raises(RuntimeError) { shape.at(3) }
  end

  def test_varying_shape
    a = C::VaryingShape.new([3, 4])
    b = C::VaryingShape.new([3, 5])
    assert_equal [3, 4], a.concrete_sizes
    assert_equal [3, nil], a.merge(b).sizes
    assert_nil a.merge(b).concrete_sizes
    assert_nil C::VaryingShape.new.size
  end

  def test_tensor_metadata
    tensor = RbTorchAI.ones([2, 3, 5])
    type = C::TensorType.create(tensor)
    impl = tensor.get_intrusive_ptr
    assert_equal type.sizes.concrete_sizes, impl.sizes_default
    assert_equal [15, 5, 1], impl.strides_default
    assert_equal 30, impl.sym_numel_default.expect_int
    assert impl.is_contiguous_default
    assert_equal 3, impl.dim_default
  end

  def test_weak_value
    box = Box.new([1, 2])
    weak = C::WeakIValue.new(box)
    assert weak.lock.is(box)
    assert weak.is_same_identity(C::WeakIValue.new(weak))
    assert_equal 5, C::WeakIValue.new(Box.new(5)).lock.to_int
  end

  def test_await_result
    pending = C::Await.new(C::IntType.get)
    refute pending.completed
    assert_raises(RuntimeError) { pending.wait }
    assert_raises(TypeError) { pending.mark_completed(Box.new(false)) }
    pending.mark_completed(Box.new(42))
    assert_equal 42, Box.new(pending).to_await.wait.to_int
  end

  def test_await_cycles
    pending = C::Await.new(C::AnyType.get)
    assert_raises(RuntimeError) { pending.set_args([Box.new(pending)]) }
    assert_raises(RuntimeError) { pending.mark_completed(Box.new([pending])) }
    assert_empty pending.args
  end
end
