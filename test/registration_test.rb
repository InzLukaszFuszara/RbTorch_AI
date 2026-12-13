# frozen_string_literal: true

require 'minitest/autorun'
require 'rbtorch_ai'

class RegistrationTest < Minitest::Test
  T = RbTorchAI
  S = T::Stable
  F = T::CppFunction

  def setup
    @lib = T::Library.new(:def, 'ruby_registration')
    @input = S.full([2], 3.0)
  end

  def teardown
    @lib.close
  end

  def test_boxed_kernel
    @lib.def('scale(Tensor input, int factor=2) -> Tensor') { |x, factor| x.mul(factor) }
    GC.start
    assert_equal 'ruby_registration::scale', @lib._resolve('scale')
    assert_equal 12, invoke('scale').get.sum.item
    assert_equal 24, invoke('scale', 4).get.sum.item
  end

  def test_reset
    @lib.def('square(Tensor x) -> Tensor', F.make_from_boxed_function(&:square).debug('ruby square'))
    assert_equal 18, invoke('square').get.sum.item
    @lib.reset
    assert_raises(RuntimeError) { invoke('square') }
  end

  def test_separate_implementation
    @lib.def('negate(Tensor x) -> Tensor')
    impl = T::Library.new(:impl, 'ruby_registration', :CPU)
    impl.impl_unboxed('negate', &:neg)
    assert_equal(-6, invoke('negate').get.sum.item)
  ensure
    impl&.close
  end

  def test_functor
    function = F.make_from_boxed_functor(->(x) { [x, x.neg] })
    @lib.def('pair(Tensor x) -> (Tensor, Tensor)', function)
    function.close
    positive, negative = invoke('pair')
    assert_equal 6, positive.get.sum.item
    assert_equal(-6, negative.get.sum.item)
  end

  def test_kernel_error
    @lib.def('fail_op(Tensor input) -> Tensor') { raise ArgumentError, 'inside kernel' }
    assert_equal 'inside kernel', assert_raises(ArgumentError) { invoke('fail_op') }.message
  end

  def test_function_move
    source = F.new(&:square)
    target = F.make_fallthrough.assign(source)
    assert_raises(IOError) { @lib.def('gone(Tensor x) -> Tensor', source) }
    @lib.def('copied(Tensor x) -> Tensor', target)
    assert_equal 18, invoke('copied').get.sum.item
  end

  def test_library_move
    @lib.def('saved(Tensor x) -> Tensor', &:neg)
    fragment = T::Library.new(:fragment, 'ruby_registration')
    fragment.assign(@lib)
    assert_raises(RuntimeError) { @lib.reset }
    assert_equal(-6, invoke('saved').get.sum.item)
  ensure
    fragment&.close
  end

  def test_invalid_definition
    assert_raises(RuntimeError) { @lib.def('invalid(') }
    assert_raises(ArgumentError) { F.new }
    assert_raises(RuntimeError) { T::Library.new(:invalid, 'other') }
  end

  def test_custom_class
    type = @lib.class_('TensorHolder')
    assert_instance_of T::Class_, type
    assert_same type, type.def('negative', &:neg)
    assert_same type, type.def_static('square', &:square)
    assert_same type, type.def_readonly('value')
    assert_same type, type.def_readwrite('data')
    assert_same type, type.def_property('result', :abs.to_proc)
    assert_same type, type.def_pickle
  end

  private

  def invoke(name, *args)
    S.call_dispatcher("ruby_registration::#{name}", '', [@input, *args])
  end
end
