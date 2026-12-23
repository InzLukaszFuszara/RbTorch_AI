# frozen_string_literal: true

require 'minitest/autorun'
require 'objspace'
require 'rbtorch_ai'

# RbTorchAI.tidy zwalnia tensory pośrednie na końcu bloku (2.15).
class TidyTest < Minitest::Test # rubocop:disable Metrics/ClassLength
  T = RbTorchAI
  Pair = Struct.new(:input, :other)

  def test_intermediate_tensors_are_released
    x = T.ones([1000])
    middle = nil
    result = T.tidy do
      middle = x + 1
      middle * 2
    end
    refute middle.defined
    assert_operator ObjectSpace.memsize_of(middle), :<, 1000
    assert_equal [4000.0, 1000.0], [result.sum.item, x.sum.item]
  end

  def test_results_in_containers
    array, hash, pair = T.tidy { [[T.ones([2])], { a: T.ones([3]), b: 1 }, Pair.new(T.ones([4]), nil)] }
    assert_equal([2.0, 3.0, 4.0], [array[0], hash[:a], pair.input].map { |tensor| tensor.sum.item })
    assert_nil(T.tidy { nil })
    assert_equal(5, T.tidy { 5 })
  end

  def test_nested_blocks
    inner = nil
    kept = []
    outer = T.tidy do
      inner = T.tidy { T.tidy { kept << T.keep(T.ones([3])) } && T.ones([2]) }
      inner.sum
    end
    refute inner.defined
    assert_equal [2.0, 3.0], [outer.item, kept.first.sum.item]
  end

  def test_blocks_left_early # rubocop:disable Metrics/AbcSize
    tensor = nil
    assert_raises(KeyError) { T.tidy { (tensor = T.ones([2])) && raise(KeyError) } }
    refute tensor.defined
    [1].each { T.tidy { (tensor = T.ones([2])) && break } }
    refute tensor.defined
    after = T.ones([2])
    T.tidy { nil }
    assert after.defined
    assert_raises(LocalJumpError) { T.tidy }
  end

  # Bloki dwóch wątków nakładają się w czasie, a każdy zwalnia tylko swoje tensory.
  def test_other_threads_keep_their_tensors # rubocop:disable Metrics/AbcSize, Metrics/MethodLength
    ready = Queue.new
    go = Queue.new
    other = Thread.new do
      T.tidy do
        tensor = T.ones([5])
        ready << tensor
        go.pop
        tensor.sum
      end
    end
    mine = nil
    foreign = T.tidy { (mine = T.ones([2])) && ready.pop }
    assert_equal [false, true], [mine.defined, foreign.defined]
    go << 1
    assert_equal 5.0, other.value.item
    refute foreign.defined
  end

  # Graf, gradienty i parametry należą do LibTorch, więc trening w bloku daje te same wyniki.
  def test_training_gives_the_same_weights # rubocop:disable Metrics/AbcSize, Metrics/MethodLength
    weights = [false, true].map do |tidy|
      T.manual_seed(3)
      model = T::Nn::Sequential.new(T::Nn::LinearImpl.new(4, 8), T::Nn::ReLUImpl.new, T::Nn::LinearImpl.new(8, 1))
      optimizer = T::Optim::Adam.new(model.parameters, lr: 0.01)
      x = T.randn([16, 4])
      10.times do
        step = lambda do
          optimizer.zero_grad
          model.forward(x).pow(2).mean.backward
          optimizer.step
          nil
        end
        tidy ? T.tidy(&step) : step.call
      end
      model.parameters.map { |parameter| parameter.sum.item }
    end
    assert_equal(*weights)
  end

  def test_views_and_hooks_survive # rubocop:disable Metrics/AbcSize, Metrics/MethodLength
    view = T.tidy { T.arange(6).reshape([2, 3]).select(0, 1) }
    assert_equal 12, view.sum.item
    x = T.ones([2], requires_grad: true)
    seen = []
    loss = T.tidy do
      y = x * 3
      y.register_hook { |grad| (seen << grad.sum.item) && nil }
      y.sum
    end
    GC.start
    loss.backward
    assert_equal [[2.0], 6.0], [seen, x.grad.sum.item]
  end

  def test_gc_inside_the_block
    sums = Array.new(20) do |i|
      T.tidy do
        100.times { T.ones([10]) }
        GC.start if (i % 5).zero?
        T.full([10], i).sum
      end
    end
    assert_equal(Array.new(20) { |i| i * 10 }, sums.map { |tensor| tensor.item.to_i })
  end
end
