# frozen_string_literal: true

require 'minitest/autorun'
require 'tempfile'
require 'stringio'
require 'rbtorch_ai'

class SerializationTest < Minitest::Test
  T = RbTorchAI

  def setup
    @value = T.arange(6, dtype: :int64).reshape([2, 3])
  end

  def test_tensor_file
    Tempfile.create do |file|
      T.save(@value, file.path)
      restored = T.load(file.path, device: :cpu)
      assert T.equal(@value, restored)
      assert_equal :int64, restored.scalar_type
      assert_equal [2, 3], restored.sizes
    end
  end

  def test_tensor_target
    target = T.zeros([2, 3], dtype: :int64)
    Tempfile.create do |file|
      T.save(@value, file.path)
      assert_same target, T.load(target, file.path)
      assert T.equal(@value, target)
    end
  end

  def test_tensor_list
    Tempfile.create do |file|
      T.save([@value, T.ones([1])], file.path)
      values = T.load([], file.path)
      assert_equal 2, values.size
      assert T.equal(@value, values.first)
      assert_in_delta 1, values.last.item
    end
  end

  def test_model
    model = T::Nn::LinearImpl.new(3, 1)
    restored = T::Nn::LinearImpl.new(3, 1)
    Tempfile.create do |file|
      T.save(model, file.path)
      assert_same restored, T.load(restored, file.path)
    end
    assert T.equal(model.parameters.first, restored.parameters.first)
  end

  def test_optimizer
    weight = T.ones([1]).requires_grad_
    opt = T::Optim::Adam.new([weight])
    weight.sum.backward
    opt.step
    other = T::Optim::Adam.new([weight])
    Tempfile.create do |file|
      T.save(opt, file.path)
      T.load(other, file.path)
    end
    assert_equal 1, other.state.size
  end

  def test_invalid_input
    Tempfile.create do |file|
      assert_raises(TypeError) { T.save([@value, 1], file.path) }
      assert_raises(RuntimeError) { T.load(file.path) }
    end
  end
end

class ArchiveTest < Minitest::Test
  S = RbTorchAI::Serialize

  def setup
    @output = S::OutputArchive.new
    @input = S::InputArchive.new
    @tensor = RbTorchAI.ones([2])
  end

  def test_buffer
    @output.call('running', @tensor, is_buffer: true)
    target = RbTorchAI.zeros([2])
    restore
    assert_same target, @input.call('running', target, is_buffer: true)
    assert_equal 2, target.sum.item
  end

  def test_scalars
    values = { 'epoch' => 3, 'rate' => 0.125, 'trained' => false, 'note' => 'cpu' }
    values.each { |key, value| @output.write(key, value) }
    restore
    assert_equal values.keys.sort, @input.keys.sort
    values.each { |key, value| assert_equal value, @input.read(key, :value) }
  end

  def test_nested
    child = S::OutputArchive.new(@output.compilation_unit)
    child.write('weight', @tensor)
    @output.write('layer', child)
    restore
    nested = @input.read('layer', S::InputArchive.new)
    assert RbTorchAI.equal(@tensor, nested.read('weight'))
  end

  def test_missing
    @output.write('present', @tensor)
    restore
    assert_nil @input.try_read('missing')
    assert_nil @input.try_read('other', S::InputArchive.new)
    assert_raises(RuntimeError) { @input.read('absent') }
    assert_equal 2, @input.try_read('present').sum.item
  end

  def test_file
    @output.write('layer', @tensor)
    Tempfile.create do |file|
      @output.save_to(file.path)
      @input.load_from(file.path, RbTorchAI::C10::Device.new(:cpu))
    end
    assert_equal ['layer'], @input.keys
  end

  def test_move_input
    @output.write('item', @tensor)
    restore
    moved = S::InputArchive.new.assign(@input)
    assert_equal ['item'], moved.keys
    assert_raises(RuntimeError) { @input.keys }
    moved.close
    assert_nil moved.close
    assert_raises(RuntimeError) { moved.keys }
  end

  def test_move_output
    source = S::OutputArchive.new
    source.write('weights', @tensor)
    @output.assign(source)
    assert_raises(RuntimeError) { source.write('test', @tensor) }
    restore
    assert_equal ['weights'], @input.keys
  end

  def test_invalid_entry
    assert_raises(TypeError) { @output.write('bad', Object.new) }
    assert_raises(RuntimeError) { @output.write('self', @output) }
  end

  private

  def restore
    io = StringIO.new(''.b)
    @output.save_to(io)
    io.rewind
    @input.load_from(io)
  end
end
