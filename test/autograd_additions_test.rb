# frozen_string_literal: true

require 'minitest/autorun'
require 'rbtorch_ai'

# Deklaracje autogradu i TorchScript dodane w LibTorch 2.15 (etap 2.5), których wynik zależy od
# czasu, procesu lub symbolu niewyeksportowanego; pozostałe porównują z C++ testy autograd_api i jit_api.
class AutogradAdditionsTest < Minitest::Test
  T = RbTorchAI
  A = T::Autograd
  P = A::Profiler
  J = T::Jit

  class Doubled < A::Function
    def self.forward(ctx, inputs)
      ctx.save_for_backward(inputs)
      [inputs[0].mul(2)]
    end

    def self.backward(_ctx, grads) = grads
  end

  def test_node_creation_hooks
    node = Class.new(A::Node) { def apply(inputs) = inputs }.new
    refute node.node_creation_hooks_fired
    A.fire_node_creation_hooks(node)
    assert node.node_creation_hooks_fired
    other = Class.new(A::Node).new
    other.set_node_creation_hooks_fired
    assert other.node_creation_hooks_fired
    assert_raises(RuntimeError) { A.fire_node_creation_hooks(nil) }
  end

  # Bez interpretera każdy licznik zgłasza błąd. W wariancie --enable-python węzeł bez obiektu Pythona
  # daje false z try_incref_pyobject i błąd z pozostałych.
  def test_python_slot_without_python_object
    node = T.ones([1]).requires_grad_.mul(2).grad_fn
    assert_operator node.pyobj_slot, :>, 0
    %i[incref_pyobject decref_pyobject].each { |name| assert_raises(RuntimeError) { node.public_send(name) } }
    if T.const_defined?(:Python) && T::Python.respond_to?(:thp_variable_wrap)
      refute node.try_incref_pyobject
    else
      assert_raises(RuntimeError) { node.try_incref_pyobject }
    end
  end

  def test_released_custom_node
    output = Doubled.apply([T.ones([2]).requires_grad_])[0]
    output.grad_fn.release_resources
    refute output.grad_fn.next_edge(0).is_valid
    assert_raises(RuntimeError) { output.sum.backward }
  end

  def test_stale_capture_stream
    stream = T::C10::Stream.new(:cpu)
    error = assert_raises(RuntimeError) { A.maybe_override_stale_capture_stream(nil, stream, 'Mul') }
    assert_match(/node_stream must be set and non-capturing/, error.message)
    error = assert_raises(RuntimeError) { A.maybe_override_stale_capture_stream(stream, stream, 'Mul') }
    assert_match(/capturing_stream must be set and capturing/, error.message)
  end

  def test_saved_hooks_without_python
    hooks = A::SavedVariableHooks.new(->(_) {}, -> { T.ones([1]) })
    assert_nil hooks.retrieve_unpack_hook
  end

  def test_input_buffer_closes
    buffer = A::InputBuffer.new(1)
    buffer.close
    assert_raises(RuntimeError) { buffer.size }
  end

  def test_kineto_event_fields # rubocop:disable Metrics/AbcSize
    event = profiled { T.cat([T.ones([2, 3]), T.ones([4, 3])], 0) }.find { |item| item.name == 'aten::cat' }
    assert_equal [[[2, 3], [4, 3]], []], event.structured_input_shapes
    assert_equal [[[3, 1], [3, 1]], []], event.structured_input_strides
    assert_equal [false, false], [event.is_hidden_event, event.flow_start]
    assert_equal [-1, -1, -1], [event.python_id, event.python_parent_id, event.python_module_id]
    [event.flow_id, event.flow_type, event.external_id].each { |value| assert_kind_of Integer, value }
    assert_kind_of Hash, event.typed_metadata
    assert_kind_of String, event.metadata_json
  end

  def test_prepare_profiler_arguments
    config = P::ProfilerConfig.new(:kineto)
    P.prepare_profiler(config, [:cpu], { cpu: %w[CPU_OP USER_ANNOTATION] }, { 'name' => 'value' })
    P.enable_profiler(config, [:cpu])
    refute_nil P.disable_profiler
    assert_raises(TypeError) { P.prepare_profiler(config, [:cpu], [:cpu]) }
    assert_raises(TypeError) { P.prepare_profiler(config, [:cpu], { unknown: [] }) }
    assert_raises(RuntimeError) { P.prepare_profiler(config, [:cpu], { cpu: ['unknown'] }) }
  end

  def test_pop_checks_types_before_the_stack
    stack = J::Stack.new([1, 2.0])
    assert_raises(RuntimeError) { J.pop(stack, %i[int int]) }
    assert_raises(RuntimeError) { J.pop(stack, [:unknown]) }
    assert_raises(RuntimeError) { J.pop(stack, %i[int float int]) }
    assert_equal 2, stack.size
    assert_equal [1, 2.0], J.pop(stack, %i[int scalar])
  end

  def test_empty_calls
    calls = J::ErrorReport::Calls.new
    range = J::SourceRange.new(J::Source.new('x'), 0, 1)
    assert_raises(RuntimeError) { calls.pop_back }
    assert_raises(RuntimeError) { calls.update_pending_range(range) }
  end

  private

  def profiled
    config = P::ProfilerConfig.new(:kineto, true)
    P.prepare_profiler(config, [:cpu])
    P.enable_profiler(config, [:cpu])
    yield
    P.disable_profiler.events
  end
end
