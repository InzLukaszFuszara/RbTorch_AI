# frozen_string_literal: true

# Wyrażenia Ruby dla wierszy tools/autograd_reference.cpp (etap 1.5, autograd).
# Błąd daje [:error, pierwsza linia komunikatu], jak w programie C++.
module AutogradApiCases
  T = RbTorchAI
  A = T::Autograd

  def self.values(tensor)
    return nil if tensor.nil?

    flat = tensor.detach.to(dtype: :float64).contiguous.reshape([-1])
    (0...flat.numel).map { |i| flat.select(0, i).item }
  end

  def self.guarded
    yield
  rescue StandardError => e
    [:error, e.message.lines.first.chomp]
  end

  def self.leaf(data) = T.tensor(data, dtype: :float64).requires_grad_
  def self.scalar(value) = T.full([], value, dtype: :float64).requires_grad_
  def self.plain(data) = T.tensor(data, dtype: :float64)

  # Funkcje użytkownika odpowiadające strukturom z programu C++.
  class Square < A::Function
    def self.forward(ctx, inputs)
      ctx.save_for_backward(inputs)
      [inputs[0].mul(inputs[0])]
    end

    def self.backward(ctx, grads)
      [grads[0].mul(2).mul(ctx.get_saved_variables[0])]
    end
  end

  class MulPair < A::Function
    def self.forward(ctx, inputs)
      ctx.save_for_backward(inputs)
      inputs[0].mul(inputs[1]).then { |out| [out] }
    end

    def self.backward(ctx, grads)
      a, b = ctx.get_saved_variables
      [ctx.needs_input_grad(0) ? grads[0].mul(b) : nil, ctx.needs_input_grad(1) ? grads[0].mul(a) : nil]
    end
  end

  class DoubleInPlace < A::Function
    def self.forward(ctx, inputs)
      inputs[0].mul!(2)
      ctx.mark_dirty(inputs)
      inputs
    end

    def self.backward(_ctx, grads) = [grads[0].mul(2)]
  end

  # Dodaje gradient do bufora wejścia w miejscu i nie zwraca gradientu.
  class DirectAdd < A::Function
    singleton_class.attr_accessor :seen

    def self.forward(_ctx, inputs) = [inputs[0].mul(5)]

    def self.backward(_ctx, grads)
      buffer = A.get_current_input_grad_buffers(A.get_current_node)[0]
      self.seen = AutogradApiCases.values(buffer)
      buffer.add!(grads[0].mul(5))
      [nil]
    end
  end

  class ArgMax < A::Function
    def self.forward(ctx, inputs)
      x = inputs[0]
      index = x.argmax
      ctx.mark_non_differentiable([index])
      ctx.save_for_backward([T.one_hot(index, x.numel).to(dtype: x.dtype)])
      [x.max, index]
    end

    def self.backward(ctx, grads) = [grads[0].mul(ctx.get_saved_variables[0])]
  end

  SEEN = [] # rubocop:disable Style/MutableConstant

  # Dwa wyjścia; backward zapisuje, które gradienty są zdefiniowane.
  class SplitOn < A::Function
    def self.forward(ctx, inputs)
      ctx.set_materialize_grads(materialize?)
      [inputs[0].mul(1), inputs[0].mul(2)]
    end

    def self.materialize? = true

    def self.backward(_ctx, grads)
      SEEN.replace([!grads[0].nil?, !grads[1].nil?])
      g = grads[0].clone
      g = g.add(grads[1].mul(2)) if grads[1]
      [g]
    end
  end

  class SplitOff < SplitOn
    def self.materialize? = false
  end

  class Failing < A::Function
    def self.forward(_ctx, inputs) = [inputs[0].mul(1)]
    def self.backward(_ctx, _grads) = raise(ArgumentError, 'backward failed')
  end

  BACKWARD = ->(tensors, **options) { A.backward(tensors, **options) }

  CASES = {
    'higher_order' => lambda {
      x = scalar(3.0)
      g1 = A.grad([x.pow(3)], [x], create_graph: true).first
      g2 = A.grad([g1], [x], create_graph: true).first
      g3 = A.grad([g2], [x]).first
      [values(g1), values(g2), values(g3), g1.requires_grad, g3.requires_grad]
    },
    'accumulate' => lambda {
      x = scalar(3.0)
      y = x.mul(x)
      A.backward([y], retain_graph: true)
      first = values(x.grad)
      A.backward([y])
      [first, values(x.grad)]
    },
    'backward_twice' => lambda {
      y = scalar(3.0).exp
      A.backward([y])
      guarded { A.backward([y]) }
    },
    'unused_allowed' => lambda {
      x = scalar(3.0)
      A.grad([x.mul(x)], [x, scalar(1.0)], allow_unused: true).map { |g| values(g) }
    },
    'unused_error' => -> { guarded { A.grad([scalar(3.0).square], [scalar(1.0)]) } },
    'implicit_grad' => -> { guarded { leaf([1.0, 2.0]).square.backward } },
    'explicit_grad' => lambda {
      x = leaf([1.0, 2.0])
      x.mul(x).backward(plain([3.0, 5.0]))
      values(x.grad)
    },
    'inputs_subset' => lambda {
      a = scalar(2.0)
      b = scalar(5.0)
      a.mul(b).backward(inputs: [b])
      [values(a.grad), values(b.grad)]
    },
    'leaf_inplace' => -> { guarded { leaf([1.0, 2.0]).add!(1) } },
    'version_counter' => lambda {
      b = leaf([1.0, 2.0]).mul(2)
      c = b.sin
      b.add!(1)
      guarded { c.sum.backward }
    },
    'integer_requires_grad' => -> { guarded { T.ones([2], dtype: :int64).requires_grad_ } },
    'graph_state' => lambda {
      x = leaf([1.0, 2.0])
      y = x.mul(x).sum
      node = y.grad_fn
      edge = node.next_edge(0)
      acc = edge.function.next_edge(0).function
      [node.name, node.num_inputs, node.num_outputs, edge.function.name, edge.input_nr, acc.name,
       x.is_leaf, y.is_leaf, y.requires_grad, x.grad_fn.nil?, y.output_nr]
    },
    'retain_grad' => lambda {
      x = leaf([1.0, 2.0])
      h = x.mul(3)
      h.retain_grad
      h.mul(h).sum.backward
      [values(h.grad), values(x.grad), h.retains_grad]
    },
    'hook_scale' => lambda {
      x = scalar(3.0)
      x.register_hook { |g| g.mul(2) }
      x.mul(x).backward
      values(x.grad)
    },
    'hook_removed' => lambda {
      x = scalar(3.0)
      calls = 0
      first = x.register_hook { |g| (calls += 1) && g.mul(10) }
      x.register_hook { |g| g.add(1) }
      x.remove_hook(first)
      x.mul(x).backward
      [values(x.grad), calls]
    },
    'hook_order' => lambda {
      x = scalar(1.0)
      seen = []
      x.register_hook { |g| (seen << 'a') && g.mul(2) }
      x.register_hook { |g| (seen << 'b') && g.add(3) }
      x.mul(5).backward
      [seen, values(x.grad)]
    },
    'hook_observe' => lambda {
      x = scalar(2.0)
      seen = []
      x.register_hook { |g| (seen << values(g)) && nil }
      x.mul(4).backward
      [seen, values(x.grad)]
    },
    'hook_shape' => lambda {
      x = leaf([1.0, 2.0])
      x.register_hook(&:sum)
      guarded { x.mul(x).sum.backward }
    },
    'hook_intermediate' => lambda {
      x = scalar(3.0)
      h = x.mul(2)
      h.register_hook { |g| g.mul(100) }
      h.mul(h).backward
      values(x.grad)
    },
    'custom_square' => lambda {
      x = leaf([1.0, 3.0])
      y = Square.apply([x]).first
      name = y.grad_fn.name
      y.sum.backward
      [values(y), values(x.grad), name.include?('CppNode')]
    },
    'custom_needs_input_grad' => lambda {
      a = scalar(2.0)
      b = T.full([], 7.0, dtype: :float64)
      MulPair.apply([a, b]).first.backward
      [values(a.grad), values(b.grad), b.requires_grad]
    },
    'custom_dirty' => lambda {
      x = leaf([1.0, 2.0])
      base = x.mul(1)
      version = base._version
      y = DoubleInPlace.apply([base]).first
      same = y.is_same(base)
      y.sum.backward
      [values(y), values(x.grad), same, base._version - version]
    },
    'custom_dirty_leaf' => -> { guarded { DoubleInPlace.apply([leaf([1.0, 2.0])]) } },
    'custom_non_differentiable' => lambda {
      x = leaf([1.0, 5.0, 2.0])
      value, index = ArgMax.apply([x])
      value.backward
      [values(value), index.item, index.requires_grad, values(x.grad)]
    },
    'custom_materialize' => lambda {
      [SplitOn, SplitOff].map do |klass|
        x = scalar(3.0)
        klass.apply([x]).first.backward
        SEEN + [values(x.grad)]
      end
    },
    'custom_double_backward' => lambda {
      x = scalar(3.0)
      g = A.grad([Square.apply([x]).first], [x], create_graph: true).first
      [values(g), values(A.grad([g], [x]).first)]
    },
    'custom_error' => -> { guarded { Failing.apply([scalar(3.0)]).first.backward } },
    'no_grad' => lambda {
      x = scalar(3.0)
      inside = T::NoGradGuard.new { x.mul(2).requires_grad }
      [inside, x.mul(2).requires_grad, T::C10::GradMode.is_enabled]
    },
    'mode_restored_after_error' => lambda {
      grad_inside = inference_inside = nil
      begin
        T::NoGradGuard.new { (grad_inside = T::C10::GradMode.is_enabled) && raise('inside') }
      rescue RuntimeError
        nil
      end
      begin
        T::InferenceMode.new { (inference_inside = T::InferenceMode.is_enabled) && raise('inside') }
      rescue RuntimeError
        nil
      end
      A::AnomalyMode.set_enabled(true, true)
      begin
        A::DetectAnomalyGuard.new(false) { raise 'inside' }
      rescue RuntimeError
        nil
      end
      anomaly = A::AnomalyMode.is_enabled
      A::AnomalyMode.set_enabled(false, true)
      [grad_inside, T::C10::GradMode.is_enabled, inference_inside, T::InferenceMode.is_enabled, anomaly]
    },
    'inference_tensor' => lambda {
      t = T::InferenceMode.new { T.ones([2], dtype: :float64) }
      x = leaf([1.0, 2.0])
      [t.is_inference, guarded { x.mul(t).sum && true }, guarded { t.requires_grad_ && nil }]
    },
    'anomaly_nan' => lambda {
      x = scalar(0.0)
      A::DetectAnomalyGuard.new { guarded { x.div(x).backward } }
    },
    'anomaly_flags' => lambda {
      before = A::AnomalyMode.is_enabled
      inside = A::DetectAnomalyGuard.new(false) { [A::AnomalyMode.is_enabled, A::AnomalyMode.should_check_nan] }
      [before, inside, A::AnomalyMode.is_enabled]
    },
    'dual_levels' => lambda {
      a = A::ForwardAD.enter_dual_level
      error = guarded { A::ForwardAD.enter_dual_level && nil }
      A::ForwardAD.exit_dual_level(a)
      b = A::ForwardAD.enter_dual_level
      A::ForwardAD.exit_dual_level(b)
      [a, error, b]
    },
    'forward_grad' => lambda {
      level = A::ForwardAD.enter_dual_level
      x = plain([1.0, 2.0])
      x._set_fw_grad(plain([10.0, 20.0]), level, true)
      y = x.mul(x)
      tangent = y._fw_grad(level)
      defined = A.is_fw_grad_defined(x)
      A::ForwardAD.exit_dual_level(level)
      [values(tangent), defined, !y._fw_grad(level).nil?]
    },
    'saved_variable' => lambda {
      saved = A::SavedVariable.new(leaf([1.0, 2.0]), false)
      first = saved.unpack
      saved.reset_data
      [values(first), first.requires_grad, guarded { saved.unpack && nil }]
    },
    'saved_variable_output' => lambda {
      y = leaf([1.0, 2.0]).mul(2)
      back = A::SavedVariable.new(y, true).unpack(y.grad_fn)
      [values(back), back.grad_fn.equal?(y.grad_fn)]
    },
    'saved_hooks' => lambda {
      saved = A::SavedVariable.new(plain([1.0, 4.0]), false)
      stored = nil
      hooks = -> { A::SavedVariableHooks.new(->(t) { stored = t.mul(2) }, -> { stored.div(2).add(1) }) }
      before = saved.has_hooks
      saved.register_hooks(hooks.call)
      [before, saved.has_hooks, values(saved.unpack), guarded { saved.register_hooks(hooks.call) && nil }]
    },
    'graph_release' => lambda {
      x = leaf([1.0, 2.0])
      y = x.exp.mul(x).sum
      y.grad_fn.next_edge(0).function.release_variables
      [guarded { y.backward && nil }, true]
    },
    'graph_release_after_backward' => lambda {
      x = leaf([1.0, 2.0])
      y = x.exp.sum
      y.backward(retain_graph: true)
      retained = values(x.grad)
      y.backward
      [retained, values(x.grad), guarded { y.backward && nil }]
    },
    'node_hooks' => lambda {
      x = scalar(2.0)
      y = x.mul(3)
      node = y.grad_fn
      post = 0
      make = -> { A::FunctionPostHook.new { |outputs, _inputs| (post += 1) && outputs } }
      node.add_post_hook(make.call)
      removed = node.add_post_hook(make.call)
      first = node.del_post_hook(removed)
      second = node.del_post_hook(removed)
      node.add_pre_hook(A::FunctionPreHook.new { |grads| [grads[0].mul(10)] })
      y.backward(retain_graph: true)
      [first, second, post, values(x.grad), node.pre_hooks.size, node.post_hooks.size]
    },
    'input_metadata' => lambda {
      meta = A::InputMetadata.new(T.ones([2, 3], dtype: :float64))
      big = T.ones([4, 2, 3], dtype: :float64)
      [meta.is_same_shape(T.zeros([2, 3])), meta.is_same_shape(T.zeros([3, 2])),
       meta.is_expandable_to_shape(big), meta.is_expandable_to_shape(T.ones([3])),
       values(meta.reduce_grad(big).sum([0])), meta.was_default_constructed,
       A::InputMetadata.new.was_default_constructed, values(meta.zeros_like.sum)]
    },
    'input_metadata_error' => lambda {
      meta = A::InputMetadata.new(T.ones([2, 3], dtype: :float64))
      guarded { meta.maybe_reduce(0, T.ones([3, 2], dtype: :float64)) { |m| "hook: #{m}" } && nil }
    },
    'edge' => lambda {
      y = leaf([1.0]).mul(2)
      empty = A::Edge.new
      a = A::Edge.new(y.grad_fn, 0)
      [empty.is_valid, a.is_valid, a == A::Edge.new(y.grad_fn, 0), a != A::Edge.new(y.grad_fn, 1),
       empty == A::Edge.new]
    },
    'gradient_edge' => lambda {
      x = leaf([1.0])
      edges = A.collect_next_edges(x, x.mul(2))
      [edges.size, edges[0].function.name, edges[1].function.name]
    },
    'requires_grad_helpers' => lambda {
      a = leaf([1.0])
      b = T.ones([1], dtype: :float64)
      [A.compute_requires_grad(a, b), A.compute_requires_grad(b), A.any_variable_requires_grad([b, a]),
       A.any_variable_requires_grad([b]), A.is_differentiable_type(:float32), A.is_differentiable_type(:int64),
       A.is_differentiable_type(:complex128)]
    },
    'check_input_variables' => lambda {
      a = leaf([1.0])
      [guarded { A.check_input_variables('Name', [a], 2) }, guarded { A.check_input_variables('Name', [a, nil], 2, 1) }]
    },
    'fallback_mode' => lambda {
      before = A.get_autograd_fallback_mode
      A.set_autograd_fallback_mode(:nothing)
      after = A.get_autograd_fallback_mode
      A.set_autograd_fallback_mode(before)
      error = guarded { A.set_autograd_fallback_mode(:error) }
      [before, after, error, A.get_autograd_fallback_mode]
    },
    'creation_meta' => lambda {
      [A.propagate_creation_meta(:default, :no_grad_mode), A.propagate_creation_meta(:no_grad_mode, :default),
       A.propagate_creation_meta(:multi_output_node, :inference_mode)]
    },
    'view_inplace' => lambda {
      parts = leaf([1.0, 2.0, 3.0, 4.0]).mul(1).split(2)
      guarded { parts[0].mul!(2) && nil }
    },
    'view_no_grad_inplace' => lambda {
      x = leaf([1.0, 2.0])
      view = T::NoGradGuard.new { x.view([2]) }
      guarded { view.mul!(2) && nil }
    },
    'view_rebase' => lambda {
      x = leaf([1.0, 2.0, 3.0])
      base = x.mul(1)
      view = base.narrow(0, 0, 2)
      view.mul!(3)
      base.sum.backward
      [values(x.grad), view.grad_fn.name, base.grad_fn.name]
    },
    'type_and_size' => lambda {
      z = A::TypeAndSize.new(T.ones([2, 3], dtype: :float32)).zeros
      [values(z.sum), z.dim, 'Float']
    },
    'set_data' => lambda {
      x = leaf([1.0, 2.0])
      x.set_data(plain([5.0, 6.0, 7.0]))
      x.mul(x).sum.backward
      [values(x.grad), x.requires_grad]
    },
    'detach_variable_data' => lambda {
      y = leaf([1.0, 2.0]).mul(2)
      d = y.variable_data
      t = y.tensor_data
      [d.requires_grad, d.is_leaf, t.requires_grad, y.is_view, y._version]
    },
    'grad_dtype' => lambda {
      x = leaf([1.0, 2.0])
      meta = A::Impl.get_autograd_meta(x)
      hooks = A::VariableHooks.new
      seen = [meta.grad_dtype(x), hooks.grad_dtype(x)]
      meta.set_grad_dtype(:float32, x)
      x.mul(x).sum.backward
      seen.push(hooks.grad_dtype(x), x.grad.scalar_type)
      y = leaf([1.0])
      hooks.set_grad_dtype(y, nil)
      seen.push(hooks.grad_dtype(y), guarded { hooks.set_grad_dtype(x.mul(2), :float32) && nil })
    },
    'input_metadata_grad_dtype' => lambda {
      meta = A::InputMetadata.new(T.ones([2], dtype: :float64))
      before = meta.grad_dtype
      meta.set_grad_dtype(:float32)
      single = meta.grad_dtype
      meta.set_grad_dtype(nil)
      [before, single, meta.grad_dtype]
    },
    'node_creation' => lambda {
      node = leaf([1.0, 2.0]).mul(3).grad_fn
      [node.forward_op_name, node.name, node.node_creation_hooks_fired]
    },
    'node_release_resources' => lambda {
      node = leaf([1.0, 2.0]).mul(3).sum.grad_fn
      before = node.next_edge(0).is_valid
      node.add_pre_hook(A::FunctionPreHook.new { |grads| grads })
      node.release_resources
      [before, node.next_edge(0).is_valid, node.pre_hooks.size]
    },
    'input_buffer_direct' => lambda {
      buffer = A::InputBuffer.new(2)
      first = plain([1.0, 2.0])
      buffer.add(0, first)
      shared = buffer.get_for_direct_accumulation(0, nil, nil)
      T::NoGradGuard.new { buffer.add(0, plain([10.0, 20.0])) }
      direct = buffer.get_for_direct_accumulation(0, nil, nil)
      direct.add!(1)
      [values(shared), values(buffer[0]), values(buffer.get_for_direct_accumulation(1, nil, nil)), values(first)]
    },
    'input_grad_buffers' => lambda {
      DirectAdd.seen = nil
      x = leaf([1.0, 2.0])
      direct = DirectAdd.apply([x])[0]
      direct.add(x.mul(2)).sum.backward
      [DirectAdd.seen, values(x.grad)]
    },
    'input_grad_buffers_error' => lambda {
      guarded { A.get_current_input_grad_buffers(leaf([1.0]).mul(2).grad_fn) }
    },
    'forward_level' => lambda {
      before = A::ForwardADLevel.has_any_level
      level = A::ForwardAD.enter_dual_level
      inside = A::ForwardADLevel.has_any_level
      A::ForwardAD.exit_dual_level(level)
      [before, inside, A::ForwardADLevel.has_any_level]
    },
    'saved_raw_data' => lambda {
      saved = A::SavedVariable.new(plain([1.0, 2.0]), false)
      raw = values(saved.get_raw_data)
      stored = nil
      saved.register_hooks(A::SavedVariableHooks.new(->(t) { stored = t.mul(2) }, -> { stored }))
      [raw, values(saved.get_raw_data), saved.retrieve_unpack_hook]
    }
  }.freeze
end
