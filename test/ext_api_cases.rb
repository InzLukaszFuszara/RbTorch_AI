# frozen_string_literal: true

# Wyrażenia Ruby dla wierszy tools/ext_reference.cpp (etap 1.9, rozszerzenia). Błąd daje
# [:error, pierwsza linia komunikatu], jak w programie C++. Tensory są płaskimi tablicami Float.
module ExtApiCases
  T = RbTorchAI
  C = T::C10d
  E = T::Enumtype
  A = T::AotInductor
  SCHEMA = 'aten::add_.Tensor(Tensor(a!) self, Tensor other, *, Scalar alpha=1) -> Tensor(a!)'

  def self.values(tensor)
    flat = tensor.detach.to(dtype: :float64).contiguous.reshape([-1])
    (0...flat.numel).map { |i| flat.select(0, i).item }
  end

  def self.error
    yield
  rescue StandardError => e
    [:error, e.message.lines.first.chomp]
  end

  def self.store
    store = C::HashStore.new
    store.set('a', 'xy')
    [store.get('a'), store.add('n', 5), store.add('n', 2), store.check(%w[a b]), store.get_num_keys,
     store.compare_set('a', 'xy', 'z'), store.get('a'), store.delete_key('a'), store.get_num_keys]
  end

  def self.prefix_store
    base = C::HashStore.new
    prefixed = C::PrefixStore.new('p', base)
    prefixed.set('k', 'v')
    [base.get('p/k'), prefixed.get('k'), prefixed.check(['k']), base.check(['k'])]
  end

  CASES = {
    'enum_names' => lambda {
      [E::KSum.new.name, E::ComputeEnumName.new.call(E::KRNN_TANH.new), E.get_enum_name(:bilinear)]
    },
    'enum_reduction' => -> { [E::KNone, E::KMean, E::KSum].map { |k| E.reduction_get_enum(k.new) } },
    'expanding_array' => lambda {
      array = T::ExpandingArray.new(2, 3)
      [array.to_a, array.size, array.to_s]
    },
    'expanding_optional' => -> { T::ExpandingArrayWithOptionalElem.new(3, [1, nil, 2]).then { |a| [a.to_a, a.to_s] } },
    'count_tensors' => -> { T.count_tensors(T.ones([1]), [T.ones([1]), T.ones([2])]) },
    'schema_info' => lambda {
      info = T::Utils::SchemaInfo.new(SCHEMA)
      [info.is_mutable, info.is_mutable('other'), info.is_mutable('self'), info.has_argument('alpha'),
       info.is_nondeterministic]
    },
    'pickle' => lambda {
      bytes = T.pickle_save([1, 2.5, 'x'])
      [bytes.bytesize, T.pickle_load(bytes)]
    },
    'hash_store' => -> { store },
    'prefix_store' => -> { prefix_store },
    'store_missing_key' => -> { error { C::HashStore.new.tap { |s| s.set_timeout(1) }.get('none') } },
    'reduce_op' => lambda {
      max = C::ReduceOp.new(:max)
      [max.to_i, C::ReduceOp.new(:avg).to_i, max == C::ReduceOp.new(:max)]
    },
    'split' => -> { C.split(',', 'a,b,c') },
    'lengths_and_offsets' => -> { C.compute_lengths_and_offsets([], T.ones([4, 2]), 2) },
    'assert_non_empty' => -> { error { C.assert_non_empty([]) } },
    'aoti_handle' => lambda {
      handle = A::RAIIAtenTensorHandle.new(A.new_tensor_handle(T.arange(6, dtype: :float32).reshape([2, 3])))
      [handle.sizes, handle.strides]
    },
    'store_list_keys' => -> { C::HashStore.new.tap { |s| %w[b a].each { |k| s.set(k, '1') } }.list_keys },
    'pre_mul_sum' => -> { C.make_pre_mul_sum(0.5).then { |op| [op.to_i, op.supplement.double_factor] } },
    'complex_view_as_real' => lambda {
      %i[sum avg product min max band bor bxor].map { |op| C.is_complex_view_as_real_allowed(C::ReduceOp.new(op)) }
    },
    'assert_root_rank' => -> { error { C.assert_root_rank(2, 2) } },
    'group_support' => -> { error { C::ProcessGroup.new(0, 1).supports_window } },
    'stable_device' => lambda {
      device = T::Stable::Device.new('cuda:1')
      cpu = T::Stable::Device.new(:cpu)
      [device.index, device.is_cuda, cpu.has_index, cpu.index, device == cpu,
       device.tap { |d| d.set_index(3) }.index]
    },
    'stable_tensor' => lambda {
      tensor = T::Stable::Tensor.new(T.arange(6, dtype: :float32).reshape([2, 3]).select(1, 1))
      [tensor.sizes, tensor.strides, tensor.storage_offset, tensor.element_size]
    }
  }.freeze
end
