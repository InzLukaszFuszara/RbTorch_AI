# frozen_string_literal: true

# Wyrażenia Ruby dla wierszy tools/aten_types_reference.cpp (siódma partia 1.4).
module AtenTypesCases
  T = RbTorchAI
  I = T::Indexing
  X = -> { T.arange(6, dtype: :float64).reshape([2, 3]) }
  NAMED = lambda do
    T.ones([2, 3], dtype: :float64).tap { |x| T.internal_set_names_inplace(x, %w[a b]) }
  end
  TEXT = ->(names) { names.map { |name| name.symbol.to_unqual_string } }
  STATUS = lambda do |&block|
    block.call
    :ok
  rescue StandardError
    :error
  end
  CASES = {
    'dimname_valid' => -> { [T::Dimname.is_valid_name('abc'), T::Dimname.is_valid_name('1a')] },
    'dimname_wildcard' => -> { [T::Dimname.wildcard.is_wildcard, T::Dimname.wildcard.type] },
    'dimname_unify' => -> { TEXT.call([NAMED.call.names[0].unify(T::Dimname.wildcard)]) },
    'dimname_matches' => -> { NAMED.call.names[0].matches(T::Dimname.wildcard) },
    'range_size' => -> { T::ATen::Range.new(2, 9).size },
    'slice_fields' => -> { I::Slice.new(1, 5, 2).then { |s| [s.start, s.stop, s.step] } },
    'slice_defaults' => -> { I::Slice.new(nil, nil, nil).then { |s| [s.start, s.stop, s.step] } },
    'index_kinds' => lambda {
      [I::TensorIndex.new(3).is_integer, I::TensorIndex.new(nil).is_none,
       I::TensorIndex.new('...').is_ellipsis, I::TensorIndex.new(I::Slice.new(nil, nil, nil)).is_slice]
    },
    'get_item' => -> { I.get_item(X.call, [I::TensorIndex.new(1)], true).sum.item },
    'get_item_slice' => lambda {
      I.get_item(X.call, [I::TensorIndex.new('...'), I::TensorIndex.new(I::Slice.new(1, nil, nil))], true).sizes
    },
    'set_item' => lambda {
      X.call.tap { |x| I.set_item(x, [I::TensorIndex.new(0)], T.zeros([3], dtype: :float64), true) }.sum.item
    },
    'overlap_status' => lambda {
      x = X.call
      [T.get_overlap_status(x, x), T.get_overlap_status(x, x.narrow(1, 0, 2)), T.get_overlap_status(x, X.call)]
    },
    'internal_overlap' => -> { [T.has_internal_overlap(X.call), T.has_internal_overlap(T.ones([3]).expand([2, 3]))] },
    'q_engines' => -> { T::Context.supported_q_engines },
    'matmul_precision' => -> { T.global_context.float32_matmul_precision },
    'sdp_order' => -> { T.global_context.s_dp_priority_order },
    'infer_size' => -> { T.infer_size_symint([2, 1], [3]) },
    'infer_expand' => -> { T.infer_expand_geometry([3], [1], [2, 3]) },
    'bitset' => -> { T.dim_list_to_bitset([0, 2], 3).first(4) },
    'cat_wrap_dim' => -> { T.legacy_cat_wrap_dim(-1, [[2, 3], [2, 3]]) },
    'wrap_dim_nested' => -> { T.maybe_wrap_dim(-1, [[2, 3], [2, 3]]) },
    'names' => -> { TEXT.call(NAMED.call.names) },
    'name_position' => -> { [T.dimname_to_position(NAMED.call, 'b'), T.dimnames_to_positions(NAMED.call, %w[b a])] },
    'squeeze_names' => -> { TEXT.call(T::Namedinference.compute_squeeze_outnames(NAMED.call)) },
    'diagonal_names' => -> { TEXT.call(T::Namedinference.compute_diagonal_outnames(NAMED.call, 0, 1)) },
    'broadcast_names' => -> { TEXT.call(T::Namedinference.compute_broadcast_outnames(NAMED.call, X.call)) },
    'unify_names' => -> { TEXT.call(T.unify_from_right(%w[a b], ['*', 'b'], 'op')) },
    'default_names' => -> { T.default_names(2).map(&:is_wildcard) },
    'names_valid' => lambda {
      [STATUS.call { T.check_names_valid_for(2, %w[a b]) }, STATUS.call { T.check_names_valid_for(2, %w[a a]) }]
    },
    'meta_dim' => -> { NAMED.call.get_named_tensor_meta.slow_dim },
    'has_names' => -> { [T.has_names([X.call]), T.has_names([NAMED.call])] },
    'engine' => -> { T::MT19937Engine.new(5).then { |e| [e.seed, e.is_valid] } },
    'string_view' => -> { [T::ATen::StringView.new('abc').str, T::ATen::StringView.new.str] },
    'check_dim_range' => lambda {
      arg = T::TensorGeometryArg.new(T::TensorArg.new(X.call, 'x', 1))
      [STATUS.call { T.check_dim_range('f', arg, 1, 3) }, STATUS.call { T.check_dim_range('f', arg, 3, 4) }]
    },
    'check_same_size' => lambda {
      a = T::TensorArg.new(X.call, 'a', 1)
      [STATUS.call { T.check_same_size('f', a, T::TensorArg.new(X.call, 'b', 2)) },
       STATUS.call { T.check_same_size('f', a, T::TensorArg.new(T.ones([3]), 'c', 3)) }]
    },
    'check_scalar_type' => lambda {
      a = T::TensorArg.new(X.call, 'a', 1)
      [STATUS.call { T.check_scalar_type('f', a, :float64) }, STATUS.call { T.check_scalar_type('f', a, :float32) }]
    },
    'check_all_same_type' => lambda {
      args = [T::TensorArg.new(X.call, 'a', 1), T::TensorArg.new(T.ones([2]), 'b', 2)]
      STATUS.call { T.check_all_same_type('f', args) }
    },
    'device_and_key' => -> { [T.get_device(X.call), T.legacy_extract_dispatch_key(X.call)] },
    'kernel_dtype' => -> { T.should_include_kernel_dtype('add', :float64) },
    'step_callbacks' => -> { T.get_step_callbacks(:function).empty },
    'names_guard' => lambda {
      guard = T::NoNamesGuard.new
      inside = T::NamesMode.is_enabled
      guard.close
      [inside, T::NamesMode.is_enabled]
    },
    'expand_list' => -> { T.expand_outplace([T.ones([3]), T.ones([2, 1])]).map(&:sizes) },
    'sum_to' => -> { T.sum_to(X.call, [3], false).sum.item },
    'scalar_to_tensor' => lambda {
      I.scalar_to_tensor(2.5, T::TensorOptions.new.dtype(:float64), T::C10::Device.new('cpu')).then { |t| [t.dim, t.item] }
    },
    'default_generator' => lambda {
      T.global_context.default_generator(T::C10::Device.new('cpu')).tap { |g| g.set_current_seed(9) }.current_seed
    },
    'record_function' => lambda {
      record = T::RecordFunction.new(:user_scope)
      record.before('label', 7)
      [record.name, record.seq_nr, record.scope, record.is_active]
    },
    'meta_names' => -> { TEXT.call(T::NamedTensorMeta.new(:has_non_wildcard, %w[p q]).names) }
  }.freeze
end
