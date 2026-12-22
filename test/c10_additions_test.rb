# frozen_string_literal: true

require 'minitest/autorun'
require 'rbtorch_ai'

# Deklaracje c10 dodane lub zmienione między LibTorch 2.8 i 2.15.
# rubocop:disable-next Metrics
class C10AdditionsTest < Minitest::Test
  C = RbTorchAI::C10
  Config = C::CachingAllocator::AcceleratorAllocatorConfig
  Handle = C::DispatchKeySet

  def dispatcher
    C::Dispatcher.singleton
  end

  def operator(name = 'aten::add', overload = 'Tensor')
    dispatcher.find_schema_or_throw(name, overload)
  end

  def cpu_keys
    Handle.new(:CPU)
  end

  def boxes(*values)
    values.map { |value| C::IValue.new(value) }
  end

  def test_header_only_array_ref
    view = C::HeaderOnlyArrayRef.new([1, 2, 3])
    assert_equal [1, 3, 2, 3], [view.front, view.back, view.at(1), view.size]
    assert_equal [2, 3], view.slice(1).vec
    assert_instance_of C::HeaderOnlyArrayRef, view.slice(0, 2)
    assert_raises(IndexError) { view.at(3) }
    assert_kind_of C::HeaderOnlyArrayRef, C::ArrayRef.new([1])
    assert_instance_of C::ArrayRef, C.make_array_ref(view)
    assert view.equals(C.make_array_ref([1, 2, 3]))
    assert_equal [1, 2, 3], RbTorchAI.zeros(view).sizes
  end

  def test_kernels
    op = operator
    kernel = op.lookup(cpu_keys)
    assert kernel.is_valid
    assert_nil kernel.boxed_kernel_functor
    copy = C::KernelFunction.new(kernel)
    token = C::KernelToken.new
    assert token.is_valid
    copy.register_token(token)
    copy.close
    refute token.is_valid
    assert C::KernelFunction.new.assign(kernel).is_valid
    assert C::KernelFunction.move(C::KernelFunction.new(kernel)).is_valid
    other = C::KernelToken.new
    other.invalidate
    refute other.is_valid
  end

  def test_safe_kernel
    op = operator
    safe = op.get_computed_kernel_for_dispatch_key(:CPU)
    assert_equal op.operator_name, safe.op_handle.operator_name
    assert_kind_of String, safe.debug
    stack = boxes(RbTorchAI.ones([2]), RbTorchAI.ones([2]), 2)
    safe.call_boxed(op, cpu_keys, stack)
    assert_equal([3.0, 3.0], (0..1).map { |i| stack.fetch(0).to_tensor.select(0, i).item })
    manual = C::SafeKernelFunction.new(safe.kernel_function, 'mine', op)
    assert_equal 'mine', manual.debug
    assert_raises(RuntimeError) { C::SafeKernelFunction.new(nil, '', op).call_boxed(op, cpu_keys, stack) }
  end

  def test_key_extractor
    extractor = operator.dispatch_key_extractor
    assert_equal [1, 2], extractor.dispatch_arg_indices_reverse
    assert extractor.get_dispatch_key_set_from_raw_dispatch_key_set(cpu_keys).has(:CPU)
    refute dispatcher.has_backend_fallback_for_dispatch_key(:CPU)
  end

  def test_unsigned_and_tuple_values
    value = C::IValue.from_unsigned((2**64) - 1)
    assert value.is_unsigned
    assert_equal (2**64) - 1, value.to_u_int
    refute C::IValue.new(-1).is_unsigned
    pair = C::IValue.from_tuple(boxes(1, 'a'))
    assert pair.is_tuple
    assert_equal 2, C::IValue.from_tuple(boxes(1, 'a'), true).to_tuple.size
    assert_raises(RuntimeError) { C::IValue.from_tuple([]) }
    assert RbTorchAI::Scalar.new(2**63).is_unsigned
    assert_equal Complex(1.0, 2.0), RbTorchAI::Scalar.new(Complex(1, 2)).to_b_complex32
  end

  def test_symbolic_values
    assert_equal 1, C::SymBool.new(true).to_sym_int.expect_int
    assert C.sym_equals([1, C::SymInt.new(2)], [1, 2]).expect_true('f', 1)
    refute C.sym_equals([1], [2]).guard_bool('f', 1)
    message = C.format_sym_int_array_ref_to_int_array_ref_error([1, 2], 2, 'f.rb', 7)
    assert_includes message, 'f.rb:7'
    shape = C::SymbolicShapeMeta.new
    refute shape.has_materialized_sizes
    refute shape.has_materialized_strides
    assert_equal [[0], [1]], [shape.materialized_sizes, shape.materialized_strides]
    assert shape.has_materialized_sizes
    assert_equal %w[f32 bf16], [C.get_scalar_type_abbr(:float32), C.get_scalar_type_abbr(:bfloat16)]
    assert_equal %i[uint8 uint32], [C.opaque_scalar_type(:int8), C.opaque_scalar_type(:float32)]
  end

  def test_complex_bfloat
    value = C::StaticCastWithInterType.apply(:bcomplex32, Complex(1.5, -2))
    assert_instance_of C::ComplexBFloat16, value
    assert_equal [1.5, -2.0], [value.real.to_float, value.imag.to_float]
    value.add!(value)
    value.mul!(C::ComplexBFloat16.new(C::BFloat16.new(0.0), C::BFloat16.new(1.0)))
    value.sub!(C::ComplexBFloat16.new)
    assert_equal [4.0, 3.0], [value.real.to_float, value.imag.to_float]
    assert_equal [4.0, 3.0], [value.to_complex.real, value.to_complex.imag]
    assert_equal 4.0, C::StaticCastWithInterType.apply(:bfloat16, value).to_float
    assert_equal 4.0, C::StaticCastWithInterType.apply(:float16, value).to_float
    half = C::StaticCastWithInterType.apply(:complex32, value)
    assert_instance_of C::ComplexHalf, half
    assert_equal 3.0, C::StaticCastWithInterType.apply(:bcomplex32, half).imag.to_float
    [C::BFloat16, C::Half, C::Float8E4M3FN, C::Float8E4M3FNUZ, C::Float8E5M2, C::Float8E5M2FNUZ, C::Float8E8M0FNU]
      .each { |type| assert_equal 2.0, C::StaticCastWithInterType.apply(:bcomplex32, type.new(2.0)).real.to_float }
    refute C::Float8E4M3FN.new(1.0).isinf
    refute C::Float8E4M3FNUZ.new(1.0).isinf
  end

  def test_integer_conversions
    assert_equal 200, C.safe_conv(:uint8, 200)
    assert_raises(RangeError, RuntimeError) { C.safe_conv(:int8, 200, 'x') }
    assert_equal 200, C.unsafe_wrapping_convert(:uint8, -56)
    assert_raises(RuntimeError) { C.unsafe_wrapping_convert(:int8, 200) }
    assert_equal 3, C.unchecked_cast_to_int(:int64, 3.9)
    assert_kind_of Integer, C.transparent_string_hash('a')
    bits = []
    C::Utils.for_each_set_bit(0b1011) { |bit| bits << bit }
    assert_equal [0, 1, 3], bits
    ENV['RBTORCH_UNSET'] = '1'
    C::Utils.unset_env('RBTORCH_UNSET')
    assert_nil ENV.fetch('RBTORCH_UNSET', nil)
    assert_equal [[false, 2], true], [C.add_overflows(1, 1, true), C.add_overflows((2**63) - 1, 1, true).first]
  end

  def test_storage_materializer
    storage = C::StorageImpl.new(4)
    refute storage.has_materializer
    seen = []
    storage.set_materializer { |source| seen << source.nbytes }
    assert storage.has_materializer
    storage.clear_materializer
    refute storage.has_materializer
    assert_equal [false, false], [storage.throw_on_immutable_data_ptr, storage.throw_on_mutable_data_ptr]
    storage.clear_data_ptr_access_error_msg_
    assert_raises(RuntimeError) { storage.try_incref_pyobject }
    assert_raises(RuntimeError) { storage.incref_pyobject }
    assert_raises(RuntimeError) { storage.decref_pyobject }
    assert_empty seen
  end

  def test_materializer_runs_once
    storage = C::StorageImpl.new(4)
    count = 0
    storage.set_materializer { count += 1 }
    GC.start
    2.times { storage.mutable_data }
    assert_equal 1, count
    refute storage.has_materializer
    storage.set_materializer { raise ArgumentError, 'inside' }
    assert_raises(ArgumentError) { storage.mutable_data }
  end

  def test_pointer_order
    first, second = Array.new(2) { |value| C.make_intrusive(value) }
    copy = C::IntrusivePtr.new(first)
    assert_equal [0, 0], [copy <=> first, (first <=> second) + (second <=> first)]
    refute first.is_uniquely_owned
    assert second.is_uniquely_owned
    weak = C::WeakIntrusivePtr.new(first)
    assert_equal 0, weak <=> C::WeakIntrusivePtr.new(first)
  end

  def test_symbolic_storage
    storage = C::Storage.new(C::SymInt.new(8), C.get_allocator(:cpu).allocate(8))
    assert_equal 8, storage.nbytes
  end

  def test_swap
    a = RbTorchAI.ones([1])
    b = RbTorchAI.zeros([1])
    a.storage.swap_data_ptr(b.storage)
    assert_equal [0.0, 1.0], [a.item, b.item]
  end

  def test_fake_tensors
    impl = RbTorchAI.ones([2, 2]).unsafe_get_tensor_impl
    refute impl.is_fake
    assert_nil impl.fake_device
    assert_nil impl.maybe_get_extra_meta
    impl.set_fake_device(C::Device.new('cuda:1'))
    assert impl.is_fake
    assert_equal 'cuda:1', impl.fake_device.str
    impl.set_and_normalize_fake_device(C::Device.new('cpu'))
    assert_equal 'cpu', impl.fake_device.str
    assert_equal 'C10::ExtraMeta', impl.maybe_get_extra_meta.class.name.delete_prefix('RbTorchAI::')
    mode = C::FakeTensorMode.new(nil, nil)
    impl.set_fake_tensor_mode(mode)
    assert_equal mode, impl.fake_tensor_mode
    impl.set_fake_tensor_mode(nil)
    assert_nil impl.fake_tensor_mode
    assert_raises(RuntimeError) { impl.try_incref_pyobject }
  end

  def test_fake_constants
    mode = C::FakeTensorMode.new
    source = RbTorchAI.ones([2])
    fake = RbTorchAI.ones([2]).unsafe_get_tensor_impl
    fake.set_fake_device(C::Device.new('cpu'))
    mode.set_constant(fake, source.unsafe_get_tensor_impl)
    assert_equal [2], mode.get_constant(fake).sizes
    mode.clear_non_cpu_constants
    refute_nil mode.get_constant(fake)
    mode.invalidate_constant_aliases(source.storage.unsafe_get_storage_impl)
    assert_nil mode.get_constant(fake)
    mode.set_constant(fake, source.unsafe_get_tensor_impl)
    mode.clear_constant(fake)
    assert_nil mode.get_constant(fake)
  end

  def test_contiguity
    impl = RbTorchAI.ones([2, 3]).unsafe_get_tensor_impl
    [impl.sym_is_contiguous, impl.sym_is_contiguous(:contiguous), impl.sym_is_contiguous_default(:contiguous),
     impl.is_contiguous_default_impl(:contiguous, true), impl.sym_is_non_overlapping_and_dense,
     impl.sym_is_non_overlapping_and_dense_default].each { |value| assert value.guard_bool('f', 1) }
    assert impl.is_contiguous_default_impl(:contiguous)
    assert impl.is_non_overlapping_and_dense_or_false
    refute RbTorchAI.ones([2, 3]).t.unsafe_get_tensor_impl.sym_is_contiguous.guard_bool('f', 1)
  end

  def test_errors
    place = ['f', 'a.rb', 3]
    C::Errors.constants.each do |name|
      error = C::Errors.const_get(name).new(place, 'text')
      assert_includes error.what, 'text', name
      assert_kind_of C::Error, error
    end
    assert_equal 16, C::Errors.constants.size
    assert_includes C::Errors::ErrorAlwaysShowCppStacktrace.new(place, 'text').what_without_backtrace, 'text'
    assert_operator C::Errors::DistQueueEmptyError, :<, C::Errors::DistStoreError
  end

  def test_scope_exit
    seen = []
    guard = C::ScopeExit.new { seen << 1 }
    guard.close
    guard.close
    released = C.make_scope_exit { seen << 2 }
    released.release
    released.close
    source = C.make_scope_exit { seen << 3 }
    moved = C::ScopeExit.move(source)
    source.close
    assert_equal [1], seen
    moved.close
    assert_equal [1, 3], seen
    assert_raises(ArgumentError) { C::ScopeExit.new { raise ArgumentError }.close }
  end

  def test_collected_guard_does_not_run
    seen = []
    100.times { C::ScopeExit.new { seen << 1 } }
    GC.start
    assert_empty seen
  end

  def test_location_and_debug_kinds
    function, file, line = C::SourceLocation.current
    assert_equal ['', __FILE__, __LINE__ - 1], [function, file, line]
    assert_equal ['g', 'x.rb', 5], C::SourceLocation.current('x.rb', 'g', 5)
    kind = C::DebugInfoKind
    assert_equal kind.TEST_INFO, kind.TEST_INFO
    assert kind.TEST_INFO != kind.TEST_INFO_2
    assert_equal kind.new('mine'), kind.new('mine')
    assert(kind.new < kind.new('mine') || kind.new('mine') < kind.new)
    refute_equal kind.new, 1
  end

  def test_stream_state_and_pointers
    stream = C::Stream.new(:cpu)
    refute stream.is_capturing
    assert_raises(RuntimeError) { stream.native_handle }
    state = C::AutogradState.new(true, false, true, false)
    previous = state.get_grad_layout_enforcement_enabled
    state.set_grad_layout_enforcement_enabled(!previous)
    assert_equal !previous, state.get_grad_layout_enforcement_enabled
    assert_nil state.get_graph_exec_group
    state.set_graph_exec_group(nil)
    assert_raises(RuntimeError) { state.set_graph_exec_group(1) }
  end

  def test_config_tokenizer
    tokens = C::CachingAllocator::ConfigTokenizer.new('max_split_size_mb:32,expandable_segments:True')
    assert_equal(['max_split_size_mb', ':', '32'], (0..2).map { |i| tokens[i] })
    assert_equal 32, tokens.to_size_t(2)
    assert_in_delta 32.0, tokens.to_double(2)
    assert tokens.to_bool(tokens.size - 1)
    assert tokens.check_token(1, ':')
    assert_kind_of Integer, tokens.skip_key(0)
    assert_raises(RuntimeError) { tokens.to_bool(0) }
  end

  def test_allocator_config
    assert_kind_of Config, Config.instance
    C::CachingAllocator.set_allocator_settings('max_split_size_mb:64,garbage_collection_threshold:0.5')
    assert_equal 'max_split_size_mb:64,garbage_collection_threshold:0.5', C::CachingAllocator.get_allocator_settings
    assert_equal [64 * 1024 * 1024, 0.5], [Config.max_split_size, Config.garbage_collection_threshold]
    Config.instance.parse_args('max_split_size_mb:32')
    assert_equal 32 * 1024 * 1024, Config.max_split_size
    assert_equal Config.roundup_power2_divisions(0), Config.roundup_power2_divisions.first
    %i[large_segment_size max_non_split_rounding_size pinned_max_round_threshold pinned_max_cached_size]
      .each { |name| assert_kind_of Integer, Config.public_send(name) }
    refute Config.pinned_use_background_threads
    refute Config.use_expandable_segments
    assert_includes Config.get_keys, 'max_split_size_mb'
    assert_equal Config.get_keys, Config.get_mutable_keys
    assert_raises(RuntimeError) { C::CachingAllocator.set_allocator_settings('max_split_size_mb:abc') }
  end

  def test_config_hook
    seen = []
    Config.register_device_config_parser_hook(['ruby_key']) { |text| seen << text }
    assert_includes Config.get_keys, 'ruby_key'
    Config.call_device_config_parser_hook('ruby_key:1')
    Config.get_config_parser_hook.call('direct')
    assert_equal ['ruby_key:1', 'direct'], seen
  end

  def test_device_allocator
    assert_raises(RuntimeError) { C::DeviceAllocator.new }
    assert_raises(RuntimeError) { C.get_device_allocator(:cpu) }
    assert_kind_of Integer, C.hash_mempool_id([1, 2])
    trace = C::CachingDeviceAllocator::TraceEntry.new('alloc', 0, 16, 32, nil, nil, 5, nil, 'ctx', 'meta')
    entry = trace.to_h
    assert_equal [:alloc, 32], [entry.fetch(:action), entry.fetch(:size)]
    assert_equal :alloc, C::CachingDeviceAllocator.parse_trace_entry_action('alloc')
    note = C::CachingDeviceAllocator::AnnotationEntry.new(1, 5)
    note.record_user_metadata('k', 'v')
    assert_equal [1, { 'k' => 'v' }], [note.device, note.metadata]
  end

  def test_device_capability
    types = []
    capability = C::DeviceCapability.new
    capability.for_each_supported_scalar_type { |type| types << type }
    assert_includes types, :float32
    assert_raises(ArgumentError) { capability.for_each_supported_scalar_type { raise ArgumentError } }
  end
end
