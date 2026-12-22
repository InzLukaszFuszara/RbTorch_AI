# frozen_string_literal: true

require 'minitest/autorun'
require 'rbtorch_ai'

# Etap 2.6: deklaracje rozszerzeń dodane w LibTorch 2.15 (c10d, AOTInductor, torch::stable).
module ExtAdditions
  T = RbTorchAI
  C = T::C10d
  A = T::AotInductor
  S = T::Stable

  # Backend w Ruby z nowymi metodami wirtualnymi.
  class Backend < C::Backend
    attr_reader :log

    def initialize(rank, size)
      super
      @log = []
      @hooks = {}
    end

    # rubocop:disable Naming -- nazwy metod wirtualnych c10d::Backend
    def supports_window = true
    def supports_splitting = true
    def supports_abort_hooks = true
    def supports_completion_hooks = true
    def get_backend_name = 'ruby26'
    def get_backend_options = C::Backend::Options.new('ruby26', 5000)
    def get_memory_stats = { 'bytes' => 7 }
    def new_window(_tensor = nil) = Window.new
    def set_timeout(millis) = @log << [:timeout, millis]
    # rubocop:enable Naming
    def suspend = @log << :suspend
    def register_abort_hook(id, hook) = @hooks[id] = hook
    def register_completion_hook(id, hook) = @hooks[id] = hook
    def unregister_completion_hook(id) = @hooks.delete(id)
    def abort = @hooks[1].call
    def complete = @hooks[2].call({ completion_key: 9, duration_ms: 1.5 })
  end

  # Okno pamięci zdalnej w Ruby.
  class Window < C::Window
    def map_remote_tensor(rank) = T.ones([rank + 1])
    def get_attr(_rank) = { access_type: :separate }
  end

  # Magazyn w Ruby, który definiuje tylko listę kluczy.
  class Store < C::Store
    def list_keys = %w[b a]
  end
end

# Backend, grupa procesów, magazyn i operacje redukcji.
class ExtC10dAdditionsTest < Minitest::Test
  include ExtAdditions

  def test_backend_virtuals_reach_ruby
    backend = Backend.new(0, 1)
    assert backend.supports_window
    refute backend.supports_shrinking
    assert_raises(RuntimeError) { backend.resume }
    options = C::Backend::Options.new('x', 10)
    options.group_name = 'g'
    copy = options.clone
    options.group_name = 'h'
    assert_equal ['x', 10, 'g', false], [copy.backend, copy.timeout, copy.group_name, copy.enable_reconfigure]
  end

  def test_window_subclass_and_base
    window = Backend.new(0, 1).new_window
    assert_equal [3], window.map_remote_tensor(2).sizes
    assert_equal({ access_type: :separate }, window.get_attr(0))
    assert_raises(RuntimeError) { window.tensor_deregister }
  end

  def test_group_forwards_to_the_ruby_backend # rubocop:disable Metrics/AbcSize
    group, backend = group_with_backend
    assert group.supports_window
    assert_equal [1], group.new_window.map_remote_tensor(0).sizes
    group.set_timeout(1234)
    assert_equal [[:timeout, 1234]], backend.log
    assert group.has_backend_for_device_type(:cpu)
    refute group.has_backend_for_device_type(:cuda)
    assert_equal [0, 1], [group.increment_split_count, group.increment_split_count]
    assert_instance_of C::HashStore, group.get_store
  end

  def test_abort_and_completion_hooks
    group, backend = group_with_backend
    seen = []
    group.register_abort_hook(1) { seen << :abort }
    group.register_completion_hook(2) { |args| seen << args }
    backend.abort
    backend.complete
    assert_equal [:abort, { completion_key: 9, duration_ms: 1.5 }], seen
    group.unregister_completion_hook(2)
    assert_raises(NoMethodError) { backend.complete }
  end

  def test_pre_and_post_hooks # rubocop:disable Metrics/AbcSize, Metrics/MethodLength
    group, = group_with_backend
    seen = []
    group.register_pre_hook(1) do |args|
      seen << args.slice(:name, :async_op, :root).merge(n: args[:input_tensors].size)
    end
    group.register_post_hook(1) { |args| seen << args.slice(:name, :work) }
    id = group.fire_pre_hook(:broadcast, true, 3, [T.ones([1]), T.ones([2])])
    group.fire_post_hook(:broadcast, true, id, nil)
    assert_equal [{ name: :broadcast, async_op: true, root: 3, n: 2 }, { name: :broadcast, work: nil }], seen
    group.unregister_pre_hook(1)
    group.unregister_post_hook(1)
    group.fire_pre_hook(:barrier, false, 0)
    assert_equal 2, seen.size
  end

  def test_current_process_group
    group, = group_with_backend
    assert_nil C.current_process_group
    C.set_process_group(group)
    assert_equal 1, C.current_process_group.get_size
    refute C.is_process_group_registered('missing')
  ensure
    C.set_process_group(nil)
  end

  def test_merge_options
    options = C::ProcessGroup::MergeOptions.new(100, 'merged')
    assert_equal [100, 'merged', nil], [options.timeout, options.group_name, options.group_desc]
  end

  def test_ruby_store_overrides_list_keys
    assert_equal %w[a b], Store.new.list_keys.sort
    assert_raises(RuntimeError, NotImplementedError) { Class.new(C::Store).new.list_keys }
  end

  def test_tensor_supplement
    op = C.make_pre_mul_sum(T.ones([1]) * 4)
    assert_equal 4.0, op.supplement.tensor_factor.item
    assert_same C::PreMulSumSupplement, C::NCCLPreMulSumSupplement
  end

  private

  def group_with_backend
    group = C::ProcessGroup.new(C::HashStore.new, 0, 1)
    backend = Backend.new(0, 1)
    group.set_backend(:cpu, :custom, backend)
    group.set_default_backend(:custom)
    [group, backend]
  end
end

# Uchwyty AOTInductor i obserwator kontenera.
class ExtAotiAdditionsTest < Minitest::Test
  include ExtAdditions

  def test_value_handles_move_ownership
    value = A::RAIIC10IValueHandle.new(A::IValueHandle.new(%w[a b]))
    assert_equal %w[a b], value.value
    other = A::RAIIC10IValueHandle.new
    other.assign(value)
    assert_equal %w[a b], other.value
    assert_equal 0, value.get
    raw = other.release
    assert_equal %w[a b], raw.value
    A.delete_c10_value_object(raw)
    assert_raises(StandardError) { raw.value }
  end

  def test_optional_array_refs
    list = A::BorrowedOptionalArrayRef.new([3, 4])
    assert_equal [3, 4], list.to_optional
    assert_equal [3, 4], A::OwnedOptionalArrayRef.new([3, 4]).to_optional_array_ref
    assert_nil A::BorrowedOptionalArrayRef.new(nil).to_optional
  end

  def test_shim_errors
    details = T::Csrc::Shim::Details
    details.set_torch_exception_what_without_backtrace('short')
    assert_equal 'short', details.get_torch_exception_what_without_backtrace
    A.set_last_error('last')
    assert_equal 'last', A.get_last_error
  end

  def test_scratch_tensor_and_size_check
    handle = A::RAIIAtenTensorHandle.new(A.new_tensor_handle(T.ones([2, 3])))
    assert_nil A.assert_size_stride(handle, [2, 3], [3, 1])
    assert_raises(RuntimeError) { A.assert_size_stride(handle, [2, 4], [4, 1]) }
  end
end

# Klasy torch::stable w C++; zgodne z klasami c10, które zastępowały do wersji 2.5.
class ExtStableAdditionsTest < Minitest::Test
  include ExtAdditions

  def test_device_is_a_c10_device # rubocop:disable Metrics/AbcSize
    device = S::Device.new('cuda:1')
    assert_kind_of T::C10::Device, device
    assert_equal [:cuda, 1, true, false], [device.type, device.index, device.is_cuda, device.is_cpu]
    device.assign(S::Device.new(:cpu))
    assert_equal S::Device.new('cpu'), device
    refute device.has_index
    assert_equal :cpu, T::C10::Device.new(device).type
    device.close
    assert_raises(FrozenError) { device.set_index(0) }
  end

  def test_tensor_metadata # rubocop:disable Metrics/AbcSize
    source = T.ones([2, 3])
    tensor = S::Tensor.new(source)
    assert_equal [[2, 3], [3, 1]], [tensor.sizes, tensor.strides]
    assert_equal source.scalar_type, tensor.scalar_type
    assert_equal source.layout, tensor.layout
    assert_equal tensor.const_data_ptr, tensor.mutable_data_ptr(:float32)
    assert_raises(RuntimeError) { tensor.const_data_ptr(:int64) }
    assert_same tensor, tensor.set_requires_grad(true)
    assert source.requires_grad
  end

  def test_generator_copy_shares_state
    generator = T::Generator.new
    copy = generator.copy
    generator.set_current_seed(5)
    assert_equal 5, copy.current_seed
    assert_equal :cpu, generator.device.type
    other = T::Generator.new.assign(generator)
    assert_equal 5, other.current_seed
  end

  def test_stream_is_a_c10_stream
    source = T::C10::Stream.new('cpu')
    stream = S::Accelerator::Stream.new(source)
    assert_kind_of T::C10::Stream, stream
    assert_equal source.id, stream.id
    assert_equal source, stream
    result = S::Accelerator::DeviceGuard.new('cpu') { 1 }
    assert_equal 1, result
  end
end
