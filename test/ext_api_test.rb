# frozen_string_literal: true

require 'minitest/autorun'
require 'rbtorch_ai'
require_relative 'ext_api_cases'
require_relative 'reference_match'

# Etap 1.9: rozszerzenia i konfiguracje sprzętowe. Manifest identyfikatorów etapu
# (audit/ext-implemented.tsv, ext-open.tsv), porównanie z LibTorch (tools/ext_reference.cpp →
# audit/ext-reference.tsv), adaptery Ruby oraz przypadki wariantów --enable-cuda i
# --enable-python, uruchamiane tylko w tych wariantach.
class ExtApiTest < Minitest::Test # rubocop:disable Metrics/ClassLength
  T = RbTorchAI
  AUDIT = File.expand_path('../audit', __dir__)
  REFERENCE = File.join(AUDIT, 'ext-reference.tsv')
  CPU_PROFILES = %w[cpu distributed runtime].freeze

  def test_manifest_covers_stage # rubocop:disable Metrics/AbcSize
    implemented = table('ext-implemented.tsv')
    open = table('ext-open.tsv')
    assert_equal stage_ids, (implemented.map(&:first) + open.map(&:first)).sort
    assert_equal({ 'native' => 1499, 'adapter' => 26 }, implemented.map { |row| row[5] }.tally)
    # 15 ID XPU bez sprzętu i bibliotek.
    assert(open.all? { |row| row[5].include?('brak sprzętu') })
    assert_equal({ 'xpu' => 15 }, open.map { |row| row[3] }.tally)
  end

  def test_every_path_of_this_build_is_visible
    rows = table('ext-implemented.tsv').select { |row| built?(row[3]) }
    assert_empty(rows.map { |row| row[4] }.uniq.reject { |path| visible?(path) })
  end

  def test_reference_covers_all_cases
    names = File.foreach(REFERENCE, encoding: 'UTF-8').map { |line| line.split("\t", 2).first }
    assert_equal ExtApiCases::CASES.keys.sort, names.sort
  end

  def test_results_match_libtorch
    mismatches = File.foreach(REFERENCE, chomp: true, encoding: 'UTF-8').filter_map do |line|
      name, expected = line.split("\t", 2)
      actual = ExtApiCases::CASES.fetch(name).call.inspect
      [name, expected, actual] unless ReferenceMatch.same?(expected, actual)
    end
    assert_empty mismatches
  end

  def test_apply_and_unpack_adapters # rubocop:disable Metrics/AbcSize
    seen = []
    assert_nil T.apply(1, :a, 'b') { |value| seen << value }
    assert_equal [1, :a, 'b'], seen
    assert_raises(ArgumentError) { T.apply(1) }
    assert_equal [0, 10, 20], T.unpack(->(*a) { a }, ->(i) { i * 10 }, 3)
    assert_equal [20, 0], T.unpack(->(*a) { a }, ->(i) { i * 10 }, [2, 0])
  end

  def test_custom_class_names_follow_registrations # rubocop:disable Metrics/MethodLength
    T::Class_.new('ext19ns', 'Foo')
    library = T::Library.new('fragment', 'ext19lib')
    library.class_('Bar')
    T.selective_class_('ext19sel', 'Baz')
    T.selective_class_('ext19sel', 'Skipped', false)
    names = T.get_all_custom_classes_names
    prefix = '__torch__.torch.classes'
    assert_operator names, :superset?, Set["#{prefix}.ext19ns.Foo", "#{prefix}.ext19lib.Bar", "#{prefix}.ext19sel.Baz"]
    refute_includes names, "#{prefix}.ext19sel.Skipped"
    assert(names.all? { |name| T.get_custom_class(name) })
  ensure
    library&.close
  end

  def test_unwind_frames_and_missing_stats
    frames = T::Unwind.unwind
    # LibTorch odczytuje stos tylko na Linuksie.
    assert_operator frames.size, :>, 0 if RUBY_PLATFORM.include?('linux')
    assert_equal frames.size, T::Unwind.symbolize(frames, T.get_symbolize_mode).size
    assert_raises(NotImplementedError) { T::Unwind.stats }
  end

  # Wariant --enable-cuda: bez sterownika i GPU wywołania urządzenia zgłaszają brak sprzętu.
  def test_cuda_runtime_without_device # rubocop:disable Metrics/AbcSize
    skip 'wariant --enable-cuda' unless cuda_build?
    cuda = T::C10::Cuda
    assert_equal 'native', cuda::CUDACachingAllocator.allocator_name
    assert_equal 'native', cuda::CUDACachingAllocator.get.name
    assert_equal 'cudaStreamCaptureStatusActive', cuda.capture_status_to_s(:active)
    skip 'brak sprzętu: GPU dostępne, uruchom przypadki urządzenia' unless cuda.device_count.zero?
    assert_equal 0, T::Cuda.get_num_gpus
    error = assert_raises(RuntimeError) { cuda.device_count_ensure_non_zero }
    assert_match(/no NVIDIA driver|no CUDA GPUs/i, error.message)
  end

  # Wariant --enable-cuda: ustawienia alokatora i pomoc błędów działają bez GPU.
  def test_cuda_additions_without_device # rubocop:disable Metrics/AbcSize, Metrics/MethodLength
    skip 'wariant --enable-cuda' unless cuda_build?
    cuda = T::C10::Cuda
    caching = cuda::CUDACachingAllocator
    config = caching::CUDAAllocatorConfig
    assert_includes config.get_keys, 'expandable_segments_reserve'
    assert_equal 128, config.pinned_max_register_threads
    assert_equal :unspecified, config.expandable_segments_handle_type
    spec = caching::ExpandableSegmentReserveSpec.new(0.5)
    assert_equal 500, spec.resolve_bytes(1000)
    assert_equal 2 * (1 << 30), caching::ExpandableSegmentReserveSpec.new(2, false).resolve_bytes(1)
    config.set_default_reserve_for_class('rbtorch', spec)
    decision = config.expandable_segments_reserve_decision('rbtorch', 1000)
    assert_equal({ reserve_bytes: 500, class_known: true }, decision)
    assert_equal [400, 500], [config.clamp_reserve_bytes(decision, 400), config.clamp_reserve_bytes(decision, 900)]
    assert_equal [0, 0], [caching.get_expandable_segments_count, caching.get_expandable_segments_reserved_bytes]
    size = caching::StreamSegmentSize.new(nil, true, 64)
    assert_equal [0, true, 64], [size.stream, size.is_small_pool, size.total_size]
    assert_kind_of String, cuda.get_cuda_error_help(2)
    assert_equal '', cuda::CUDAErrorLogCapture.new.get_error_log_suffix
    assert_nil cuda.c10_cuda_check_implementation(0, 'f', 'g', 1, false, cuda::CUDAErrorLogCapture.new)
    assert_empty T::Cuda.cublaslt_handle_stream_to_workspace
    assert_same T::Cuda::MemPool, cuda::MemPool
    skip 'brak sprzętu: GPU dostępne, uruchom przypadki urządzenia' unless cuda.device_count.zero?
    assert_raises(RuntimeError) { T::Cuda.get_chosen_workspace_size }
  end

  # Wariant --enable-python: obiekty CPython przez libtorch_python.
  def test_python_objects # rubocop:disable Metrics/AbcSize, Metrics/MethodLength
    skip 'wariant --enable-python' unless python_build?
    py = T::Python
    tensor = T.ones([2, 3])
    object = py.thp_variable_wrap(tensor)
    assert py.thp_variable_check(object)
    assert_equal [2, 3], py.thp_variable_unpack(object).sizes
    assert_equal 7, py.thp_utils_unpack_long(py.thp_utils_pack_int64(7))
    assert py.thp_utils_check_index(py.thp_utils_pack_int64(3))
    refute py.thp_utils_check_index(py.thp_device_new('cpu'))
    assert py.thp_layout_check(py.thp_layout_new(:strided, 'torch.strided'))
    assert_equal 'TypeError: bad', py.translate_exception_to_python(:type_error, 'bad')
    assert_raises(NotImplementedError) { py.thp_exception_init(object) }
  end

  # Wariant --enable-python: funkcje dodane w LibTorch 2.15.
  def test_python_additions # rubocop:disable Metrics/AbcSize, Metrics/MethodLength
    skip 'wariant --enable-python' unless python_build?
    py = T::Python
    tensor = T.ones([2])
    assert_equal [2], py.thp_variable_unpack(py.thp_variable_wrap_move(tensor)).sizes
    assert_equal [2], tensor.sizes
    assert_raises(RuntimeError) { py.thp_variable_wrap(tensor, py.thp_utils_pack_int64(1)) }
    assert_equal(-3, py.thp_utils_unpack_integer(py.thp_utils_pack_int64(-3)))
    assert_equal (2**64) - 1, py.thp_utils_unpack_integer(py.thp_utils_pack_uint64((2**64) - 1), :uint64)
    assert_nil py.thp_stream_dealloc_common(T::C10::Stream.new('cpu'))
    assert_raises(RuntimeError) { py.thp_stream_init(py.thp_utils_pack_int64(1)) }
    error = assert_raises(RuntimeError) { py.throw_python_error('boom') }
    assert_match(/RuntimeError: boom/, error.message)
    assert_equal ['', 'bad'], [py::PyTorchError.type_error.what, py::PyTorchError.type_error('bad').what]
  end

  private

  def cuda_build?
    T.const_defined?(:C10) && T::C10.const_defined?(:Cuda) && T::C10::Cuda.respond_to?(:device_synchronize)
  end

  def python_build?
    T.const_defined?(:Python) && T::Python.respond_to?(:thp_variable_wrap)
  end

  def built?(profiles)
    list = profiles.split(',')
    return true if list.intersect?(CPU_PROFILES)
    return cuda_build? if list.include?('cuda')
    return python_build? if list.include?('python')

    false
  end

  def stage_ids
    rows = File.foreach(File.join(AUDIT, 'scope.tsv'), encoding: 'UTF-8').map { |line| line.split("\t") }
    rows.select { |row| row[3] == '1.9' && row[1] == 'public' }.map(&:first).sort
  end

  def table(name)
    File.readlines(File.join(AUDIT, name), chomp: true, encoding: 'UTF-8').drop(1).map { |line| line.split("\t") }
  end

  def visible?(path)
    name, separator, method = path.partition(/[.#]/)
    owner = Object.const_get(name)
    return owner.respond_to?(method) if separator == '.'

    owner.method_defined?(method) || owner.private_method_defined?(method)
  end
end
