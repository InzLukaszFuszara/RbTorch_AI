# frozen_string_literal: true

require 'minitest/autorun'
require 'rbtorch_ai'
require_relative 'ext_api_cases'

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
    assert_equal({ 'native' => 1153, 'adapter' => 26 }, implemented.map { |row| row[5] }.tally)
    # 14 ID XPU bez sprzętu; reszta to ID dodane lub zmienione w LibTorch 2.15.0 (etap 2.6).
    hardware, upgrade = open.partition { |row| row[5].include?('brak sprzętu') }
    assert_equal({ 'xpu' => 14 }, hardware.map { |row| row[3] }.tally)
    assert_equal 347, upgrade.size
    assert(upgrade.all? { |row| row[5].include?('LibTorch 2.15.0') })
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
      [name, expected, actual] unless actual == expected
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
    assert_operator frames.size, :>, 0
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
    assert_raises(NotImplementedError) { py.thp_stream_init(object) }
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
