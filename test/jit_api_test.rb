# frozen_string_literal: true

require 'minitest/autorun'
require 'stringio'
require 'tmpdir'
require 'rbtorch_ai'
require_relative 'jit_api_cases'
require_relative 'reference_match'

# Etap 1.8: TorchScript i serializacja. Manifest 1492 identyfikatorów i porównanie z LibTorch
# (tools/jit_reference.cpp → audit/jit-reference.tsv): forward z argumentami nazwanymi, metody,
# parametry, bufory, grafy, zapis i odczyt archiwów z plikami dodatkowymi w obu kierunkach
# (test/fixtures/jit), pickle, kompilacja, śledzenie i komunikaty błędów.
class JitApiTest < Minitest::Test # rubocop:disable Metrics/ClassLength
  T = RbTorchAI
  J = T::Jit
  AUDIT = File.expand_path('../audit', __dir__)
  REFERENCE = File.join(AUDIT, 'jit-reference.tsv')
  PYTHON_ONLY = %w[RbTorchAI::Jit::Graph#create_python_op RbTorchAI::Jit::PythonOp#autograd_function].freeze

  def test_manifest_covers_stage
    rows = table('jit-implemented.tsv')
    open = table('jit-open.tsv')
    assert_equal stage_ids, (rows + open).map(&:first).sort
    assert_equal({ 'native' => 1446, 'adapter' => 46 }, rows.map { |row| row[5] }.tally)
    assert_empty open
  end

  def test_every_path_is_visible
    paths = table('jit-implemented.tsv').map { |row| row[4] }.uniq
    paths -= PYTHON_ONLY unless J::Graph.method_defined?(:create_python_op)
    assert_empty(paths.reject { |path| visible?(path) })
  end

  def test_reference_covers_all_cases
    names = File.foreach(REFERENCE, encoding: 'UTF-8').map { |line| line.split("\t", 2).first }
    assert_equal JitApiCases::CASES.keys.sort, names.sort
  end

  def test_results_match_libtorch
    mismatches = File.foreach(REFERENCE, chomp: true, encoding: 'UTF-8').filter_map do |line|
      name, expected = line.split("\t", 2)
      actual = JitApiCases::CASES.fetch(name).call.inspect
      [name, expected, actual] unless ReferenceMatch.same?(expected, actual)
    end
    assert_empty mismatches
  end

  def test_save_and_load_through_io_and_reader # rubocop:disable Metrics/AbcSize
    io = StringIO.new(+'', 'wb')
    JitApiCases.build.save(io, extra_files: { 'notes' => "a\0b" })
    files = { 'notes' => '', 'absent' => 'kept?' }
    loaded = J.load(StringIO.new(io.string), extra_files: files)
    assert_equal "a\0b", files['notes']
    assert_equal [1.5, -3.75], JitApiCases.values(loaded.forward(JitApiCases.input))
    reader = Reader.new(io.string)
    assert_equal [1.5, -3.75], JitApiCases.values(J.load(reader).forward(JitApiCases.input))
    assert_operator reader.reads, :>, 0
  end

  def test_reader_errors_are_raised_again
    reader = Reader.new('x' * 64)
    def reader.read(*) = raise(ArgumentError, 'broken reader')
    assert_raises(ArgumentError) { J.load(reader) }
  end

  def test_module_to_and_copies # rubocop:disable Metrics/AbcSize
    mod = JitApiCases.build
    assert_same mod, mod.to(dtype: :float32)
    assert_equal :float32, mod.named_parameters.first.last.dtype
    assert_raises(ArgumentError) { mod.to }
    copy = mod.deepcopy
    copy.register_parameter('w', T.tensor([0.0, 0.0], dtype: :float32), false)
    refute_equal JitApiCases.values(copy.named_parameters.first.last),
                 JitApiCases.values(mod.named_parameters.first.last)
  end

  def test_slot_list_and_iterator # rubocop:disable Metrics/AbcSize
    parent = J::Module.new('Holder')
    parent.register_module('child', JitApiCases.build)
    list = J::SlotList.new(parent, :named_modules, return_module: true)
    assert_equal ['', 'child'], list.map(&:first)
    iterator = list.begin
    assert_equal '', iterator.deref.first
    assert_equal list.end, iterator.increment.increment
    assert_raises(IndexError) { iterator.deref }
    assert_raises(ArgumentError) { J::SlotList.new(parent, :bogus) }
  end

  def test_small_adapters
    stack = J::Stack.new
    J::TuplePacker.execute(stack, [1, 2.5])
    assert_equal 2, stack.size
    range = J::SourceRange.new(J::Source.new("x = 1\n"), 0, 1)
    assert_equal J.source_range_hash(range), J::SourceRangeHasher.new.call(range)
    report = J::ErrorReport.new(range) << 'extra'
    assert_kind_of J::ErrorReport, report
    assert_includes report.message, 'extra'
  end

  def test_jit_exception_fields
    error = J::JITException.new('boom', 'builtins.ValueError', 'original')
    assert_equal 'boom', error.message
    assert_equal 'builtins.ValueError', error.get_python_class_name
    assert_equal 'original', error.get_original_msg
  end

  def test_interpreter_future_completes_with_run_async # rubocop:disable Metrics/AbcSize
    graph = J.compile(JitApiCases::FUNCTIONS).get_function('mul_add').graph
    state = J::InterpreterState.new(J::Code.new(graph, 'mul_add'))
    early = state.get_future
    stack = J::Stack.new
    J.push(stack, 4)
    J.push(stack, 5)
    late = state.run_async(stack)
    late.wait
    assert early.completed
    assert_equal [21, 21], [early.value.to_int, late.value.to_int]
  end

  def test_tracer_requires_block_and_restores_state
    assert_raises(ArgumentError) { J::Tracer.trace([JitApiCases.input]) }
    assert_raises(ZeroDivisionError) { J::Tracer.trace([JitApiCases.input]) { raise ZeroDivisionError } }
    refute J::Tracer.is_tracing
  end

  def test_ir_handles_survive_module_release
    graph = JitApiCases.build.get_method('forward').graph
    GC.start
    kinds = graph.nodes.map { |node| node.kind.to_qual_string }
    assert_includes kinds, 'aten::mul'
  end

  # Archiwum odczytywane strumieniowo przez ReadAdapterInterface (size, read).
  class Reader
    attr_reader :reads

    def initialize(data)
      @data = data
      @reads = 0
    end

    def size = @data.bytesize

    def read(pos, count, _what = nil)
      @reads += 1
      @data.byteslice(pos, count)
    end
  end

  # torch::jit::OperatorGenerator: ten sam wynik co Operator.new.
  def test_operator_generator
    operator = RbTorchAI::Jit.operator_generator('perf::same(Tensor x) -> Tensor', ->(stack) { stack })
    assert_instance_of RbTorchAI::Jit::Operator, operator
    assert_equal 'perf::same(Tensor x) -> Tensor', operator.schema.to_s
  end

  private

  def stage_ids
    rows = File.foreach(File.join(AUDIT, 'scope.tsv'), encoding: 'UTF-8').map { |line| line.split("\t") }
    rows.select { |row| row[3] == '1.8' && row[1] == 'public' }.map(&:first).sort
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
