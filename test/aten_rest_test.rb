# frozen_string_literal: true

require 'minitest/autorun'
require 'rbtorch_ai'
require_relative 'aten_rest_cases'
require_relative 'libtorch_changes'

# Ósma i dziewiąta partia 1.4: ostatnie identyfikatory ATen (operatory, destruktory, szablony,
# akcesory, TensorMaker, fabryki torch::, przeciążenia usunięte i wywołania zwrotne).
class AtenRestTest < Minitest::Test
  T = RbTorchAI
  CASES = AtenRestCases::CASES
  REFERENCE = ENV.fetch('ATEN_REST_REFERENCE', nil)
  BATCHES = { 'aten-implemented-8' => { 'native' => 9 },
              'aten-implemented-9' => { 'native' => 231, 'adapter' => 50 } }.freeze

  def test_manifests_close_the_stage
    BATCHES.each do |name, kinds|
      assert_equal kinds, rows(name).map { |row| row[4] }.tally
      assert_empty earlier_ids & ids(name)
    end
    assert_equal({ 'candidate' => 8349, 'unmapped' => 319 }, rows('aten-overloads').map(&:last).tally)
  end

  # 2.3: ID dodane lub zmienione w LibTorch 2.15.0 czekają na etap 2.4.
  def test_open_ids_come_from_the_upgrade
    open = rows('aten-open')
    unmapped = rows('aten-overloads').select { |row| row.last == 'unmapped' }.map(&:first)
    assert_equal unmapped.sort, open.map(&:first).sort
    assert(open.all? { |row| row[3].include?('LibTorch 2.15.0') })
  end

  def test_registry_and_visibility
    registry = rows('aten-overloads').to_h { |row| [row.first, row] }
    BATCHES.each_key do |name|
      rows(name).each do |id, cpp, sig, ruby|
        assert_equal [cpp, sig, 'candidate'], registry.fetch(id).values_at(1, 2, 5)
        assert_includes registry.fetch(id)[4].split(' | '), ruby
        check_visible(id, ruby)
      end
    end
  end

  # Typowane wiązania sygnatur zmienionych w LibTorch 2.15 wracają w etapie 2.4.
  def check_visible(id, ruby)
    assert visible?(ruby), ruby unless LibTorchChanges.changed?(id)
  end

  REFERENCE&.each_line(chomp: true) do |line|
    name, value = line.split("\t", 2)
    define_method("test_reference_#{name}") { assert_equal value, CASES.fetch(name).call.inspect }
  end

  private

  def earlier_ids
    ['', '-2', '-3', '-4', '-5', '-6', '-7'].flat_map { |suffix| ids("aten-implemented#{suffix}") }
  end

  def ids(name)
    rows(name).map(&:first)
  end

  def rows(name)
    file = File.expand_path("../audit/#{name}.tsv", __dir__)
    File.readlines(file, chomp: true, encoding: 'UTF-8').drop(1).map { |line| line.split("\t") }
  end

  def visible?(path)
    name, separator, method = path.partition(/[.#]/)
    owner = Object.const_get(name)
    separator == '.' ? owner.respond_to?(method) : owner.public_method_defined?(method)
  end
end

# Zachowanie ręcznych wiązań ósmej i dziewiątej partii 1.4 (bez odpowiednika tekstowego w C++).
class AtenRestBehaviourTest < Minitest::Test
  T = RbTorchAI

  def test_deleted_overloads_and_unsupported_element_types_follow_libtorch
    assert_raises(RuntimeError) { T::ATen.tensor_of(:bool, [true]) }
    assert_raises(RuntimeError) { T::ATen.tensor_of(:half, [1.5]) }
    assert_raises(RuntimeError) { T::ATen.tensor_of(:float8, [1]) }
  end

  def test_tensor_maker_deleter_runs_in_poll_callbacks
    T.poll_callbacks
    addresses = []
    tensor = T.for_blob([1, 2], [2]).deleter { |address| addresses << address }.make_tensor
    pointer = tensor.data_ptr
    tensor.close
    T.poll_callbacks
    assert_equal [pointer], addresses
  end

  def test_tensor_maker_context_runs_in_poll_callbacks
    T.poll_callbacks
    contexts = []
    T.for_blob([1, 2], [2]).context(:ctx) { |object| contexts << object }.make_tensor.close
    T.poll_callbacks
    assert_equal [:ctx], contexts
  end

  def test_tensor_maker_checks_memory_and_arguments
    error = assert_raises(RuntimeError) { T.for_blob([1, 2, 3], [2, 2]).make_tensor }
    assert_match(/past the blob memory/, error.message)
    assert_raises(RuntimeError) { T.for_blob([1, 2], [2]).strides([2]).make_tensor }
    error = assert_raises(RuntimeError) { T.for_blob([1], [1]).context(1) { nil }.deleter { nil }.make_tensor }
    assert_match(/mutually exclusive/, error.message)
  end

  def test_tensor_maker_resizeable_storage_needs_allocator
    tensor = T.for_blob([1, 2], [2]).allocator(T.get_cpu_allocator).resizeable_storage.make_tensor
    tensor.resize_([10])
    assert_equal 10, tensor.size(0)
    assert_raises(RuntimeError) { T.for_blob([1], [1]).resizeable_storage.make_tensor }
  end

  def test_record_function_callback_queues_events
    events = record_events { T.ones([2]).add(1) }
    assert(events.all? { |event| event['phase'] == 'start' })
    assert(events.any? { |event| event['name'].start_with?('aten::') })
  end

  def test_launch_runs_blocks_in_ruby_threads
    assert_equal 42, T.launch { 42 }.value
    assert_equal 7, T.intraop_launch { 7 }.value
    assert_equal 3, T::Internal.launch_no_thread_state { 3 }.value
  end

  def test_thread_local_state
    wrapped = T.wrap_propagate_tls_state { |value| value + 1 }
    assert_equal 2, Thread.new { wrapped.call(1) }.value
    assert_kind_of T::RecordFunctionTLS, T.get_record_function_tls_
    T.set_record_function_tls_(T.get_record_function_tls_)
  end

  # Liczy argumenty, aż do pięciu (short_circuit).
  class Counter
    include RbTorchAI::IterArgs

    attr_reader :count

    def initialize
      @count = 0
    end

    def call(_value)
      @count += 1
    end

    def short_circuit # rubocop:disable Naming/PredicateMethod
      @count >= 5
    end
  end

  def test_iter_args_and_tensor_m
    assert_equal 5, Counter.new.apply(1, [2, 3], [4, [5, 6]], 7).count
    assert_equal 3, Counter.new.apply(1, [2], 3).count
    assert_in_delta 6.0, T.ones([2]).m(->(tensor, k) { tensor.mul(k) }, 3).sum.item
  end

  def test_tensor_iterator_loops
    iterator = T::TensorIterator.unary_op(T.empty([5]), T.ones([5]))
    sizes = []
    iterator.for_each { |*args| sizes << args.last }
    assert_equal 5, sizes.sum
    serial = []
    iterator.serial_for_each(T::ATen::Range.new(1, 4)) { |*args| serial << args.last }
    assert_equal 3, serial.sum
  end

  def test_generator_mutex
    mutex = T::Generator.new(5).mutex
    mutex.lock
    refute mutex.try_lock
    mutex.unlock
  end

  def test_generator_objects
    generator = T::Generator.new(5)
    cpu = generator.get(T::CPUGeneratorImpl)
    engine = cpu.engine
    assert_kind_of Integer, engine.call
    cpu.set_engine(engine)
    assert_nil generator.pyobj
    refute T::Generator.new(nil).defined
    assert_raises(RuntimeError) { T::C10::Quantizer.new }
  end

  private

  def record_events
    T.poll_callbacks
    events = []
    callback = T::RecordFunctionCallback.new(proc { |event| events << event }, nil)
    assert_nil callback.end
    handle = T.add_global_callback(callback)
    yield
    T.remove_callback(handle)
    T.poll_callbacks
    events
  end
end
