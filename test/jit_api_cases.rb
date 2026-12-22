# frozen_string_literal: true

# Wyrażenia Ruby dla wierszy tools/jit_reference.cpp (etap 1.8, TorchScript i serializacja).
# Błąd daje [:error, pierwsza linia komunikatu], jak w programie C++. Tensory są płaskimi
# tablicami Float. Archiwa wymiany leżą w test/fixtures/jit: ruby_module.pt zapisuje Ruby
# (JitApiCases.write_fixture), cpp_module.pt zapisuje program C++.
require 'fileutils'
require 'stringio'

module JitApiCases
  T = RbTorchAI
  J = T::Jit
  FIXTURES = File.expand_path('fixtures/jit', __dir__)
  SOURCE = <<~PY
    def forward(self, x: Tensor, bias: float = 0.0) -> Tensor:
        return x * self.w + self.b + bias

    def twice(self, x: Tensor) -> Tuple[Tensor, int]:
        return (x * 2, self.scale)
  PY
  FUNCTIONS = <<~PY
    def mul_add(a: int, b: int) -> int:
        return a * b + 1

    def total(xs: List[float]) -> float:
        s = 0.0
        for x in xs:
            s += x
        return s
  PY

  def self.values(tensor)
    return nil if tensor.nil?

    flat = tensor.detach.to(dtype: :float64).contiguous.reshape([-1])
    (0...flat.numel).map { |i| flat.select(0, i).item }
  end

  def self.norm(value)
    case value
    when T::Tensor then values(value)
    when Array then value.map { |item| norm(item) }
    when Hash then value.map { |key, item| [norm(key), norm(item)] }
    else value
    end
  end

  # Pierwsza niepusta linia komunikatu (ErrorReport zaczyna się od pustej linii).
  def self.guarded
    yield
  rescue StandardError => e
    [:error, e.message.lines.map(&:strip).find { |line| !line.empty? }]
  end

  # Liczniki nazw (___torch_mangle_N) zależą od wcześniejszych przypadków w procesie.
  def self.unmangled(text) = text.gsub(/___torch_mangle_\d+\./, '')

  def self.input = T.tensor([1.0, 2.0], dtype: :float64)

  # Moduł Net z tymi samymi składnikami co make_module w programie C++.
  def self.build
    mod = J::Module.new('Net')
    mod.register_parameter('w', T.tensor([1.0, -2.0], dtype: :float64), false)
    mod.register_buffer('b', T.tensor([0.5, 0.25], dtype: :float64))
    mod.register_attribute('scale', T::C10::IntType.get, 3)
    mod.register_attribute('training', T::C10::BoolType.get, true)
    mod.define(SOURCE)
    mod
  end

  # FNV-1a (64 bity) bajtów archiwum, jak fnv w programie C++.
  def self.fnv(bytes)
    bytes.each_byte.reduce(0xcbf29ce484222325) { |hash, byte| ((hash ^ byte) * 0x100000001b3) & 0xffffffffffffffff }
  end

  # Rekordy archiwum ZIP (zapisane bez kompresji): [nazwa, rozmiar, fnv], bez losowego
  # serialization_id; jak records w programie C++.
  def self.records(bytes) # rubocop:disable Metrics/AbcSize
    result = []
    offset = 0
    while bytes.byteslice(offset, 4) == "PK\x03\x04".b
      size, name_length, extra_length = bytes.byteslice(offset + 18, 12).unpack('Vx4vv')
      name = bytes.byteslice(offset + 30, name_length)
      data = bytes.byteslice(offset + 30 + name_length + extra_length, size)
      result << [name, size, fnv(data)] unless name.end_with?('serialization_id')
      offset += 30 + name_length + extra_length + size
    end
    result
  end

  def self.saved_bytes(mod, extra_files = nil)
    io = StringIO.new(+'', 'wb')
    mod.save(io, extra_files: extra_files)
    io.string
  end

  def self.loaded(name)
    files = { 'meta.txt' => '' }
    mod = J.load(File.join(FIXTURES, name), extra_files: files)
    [mod, files]
  end

  def self.summary(mod, files)
    [values(mod.forward(input)), values(mod.forward(input, bias: 1.5)), norm(mod.get_method('twice').call(input)),
     mod.named_parameters.map { |name, t| [name, values(t)] }, files['meta.txt']]
  end

  def self.write_fixture
    FileUtils.mkdir_p(FIXTURES)
    build.save(File.join(FIXTURES, 'ruby_module.pt'), extra_files: { 'meta.txt' => 'from Ruby' })
  end

  def self.traced
    state, outputs = J::Tracer.trace([input]) { |inputs| [(inputs[0] * 2) + 1] }
    [state.graph.to_s, outputs.map { |t| values(t) }]
  end

  CASES = {
    'forward' => -> { values(build.forward(input)) },
    'forward_kwargs' => -> { values(build.forward(input, bias: 1.5)) },
    'forward_too_many' => -> { guarded { build.forward(input, 1.0, 2.0) } },
    'forward_unknown_kwarg' => -> { guarded { build.forward(input, gain: 2.0) } },
    'method_twice' => -> { norm(build.get_method('twice').call(input)) },
    'missing_method' => -> { guarded { build.get_method('nope') } },
    'parameters' => -> { build.named_parameters.map { |name, t| [name, values(t)] } },
    'buffers' => -> { build.named_buffers.map { |name, t| [name, values(t)] } },
    'attributes' => lambda {
      build.named_attributes(false).filter_map do |name, v|
        [name, norm(v)] unless v.is_a?(T::Tensor)
      end
    },
    'graph_forward' => -> { build.get_method('forward').graph.to_s },
    'schema_twice' => -> { build.get_method('twice').function.get_schema.to_s },
    'save_records' => -> { records(saved_bytes(build, { 'meta.txt' => 'x' })) },
    'load_cpp_archive' => -> { summary(*loaded('cpp_module.pt')) },
    'cpp_loads_ruby' => -> { summary(*loaded('ruby_module.pt')) },
    'load_missing' => -> { guarded { J.load('/nonexistent/rbtorch_ai_model.pt') } },
    'load_garbage' => -> { guarded { J.load(StringIO.new('not a zip archive')) } },
    'eval_mode' => lambda {
      mod = build
      mod.eval
      [mod.is_training, mod.tap(&:train).is_training]
    },
    'compile_mul_add' => -> { J.compile(FUNCTIONS).get_function('mul_add').call([6, 2]) },
    'compile_total' => -> { J.compile(FUNCTIONS).get_function('total').call([[0.5, 1.25, 2.0]]) },
    'compile_error' => -> { guarded { J.compile("def f(x: int) -> int:\n    return y\n") } },
    'pickle' => -> { J.pickle(T::C10::IValue.new([1, 2, 3])).bytes },
    'pickle_save_records' => -> { records(J.pickle_save(T::C10::IValue.new({ 'k' => [1.5, 2.5] }))) },
    'pickle_round_trip' => -> { norm(J.pickle_load(J.pickle_save(T::C10::IValue.new({ 'a' => 1.5, 'b' => 2.5 })))) },
    'trace' => -> { traced },
    'compile_graph' => -> { J.compile(FUNCTIONS).get_function('mul_add').graph.to_s },
    'parse_schema' => -> { J.parse_schema('my::op(Tensor a, int b=1, *, float? c=None) -> Tensor[]').to_s },
    'module_children' => lambda {
      parent = J::Module.new('Parent')
      parent.register_module('child', build)
      [parent.named_modules.map(&:first), J::SlotList.new(parent, :modules).size,
       J::SlotList.new(parent, :parameters).size, values(parent.parameters.first)]
    },
    'freeze_graph' => lambda {
      mod = build
      mod.eval
      unmangled(J.freeze(mod).get_method('forward').graph.to_s)
    },
    'num_nodes' => -> { J.compile(FUNCTIONS).get_function('mul_add').graph.num_nodes },
    'input_independent_plan' => lambda {
      executor = J::GraphExecutor.new(J.compile(FUNCTIONS).get_function('mul_add').graph, 'mul_add')
      plan = executor.get_input_independent_plan
      stack = J::Stack.new([6, 2])
      J::InterpreterState.new(plan.code).run(stack)
      [plan.graph.to_s, stack[0], plan.graph == executor.get_input_independent_plan.graph]
    },
    'pop_types' => lambda {
      stack = J::Stack.new([true, 2, 1.5, 'x'])
      J.pop(stack, %i[int float string]) + J.pop(stack, [:bool]) + [stack.size]
    },
    'error_calls' => lambda {
      source = J::Source.new("a = b\n")
      first = J::SourceRange.new(source, 0, 1)
      calls = J::ErrorReport::Calls.new
      before = calls.empty
      calls.push_back('f', first)
      calls.push_back('g', first)
      calls.update_pending_range(J::SourceRange.new(source, 4, 5))
      seen = calls.get_stack.map { |name, range| [name, range.start, range.end] }
      calls.pop_back
      [before, seen, calls.get_stack.size, calls.empty]
    },
    'torch_check' => lambda {
      function = J.compile(FUNCTIONS).get_function('mul_add')
      graph = function.graph
      range = J::SourceRange.new(J::Source.new('check'), 0, 5)
      check = J::TorchCheckValue.new
      check.call(range, function, [graph.insert_constant(true), graph.insert_constant('bad')], [])
      [check.kind, graph.to_s, guarded { check.call(range, function, [], []) && nil }]
    },
    'object_loader_version' => lambda {
      unit = J::CompilationUnit.new
      type = T::C10::ClassType.create('__torch__.Pair', unit)
      %w[a b].each { |name| type.add_attribute(name, T::C10::IntType.get) }
      unit.register_type(type)
      object = J.obj_loader_func_with_version(unit, type, { 'b' => 5, 'a' => 4 }, 3)
      [object.attr('a'), object.attr('b')]
    }
  }.freeze
end
