# frozen_string_literal: true

# Ruby side of tools/aten_verify.py. Builds the same arguments as the C++ reference
# program from cases.json, calls the Ruby binding of every declaration ID and writes
# actual.jsonl in the format of expected.jsonl. Each variant runs in a forked child.
# Needs the --enable-audit build, which records the schema chosen by dispatch.
#
#   ruby -Ilib -Iext tools/aten_verify.rb DIR [SHARD SHARDS]
#   ONLY=12,40 ruby -Ilib -Iext tools/aten_verify.rb DIR   # writes actual_extra.jsonl
require 'json'
require 'tmpdir'
require 'fileutils'
require 'rbtorch_ai'

# Differential check of the ATen bindings against the C++ reference program.
module AtenVerify
  T = RbTorchAI
  DTYPES = {
    float64: 'Double', float32: 'Float', float16: 'Half', bfloat16: 'BFloat16', int64: 'Long', int32: 'Int',
    int16: 'Short', int8: 'Char', uint8: 'Byte', bool: 'Bool', complex64: 'ComplexFloat',
    complex128: 'ComplexDouble', complex32: 'ComplexHalf', uint16: 'UInt16', uint32: 'UInt32', uint64: 'UInt64',
    qint8: 'QInt8', quint8: 'QUInt8', qint32: 'QInt32', float8_e4m3fn: 'Float8_e4m3fn', float8_e5m2: 'Float8_e5m2'
  }.freeze
  LAYOUTS = { strided: 'Strided', sparse: 'Sparse', sparse_csr: 'SparseCsr', sparse_csc: 'SparseCsc',
              sparse_bsr: 'SparseBsr', sparse_bsc: 'SparseBsc', mkldnn: 'Mkldnn', jagged: 'Jagged',
              SparseCsr: 'SparseCsr', SparseCsc: 'SparseCsc', SparseBsr: 'SparseBsr', SparseBsc: 'SparseBsc' }.freeze
  OPTIONS = ['at::TensorOptions', 'const at::TensorOptions &'].freeze

  # Input tensors with the same data as the builders in tools/aten_verify.hpp.
  module Recipes
    SPECIAL = { 'nan' => Float::NAN, 'inf' => Float::INFINITY, '-inf' => -Float::INFINITY }.freeze

    module_function

    def recipe(spec)
      return empty(spec) if spec['t'] == 'e'
      return explicit(spec) if spec['t'] == 'v'

      shape, mod, k, names = spec.values_at('shape', 'mod', 'k', 'names')
      t = build(spec['t'], shape, mod, k)
      names ? t.refine_names(names) : t
    end

    def empty(spec)
      T.empty([0], dtype: dtype(spec['dtype']))
    end

    def dtype(name)
      { 'i64' => :int64, 'c128' => :complex128, 'f64' => :float64 }.fetch(name) { name.to_sym }
    end

    # Explicit values captured by tools/aten_samples.py (complex values as interleaved pairs).
    def explicit(spec)
      base = T.tensor(numbers(spec['values']), dtype: :float64)
      kind = dtype(spec['dtype'])
      return base.reshape(spec['shape']).to(kind) unless kind.to_s.start_with?('complex')

      T.view_as_complex(base.reshape(spec['shape'] + [2])).to(kind)
    end

    def numbers(values)
      values.map { |v| SPECIAL.fetch(v, v).to_f }
    end

    def build(kind, shape, mod, index)
      return spd(index) if kind == 's'

      n = shape.inject(1, :*)
      (%w[f c].include?(kind) ? real(kind, n, index) : integer(kind, n, mod, index)).reshape(shape)
    end

    def real(kind, count, index)
      values = floats(count, 8, 0.25 * index)
      kind == 'c' ? T.complex(values, floats(count, 4, -0.5 * index)) : values
    end

    def integer(kind, count, mod, index)
      longs = T.arange(count, dtype: :int64).add(index)
      kind == 'l' ? longs.remainder(mod) : longs.remainder(2).eq(0)
    end

    def floats(count, divisor, shift)
      T.arange(1, count + 1, dtype: :float64).div(divisor).add(shift)
    end

    def spd(index)
      a = floats(9, 9, 0.25 * index).reshape([3, 3])
      a.matmul(a.t).add(T.eye(3, dtype: :float64).mul(3))
    end
  end

  # Converts argument specs of cases.json to Ruby values.
  module Arguments
    PLAIN = %w[int double bool ints doubles bools string dimname dimnames device].freeze
    SYMBOLS = %w[dtype layout memory_format].freeze
    BUILDERS = {
      'tensor' => ->(item) { Recipes.recipe(item) },
      'storage' => ->(item) { Recipes.recipe(item).storage },
      'tensors' => ->(item) { item.map { |t| Recipes.recipe(t) } },
      'opt_tensors' => ->(item) { item.map { |t| t && Recipes.recipe(t) } },
      'scalar' => ->(item) { Arguments.scalar(item) },
      'scalars' => ->(item) { item.map { |s| Arguments.scalar(s) } },
      'generator' => ->(item) { T.make_generator(T::CPUGeneratorImpl, item) }
    }.freeze

    module_function

    def scalar(spec)
      spec['s'] == 'b' ? spec['v'] == 1 : spec['v']
    end

    def argument(spec)
      return nil if spec.nil? || spec['none']

      key, item = spec.first
      return item if PLAIN.include?(key)
      return item.to_sym if SYMBOLS.include?(key)

      BUILDERS.fetch(key) { raise "Unknown argument #{key}" }.call(item)
    end

    def target(item, receiver)
      ruby = item['ruby']
      return [receiver, ruby.split('#').last] if ruby.include?('#')

      owner, name = ruby.split(/\.(?=[^.]+\z)/)
      [Object.const_get(owner), name]
    end

    # The C++ reference passes an explicit TensorOptions, so Ruby passes the object too.
    def options(spec)
      object = T::TensorOptions.new
      spec['options'] ? object.dtype(spec['options'].to_sym) : object
    end

    # C++ parameters after TensorOptions follow the schema keywords, so Ruby passes them by name.
    # ordered keeps one value per C++ parameter (nil for TensorOptions), as in expected.jsonl.
    def call_arguments(item, variant)
      call = { positional: [], keywords: {}, ordered: [], options: false }
      item['types'].each_with_index do |type, index|
        add(call, type, item['names'][index], variant['args'][index])
      end
      call.values_at(:positional, :keywords, :ordered)
    end

    def add(call, type, name, spec)
      if OPTIONS.include?(type)
        call[:options] = true
        call[:positional] << options(spec)
        call[:ordered] << nil
        return
      end
      value = argument(spec)
      call[:ordered] << value
      call[:options] ? call[:keywords][name.to_sym] = value : call[:positional] << value
    end
  end

  # Builds JSON records in the format written by the C++ reference.
  module Records
    TENSOR_LISTS = ['at::TensorList', 'const at::ITensorListRef &'].freeze

    module_function

    def first_line(text)
      text.to_s.lines.first.to_s.chomp.gsub(/[[:cntrl:]]/, '')
    end

    def number(value)
      return 'nan' if value.nan?
      return value.positive? ? 'inf' : '-inf' if value.infinite?

      value
    end

    def readable?(tensor)
      tensor.layout == :strided && !tensor.is_quantized && tensor.numel < 4096 && !tensor.is_meta
    end

    def values(tensor)
      return nil unless readable?(tensor)

      flat = resolved(tensor).to(:float64).contiguous.reshape([-1])
      Array.new(flat.numel) { |i| number(flat[i].item.to_f) }
    rescue StandardError
      nil # no readable data, as in the C++ reference
    end

    def resolved(tensor)
      plain = tensor.has_names ? tensor.rename(nil) : tensor
      plain.is_complex ? T.view_as_real(plain.resolve_conj.resolve_neg) : plain.resolve_neg
    end

    def relation(tensor, seen)
      same = find(seen) { |arg| arg.is_same(tensor) }
      return { 'same' => same } if same

      found = find(seen) { |arg| arg.has_storage && tensor.has_storage && arg.is_alias_of(tensor) }
      found ? { 'alias' => found } : {}
    end

    def find(seen)
      seen.each_with_index do |items, i|
        items.each_with_index do |arg, j|
          return [i, j] if arg.is_a?(T::Tensor) && yield(arg)
        end
      end
      nil
    end

    def tensor(value, with_values, seen)
      return nil if value.nil? || !value.defined

      data = layout(value).merge('conj' => value.is_conj, 'neg' => value.is_neg, 'names' => value.has_names)
      data.merge!(relation(value, seen)) if seen
      data['values'] = with_values ? values(value) : nil
      data
    end

    def layout(value)
      strided = value.layout == :strided
      { 'dtype' => DTYPES.fetch(value.scalar_type, value.scalar_type.to_s), 'layout' => LAYOUTS.fetch(value.layout),
        'sizes' => value.sizes, 'strides' => strided ? value.strides : [],
        'offset' => strided ? value.storage_offset : nil }
    end

    def emit(value, with_values, seen)
      case value
      when T::Tensor then tensor(value, with_values, seen)
      when Array then value.map { |v| emit(v, with_values, seen) }
      when Float then number(value)
      when Symbol then DTYPES.fetch(value, value.to_s)
      else other(value)
      end
    end

    def other(value)
      return value if [Integer, TrueClass, FalseClass, NilClass].any? { |type| value.is_a?(type) }

      value.respond_to?(:to_i) ? value.to_i : value.to_s
    end

    # Index of the argument object returned as the result (C++ reference returns).
    def identity(result, args)
      return result.map { |r| identity(r, args) } if result.is_a?(Array)

      args.index { |a| a.equal?(result) }
    end

    def tensorish(arg)
      return [arg] if arg.is_a?(T::Tensor)
      return arg.map { |a| a.is_a?(T::Tensor) ? a : nil } if arg.is_a?(Array)

      [nil]
    end

    # The C++ reference records tensors and tensor lists (also empty), not lists of optional tensors.
    def argument_record(arg, with_values, type)
      return tensor(arg, with_values, nil) if arg.is_a?(T::Tensor)
      return arg.map { |a| tensor(a, with_values, nil) } if arg.is_a?(Array) && TENSOR_LISTS.include?(type)

      nil
    end

    def error(exception, overload)
      { 'error' => first_line(exception.message), 'class' => exception.class.name, 'overload' => overload }
    end
  end

  # One variant of one declaration ID, called through the Ruby binding.
  class Case
    def initialize(item, variant)
      @item = item
      @variant = variant
    end

    # Errors while building arguments propagate: the runner records them as harness faults.
    def run
      prepare
      execute
    end

    private

    def execute
      T.manual_seed(0)
      T::Audit.reset
      result = call
      record(result, T::Audit.last_overload)
    rescue StandardError => e
      Records.error(e, T::Audit.last_overload)
    end

    def prepare
      receiver = @variant['self'] && Arguments.argument(@variant['self'])
      @positional, @keywords, ordered = Arguments.call_arguments(@item, @variant)
      @owner, @name = Arguments.target(@item, receiver)
      @args = (receiver ? [receiver] : []) + ordered
      @types = (receiver ? ['self'] : []) + @item['types']
      @seen = @args.map { |a| Records.tensorish(a) }
    end

    def call
      return @owner.public_send(@name, *@positional) if @keywords.empty?

      @owner.public_send(@name, *@positional, **@keywords)
    end

    def arguments(with_values)
      @args.zip(@types).map { |arg, type| Records.argument_record(arg, with_values, type) }
    end

    # The C++ reference records a failure to read the result as an error of the case.
    def record(result, overload)
      with_values = @item['values']
      { 'result' => Records.emit(result, with_values, @seen), 'ident' => Records.identity(result, @args),
        'overload' => overload, 'arguments' => arguments(with_values) }
    rescue StandardError => e
      Records.error(e, overload)
    end
  end

  # Runs one shard of cases, each variant in a forked child.
  class Runner
    def initialize(dir, shard, shards)
      @dir = dir
      @shard = shard
      @shards = shards
      @only = ENV['ONLY']&.split(',')&.map { |i| Integer(i) }
    end

    def main
      T.set_num_threads(1)
      data = JSON.parse(File.read(File.join(@dir, 'cases.json'), encoding: 'UTF-8'))
      @expected = expected
      name = @only ? 'actual_extra.jsonl' : "actual_#{@shard}.jsonl"
      File.open(File.join(@dir, name), 'w', encoding: 'UTF-8') { |output| write(output, data['cases']) }
    end

    private

    def expected
      records = {}
      File.foreach(File.join(@dir, 'expected.jsonl'), encoding: 'UTF-8') do |line|
        record = JSON.parse(line) rescue next # rubocop:disable Style/RescueModifier
        records[[record['case'], record['variant']]] = record
      end
      records
    end

    def write(output, cases)
      number = -1
      cases.each_with_index do |item, index|
        next if @only && !@only.include?(index)

        item['variants'].each do |variant|
          number += 1
          output.puts line(index, item, variant) if @only || (number % @shards) == @shard
        end
      end
    end

    def line(index, item, variant)
      reference = @expected[[index, variant['variant']]]
      return fork_case(index, item, variant) unless reference.nil? || reference['crash']

      JSON.generate('case' => index, 'variant' => variant['variant'], 'skipped' => 'crash in C++')
    end

    def fork_case(index, item, variant)
      reader, writer = IO.pipe
      pid = fork do
        reader.close
        child(index, item, variant, writer)
      end
      writer.close
      text = collect(reader, pid)
      _, status = Process.wait2(pid)
      text.nil? || text.empty? ? crash(index, variant, status) : text
    end

    def crash(index, variant, status)
      JSON.generate('case' => index, 'variant' => variant['variant'],
                    'crash' => status.signaled? ? status.termsig : status.exitstatus)
    end

    def collect(reader, pid)
      text = nil
      waiter = Thread.new { text = reader.read }
      unless waiter.join(60)
        Process.kill(:KILL, pid)
        waiter.join
      end
      reader.close
      text
    end

    # A fresh working folder per case: operators such as from_file create files.
    def child(index, item, variant, writer)
      $stdout.reopen(File::NULL)
      Dir.chdir(Dir.mktmpdir('aten_verify'))
      record = { 'case' => index, 'variant' => variant['variant'] }.merge(outcome(item, variant))
      writer.write(JSON.generate(record))
      writer.close
      FileUtils.rm_rf(Dir.pwd)
      exit!(0)
    end

    def outcome(item, variant)
      Case.new(item, variant).run
    rescue Exception => e # rubocop:disable Lint/RescueException
      { 'harness' => "#{e.class}: #{Records.first_line(e.message)}" }
    end
  end
end

if $PROGRAM_NAME == __FILE__
  AtenVerify::Runner.new(ARGV.fetch(0), Integer(ARGV.fetch(1, '0')), Integer(ARGV.fetch(2, '1'))).main
end
