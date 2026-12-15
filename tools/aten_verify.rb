# frozen_string_literal: true

# Ruby side of tools/aten_verify.py. Builds the same arguments as the C++ reference
# program from cases.json, calls the Ruby binding of every declaration ID and writes
# actual.jsonl in the format of expected.jsonl. Each variant runs in a forked child.
# Needs the --enable-audit build, which records the schema chosen by dispatch.
#
#   ruby -Ilib -Iext tools/aten_verify.rb DIR [SHARD SHARDS]
require 'json'
require 'tmpdir'
require 'fileutils'
require 'rbtorch_ai'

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

  module_function

  def recipe(spec)
    return T.empty([0], dtype: { 'i64' => :int64, 'c128' => :complex128 }.fetch(spec['dtype'], :float64)) if spec['t'] == 'e'

    shape, mod, k, names = spec.values_at('shape', 'mod', 'k', 'names')
    n = shape.inject(1, :*)
    t = case spec['t']
        when 'f' then T.arange(1, n + 1, dtype: :float64).div(8).add(0.25 * k).reshape(shape)
        when 'c'
          T.complex(T.arange(1, n + 1, dtype: :float64).div(8).add(0.25 * k),
                    T.arange(1, n + 1, dtype: :float64).div(4).sub(0.5 * k)).reshape(shape)
        when 's' then spd(k)
        when 'l' then T.arange(n, dtype: :int64).add(k).remainder(mod).reshape(shape)
        when 'b' then T.arange(n, dtype: :int64).add(k).remainder(2).eq(0).reshape(shape)
        end
    names ? t.refine_names(names) : t
  end

  def spd(index)
    a = T.arange(1, 10, dtype: :float64).div(9).add(0.25 * index).reshape([3, 3])
    a.matmul(a.t).add(T.eye(3, dtype: :float64).mul(3))
  end

  def scalar(spec)
    spec['s'] == 'b' ? spec['v'] == 1 : spec['v']
  end

  # Returns [value, keyword] where keyword holds TensorOptions fields.
  def argument(spec)
    return nil if spec.nil? || spec['none']

    key, item = spec.first
    case key
    when 'tensor' then recipe(item)
    when 'storage' then recipe(item).storage
    when 'tensors' then item.map { |t| recipe(t) }
    when 'opt_tensors' then item.map { |t| t && recipe(t) }
    when 'int', 'double', 'bool', 'ints', 'doubles', 'bools', 'string', 'dimname', 'dimnames' then item
    when 'scalar' then scalar(item)
    when 'scalars' then item.map { |s| scalar(s) }
    when 'dtype', 'layout', 'memory_format' then item.to_sym
    when 'device' then item
    when 'generator' then T.make_generator(T::CPUGeneratorImpl, item)
    else raise "Unknown argument #{key}"
    end
  end

  def target(item, receiver)
    ruby = item['ruby']
    return [receiver, ruby.split('#').last] if ruby.include?('#')

    owner, name = ruby.split(/\.(?=[^.]+\z)/)
    [Object.const_get(owner), name]
  end

  # C++ parameters after TensorOptions follow the schema keywords, so Ruby passes them by name.
  # ordered keeps one value per C++ parameter (nil for TensorOptions), as in expected.jsonl.
  def call_arguments(item, variant)
    positional = []
    keywords = {}
    ordered = []
    options = false
    item['types'].each_with_index do |type, index|
      spec = variant['args'][index]
      if ['at::TensorOptions', 'const at::TensorOptions &'].include?(type)
        # The C++ reference passes an explicit TensorOptions, so Ruby passes the object too.
        options = true
        object = T::TensorOptions.new
        positional << (spec['options'] ? object.dtype(spec['options'].to_sym) : object)
        ordered << nil
        next
      end
      value = argument(spec)
      ordered << value
      options ? keywords[item['names'][index].to_sym] = value : positional << value
    end
    [positional, keywords, ordered]
  end

  def first_line(text)
    text.to_s.lines.first.to_s.chomp.gsub(/[[:cntrl:]]/, '')
  end

  def number(value)
    return 'nan' if value.nan?
    return value.positive? ? 'inf' : '-inf' if value.infinite?

    value
  end

  def values(x)
    return nil if x.layout != :strided || x.is_quantized || x.numel >= 4096 || x.is_meta

    plain = x.has_names ? x.rename(nil) : x
    flat = (plain.is_complex ? T.view_as_real(plain.resolve_conj.resolve_neg) : plain.resolve_neg).to(:float64).contiguous.reshape([-1])
    Array.new(flat.numel) { |i| number(flat[i].item.to_f) }
  rescue StandardError
    nil # no readable data, as in the C++ reference
  end

  def relation(x, seen)
    seen.each_with_index do |items, i|
      items.each_with_index do |arg, j|
        return { 'same' => [i, j] } if arg.is_a?(T::Tensor) && arg.is_same(x)
      end
    end
    seen.each_with_index do |items, i|
      items.each_with_index do |arg, j|
        next unless arg.is_a?(T::Tensor) && arg.has_storage && x.has_storage
        return { 'alias' => [i, j] } if arg.is_alias_of(x)
      end
    end
    {}
  end

  def tensor(x, with_values, seen)
    return nil if x.nil?

    strided = x.layout == :strided
    data = { 'dtype' => DTYPES.fetch(x.scalar_type, x.scalar_type.to_s), 'layout' => LAYOUTS.fetch(x.layout),
             'sizes' => x.sizes, 'strides' => strided ? x.strides : [], 'offset' => strided ? x.storage_offset : nil,
             'conj' => x.is_conj, 'neg' => x.is_neg, 'names' => x.has_names }
    data.merge!(relation(x, seen)) if seen
    data['values'] = with_values ? values(x) : nil
    data
  end

  def emit(value, with_values, seen)
    case value
    when T::Tensor then tensor(value, with_values, seen)
    when Array then value.map { |v| emit(v, with_values, seen) }
    when Float then number(value)
    when Symbol then DTYPES.fetch(value, value.to_s)
    when Integer, true, false, nil then value
    else value.respond_to?(:to_i) ? value.to_i : value.to_s
    end
  end

  def run(item, variant)
    receiver = variant['self'] && argument(variant['self'])
    positional, keywords, ordered = call_arguments(item, variant)
    owner, name = target(item, receiver)
    args = (receiver ? [receiver] : []) + ordered
    seen = args.map { |a| tensorish(a) }
    T.manual_seed(0)
    T::Audit.reset
    result = begin
      keywords.empty? ? owner.public_send(name, *positional) : owner.public_send(name, *positional, **keywords)
    rescue StandardError => e
      return { 'error' => first_line(e.message), 'class' => e.class.name, 'overload' => T::Audit.last_overload }
    end
    overload = T::Audit.last_overload
    with_values = item['values']
    begin
      { 'result' => emit(result, with_values, seen), 'ident' => identity(result, args),
        'overload' => overload, 'arguments' => args.map { |a| argument_record(a, with_values) } }
    rescue StandardError => e
      # The C++ reference records a failure to read the result as an error of the case.
      { 'error' => first_line(e.message), 'class' => e.class.name, 'overload' => overload }
    end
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

  def argument_record(arg, with_values)
    return tensor(arg, with_values, nil) if arg.is_a?(T::Tensor)
    return arg.map { |a| tensor(a, with_values, nil) } if arg.is_a?(Array) && !arg.empty? && arg.all?(T::Tensor)

    nil
  end

  def child(index, item, variant, writer)
    $stdout.reopen(File::NULL)
    # A fresh working folder per case: operators such as from_file create files.
    Dir.chdir(Dir.mktmpdir('aten_verify'))
    record = { 'case' => index, 'variant' => variant['variant'] }
    begin
      record.merge!(run(item, variant))
    rescue Exception => e # rubocop:disable Lint/RescueException
      record['harness'] = "#{e.class}: #{first_line(e.message)}"
    end
    writer.write(JSON.generate(record))
    writer.close
    FileUtils.rm_rf(Dir.pwd)
    exit!(0)
  end

  def main(dir, shard, shards)
    data = JSON.parse(File.read(File.join(dir, 'cases.json'), encoding: 'UTF-8'))
    expected = {}
    File.foreach(File.join(dir, 'expected.jsonl'), encoding: 'UTF-8') do |line|
      record = JSON.parse(line) rescue next # rubocop:disable Style/RescueModifier
      expected[[record['case'], record['variant']]] = record
    end
    T.set_num_threads(1)
    number = -1
    File.open(File.join(dir, "actual_#{shard}.jsonl"), 'w', encoding: 'UTF-8') do |output|
      data['cases'].each_with_index do |item, index|
        item['variants'].each do |variant|
          number += 1
          next unless (number % shards) == shard

          reference = expected[[index, variant['variant']]]
          if reference.nil? || reference['crash']
            output.puts JSON.generate('case' => index, 'variant' => variant['variant'], 'skipped' => 'crash in C++')
            next
          end
          output.puts fork_case(index, item, variant)
        end
      end
    end
  end

  def fork_case(index, item, variant)
    reader, writer = IO.pipe
    pid = fork do
      reader.close
      child(index, item, variant, writer)
    end
    writer.close
    text = nil
    waiter = Thread.new { text = reader.read }
    unless waiter.join(60)
      Process.kill(:KILL, pid)
      waiter.join
    end
    _, status = Process.wait2(pid)
    reader.close
    return text unless text.nil? || text.empty?

    JSON.generate('case' => index, 'variant' => variant['variant'],
                  'crash' => status.signaled? ? status.termsig : status.exitstatus)
  end
end

if $PROGRAM_NAME == __FILE__
  AtenVerify.main(ARGV.fetch(0), Integer(ARGV.fetch(1, '0')), Integer(ARGV.fetch(2, '1')))
end
