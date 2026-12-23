# frozen_string_literal: true

# Mierzy czas operacji gema. Wynik to najkrótsza z prób w mikrosekundach.
#   ruby benchmarks/run.rb                          tabela
#   ruby benchmarks/run.rb --json wynik.json        zapis wyników
#   ruby benchmarks/run.rb --compare stary.json     porównanie z wcześniejszym zapisem
#   ruby benchmarks/run.rb add item                 tylko przypadki zawierające podany tekst
require 'json'
require 'optparse'
require 'rbtorch_ai'
require_relative 'cases'

# Pomiar jednego przypadku: liczba powtórzeń dobrana tak, by próba trwała co najmniej SAMPLE sekund.
module Benchmarks
  SAMPLE = 0.05
  SAMPLES = 9

  module_function

  def seconds(count, operation)
    start = Process.clock_gettime(Process::CLOCK_MONOTONIC)
    count.times { operation.call }
    Process.clock_gettime(Process::CLOCK_MONOTONIC) - start
  end

  def repetitions(operation)
    count = 1
    count *= 2 while seconds(count, operation) < SAMPLE
    count
  end

  # Czas jednej operacji w mikrosekundach. Najkrótsza próba najmniej zależy od innych procesów.
  def measure(setup)
    operation = setup.call
    GC.start
    count = repetitions(operation)
    Array.new(SAMPLES) { seconds(count, operation) / count }.min * 1e6
  end

  def row(name, time, old)
    line = format('%<name>-26s %<time>12.2f µs', name: name, time: time)
    old ? line + format(' %<old>12.2f µs %<ratio>7.2fx', old: old, ratio: old / time) : line
  end
end

options = {}
filters = OptionParser.new do |parser|
  parser.on('--json PLIK') { |path| options[:json] = path }
  parser.on('--compare PLIK') { |path| options[:compare] = path }
end.parse(ARGV)

RbTorchAI.set_num_threads(1)
RbTorchAI.manual_seed(0)
previous = options[:compare] ? JSON.parse(File.read(options[:compare], encoding: 'UTF-8')) : {}
selected = BenchmarkCases::ALL.select { |name, _| filters.empty? || filters.any? { |text| name.include?(text) } }
results = selected.to_h do |name, setup|
  time = Benchmarks.measure(setup)
  puts Benchmarks.row(name, time, previous[name])
  [name, time.round(3)]
end
File.write(options[:json], "#{JSON.pretty_generate(results)}\n") if options[:json]
