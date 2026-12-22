# frozen_string_literal: true

# Uruchamia każdy plik testów w osobnym procesie, na zainstalowanym gemie.
#   ruby tools/run_tests.rb                wszystkie pliki
#   ruby tools/run_tests.rb numo modules   pliki test/numo_test.rb i test/modules_test.rb
require 'etc'
require 'open3'
require 'rbconfig'

LIMIT = Integer(ENV.fetch('TEST_TIMEOUT', '600'))
# Ruby 4.0 ma w zestawie Minitest 6, a testy używają wersji 5.
LOADER = "gem 'minitest', '~> 5.20'; load ARGV.shift"
# Bez MT_NO_PLUGINS Minitest 5 wczytuje wtyczkę z Minitest 6, a ta podmienia klasy i nie wykonuje się żaden test.
ENVIRONMENT = { 'OMP_NUM_THREADS' => '1', 'MT_NO_PLUGINS' => '1' }.freeze

def run(path)
  command = [RbConfig.ruby, '-e', LOADER, path, '--verbose']
  Open3.popen2e(ENVIRONMENT, *command) do |input, output, process|
    input.close
    reader = Thread.new { output.read }
    next [process.value.success?, "#{reader.value}\n#{process.value.inspect}"] if process.join(LIMIT)

    Process.kill(:KILL, process.pid)
    [false, "przekroczony limit #{LIMIT} s"]
  end
end

root = File.expand_path('../test', __dir__)
files = ARGV.empty? ? Dir[File.join(root, '*_test.rb')] : ARGV.map { |name| File.join(root, "#{name}_test.rb") }
queue = Queue.new
files.sort.each { |path| queue << path }
queue.close
failed = Queue.new
workers = Array.new(Etc.nprocessors) do
  Thread.new do
    while (path = queue.pop)
      passed, output = run(path)
      summary = output.b[/^\d+ runs.*$/]
      # Plik bez wykonanych testów to błąd uruchomienia, a nie sukces.
      passed &&= summary.to_i.positive?
      puts "#{passed ? 'ok  ' : 'BŁĄD'} #{File.basename(path)} #{summary}"
      failed << [path, output] unless passed
    end
  end
end
workers.each(&:join)

puts "#{files.size - failed.size} z #{files.size} plików bez błędów"
failed_count = failed.size
until failed.empty?
  path, output = failed.pop
  # Raport awarii Ruby kończy się długą listą wczytanych plików, więc potrzebny jest też początek.
  lines = output.b.lines
  lines = lines.first(60) + ["...\n"] + lines.last(80) if lines.size > 140
  puts "\n===== #{File.basename(path)}", lines.join
end
exit failed_count.zero?
