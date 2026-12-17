# frozen_string_literal: true

# Ruby methods left without a binding after a LibTorch upgrade. Reads the rows `removed` of
# audit/removed-<VERSION>.tsv (tools/libtorch_diff.py removed) and checks every Ruby path in
# the build given by -I, first against native.so alone and then against the whole gem: a class
# reopened only by an RDoc file does not make its methods count. Prints a TSV with the status
#   defined   - the method is still bound (another ID or a new USR of the same C++ entity)
#   inherited - only Object, Kernel, Module or Class answers it (e.g. #!= from #==, .new)
#   missing   - no method or no class; tools/libtorch_diff.py prune deletes its RDoc and rows.
# Usage: ruby -I<build>/lib -Ilib tools/removed_methods.rb audit/removed-2.15.0.tsv > /tmp/methods.tsv
require 'rbtorch_ai/native'

BASE = [Object, Kernel, BasicObject, Module, Class, Comparable].freeze

def owner_of(name)
  Object.const_get(name)
rescue NameError
  nil
end

def status(path)
  match = path.match(/\A(.+?)([#.])([^#.]+)\z/)
  return Object.const_defined?(path) ? 'defined' : 'missing' unless match

  owner = owner_of(match[1]) or return 'missing'
  method = match[2] == '#' ? owner.instance_method(match[3]) : owner.method(match[3])
  BASE.include?(method.owner) ? 'inherited' : 'defined'
rescue NameError
  'missing'
end

rows = File.readlines(ARGV.fetch(0), chomp: true, encoding: 'UTF-8').drop(1).map { |line| line.split("\t") }
paths = Hash.new { |hash, key| hash[key] = [] }
rows.each do |row|
  id, change, ruby, binding = row.values_at(0, 1, 7, 8)
  next unless change == 'removed' && ruby && ruby != '-'

  ruby.split(' | ').each { |path| paths[[path, binding]] << id }
end
native = paths.keys.to_h { |key| [key[0], status(key[0])] }
require 'rbtorch_ai'
puts "ruby\tbinding\tstatus\tids"
paths.sort.each do |(path, binding), ids|
  found = native.fetch(path)
  found = status(path) unless found == 'defined'
  found = 'missing' if found == 'inherited' && native.fetch(path) == 'missing' && binding != 'adapter'
  puts [path, binding, found, ids.uniq.size].join("\t")
end
