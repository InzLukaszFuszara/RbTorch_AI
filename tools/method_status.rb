# frozen_string_literal: true

# Status of Ruby paths in a build: reads one path per line on stdin and prints `path<TAB>status`
# with the statuses of tools/removed_methods.rb (defined, inherited, missing). Used by
# `tools/libtorch_diff.py rebind` for the bindings of IDs whose signature changed in a LibTorch upgrade.
# Usage: ... | ruby -I<build>/lib -Ilib tools/method_status.rb > status.tsv
require 'rbtorch_ai'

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

$stdin.each_line(chomp: true).reject(&:empty?).uniq.each { |path| puts "#{path}\t#{status(path)}" }
