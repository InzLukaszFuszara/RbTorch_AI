# frozen_string_literal: true

# Prints, as JSON, the methods of every class and module reachable by constant path under
# RbTorchAI::Jit and RbTorchAI::Serialize (aliases included); input of tools/jit_api.py.
# Usage: ruby -I<build> -Ilib tools/jit_methods.rb
require 'json'
require 'rbtorch_ai'

result = {}
walk = lambda do |mod, name|
  return if result.key?(name)

  result[name] = { 'module' => !mod.is_a?(Class), 'instance' => mod.instance_methods(true).map(&:to_s).sort,
                   'singleton' => mod.singleton_methods(true).map(&:to_s).sort }
  mod.constants.sort.each do |const|
    value = mod.const_get(const)
    walk.call(value, "#{name}::#{const}") if value.is_a?(Module) && value.name&.start_with?('RbTorchAI::')
  end
end
[RbTorchAI::Jit, RbTorchAI::Serialize].each { |mod| walk.call(mod, mod.name) }
result['RbTorchAI'] = { 'instance' => [], 'singleton' => RbTorchAI.singleton_methods.map(&:to_s).sort }
puts JSON.generate(result)
