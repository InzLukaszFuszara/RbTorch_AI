# frozen_string_literal: true

# Prints, as JSON, the methods of every class and module reachable by constant path under
# RbTorchAI (aliases included); input of tools/ext_api.py. Run it once per build variant
# (CPU, --enable-cuda, --enable-python) and pass the files to tools/ext_api.py.
# Usage: ruby -I<build> -Ilib tools/ext_methods.rb > /tmp/ext-methods-cpu.json
require 'json'
require 'rbtorch_ai'

result = {}
module_name = Module.instance_method(:name)
walk = lambda do |mod, name|
  return if result.key?(name)

  result[name] = { 'module' => !mod.is_a?(Class), 'instance' => mod.instance_methods(true).map(&:to_s).sort,
                   'singleton' => mod.singleton_methods(true).map(&:to_s).sort }
  mod.constants.sort.each do |const|
    value = mod.const_get(const)
    next unless value.is_a?(Module) && module_name.bind_call(value)&.start_with?('RbTorchAI::')

    walk.call(value, "#{name}::#{const}")
  rescue NameError, LoadError
    next
  end
end
walk.call(RbTorchAI, 'RbTorchAI')
puts JSON.generate(result)
