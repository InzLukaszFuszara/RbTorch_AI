# frozen_string_literal: true

require 'minitest/autorun'
require 'rbtorch_ai'

# Wzorzec generuje tools/registry_reference.cpp z tej samej wersji LibTorch.
class RegistryReferenceTest < Minitest::Test
  def test_native_schemas
    skip 'Wymagany wynik programu C++' unless ENV.key?('REGISTRY_REFERENCE')

    rows = ENV.fetch('REGISTRY_REFERENCE').lines(chomp: true)
    assert_equal 3, rows.size
    rows.each do |line|
      name, overload = line.split("\t", 3)
      handle = RbTorchAI::C10::Dispatcher.singleton.find_schema_or_throw(name, overload)
      assert_equal line, describe_schema(handle)
    end
  end

  private

  def flags(*values)
    values.map { |value| value ? 1 : 0 }.join
  end

  def describe_schema(handle)
    schema = handle.schema
    fields = [schema.name, schema.overload_name, schema_flags(schema, handle)]
    [schema.arguments, schema.returns].each do |args|
      fields << args.size
      args.each { |arg| fields << describe_argument(arg) }
    end
    fields.join("\t")
  end

  def schema_flags(schema, handle)
    flags(schema.is_vararg, schema.is_varret, schema.has_any_alias_info,
          handle.has_computed_kernel_for_dispatch_key(:CPU))
  end

  def describe_argument(arg)
    attributes = flags(arg.kwarg_only, arg.is_out, arg.is_inferred_type)
    [arg.name, arg.type.str, arg.real_type.str, attributes].join(':')
  end
end
