# frozen_string_literal: true

require 'minitest/autorun'
require 'rbtorch_ai'

# Weryfikuje rejestrację, niezależnie od testów semantyki przeciążeń.
class RegistryMappingTest < Minitest::Test
  def test_registration
    names = %w[registry tuple].flat_map { |table| bindings(table) }
    names.uniq.each do |binding|
      path, separator, method = binding.partition(/[.#]/)
      owner = Object.const_get(path)
      methods = separator == '.' ? owner.singleton_methods(false) : owner.instance_methods(false)
      assert methods.include?(method.to_sym), binding
    end
  end

  private

  def bindings(table)
    path = File.expand_path("../audit/#{table}.tsv", __dir__)
    File.readlines(path, chomp: true, encoding: 'UTF-8').drop(1).map { |row| row.split("\t").last }
  end
end
