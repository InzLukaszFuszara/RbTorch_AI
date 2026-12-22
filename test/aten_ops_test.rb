# frozen_string_literal: true

require 'minitest/autorun'
require 'rbtorch_ai'
require 'set'

# Manifest partii 1.4 i 2.4 z wywołaniami ATen przez dyspozytor.
class AtenOpsTest < Minitest::Test
  BATCHES = { 'aten-implemented' => 500, 'aten-implemented-2' => 500, 'aten-implemented-3' => 552,
              'aten-implemented-10' => 172 }.freeze

  def test_batches_are_disjoint
    ids = BATCHES.keys.flat_map { |name| rows(name).map(&:first) }
    assert_equal 1724, ids.size
    assert_equal ids.size, ids.uniq.size
    BATCHES.each { |name, count| assert_equal count, rows(name).size, name }
  end

  def test_manifest_matches_registry
    index = rows('aten-overloads').to_h { |row| [row.first, row] }
    BATCHES.each_key do |name|
      rows(name).each do |id, cpp, sig, ruby, binding|
        entry = index.fetch(id)
        assert_equal [cpp, sig, 'candidate'], entry.values_at(1, 2, 5), id
        assert_includes entry[4].split(' | '), ruby
        assert_equal 'native', binding
      end
    end
  end

  def test_methods_are_visible
    BATCHES.each_key do |name|
      rows(name).each { |_, _, _, ruby| assert visible?(ruby), ruby }
    end
  end

  def test_symint_templates_share_integer_arguments
    x = RbTorchAI.arange(6, dtype: :float64)
    assert_equal [2, 3], RbTorchAI::Symint.view(x, [2, 3]).sizes
    assert_equal [2, 3], RbTorchAI::Symint.view(x, [RbTorchAI::C10::SymInt.new(2), 3]).sizes
  end

  def test_out_order_and_identity
    x = RbTorchAI.arange(6, dtype: :float64).reshape([2, 3])
    out = RbTorchAI.empty([0], dtype: :float64)
    assert_same out, RbTorchAI._log_softmax_out(out, x, 1, false)
    assert_same out, RbTorchAI._log_softmax_outf(x, 1, false, out)
    assert RbTorchAI.allclose(RbTorchAI._log_softmax(x, 1, false), out)
  end

  def test_factory_accepts_options
    zero = RbTorchAI._efficientzerotensor([2, 3], dtype: :float32)
    assert_equal [[2, 3], :float32], [zero.sizes, zero.scalar_type]
    assert_in_delta 0.0, zero.sum.item
    grad = RbTorchAI._efficientzerotensor([1], dtype: :float64, requires_grad: true)
    assert grad.requires_grad
  end

  private

  def rows(name)
    file = File.expand_path("../audit/#{name}.tsv", __dir__)
    File.readlines(file, chomp: true, encoding: 'UTF-8').drop(1).map { |line| line.split("\t") }
  end

  def visible?(path)
    name, separator, method = path.partition(/[.#]/)
    owner = Object.const_get(name)
    separator == '.' ? owner.respond_to?(method) : owner.public_method_defined?(method)
  end
end
