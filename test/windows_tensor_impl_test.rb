# frozen_string_literal: true

require 'minitest/autorun'

# Weryfikacja uchwytu z libtorch_cpu.dll.
class WindowsTensorImplTest < Minitest::Test
  def test_msvc_reference
    skip 'Wymagany Windows x64 MSVC' unless RUBY_PLATFORM.include?('mswin')

    gem 'rbtorch_ai', '= 1.5.0'
    require 'rbtorch_ai'
    impl = RbTorchAI.zeros([3, 7]).get_intrusive_ptr
    GC.start
    assert_equal 21, impl.sym_numel.expect_int
    assert impl.key_set.has(:CPU)
    assert_equal :cpu, impl.storage.device_type
  end
end
