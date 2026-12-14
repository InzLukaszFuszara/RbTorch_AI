# frozen_string_literal: true

require 'minitest/autorun'
require 'open3'
require 'rbtorch_ai'

# Zmiany globalne nie mogą naruszyć stanu procesu wykonującego inne testy.
class C10ProcessTest < Minitest::Test
  def test_dispatcher_lifetime
    _, error, status = isolated(dispatcher_lifetime_code)
    assert status.success?, error
  end

  def test_hooks
    _, error, status = isolated(hooks_code)
    assert status.success?, error
  end

  def test_fatal_diagnostic
    _, error, status = isolated("C.log_message_fatal('isolated.rb', 19, 'fatal probe')")
    refute status.success?
    assert_includes error, 'fatal probe'
  end

  def test_unsigned_boundary
    high = 2**63
    scalar = RbTorchAI::Scalar.new(high)
    assert scalar.is_integral
    refute scalar.is_floating_point
    assert scalar.equal(high)
    refute scalar.equal(high - 1)
    assert_raises(RangeError) { RbTorchAI::Scalar.new(2**64) }
  end

  private

  def hooks_code
    <<~CODE
      C.set_stack_trace_fetcher('string')
      C.set_stack_trace_fetcher('lazy')
      C.set_storage_impl_create('privateuseone', 'standard')
      begin
        C.set_storage_impl_create('privateuseone', 'standard')
        exit 1
      rescue RuntimeError
        exit 0
      end
    CODE
  end

  def dispatcher_lifetime_code
    <<~CODE
      old = C::Dispatcher.singleton
      old.close
      begin
        old.get_all_op_names
        exit 1
      rescue IOError
        C::Dispatcher.singleton.find_schema_or_throw('aten::neg', '')
      end
    CODE
  end

  def isolated(code)
    load_path = $LOAD_PATH.join(File::PATH_SEPARATOR)
    options = Process.const_defined?(:RLIMIT_CORE) ? { rlimit_core: 0 } : {}
    Open3.capture3(RbConfig.ruby, '-I', load_path, '-rrbtorch_ai', '-e', "C = RbTorchAI::C10\n#{code}", **options)
  end
end
