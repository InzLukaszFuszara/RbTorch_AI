# frozen_string_literal: true

require 'minitest/autorun'
require 'timeout'
require 'weakref'
require 'rbtorch_ai'

# Obliczenia bez blokady Ruby (GVL) od 2.13. Próg 0 zwalnia ją przy każdej operacji.
class GvlTest < Minitest::Test # rubocop:disable Metrics/ClassLength
  T = RbTorchAI

  def setup
    @threshold = T.gvl_threshold
    T.gvl_threshold = 0
  end

  def teardown = T.gvl_threshold = @threshold

  # Liczy kroki innego wątku w czasie bloku.
  def ticks
    count = 0
    stop = false
    thread = Thread.new { (count += 1) && sleep(0.001) until stop }
    sleep 0.01
    before = count
    yield
    count - before
  ensure
    stop = true
    thread.join
  end

  # Mnożenie macierzy, które trwa co najmniej ułamek sekundy.
  def long_operation
    x = T.ones([1500, 1500])
    -> { x.matmul(x) }
  end

  def test_threshold
    assert_equal 1 << 18, @threshold
    T.gvl_threshold = nil
    assert_nil T.gvl_threshold
    T.gvl_threshold = 100
    assert_equal 100, T.gvl_threshold
    assert_raises(ArgumentError, IndexError, RuntimeError) { T.gvl_threshold = -1 }
    assert_raises(TypeError) { T.gvl_threshold = 'x' }
    assert_equal 100, T.gvl_threshold
  end

  def test_other_threads_run_during_an_operation
    operation = long_operation
    T.gvl_threshold = @threshold
    assert_operator ticks(&operation), :>=, 3
  end

  def test_same_results_in_threads # rubocop:disable Metrics/AbcSize
    x = T.arange(10_000, dtype: :float32).reshape([100, 100])
    expected = x.matmul(x).add(1.0).sum.item
    results = Array.new(8) { Thread.new { Array.new(30) { x.matmul(x).add(1.0).sum.item }.uniq } }.flat_map(&:value)
    assert_equal [expected], results.uniq
  end

  def test_errors_from_operations
    error = assert_raises(RuntimeError) { T.ones([2, 3]).matmul(T.ones([2, 3])) }
    assert_match(/mat1 and mat2/, error.message)
    assert_raises(TypeError) { T.ones([2]).add('text') }
  end

  # Tryb gradientu należy do wątku i obejmuje operację bez GVL.
  def test_grad_mode_belongs_to_the_thread
    x = T.ones([4], requires_grad: true)
    T::NoGradGuard.new do
      refute_predicate x.mul(2), :requires_grad
      assert Thread.new { x.mul(2).requires_grad }.value
    end
    assert_predicate x.mul(2), :requires_grad
  end

  # Wątek zmienia i zwalnia obiekty Ruby, których pamięci używa trwająca operacja.
  def test_arguments_live_until_the_operation_ends # rubocop:disable Metrics/AbcSize, Metrics/MethodLength
    threads = Array.new(4) do |i|
      Thread.new do
        Array.new(50) do
          x = T.full([300, 300], i + 1.0)
          x = x.matmul(x)
          x.select(0, 0).select(0, 0).item
        end.uniq
      end
    end
    20.times { GC.start || sleep(0.001) }
    assert_equal(Array.new(4) { |i| [300.0 * ((i + 1)**2)] }, threads.map(&:value))
  end

  def test_layer_calls_ruby # rubocop:disable Metrics/AbcSize
    layer = T::Nn::FunctionalImpl.new { |x| x.mul(3) }
    assert_equal 6.0, layer.forward(T.ones([2])).sum.item
    failing = T::Nn::FunctionalImpl.new { |_| raise KeyError, 'forward' }
    assert_equal 'forward', assert_raises(KeyError) { failing.forward(T.ones([2])) }.message
    wrong = T::Nn::FunctionalImpl.new { |_| 'text' }
    assert_raises(TypeError) { wrong.forward(T.ones([2])) }
  end

  def test_sequential_with_ruby_module # rubocop:disable Metrics/AbcSize
    ruby = Class.new(T::Nn::Module) { def forward(input) = input.mul(input) }
    model = T::Nn::Sequential.new(T::Nn::LinearImpl.new(4, 4), ruby.new, T::Nn::ReLUImpl.new)
    input = T.ones([8, 4])
    results = Array.new(4) { Thread.new { Array.new(20) { model.forward(input).sum.item }.uniq } }.flat_map(&:value)
    assert_equal 1, results.uniq.size
  end

  def test_ruby_operator
    library = T::Library.new(:def, 'gvl_test')
    library.def('twice(Tensor x) -> Tensor') { |x| x.add(x) }
    library.def('broken(Tensor x) -> Tensor') { |_| raise KeyError, 'kernel' }
    assert_equal 4.0, invoke('twice').sum.item
    assert_equal 'kernel', assert_raises(KeyError) { invoke('broken') }.message
  ensure
    library&.close
  end

  def invoke(name) = T::Stable.call_dispatcher("gvl_test::#{name}", '', [T.ones([2])]).get

  def test_optimizer_closure
    weight = T.ones([3], requires_grad: true)
    optimizer = T::Optim::LBFGS.new([weight], lr: 0.1)
    loss = optimizer.step do
      optimizer.zero_grad
      weight.mul(weight).sum.tap(&:backward)
    end
    assert_equal 3.0, loss.item
    assert_raises(KeyError) { optimizer.step { raise KeyError, 'closure' } }
  end

  # Wyjątek z innego wątku kończy operację dopiero po niej, a wątek działa dalej.
  def test_interrupts
    operation = long_operation
    assert_raises(Timeout::Error) { Timeout.timeout(0.02) { 50.times { operation.call } } }
    thread = Thread.new { loop { operation.call } }
    sleep 0.05
    assert_same thread, thread.kill.join(20)
    assert_equal 2.0, T.ones([2]).sum.item
  end

  # GC w innym wątku chodzi po grafie, gdy operacje w miejscu zmieniają grad_fn.
  def test_gc_during_inplace_operations_with_hooks # rubocop:disable Metrics/AbcSize, Metrics/MethodLength
    stop = false
    collector = Thread.new { GC.start || sleep(0.001) until stop }
    calls = Array.new(3) do
      Thread.new do
        Array.new(30) do
          leaf = T.ones([64], requires_grad: true)
          count = 0
          y = leaf.mul(2)
          y.register_hook { |grad| (count += 1) && grad }
          5.times { y.add_(1.0).mul_(2.0) }
          y.sum.backward
          count
        end
      end
    end.flat_map(&:value)
    assert_equal [1], calls.uniq
  ensure
    stop = true
    collector.join
  end

  # Wpis haka zwolnionego przez poprzednie GC nie może być oznaczany w trakcie operacji.
  def test_gc_during_an_operation_after_hooks_were_collected # rubocop:disable Metrics/MethodLength
    operation = long_operation
    # Zmienne globalne GC oznacza przed rejestrem haków.
    $gvl_test_tensor = T.ones([1]) # rubocop:disable Style/GlobalVars
    5.times do
      200.times do
        x = T.ones([2], requires_grad: true)
        x.register_hook { |grad| x && grad }
      end
      GC.start
      thread = Thread.new(&operation)
      sleep 0.005
      GC.start
      assert_equal 1500.0, thread.value.select(0, 0).select(0, 0).item
    end
  end

  # Haki żyjące tylko w cyklu z tensorem zwalnia GC, gdy nie trwa żadna operacja.
  def test_hook_cycles_are_still_collected
    refs = Array.new(20) do
      x = T.ones([2], requires_grad: true)
      x.register_hook { |grad| x && grad }
      WeakRef.new(x)
    end
    T.ones([10]).add(1)
    3.times { GC.start }
    assert_operator refs.count(&:weakref_alive?), :<=, 5
  end
end
