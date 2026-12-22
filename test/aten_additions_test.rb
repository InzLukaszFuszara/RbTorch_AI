# frozen_string_literal: true

require 'minitest/autorun'
require 'rbtorch_ai'

# Deklaracje ATen dodane lub zmienione między LibTorch 2.8 i 2.15.
# rubocop:disable-next Metrics
class AtenAdditionsTest < Minitest::Test
  R = RbTorchAI
  I = R::Indexing

  def vector(*values)
    R.zeros([values.size]).tap { |tensor| values.each_with_index { |value, i| tensor.select(0, i).fill_(value) } }
  end

  def items(tensor)
    (0...tensor.sizes.fetch(0)).map { |i| tensor.select(0, i).item }
  end

  def generator
    R.make_generator(R::CPUGeneratorImpl, 7)
  end

  def test_context
    context = R::Context.new
    context.set_allow_fp16_reduction_cublas(false, false)
    assert_equal :disallow_reduced_precision_disallow_split_k, context.allow_fp16_reduction_cublas
    context.set_cudnn_depthwise_kernel(:native)
    assert_equal :native, context.cudnn_depthwise_kernel
    context.set_float32_precision(:mkldnn, :conv, :bf16)
    assert_equal :bf16, context.float32_precision(:mkldnn, :conv)
    assert_raises(RuntimeError) { context.set_float32_precision(:cuda, :conv, :bf16) }
    assert_raises(RuntimeError) { R::Context.get_level_zero }
    assert_raises(RuntimeError) { context.rocm_allow_group_gemm_ck }
  ensure
    context.set_cudnn_depthwise_kernel(:auto)
    context.set_float32_precision(:mkldnn, :conv, :none)
    context.set_allow_fp16_reduction_cublas(true, true)
  end

  # Ustawienia, które Context tylko przechowuje: getter zwraca zapisaną wartość.
  def test_context_flags
    context = R::Context.new
    { user_enabled_fa3_sdp: :set_sdp_use_fa3, user_enabled_fa4_sdp: :set_sdp_use_fa4,
      allow_native_aot: :set_allow_native_aot, mask_unconditional_native_aot: :set_mask_unconditional_native_aot,
      immediate_miopen: :set_immediate_miopen, prefer_cublaslt_grouped_gemm: :set_prefer_cublaslt_grouped_gemm,
      override_stale_capture_stream: :set_override_stale_capture_stream,
      warn_on_accumulate_grad_stream_mismatch: :set_warn_on_accumulate_grad_stream_mismatch }
      .each { |getter, setter| assert_stored(context, getter, setter) }
  end

  def assert_stored(context, getter, setter)
    before = context.public_send(getter)
    context.public_send(setter, !before)
    assert_equal !before, context.public_send(getter), getter
  ensure
    context.public_send(setter, before)
  end

  def test_iterator_and_formatting
    config = R::TensorIteratorConfig.new
    iterator = config.add_output(R.zeros([3])).add_input(R.ones([3])).build
    assert_equal :float32, iterator.maybe_common_dtype
    R.set_printoption_sci_mode(true)
    assert_match(/e\+07/, vector(0.5, 1.5e7).to_s)
    R.set_printoption_sci_mode(false)
    refute_match(/e\+07/, vector(0.5, 1.5e7).to_s)
    assert R.zeros([1]).is_uniquely_owned
  end

  def test_names
    assert_equal %i[cuda rnn tf32 native],
                 [R.str2backend('cuda'), R.str2op('rnn'), R.str2precision('tf32'), R.str2cudnn_depthwise('native')]
    assert_equal %w[bf16 auto], [R.precision2str(:bf16), R.cudnn_depthwise2str(:auto)]
    assert_raises(RuntimeError) { R.str2backend('zz') }
  end

  def test_tensor
    tensor = R.randn([3, 4])
    tensor.set_grad_dtype(:float64)
    assert_equal :float64, tensor.grad_dtype
    tensor.set_grad_dtype(nil)
    assert_nil tensor.grad_dtype
    assert tensor.is_contiguous_or_false(:contiguous)
    refute tensor.t.sym_is_contiguous(:contiguous).guard_bool('f', 1)
    assert_equal tensor.typed_data_ptr(:float32), tensor.typed_const_data_ptr(:float32)
    assert_raises(RuntimeError) { tensor.typed_const_data_ptr(:float64) }
  end

  def test_accelerator_without_device
    skip 'Wykryto akcelerator' if R.has_cuda || R.has_xpu
    accelerator = R::Accelerator
    %i[get_default_generator get_device_capability get_device_stats get_memory_info]
      .each { |name| assert_raises(RuntimeError, name) { accelerator.public_send(name, 0) } }
    assert_raises(RuntimeError) { accelerator::Graph.new(true) }
    refute R.has_graph_impl(:cuda)
    assert_nil R.create_graph_impl(:cpu, { keep_graph: true })
    assert_raises(RuntimeError) { generator.philox_state(3) }
  end

  def test_indexing
    index = vector(0, 2).to(:int64)
    target = R.zeros([3])
    assert_equal [1.0, 3.0], items(I.dispatch_index(vector(1, 2, 3), [index]))
    assert_equal [5.0, 0.0, 6.0], items(I.dispatch_index_put_(target, [index], vector(5, 6)))
    assert I.try_dispatch_index_fill_(target, [index], 9.0)
    assert I.try_dispatch_masked_fill_(target, [vector(1, 0, 0).to(:bool)], 7.0)
    assert_equal [7.0, 0.0, 9.0], items(target)
    I.set_item(target, [I::TensorIndex.new(1)], 4.0)
    assert_equal [7.0, 4.0, 9.0], items(target)
    I.set_item(target, [I::TensorIndex.new(I::Slice.new(0, 2, 1))], vector(1, 2), true)
    assert_equal [1.0, 2.0, 9.0], items(target)
  end

  def test_indexing_values
    target = R.zeros([2])
    I.copy_to(target, 3.0)
    assert_equal [3.0, 3.0], items(target)
    I.copy_to(target, vector(1, 2))
    assert_equal [1.0, 2.0], items(target)
    scalar = I.as_tensor(2.0, target)
    assert_equal [2.0, :float32], [scalar.item, scalar.scalar_type]
    assert_equal [1.0, 2.0], items(I.as_tensor(vector(1, 2), target))
  end

  def test_random_like_with_generator
    source = R.zeros([3, 4])
    high = vector(5).to(:int64).sum
    forms = [-> { R.rand_like(source, generator: generator) }, -> { R.randn_like(source, generator: generator) },
             -> { R.randint_like(source, 10, generator: generator) },
             -> { R.randint_like(source, 2, 10, generator: generator) },
             -> { R.randint_like(source, high, generator: generator) },
             -> { R.randint_like_symint(source, 1, 3, generator: generator) }]
    forms.each { |form| assert R.equal(form.call, form.call) }
  end

  def test_record_function_before
    record = R::RecordFunction.new(:function)
    record.before('a')
    assert_equal 'a', record.name
    [[:b, 3], ['c', [1]], ['c', [1], { x: 2 }], ['c', { x: 1 }, 4], ['c', [1], { x: 1 }, 5]]
      .each { |arguments| assert_nil record.before(*arguments) }
    assert_raises(TypeError) { record.before }
  end

  def test_structured_operators
    %i[StructuredUpsampleLanczos2dAa StructuredHashTensor StructuredLinalgPolar StructuredScaledAddmm]
      .each { |name| assert R::Meta.const_defined?(name), name }
  end
end
