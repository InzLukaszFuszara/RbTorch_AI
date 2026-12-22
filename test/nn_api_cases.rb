# frozen_string_literal: true

require 'tmpdir'

# Wyrażenia Ruby dla wierszy tools/nn_reference.cpp (etap 1.6, torch::nn). Plik generuje
# tools/nn_reference.py razem z programem C++. Błąd daje [:error, pierwsza linia komunikatu].
module NnApiCases
  T = RbTorchAI
  N = T::Nn
  F = N::Functional

  def self.norm(value)
    case value
    when T::Tensor then [value.sizes, value.detach.to(dtype: :float64).sum.item]
    when N::Module then value.name
    when N::OptionsFunction, Proc then :function
    when N::ASMoutput then [norm(value.output), value.loss]
    when Array then value.map { |item| norm(item) }
    else value
    end
  end

  def self.guarded
    yield
  rescue StandardError => e
    [:error, e.message.lines.first.chomp]
  end

  def self.bump(value)
    case value
    when true, false then !value
    when Integer then value + 1
    when Float then (value * 2) + 0.25
    else value
    end
  end

  def self.options(object)
    object.class.fields.map do |key|
      before = norm(object.to_h.fetch(key))
      copy = object.dup
      method = copy.class.method_defined?("#{key}_") ? "#{key}_" : key.to_s
      copy.public_send(method, bump(copy.to_h.fetch(key)))
      [key.to_s, before, norm(copy.to_h.fetch(key))]
    end
  end

  def self.tensors(value)
    case value
    when T::Tensor then [value]
    when N::ASMoutput then [value.output]
    when Array then value.flat_map { |item| tensors(item) }
    else []
    end
  end

  def self.backward(outputs)
    total = outputs.select { |t| t.respond_to?(:requires_grad) && t.requires_grad }.map(&:sum).reduce { |a, b| a.add(b) }
    total&.backward
  end

  def self.params(layer)
    layer.named_parameters.map { |key, value| [key, norm(value)] } +
      layer.named_buffers.map { |key, value| [key, norm(value)] }
  end

  def self.grads(inputs, layer)
    inputs.map { |x| x.requires_grad ? norm(x.grad) : nil } + layer.named_parameters.values.map { |p| norm(p.grad) }
  end

  def self.cloned(layer, copy)
    a = layer.parameters
    b = copy.parameters
    [b.map { |p| norm(p) }, b.each_index.any? { |i| a[i].is_same(b[i]) }, copy.is_training]
  end

  def self.layer_case(build, make, eval: false)
    guarded do
      T.manual_seed(0)
      layer = build.call
      xs = make.call
      items = [layer.pretty_print, params(layer)]
      out = layer.forward(*xs)
      items << norm(out)
      backward(tensors(out))
      items << grads(xs, layer)
      if eval
        layer.eval
        items << T::NoGradGuard.new { norm(layer.forward(*xs)) }
      end
      items << cloned(layer, layer.clone)
      layer.to(:float64)
      ys = xs.map { |x| x.is_floating_point ? x.detach.to(dtype: :float64) : x }
      items << no_grad { norm(layer.forward(*ys)) }
      items
    end
  end

  def self.no_grad(&)
    T::NoGradGuard.new(&)
  end

  def self.fcase(xs, out)
    outputs = tensors(out)
    shown = outputs.map { |t| norm(t) }
    backward(outputs)
    [shown, xs.map { |x| norm(x.grad) }]
  end

  def self.seeded
    T.manual_seed(0)
    yield
  end

  CASES = {

    'options_AdaptiveAvgPool1dOptions' => -> { options(N::AdaptiveAvgPool1dOptions.new(2)) },
    'options_AdaptiveAvgPool2dOptions' => -> { options(N::AdaptiveAvgPool2dOptions.new(2)) },
    'options_AdaptiveAvgPool3dOptions' => -> { options(N::AdaptiveAvgPool3dOptions.new(2)) },
    'options_AdaptiveLogSoftmaxWithLossOptions' => -> { options(N::AdaptiveLogSoftmaxWithLossOptions.new(2, 2, [2, 3])) },
    'options_AdaptiveMaxPool1dOptions' => -> { options(N::AdaptiveMaxPool1dOptions.new(2)) },
    'options_AdaptiveMaxPool2dOptions' => -> { options(N::AdaptiveMaxPool2dOptions.new(2)) },
    'options_AdaptiveMaxPool3dOptions' => -> { options(N::AdaptiveMaxPool3dOptions.new(2)) },
    'options_AvgPool1dOptions' => -> { options(N::AvgPool1dOptions.new(2)) },
    'options_AvgPool2dOptions' => -> { options(N::AvgPool2dOptions.new(2)) },
    'options_AvgPool3dOptions' => -> { options(N::AvgPool3dOptions.new(2)) },
    'options_BCELossOptions' => -> { options(N::BCELossOptions.new()) },
    'options_BCEWithLogitsLossOptions' => -> { options(N::BCEWithLogitsLossOptions.new()) },
    'options_BatchNormOptions' => -> { options(N::BatchNormOptions.new(2)) },
    'options_BilinearOptions' => -> { options(N::BilinearOptions.new(2, 2, 2)) },
    'options_CELUOptions' => -> { options(N::CELUOptions.new()) },
    'options_CTCLossOptions' => -> { options(N::CTCLossOptions.new()) },
    'options_ConstantPad1dOptions' => -> { options(N::ConstantPad1dOptions.new(2, 0.5)) },
    'options_ConstantPad2dOptions' => -> { options(N::ConstantPad2dOptions.new(2, 0.5)) },
    'options_ConstantPad3dOptions' => -> { options(N::ConstantPad3dOptions.new(2, 0.5)) },
    'options_Conv1dOptions' => -> { options(N::Conv1dOptions.new(2, 2, 2)) },
    'options_Conv2dOptions' => -> { options(N::Conv2dOptions.new(2, 2, 2)) },
    'options_Conv3dOptions' => -> { options(N::Conv3dOptions.new(2, 2, 2)) },
    'options_ConvTranspose1dOptions' => -> { options(N::ConvTranspose1dOptions.new(2, 2, 2)) },
    'options_ConvTranspose2dOptions' => -> { options(N::ConvTranspose2dOptions.new(2, 2, 2)) },
    'options_ConvTranspose3dOptions' => -> { options(N::ConvTranspose3dOptions.new(2, 2, 2)) },
    'options_CosineEmbeddingLossOptions' => -> { options(N::CosineEmbeddingLossOptions.new()) },
    'options_CosineSimilarityOptions' => -> { options(N::CosineSimilarityOptions.new()) },
    'options_CrossEntropyLossOptions' => -> { options(N::CrossEntropyLossOptions.new()) },
    'options_CrossMapLRN2dOptions' => -> { options(N::CrossMapLRN2dOptions.new(2)) },
    'options_DropoutOptions' => -> { options(N::DropoutOptions.new(0.5)) },
    'options_ELUOptions' => -> { options(N::ELUOptions.new()) },
    'options_EmbeddingBagFromPretrainedOptions' => -> { options(N::EmbeddingBagFromPretrainedOptions.new()) },
    'options_EmbeddingBagOptions' => -> { options(N::EmbeddingBagOptions.new(2, 2)) },
    'options_EmbeddingFromPretrainedOptions' => -> { options(N::EmbeddingFromPretrainedOptions.new()) },
    'options_EmbeddingOptions' => -> { options(N::EmbeddingOptions.new(2, 2)) },
    'options_FlattenOptions' => -> { options(N::FlattenOptions.new()) },
    'options_FoldOptions' => -> { options(N::FoldOptions.new(2, 2)) },
    'options_FractionalMaxPool2dOptions' => -> { options(N::FractionalMaxPool2dOptions.new(2)) },
    'options_FractionalMaxPool3dOptions' => -> { options(N::FractionalMaxPool3dOptions.new(2)) },
    'options_GELUOptions' => -> { options(N::GELUOptions.new()) },
    'options_GLUOptions' => -> { options(N::GLUOptions.new(2)) },
    'options_GRUCellOptions' => -> { options(N::GRUCellOptions.new(2, 2)) },
    'options_GRUOptions' => -> { options(N::GRUOptions.new(2, 2)) },
    'options_GroupNormOptions' => -> { options(N::GroupNormOptions.new(2, 2)) },
    'options_HardshrinkOptions' => -> { options(N::HardshrinkOptions.new(0.5)) },
    'options_HardtanhOptions' => -> { options(N::HardtanhOptions.new()) },
    'options_HingeEmbeddingLossOptions' => -> { options(N::HingeEmbeddingLossOptions.new()) },
    'options_HuberLossOptions' => -> { options(N::HuberLossOptions.new()) },
    'options_InstanceNormOptions' => -> { options(N::InstanceNormOptions.new(2)) },
    'options_KLDivLossOptions' => -> { options(N::KLDivLossOptions.new()) },
    'options_L1LossOptions' => -> { options(N::L1LossOptions.new()) },
    'options_LPPool1dOptions' => -> { options(N::LPPool1dOptions.new(0.5, 2)) },
    'options_LPPool2dOptions' => -> { options(N::LPPool2dOptions.new(0.5, 2)) },
    'options_LPPool3dOptions' => -> { options(N::LPPool3dOptions.new(0.5, 2)) },
    'options_LSTMCellOptions' => -> { options(N::LSTMCellOptions.new(2, 2)) },
    'options_LSTMOptions' => -> { options(N::LSTMOptions.new(2, 2)) },
    'options_LayerNormOptions' => -> { options(N::LayerNormOptions.new([2, 3])) },
    'options_LeakyReLUOptions' => -> { options(N::LeakyReLUOptions.new()) },
    'options_LinearOptions' => -> { options(N::LinearOptions.new(2, 2)) },
    'options_LocalResponseNormOptions' => -> { options(N::LocalResponseNormOptions.new(2)) },
    'options_LogSoftmaxOptions' => -> { options(N::LogSoftmaxOptions.new(2)) },
    'options_MSELossOptions' => -> { options(N::MSELossOptions.new()) },
    'options_MarginRankingLossOptions' => -> { options(N::MarginRankingLossOptions.new()) },
    'options_MaxPool1dOptions' => -> { options(N::MaxPool1dOptions.new(2)) },
    'options_MaxPool2dOptions' => -> { options(N::MaxPool2dOptions.new(2)) },
    'options_MaxPool3dOptions' => -> { options(N::MaxPool3dOptions.new(2)) },
    'options_MaxUnpool1dOptions' => -> { options(N::MaxUnpool1dOptions.new(2)) },
    'options_MaxUnpool2dOptions' => -> { options(N::MaxUnpool2dOptions.new(2)) },
    'options_MaxUnpool3dOptions' => -> { options(N::MaxUnpool3dOptions.new(2)) },
    'options_MultiLabelMarginLossOptions' => -> { options(N::MultiLabelMarginLossOptions.new()) },
    'options_MultiLabelSoftMarginLossOptions' => -> { options(N::MultiLabelSoftMarginLossOptions.new()) },
    'options_MultiMarginLossOptions' => -> { options(N::MultiMarginLossOptions.new()) },
    'options_MultiheadAttentionOptions' => -> { options(N::MultiheadAttentionOptions.new(2, 2)) },
    'options_NLLLossOptions' => -> { options(N::NLLLossOptions.new()) },
    'options_PReLUOptions' => -> { options(N::PReLUOptions.new()) },
    'options_PairwiseDistanceOptions' => -> { options(N::PairwiseDistanceOptions.new()) },
    'options_PixelShuffleOptions' => -> { options(N::PixelShuffleOptions.new(2)) },
    'options_PixelUnshuffleOptions' => -> { options(N::PixelUnshuffleOptions.new(2)) },
    'options_PoissonNLLLossOptions' => -> { options(N::PoissonNLLLossOptions.new()) },
    'options_RNNCellOptions' => -> { options(N::RNNCellOptions.new(2, 2)) },
    'options_RNNOptions' => -> { options(N::RNNOptions.new(2, 2)) },
    'options_RReLUOptions' => -> { options(N::RReLUOptions.new()) },
    'options_ReLU6Options' => -> { options(N::ReLU6Options.new(true)) },
    'options_ReLUOptions' => -> { options(N::ReLUOptions.new(true)) },
    'options_ReflectionPad1dOptions' => -> { options(N::ReflectionPad1dOptions.new(2)) },
    'options_ReflectionPad2dOptions' => -> { options(N::ReflectionPad2dOptions.new(2)) },
    'options_ReflectionPad3dOptions' => -> { options(N::ReflectionPad3dOptions.new(2)) },
    'options_ReplicationPad1dOptions' => -> { options(N::ReplicationPad1dOptions.new(2)) },
    'options_ReplicationPad2dOptions' => -> { options(N::ReplicationPad2dOptions.new(2)) },
    'options_ReplicationPad3dOptions' => -> { options(N::ReplicationPad3dOptions.new(2)) },
    'options_SELUOptions' => -> { options(N::SELUOptions.new(true)) },
    'options_SmoothL1LossOptions' => -> { options(N::SmoothL1LossOptions.new()) },
    'options_SoftMarginLossOptions' => -> { options(N::SoftMarginLossOptions.new()) },
    'options_SoftmaxOptions' => -> { options(N::SoftmaxOptions.new(2)) },
    'options_SoftminOptions' => -> { options(N::SoftminOptions.new(2)) },
    'options_SoftplusOptions' => -> { options(N::SoftplusOptions.new()) },
    'options_SoftshrinkOptions' => -> { options(N::SoftshrinkOptions.new(0.5)) },
    'options_ThresholdOptions' => -> { options(N::ThresholdOptions.new(0.5, 0.5)) },
    'options_TransformerDecoderLayerOptions' => -> { options(N::TransformerDecoderLayerOptions.new(2, 2)) },
    'options_TransformerDecoderOptions' => -> { options(N::TransformerDecoderOptions.new(N::TransformerDecoderLayerOptions.new(4, 2), 2)) },
    'options_TransformerEncoderLayerOptions' => -> { options(N::TransformerEncoderLayerOptions.new(2, 2)) },
    'options_TransformerEncoderOptions' => -> { options(N::TransformerEncoderOptions.new(N::TransformerEncoderLayerOptions.new(4, 2), 2)) },
    'options_TransformerOptions' => -> { options(N::TransformerOptions.new()) },
    'options_TripletMarginLossOptions' => -> { options(N::TripletMarginLossOptions.new()) },
    'options_TripletMarginWithDistanceLossOptions' => -> { options(N::TripletMarginWithDistanceLossOptions.new()) },
    'options_UnflattenOptions' => -> { options(N::UnflattenOptions.new(2, [2, 3])) },
    'options_UnfoldOptions' => -> { options(N::UnfoldOptions.new(2)) },
    'options_UpsampleOptions' => -> { options(N::UpsampleOptions.new()) },
    'options_ZeroPad1dOptions' => -> { options(N::ZeroPad1dOptions.new(2)) },
    'options_ZeroPad2dOptions' => -> { options(N::ZeroPad2dOptions.new(2)) },
    'options_ZeroPad3dOptions' => -> { options(N::ZeroPad3dOptions.new(2)) },
    'options_AlphaDropoutFuncOptions' => -> { options(F::AlphaDropoutFuncOptions.new()) },
    'options_BatchNormFuncOptions' => -> { options(F::BatchNormFuncOptions.new()) },
    'options_Conv1dFuncOptions' => -> { options(F::Conv1dFuncOptions.new()) },
    'options_Conv2dFuncOptions' => -> { options(F::Conv2dFuncOptions.new()) },
    'options_Conv3dFuncOptions' => -> { options(F::Conv3dFuncOptions.new()) },
    'options_ConvTranspose1dFuncOptions' => -> { options(F::ConvTranspose1dFuncOptions.new()) },
    'options_ConvTranspose2dFuncOptions' => -> { options(F::ConvTranspose2dFuncOptions.new()) },
    'options_ConvTranspose3dFuncOptions' => -> { options(F::ConvTranspose3dFuncOptions.new()) },
    'options_DropoutFuncOptions' => -> { options(F::DropoutFuncOptions.new()) },
    'options_EmbeddingBagFuncOptions' => -> { options(F::EmbeddingBagFuncOptions.new()) },
    'options_EmbeddingFuncOptions' => -> { options(F::EmbeddingFuncOptions.new()) },
    'options_FeatureAlphaDropoutFuncOptions' => -> { options(F::FeatureAlphaDropoutFuncOptions.new()) },
    'options_GridSampleFuncOptions' => -> { options(F::GridSampleFuncOptions.new()) },
    'options_GroupNormFuncOptions' => -> { options(F::GroupNormFuncOptions.new(2)) },
    'options_GumbelSoftmaxFuncOptions' => -> { options(F::GumbelSoftmaxFuncOptions.new()) },
    'options_InstanceNormFuncOptions' => -> { options(F::InstanceNormFuncOptions.new()) },
    'options_InterpolateFuncOptions' => -> { options(F::InterpolateFuncOptions.new()) },
    'options_LayerNormFuncOptions' => -> { options(F::LayerNormFuncOptions.new([2, 3])) },
    'options_LogSoftmaxFuncOptions' => -> { options(F::LogSoftmaxFuncOptions.new(2)) },
    'options_MaxUnpool1dFuncOptions' => -> { options(F::MaxUnpool1dFuncOptions.new(2)) },
    'options_MaxUnpool2dFuncOptions' => -> { options(F::MaxUnpool2dFuncOptions.new(2)) },
    'options_MaxUnpool3dFuncOptions' => -> { options(F::MaxUnpool3dFuncOptions.new(2)) },
    'options_MultiheadAttentionForwardFuncOptions' => -> { options(F::MultiheadAttentionForwardFuncOptions.new(2, 2, T.ones([2]), T.ones([2]), T.ones([2]), T.ones([2]), true, 0.5, T.ones([2]), T.ones([2]))) },
    'options_NormalizeFuncOptions' => -> { options(F::NormalizeFuncOptions.new()) },
    'options_PadFuncOptions' => -> { options(F::PadFuncOptions.new([2, 3])) },
    'options_RReLUFuncOptions' => -> { options(F::RReLUFuncOptions.new()) },
    'options_SoftmaxFuncOptions' => -> { options(F::SoftmaxFuncOptions.new(2)) },
    'options_SoftminFuncOptions' => -> { options(F::SoftminFuncOptions.new(2)) },
    'module_celu' => -> { layer_case(-> { N::CELUImpl.new(N::CELUOptions.new().alpha(0.5)) }, -> { [T.randn([2, 5]).requires_grad_] }, eval: false) },
    'module_elu' => -> { layer_case(-> { N::ELUImpl.new(N::ELUOptions.new().alpha(0.7)) }, -> { [T.randn([2, 5]).requires_grad_] }, eval: false) },
    'module_gelu' => -> { layer_case(-> { N::GELUImpl.new(N::GELUOptions.new().approximate("tanh")) }, -> { [T.randn([2, 5]).requires_grad_] }, eval: false) },
    'module_glu' => -> { layer_case(-> { N::GLUImpl.new(N::GLUOptions.new(-1)) }, -> { [T.randn([2, 6]).requires_grad_] }, eval: false) },
    'module_hardshrink' => -> { layer_case(-> { N::HardshrinkImpl.new(N::HardshrinkOptions.new(0.3)) }, -> { [T.randn([2, 5]).requires_grad_] }, eval: false) },
    'module_hardtanh' => -> { layer_case(-> { N::HardtanhImpl.new(N::HardtanhOptions.new().min_val(-0.5).max_val(0.5)) }, -> { [T.randn([2, 5]).requires_grad_] }, eval: false) },
    'module_leaky_relu' => -> { layer_case(-> { N::LeakyReLUImpl.new(N::LeakyReLUOptions.new().negative_slope(0.2)) }, -> { [T.randn([2, 5]).requires_grad_] }, eval: false) },
    'module_log_sigmoid' => -> { layer_case(-> { N::LogSigmoidImpl.new }, -> { [T.randn([2, 5]).requires_grad_] }, eval: false) },
    'module_log_softmax' => -> { layer_case(-> { N::LogSoftmaxImpl.new(N::LogSoftmaxOptions.new(1)) }, -> { [T.randn([2, 5]).requires_grad_] }, eval: false) },
    'module_mish' => -> { layer_case(-> { N::MishImpl.new }, -> { [T.randn([2, 5]).requires_grad_] }, eval: false) },
    'module_prelu' => -> { layer_case(-> { N::PReLUImpl.new(N::PReLUOptions.new().num_parameters(5).init(0.1)) }, -> { [T.randn([2, 5]).requires_grad_] }, eval: false) },
    'module_relu' => -> { layer_case(-> { N::ReLUImpl.new(N::ReLUOptions.new(false)) }, -> { [T.randn([2, 5]).requires_grad_] }, eval: false) },
    'module_relu6' => -> { layer_case(-> { N::ReLU6Impl.new(N::ReLU6Options.new()) }, -> { [T.randn([2, 5]).requires_grad_] }, eval: false) },
    'module_rrelu' => -> { layer_case(-> { N::RReLUImpl.new(N::RReLUOptions.new().lower(0.1).upper(0.3)) }, -> { [T.randn([2, 5]).requires_grad_] }, eval: true) },
    'module_selu' => -> { layer_case(-> { N::SELUImpl.new(N::SELUOptions.new()) }, -> { [T.randn([2, 5]).requires_grad_] }, eval: false) },
    'module_silu' => -> { layer_case(-> { N::SiLUImpl.new }, -> { [T.randn([2, 5]).requires_grad_] }, eval: false) },
    'module_sigmoid' => -> { layer_case(-> { N::SigmoidImpl.new }, -> { [T.randn([2, 5]).requires_grad_] }, eval: false) },
    'module_softmax' => -> { layer_case(-> { N::SoftmaxImpl.new(N::SoftmaxOptions.new(1)) }, -> { [T.randn([2, 5]).requires_grad_] }, eval: false) },
    'module_softmax2d' => -> { layer_case(-> { N::Softmax2dImpl.new }, -> { [T.randn([1, 2, 3, 3]).requires_grad_] }, eval: false) },
    'module_softmin' => -> { layer_case(-> { N::SoftminImpl.new(N::SoftminOptions.new(0)) }, -> { [T.randn([2, 5]).requires_grad_] }, eval: false) },
    'module_softplus' => -> { layer_case(-> { N::SoftplusImpl.new(N::SoftplusOptions.new().beta(2.0).threshold(1.0)) }, -> { [T.randn([2, 5]).requires_grad_] }, eval: false) },
    'module_softshrink' => -> { layer_case(-> { N::SoftshrinkImpl.new(N::SoftshrinkOptions.new(0.3)) }, -> { [T.randn([2, 5]).requires_grad_] }, eval: false) },
    'module_softsign' => -> { layer_case(-> { N::SoftsignImpl.new }, -> { [T.randn([2, 5]).requires_grad_] }, eval: false) },
    'module_tanh' => -> { layer_case(-> { N::TanhImpl.new }, -> { [T.randn([2, 5]).requires_grad_] }, eval: false) },
    'module_tanhshrink' => -> { layer_case(-> { N::TanhshrinkImpl.new }, -> { [T.randn([2, 5]).requires_grad_] }, eval: false) },
    'module_threshold' => -> { layer_case(-> { N::ThresholdImpl.new(N::ThresholdOptions.new(0.1, 20.0)) }, -> { [T.randn([2, 5]).requires_grad_] }, eval: false) },
    'module_identity' => -> { layer_case(-> { N::IdentityImpl.new }, -> { [T.randn([2, 5]).requires_grad_] }, eval: false) },
    'module_linear' => -> { layer_case(-> { N::LinearImpl.new(N::LinearOptions.new(3, 4)) }, -> { [T.randn([2, 3]).requires_grad_] }, eval: false) },
    'module_linear_no_bias' => -> { layer_case(-> { N::LinearImpl.new(N::LinearOptions.new(3, 2).bias(false)) }, -> { [T.randn([2, 3]).requires_grad_] }, eval: false) },
    'module_bilinear' => -> { layer_case(-> { N::BilinearImpl.new(N::BilinearOptions.new(3, 2, 4)) }, -> { [T.randn([2, 3]).requires_grad_, T.randn([2, 2]).requires_grad_] }, eval: false) },
    'module_flatten' => -> { layer_case(-> { N::FlattenImpl.new(N::FlattenOptions.new().start_dim(0)) }, -> { [T.randn([2, 3, 4]).requires_grad_] }, eval: false) },
    'module_unflatten' => -> { layer_case(-> { N::UnflattenImpl.new(N::UnflattenOptions.new(1, [2, 3])) }, -> { [T.randn([2, 6]).requires_grad_] }, eval: false) },
    'module_conv1d' => -> { layer_case(-> { N::Conv1dImpl.new(N::Conv1dOptions.new(2, 3, 3).stride(2).padding([1])) }, -> { [T.randn([1, 2, 7]).requires_grad_] }, eval: false) },
    'module_conv2d' => -> { layer_case(-> { N::Conv2dImpl.new(N::Conv2dOptions.new(2, 3, [3, 3]).padding([1, 1]).padding_mode(:circular).dilation([1, 1])) }, -> { [T.randn([1, 2, 5, 5]).requires_grad_] }, eval: false) },
    'module_conv2d_same' => -> { layer_case(-> { N::Conv2dImpl.new(N::Conv2dOptions.new(2, 2, 3).padding(:same).bias(false).groups(2)) }, -> { [T.randn([1, 2, 4, 4]).requires_grad_] }, eval: false) },
    'module_conv3d' => -> { layer_case(-> { N::Conv3dImpl.new(N::Conv3dOptions.new(1, 2, 2)) }, -> { [T.randn([1, 1, 3, 3, 3]).requires_grad_] }, eval: false) },
    'module_conv_transpose1d' => -> { layer_case(-> { N::ConvTranspose1dImpl.new(N::ConvTranspose1dOptions.new(2, 3, 3).stride(2).output_padding(1)) }, -> { [T.randn([1, 2, 4]).requires_grad_] }, eval: false) },
    'module_conv_transpose2d' => -> { layer_case(-> { N::ConvTranspose2dImpl.new(N::ConvTranspose2dOptions.new(2, 1, 2).dilation(2)) }, -> { [T.randn([1, 2, 3, 3]).requires_grad_] }, eval: false) },
    'module_conv_transpose3d' => -> { layer_case(-> { N::ConvTranspose3dImpl.new(N::ConvTranspose3dOptions.new(1, 1, 2)) }, -> { [T.randn([1, 1, 2, 2, 2]).requires_grad_] }, eval: false) },
    'module_avg_pool1d' => -> { layer_case(-> { N::AvgPool1dImpl.new(N::AvgPool1dOptions.new(2).stride(1)) }, -> { [T.randn([1, 2, 6]).requires_grad_] }, eval: false) },
    'module_avg_pool2d' => -> { layer_case(-> { N::AvgPool2dImpl.new(N::AvgPool2dOptions.new(3).padding(1).count_include_pad(false).ceil_mode(true)) }, -> { [T.randn([1, 1, 5, 5]).requires_grad_] }, eval: false) },
    'module_avg_pool3d' => -> { layer_case(-> { N::AvgPool3dImpl.new(N::AvgPool3dOptions.new(2).divisor_override(3)) }, -> { [T.randn([1, 1, 4, 4, 4]).requires_grad_] }, eval: false) },
    'module_max_pool1d' => -> { layer_case(-> { N::MaxPool1dImpl.new(N::MaxPool1dOptions.new(2)) }, -> { [T.randn([1, 2, 6]).requires_grad_] }, eval: false) },
    'module_max_pool2d' => -> { layer_case(-> { N::MaxPool2dImpl.new(N::MaxPool2dOptions.new(2).dilation(2).padding(1)) }, -> { [T.randn([1, 1, 6, 6]).requires_grad_] }, eval: false) },
    'module_max_pool3d' => -> { layer_case(-> { N::MaxPool3dImpl.new(N::MaxPool3dOptions.new(2)) }, -> { [T.randn([1, 1, 4, 4, 4]).requires_grad_] }, eval: false) },
    'module_adaptive_avg_pool1d' => -> { layer_case(-> { N::AdaptiveAvgPool1dImpl.new(N::AdaptiveAvgPool1dOptions.new(3)) }, -> { [T.randn([1, 2, 7]).requires_grad_] }, eval: false) },
    'module_adaptive_avg_pool2d' => -> { layer_case(-> { N::AdaptiveAvgPool2dImpl.new(N::AdaptiveAvgPool2dOptions.new([2, 3])) }, -> { [T.randn([1, 2, 5, 7]).requires_grad_] }, eval: false) },
    'module_adaptive_avg_pool3d' => -> { layer_case(-> { N::AdaptiveAvgPool3dImpl.new(N::AdaptiveAvgPool3dOptions.new(2)) }, -> { [T.randn([1, 1, 3, 4, 5]).requires_grad_] }, eval: false) },
    'module_adaptive_max_pool1d' => -> { layer_case(-> { N::AdaptiveMaxPool1dImpl.new(N::AdaptiveMaxPool1dOptions.new(3)) }, -> { [T.randn([1, 2, 7]).requires_grad_] }, eval: false) },
    'module_adaptive_max_pool2d' => -> { layer_case(-> { N::AdaptiveMaxPool2dImpl.new(N::AdaptiveMaxPool2dOptions.new([2, 2])) }, -> { [T.randn([1, 2, 5, 7]).requires_grad_] }, eval: false) },
    'module_adaptive_max_pool3d' => -> { layer_case(-> { N::AdaptiveMaxPool3dImpl.new(N::AdaptiveMaxPool3dOptions.new(2)) }, -> { [T.randn([1, 1, 3, 4, 5]).requires_grad_] }, eval: false) },
    'module_lp_pool1d' => -> { layer_case(-> { N::LPPool1dImpl.new(N::LPPool1dOptions.new(2.0, 2)) }, -> { [T.rand([1, 2, 6]).mul(0.8).add(0.1).detach.requires_grad_] }, eval: false) },
    'module_lp_pool2d' => -> { layer_case(-> { N::LPPool2dImpl.new(N::LPPool2dOptions.new(1.5, 2).stride(1)) }, -> { [T.rand([1, 1, 4, 4]).mul(0.8).add(0.1).detach.requires_grad_] }, eval: false) },
    'module_lp_pool3d' => -> { layer_case(-> { N::LPPool3dImpl.new(N::LPPool3dOptions.new(2.0, 2)) }, -> { [T.rand([1, 1, 4, 4, 4]).mul(0.8).add(0.1).detach.requires_grad_] }, eval: false) },
    'module_fractional_max_pool2d' => -> { layer_case(-> { N::FractionalMaxPool2dImpl.new(N::FractionalMaxPool2dOptions.new(2).output_size(2)) }, -> { [T.randn([1, 1, 5, 5]).requires_grad_] }, eval: false) },
    'module_fractional_max_pool3d' => -> { layer_case(-> { N::FractionalMaxPool3dImpl.new(N::FractionalMaxPool3dOptions.new(2).output_ratio(0.5)) }, -> { [T.randn([1, 1, 5, 5, 5]).requires_grad_] }, eval: false) },
    'module_max_unpool1d' => -> { layer_case(-> { N::MaxUnpool1dImpl.new(N::MaxUnpool1dOptions.new(2)) }, -> { [T.tensor([[[5.0, 6.0]]], dtype: :float32), T.tensor([[[1, 2]]], dtype: :int64)] }, eval: false) },
    'module_max_unpool2d' => -> { layer_case(-> { N::MaxUnpool2dImpl.new(N::MaxUnpool2dOptions.new(2)) }, -> { [T.tensor([[[[1.0, 2.0], [3.0, 4.0]]]], dtype: :float32), T.tensor([[[[0, 3], [8, 15]]]], dtype: :int64)] }, eval: false) },
    'module_max_unpool3d' => -> { layer_case(-> { N::MaxUnpool3dImpl.new(N::MaxUnpool3dOptions.new(2).stride(2)) }, -> { [T.tensor([[[[[7.0]]]]], dtype: :float32), T.tensor([[[[[5]]]]], dtype: :int64)] }, eval: false) },
    'module_constant_pad1d' => -> { layer_case(-> { N::ConstantPad1dImpl.new(N::ConstantPad1dOptions.new([1, 2], 0.5)) }, -> { [T.randn([1, 2, 3]).requires_grad_] }, eval: false) },
    'module_constant_pad2d' => -> { layer_case(-> { N::ConstantPad2dImpl.new(N::ConstantPad2dOptions.new([1, 1, 2, 0], 1.0)) }, -> { [T.randn([1, 2, 3]).requires_grad_] }, eval: false) },
    'module_constant_pad3d' => -> { layer_case(-> { N::ConstantPad3dImpl.new(N::ConstantPad3dOptions.new(1, -1.0)) }, -> { [T.randn([1, 1, 2, 2, 2]).requires_grad_] }, eval: false) },
    'module_reflection_pad1d' => -> { layer_case(-> { N::ReflectionPad1dImpl.new(N::ReflectionPad1dOptions.new([2, 1])) }, -> { [T.randn([1, 2, 4]).requires_grad_] }, eval: false) },
    'module_reflection_pad2d' => -> { layer_case(-> { N::ReflectionPad2dImpl.new(N::ReflectionPad2dOptions.new(1)) }, -> { [T.randn([1, 1, 3, 3]).requires_grad_] }, eval: false) },
    'module_reflection_pad3d' => -> { layer_case(-> { N::ReflectionPad3dImpl.new(N::ReflectionPad3dOptions.new(1)) }, -> { [T.randn([1, 1, 2, 3, 3]).requires_grad_] }, eval: false) },
    'module_replication_pad1d' => -> { layer_case(-> { N::ReplicationPad1dImpl.new(N::ReplicationPad1dOptions.new([0, 2])) }, -> { [T.randn([1, 2, 3]).requires_grad_] }, eval: false) },
    'module_replication_pad2d' => -> { layer_case(-> { N::ReplicationPad2dImpl.new(N::ReplicationPad2dOptions.new([1, 0, 2, 1])) }, -> { [T.randn([1, 1, 3, 3]).requires_grad_] }, eval: false) },
    'module_replication_pad3d' => -> { layer_case(-> { N::ReplicationPad3dImpl.new(N::ReplicationPad3dOptions.new(1)) }, -> { [T.randn([1, 1, 2, 2, 2]).requires_grad_] }, eval: false) },
    'module_zero_pad1d' => -> { layer_case(-> { N::ZeroPad1dImpl.new(N::ZeroPad1dOptions.new([1, 3])) }, -> { [T.randn([1, 2, 3]).requires_grad_] }, eval: false) },
    'module_zero_pad2d' => -> { layer_case(-> { N::ZeroPad2dImpl.new(N::ZeroPad2dOptions.new([1, 1, 0, 2])) }, -> { [T.randn([1, 1, 3, 3]).requires_grad_] }, eval: false) },
    'module_zero_pad3d' => -> { layer_case(-> { N::ZeroPad3dImpl.new(N::ZeroPad3dOptions.new(1)) }, -> { [T.randn([1, 1, 2, 2, 2]).requires_grad_] }, eval: false) },
    'module_batch_norm1d' => -> { layer_case(-> { N::BatchNorm1dImpl.new(N::BatchNorm1dOptions.new(3).momentum(0.3)) }, -> { [T.randn([4, 3]).requires_grad_] }, eval: true) },
    'module_batch_norm2d' => -> { layer_case(-> { N::BatchNorm2dImpl.new(N::BatchNorm2dOptions.new(2).affine(false)) }, -> { [T.randn([2, 2, 3, 3]).requires_grad_] }, eval: true) },
    'module_batch_norm3d' => -> { layer_case(-> { N::BatchNorm3dImpl.new(N::BatchNorm3dOptions.new(2).eps(0.001)) }, -> { [T.randn([2, 2, 2, 2, 2]).requires_grad_] }, eval: true) },
    'module_instance_norm1d' => -> { layer_case(-> { N::InstanceNorm1dImpl.new(N::InstanceNorm1dOptions.new(3).affine(true)) }, -> { [T.randn([2, 3, 4]).requires_grad_] }, eval: true) },
    'module_instance_norm2d' => -> { layer_case(-> { N::InstanceNorm2dImpl.new(N::InstanceNorm2dOptions.new(2).track_running_stats(true)) }, -> { [T.randn([2, 2, 3, 3]).requires_grad_] }, eval: true) },
    'module_instance_norm3d' => -> { layer_case(-> { N::InstanceNorm3dImpl.new(N::InstanceNorm3dOptions.new(2)) }, -> { [T.randn([1, 2, 2, 2, 2]).requires_grad_] }, eval: false) },
    'module_layer_norm' => -> { layer_case(-> { N::LayerNormImpl.new(N::LayerNormOptions.new([4]).eps(0.001)) }, -> { [T.randn([2, 4]).requires_grad_] }, eval: false) },
    'module_group_norm' => -> { layer_case(-> { N::GroupNormImpl.new(N::GroupNormOptions.new(2, 4)) }, -> { [T.randn([2, 4, 3]).requires_grad_] }, eval: false) },
    'module_local_response_norm' => -> { layer_case(-> { N::LocalResponseNormImpl.new(N::LocalResponseNormOptions.new(2).alpha(0.01)) }, -> { [T.randn([1, 4, 3]).requires_grad_] }, eval: false) },
    'module_cross_map_lrn2d' => -> { layer_case(-> { N::CrossMapLRN2dImpl.new(N::CrossMapLRN2dOptions.new(3)) }, -> { [T.randn([1, 3, 2, 2]).requires_grad_] }, eval: false) },
    'module_dropout' => -> { layer_case(-> { N::DropoutImpl.new(N::DropoutOptions.new(0.5)) }, -> { [T.randn([4, 5]).requires_grad_] }, eval: true) },
    'module_dropout2d' => -> { layer_case(-> { N::Dropout2dImpl.new(N::Dropout2dOptions.new(0.5)) }, -> { [T.randn([2, 3, 2, 2]).requires_grad_] }, eval: true) },
    'module_dropout3d' => -> { layer_case(-> { N::Dropout3dImpl.new(N::Dropout3dOptions.new(0.3)) }, -> { [T.randn([2, 3, 2, 2, 2]).requires_grad_] }, eval: true) },
    'module_alpha_dropout' => -> { layer_case(-> { N::AlphaDropoutImpl.new(N::AlphaDropoutOptions.new(0.5)) }, -> { [T.randn([4, 5]).requires_grad_] }, eval: true) },
    'module_feature_alpha_dropout' => -> { layer_case(-> { N::FeatureAlphaDropoutImpl.new(N::FeatureAlphaDropoutOptions.new(0.5)) }, -> { [T.randn([2, 3, 4]).requires_grad_] }, eval: true) },
    'module_cosine_similarity' => -> { layer_case(-> { N::CosineSimilarityImpl.new(N::CosineSimilarityOptions.new().dim(0)) }, -> { [T.randn([3, 4]).requires_grad_, T.randn([3, 4]).requires_grad_] }, eval: false) },
    'module_pairwise_distance' => -> { layer_case(-> { N::PairwiseDistanceImpl.new(N::PairwiseDistanceOptions.new().p(1.0).keepdim(true)) }, -> { [T.randn([3, 4]).requires_grad_, T.randn([3, 4]).requires_grad_] }, eval: false) },
    'module_embedding' => -> { layer_case(-> { N::EmbeddingImpl.new(N::EmbeddingOptions.new(10, 3).padding_idx(0)) }, -> { [T.tensor([[0, 2], [4, 9]], dtype: :int64)] }, eval: false) },
    'module_embedding_max_norm' => -> { layer_case(-> { N::EmbeddingImpl.new(N::EmbeddingOptions.new(10, 3).max_norm(0.5)) }, -> { [T.tensor([1, 2, 4], dtype: :int64)] }, eval: false) },
    'module_embedding_bag' => -> { layer_case(-> { N::EmbeddingBagImpl.new(N::EmbeddingBagOptions.new(10, 3).mode(:max)) }, -> { [T.tensor([[1, 2, 4], [4, 3, 2]], dtype: :int64)] }, eval: false) },
    'module_embedding_bag_offsets' => -> { layer_case(-> { N::EmbeddingBagImpl.new(N::EmbeddingBagOptions.new(10, 3).include_last_offset(true)) }, -> { [T.tensor([1, 2, 4, 5, 4, 3], dtype: :int64), T.tensor([0, 3, 6], dtype: :int64)] }, eval: false) },
    'module_fold' => -> { layer_case(-> { N::FoldImpl.new(N::FoldOptions.new([4, 4], [2, 2])) }, -> { [T.randn([1, 4, 9]).requires_grad_] }, eval: false) },
    'module_unfold' => -> { layer_case(-> { N::UnfoldImpl.new(N::UnfoldOptions.new([2, 2]).stride(2)) }, -> { [T.randn([1, 1, 4, 4]).requires_grad_] }, eval: false) },
    'module_pixel_shuffle' => -> { layer_case(-> { N::PixelShuffleImpl.new(N::PixelShuffleOptions.new(2)) }, -> { [T.randn([1, 4, 2, 2]).requires_grad_] }, eval: false) },
    'module_pixel_unshuffle' => -> { layer_case(-> { N::PixelUnshuffleImpl.new(N::PixelUnshuffleOptions.new(2)) }, -> { [T.randn([1, 1, 4, 4]).requires_grad_] }, eval: false) },
    'module_upsample' => -> { layer_case(-> { N::UpsampleImpl.new(N::UpsampleOptions.new().scale_factor([2.0, 2.0]).mode(:bilinear).align_corners(true)) }, -> { [T.randn([1, 1, 2, 3]).requires_grad_] }, eval: false) },
    'module_upsample_size' => -> { layer_case(-> { N::UpsampleImpl.new(N::UpsampleOptions.new().size([5]).mode(:linear)) }, -> { [T.randn([1, 1, 3]).requires_grad_] }, eval: false) },
    'module_l1_loss' => -> { layer_case(-> { N::L1LossImpl.new(N::L1LossOptions.new().reduction(:sum)) }, -> { [T.randn([3, 4]).requires_grad_, T.randn([3, 4]).requires_grad_] }, eval: false) },
    'module_mse_loss' => -> { layer_case(-> { N::MSELossImpl.new(N::MSELossOptions.new(:none)) }, -> { [T.randn([3, 4]).requires_grad_, T.randn([3, 4]).requires_grad_] }, eval: false) },
    'module_smooth_l1_loss' => -> { layer_case(-> { N::SmoothL1LossImpl.new(N::SmoothL1LossOptions.new().beta(0.5)) }, -> { [T.randn([3, 4]).requires_grad_, T.randn([3, 4]).requires_grad_] }, eval: false) },
    'module_huber_loss' => -> { layer_case(-> { N::HuberLossImpl.new(N::HuberLossOptions.new().delta(0.5)) }, -> { [T.randn([3, 4]).requires_grad_, T.randn([3, 4]).requires_grad_] }, eval: false) },
    'module_bce_loss' => -> { layer_case(-> { N::BCELossImpl.new(N::BCELossOptions.new()) }, -> { [T.rand([3, 4]).mul(0.8).add(0.1).detach.requires_grad_, T.rand([3, 4]).mul(0.8).add(0.1).detach.requires_grad_] }, eval: false) },
    'module_bce_with_logits_loss' => -> { layer_case(-> { N::BCEWithLogitsLossImpl.new(N::BCEWithLogitsLossOptions.new().pos_weight(T.full([4], 2.0))) }, -> { [T.randn([3, 4]).requires_grad_, T.rand([3, 4]).mul(0.8).add(0.1).detach.requires_grad_] }, eval: false) },
    'module_kl_div_loss' => -> { layer_case(-> { N::KLDivLossImpl.new(N::KLDivLossOptions.new(:batchmean).log_target(true)) }, -> { [T.randn([3, 4]).requires_grad_, T.randn([3, 4]).requires_grad_] }, eval: false) },
    'module_cross_entropy_loss' => -> { layer_case(-> { N::CrossEntropyLossImpl.new(N::CrossEntropyLossOptions.new().label_smoothing(0.1)) }, -> { [T.randn([3, 4]).requires_grad_, T.tensor([1, 0, 3], dtype: :int64)] }, eval: false) },
    'module_nll_loss' => -> { layer_case(-> { N::NLLLossImpl.new(N::NLLLossOptions.new().ignore_index(1)) }, -> { [T.randn([3, 4]).requires_grad_, T.tensor([1, 0, 3], dtype: :int64)] }, eval: false) },
    'module_cosine_embedding_loss' => -> { layer_case(-> { N::CosineEmbeddingLossImpl.new(N::CosineEmbeddingLossOptions.new().margin(0.2)) }, -> { [T.randn([3, 4]).requires_grad_, T.randn([3, 4]).requires_grad_, T.tensor([1.0, -1.0, 1.0], dtype: :float32)] }, eval: false) },
    'module_hinge_embedding_loss' => -> { layer_case(-> { N::HingeEmbeddingLossImpl.new(N::HingeEmbeddingLossOptions.new().margin(0.5)) }, -> { [T.randn([3]).requires_grad_, T.tensor([1.0, -1.0, 1.0], dtype: :float32)] }, eval: false) },
    'module_margin_ranking_loss' => -> { layer_case(-> { N::MarginRankingLossImpl.new(N::MarginRankingLossOptions.new().margin(0.1)) }, -> { [T.randn([3]).requires_grad_, T.randn([3]).requires_grad_, T.tensor([1.0, -1.0, 1.0], dtype: :float32)] }, eval: false) },
    'module_multilabel_margin_loss' => -> { layer_case(-> { N::MultiLabelMarginLossImpl.new(N::MultiLabelMarginLossOptions.new()) }, -> { [T.randn([2, 4]).requires_grad_, T.tensor([[3, 0, -1, 1], [0, 1, 2, 3]], dtype: :int64)] }, eval: false) },
    'module_multilabel_soft_margin_loss' => -> { layer_case(-> { N::MultiLabelSoftMarginLossImpl.new(N::MultiLabelSoftMarginLossOptions.new()) }, -> { [T.randn([2, 4]).requires_grad_, T.tensor([[0.0, 1.0, 0.0, 1.0], [1.0, 0.0, 0.0, 1.0]], dtype: :float32)] }, eval: false) },
    'module_multi_margin_loss' => -> { layer_case(-> { N::MultiMarginLossImpl.new(N::MultiMarginLossOptions.new().p(2).margin(0.5)) }, -> { [T.randn([3, 4]).requires_grad_, T.tensor([1, 0, 3], dtype: :int64)] }, eval: false) },
    'module_poisson_nll_loss' => -> { layer_case(-> { N::PoissonNLLLossImpl.new(N::PoissonNLLLossOptions.new().full(true).log_input(false)) }, -> { [T.rand([3, 4]).mul(0.8).add(0.1).detach.requires_grad_, T.rand([3, 4]).mul(0.8).add(0.1).detach.requires_grad_] }, eval: false) },
    'module_soft_margin_loss' => -> { layer_case(-> { N::SoftMarginLossImpl.new(N::SoftMarginLossOptions.new()) }, -> { [T.randn([3]).requires_grad_, T.tensor([1.0, -1.0, 1.0], dtype: :float32)] }, eval: false) },
    'module_triplet_margin_loss' => -> { layer_case(-> { N::TripletMarginLossImpl.new(N::TripletMarginLossOptions.new().swap(true).margin(0.5)) }, -> { [T.randn([3, 4]).requires_grad_, T.randn([3, 4]).requires_grad_, T.randn([3, 4]).requires_grad_] }, eval: false) },
    'module_triplet_margin_with_distance_loss' => -> { layer_case(-> { N::TripletMarginWithDistanceLossImpl.new(N::TripletMarginWithDistanceLossOptions.new().margin(0.3)) }, -> { [T.randn([3, 4]).requires_grad_, T.randn([3, 4]).requires_grad_, T.randn([3, 4]).requires_grad_] }, eval: false) },
    'module_ctc_loss' => -> { layer_case(-> { N::CTCLossImpl.new(N::CTCLossOptions.new().zero_infinity(true)) }, -> { [T.randn([5, 1, 3]).requires_grad_, T.tensor([[1, 2]], dtype: :int64), T.tensor([5], dtype: :int64), T.tensor([2], dtype: :int64)] }, eval: false) },
    'module_adaptive_log_softmax' => -> { layer_case(-> { m = N::AdaptiveLogSoftmaxWithLossImpl.new(N::AdaptiveLogSoftmaxWithLossOptions.new(16, 10, [4, 8]).div_value(2.0)); T.manual_seed(0); m.reset_parameters; m }, -> { [T.randn([3, 16]).requires_grad_, T.tensor([1, 5, 9], dtype: :int64)] }, eval: false) },
    'module_rnn' => -> { layer_case(-> { N::RNNImpl.new(N::RNNOptions.new(3, 4).num_layers(2).nonlinearity(:relu)) }, -> { [T.randn([5, 2, 3]).requires_grad_] }, eval: false) },
    'module_lstm' => -> { layer_case(-> { N::LSTMImpl.new(N::LSTMOptions.new(3, 4).bidirectional(true)) }, -> { [T.randn([5, 2, 3]).requires_grad_] }, eval: false) },
    'module_lstm_proj' => -> { layer_case(-> { N::LSTMImpl.new(N::LSTMOptions.new(3, 4).proj_size(2).batch_first(true)) }, -> { [T.randn([2, 5, 3]).requires_grad_] }, eval: false) },
    'module_gru' => -> { layer_case(-> { N::GRUImpl.new(N::GRUOptions.new(3, 4).batch_first(true).bias(false)) }, -> { [T.randn([2, 5, 3]).requires_grad_] }, eval: false) },
    'module_rnn_cell' => -> { layer_case(-> { N::RNNCellImpl.new(N::RNNCellOptions.new(3, 4).nonlinearity(:relu)) }, -> { [T.randn([2, 3]).requires_grad_] }, eval: false) },
    'module_lstm_cell' => -> { layer_case(-> { N::LSTMCellImpl.new(N::LSTMCellOptions.new(3, 4)) }, -> { [T.randn([2, 3]).requires_grad_] }, eval: false) },
    'module_gru_cell' => -> { layer_case(-> { N::GRUCellImpl.new(N::GRUCellOptions.new(3, 4)) }, -> { [T.randn([2, 3]).requires_grad_] }, eval: false) },
    'module_multihead_attention' => -> { layer_case(-> { N::MultiheadAttentionImpl.new(N::MultiheadAttentionOptions.new(4, 2).dropout(0.0).add_bias_kv(true)) }, -> { [T.randn([3, 1, 4]).requires_grad_, T.randn([3, 1, 4]).requires_grad_, T.randn([3, 1, 4]).requires_grad_] }, eval: false) },
    'module_transformer_encoder_layer' => -> { layer_case(-> { N::TransformerEncoderLayerImpl.new(N::TransformerEncoderLayerOptions.new(4, 2).dropout(0.0).dim_feedforward(8)) }, -> { [T.randn([3, 1, 4]).requires_grad_] }, eval: false) },
    'module_transformer_decoder_layer' => -> { layer_case(-> { N::TransformerDecoderLayerImpl.new(N::TransformerDecoderLayerOptions.new(4, 2).dropout(0.0).dim_feedforward(8).activation(:gelu)) }, -> { [T.randn([2, 1, 4]).requires_grad_, T.randn([3, 1, 4]).requires_grad_] }, eval: false) },
    'module_transformer_encoder' => -> { layer_case(-> { N::TransformerEncoderImpl.new(N::TransformerEncoderOptions.new(N::TransformerEncoderLayerOptions.new(4, 2).dropout(0.0), 2)) }, -> { [T.randn([3, 1, 4]).requires_grad_] }, eval: false) },
    'module_transformer_decoder' => -> { layer_case(-> { N::TransformerDecoderImpl.new(N::TransformerDecoderOptions.new(N::TransformerDecoderLayerOptions.new(4, 2).dropout(0.0), 2)) }, -> { [T.randn([2, 1, 4]).requires_grad_, T.randn([3, 1, 4]).requires_grad_] }, eval: false) },
    'module_transformer' => -> { layer_case(-> { N::TransformerImpl.new(N::TransformerOptions.new(4, 2, 1, 1).dropout(0.0).dim_feedforward(8)) }, -> { [T.randn([3, 1, 4]).requires_grad_, T.randn([2, 1, 4]).requires_grad_] }, eval: false) },
    'functional_conv2d' => -> { guarded { seeded { x = T.randn([1, 2, 5, 5]).requires_grad_; w = T.randn([3, 2, 3, 3]).requires_grad_; fcase([x, w], F.conv2d(x, w, F::Conv2dFuncOptions.new.stride(2).padding(1))) } } },
    'functional_conv_transpose1d' => -> { guarded { seeded { x = T.randn([1, 2, 4]).requires_grad_; w = T.randn([2, 3, 3]).requires_grad_; fcase([x, w], F.conv_transpose1d(x, w, F::ConvTranspose1dFuncOptions.new.stride(2).output_padding(1))) } } },
    'functional_max_pool2d_with_indices' => -> { guarded { seeded { x = T.randn([1, 1, 4, 4]).requires_grad_; fcase([x], F.max_pool2d_with_indices(x, F::MaxPool2dFuncOptions.new(2))) } } },
    'functional_adaptive_max_pool2d_with_indices' => -> { guarded { seeded { x = T.randn([1, 1, 5, 4]).requires_grad_; fcase([x], F.adaptive_max_pool2d_with_indices(x, F::AdaptiveMaxPool2dFuncOptions.new([2, nil]))) } } },
    'functional_adaptive_max_pool1d_with_indices' => -> { guarded { seeded { x = T.randn([1, 2, 7]).requires_grad_; fcase([x], F.adaptive_max_pool1d_with_indices(x, 3)) } } },
    'functional_adaptive_max_pool3d_with_indices' => -> { guarded { seeded { x = T.randn([1, 1, 3, 4, 5]).requires_grad_; fcase([x], F.adaptive_max_pool3d_with_indices(x, F::AdaptiveMaxPool3dFuncOptions.new(2))) } } },
    'functional_fractional_max_pool2d_with_indices' => -> { guarded { seeded { x = T.randn([1, 1, 5, 5]).requires_grad_; fcase([x], F.fractional_max_pool2d_with_indices(x, F::FractionalMaxPool2dFuncOptions.new(2).output_size(3))) } } },
    'functional_fractional_max_pool3d_with_indices' => -> { guarded { seeded { x = T.randn([1, 1, 5, 5, 5]).requires_grad_; fcase([x], F.fractional_max_pool3d_with_indices(x, 2, output_ratio: 0.5)) } } },
    'functional_interpolate' => -> { guarded { seeded { x = T.randn([1, 1, 2, 3]).requires_grad_; fcase([x], F.interpolate(x, F::InterpolateFuncOptions.new.size([4, 5]).mode(:bicubic).align_corners(false))) } } },
    'functional_grid_sample' => -> { guarded { seeded { x = T.randn([1, 1, 3, 3]).requires_grad_; g = T.rand([1, 2, 2, 2]).mul(2).sub(1).requires_grad_; fcase([x, g], F.grid_sample(x, g, F::GridSampleFuncOptions.new.mode(:nearest).padding_mode(:border).align_corners(true))) } } },
    'functional_pad' => -> { guarded { seeded { x = T.randn([1, 2, 4]).requires_grad_; fcase([x], F.pad(x, F::PadFuncOptions.new([2, 1]).mode(:reflect))) } } },
    'functional_normalize' => -> { guarded { seeded { x = T.randn([3, 4]).requires_grad_; fcase([x], F.normalize(x, F::NormalizeFuncOptions.new.p(1).dim(0).eps(1e-3))) } } },
    'functional_layer_norm' => -> { guarded { seeded { x = T.randn([2, 4]).requires_grad_; w = T.randn([4]).requires_grad_; fcase([x, w], F.layer_norm(x, F::LayerNormFuncOptions.new([4]).weight(w))) } } },
    'functional_group_norm' => -> { guarded { seeded { x = T.randn([2, 4, 3]).requires_grad_; fcase([x], F.group_norm(x, F::GroupNormFuncOptions.new(2).eps(1e-3))) } } },
    'functional_batch_norm' => -> { guarded { seeded { x = T.randn([4, 3]).requires_grad_; mean = T.zeros([3]); var = T.ones([3]); out = F.batch_norm(x, mean, var, F::BatchNormFuncOptions.new.training(true).momentum(0.5)); [fcase([x], out), norm(mean), norm(var)] } } },
    'functional_instance_norm' => -> { guarded { seeded { x = T.randn([2, 3, 4]).requires_grad_; fcase([x], F.instance_norm(x, F::InstanceNormFuncOptions.new.eps(1e-3))) } } },
    'functional_embedding' => -> { guarded { seeded { w = T.randn([5, 3]).requires_grad_; i = T.tensor([0, 2, 4], dtype: :int64); fcase([w], F.embedding(i, w, F::EmbeddingFuncOptions.new.padding_idx(2))) } } },
    'functional_embedding_bag' => -> { guarded { seeded { w = T.randn([5, 3]).requires_grad_; i = T.tensor([0, 2, 4, 1], dtype: :int64); fcase([w], F.embedding_bag(i, w, F::EmbeddingBagFuncOptions.new.offsets(T.tensor([0, 1], dtype: :int64)).mode(:mean))) } } },
    'functional_dropout' => -> { guarded { seeded { x = T.randn([4, 5]).requires_grad_; fcase([x], F.dropout(x, F::DropoutFuncOptions.new.p(0.3).training(true))) } } },
    'functional_alpha_dropout' => -> { guarded { seeded { x = T.randn([4, 5]).requires_grad_; fcase([x], F.alpha_dropout(x, F::AlphaDropoutFuncOptions.new.p(0.3).training(true))) } } },
    'functional_gumbel_softmax' => -> { guarded { seeded { x = T.randn([2, 5]).requires_grad_; fcase([x], F.gumbel_softmax(x, F::GumbelSoftmaxFuncOptions.new.tau(0.5).hard(true))) } } },
    'functional_softmax_dtype' => -> { guarded { seeded { x = T.randn([2, 5]).requires_grad_; fcase([x], F.softmax(x, F::SoftmaxFuncOptions.new(1).dtype(:float64))) } } },
    'functional_rrelu' => -> { guarded { seeded { x = T.randn([2, 5]).requires_grad_; fcase([x], F.rrelu(x, F::RReLUFuncOptions.new.lower(0.2).upper(0.4).training(true))) } } },
    'functional_max_unpool2d' => -> { guarded { seeded { x = T.randn([1, 1, 2, 2]).requires_grad_; i = T.tensor([0, 3, 8, 15], dtype: :int64).reshape([1, 1, 2, 2]); fcase([x], F.max_unpool2d(x, i, F::MaxUnpool2dFuncOptions.new(2).output_size([4, 4]))) } } },
    'functional_fold_unfold' => -> { guarded { seeded { x = T.randn([1, 1, 4, 4]).requires_grad_; u = F.unfold(x, F::UnfoldFuncOptions.new(2).stride(2)); fcase([x], F.fold(u, F::FoldFuncOptions.new([4, 4], [2, 2]).stride(2))) } } },
    'functional_cross_entropy' => -> { guarded { seeded { x = T.randn([3, 4]).requires_grad_; t = T.tensor([1, 0, 3], dtype: :int64); fcase([x], F.cross_entropy(x, t, F::CrossEntropyFuncOptions.new.reduction(:sum).ignore_index(0))) } } },
    'functional_smooth_l1_loss_beta' => -> { guarded { seeded { x = T.randn([3, 4]).requires_grad_; t = T.randn([3, 4]); fcase([x], F.smooth_l1_loss(x, t, F::SmoothL1LossFuncOptions.new(:sum), 0.3)) } } },
    'functional_private_smooth_l1_loss' => -> { guarded { seeded { x = T.randn([3]).requires_grad_; t = T.randn([3]); fcase([x], F._smooth_l1_loss(x, t, 0.4)) } } },
    'functional_triplet_distance' => -> { guarded { seeded { a = T.randn([3, 4]).requires_grad_; p = T.randn([3, 4]); n = T.randn([3, 4]); fn = ->(x, y) { x.sub(y).abs.sum([1]) }; fcase([a], F.triplet_margin_with_distance_loss(a, p, n, F::TripletMarginWithDistanceLossFuncOptions.new.distance_function(fn).margin(0.7))) } } },
    'functional_multi_head_attention_forward' => -> { guarded { seeded { q = T.randn([3, 1, 4]).requires_grad_; w = T.randn([12, 4]); b = T.zeros([12]); ow = T.randn([4, 4]); ob = T.zeros([4]); o = F::MultiheadAttentionForwardFuncOptions.new(4, 2, w, b, nil, nil, false, 0.0, ow, ob).training(false); fcase([q], F.multi_head_attention_forward(q, q, q, o)) } } },
    'functional_interp_output_size' => -> { guarded { seeded { x = T.randn([1, 1, 3, 5]); F._interp_output_size(2, [x, nil, [1.5, 2.0], nil]) } } },
    'functional_unpool_output_size' => -> { guarded { seeded { x = T.randn([1, 1, 3, 3]); F._unpool_output_size(x, [2, 2], [2, 2], [1, 0], nil) } } },
    'functional_one_hot_pdist' => -> { guarded { seeded { i = T.tensor([0, 2], dtype: :int64); x = T.randn([3, 2]).requires_grad_; [norm(F.one_hot(i, 4)), fcase([x], F.pdist(x, 1.0))] } } },
    'sequential_named' => -> { guarded { T.manual_seed(0); s = N::Sequential.new([['lin', N::LinearImpl.new(3, 2)], N::NamedAnyModule.new('act', N::TanhImpl.new)]); s.push_back('out', N::LinearImpl.new(2, 1)); x = T.randn([2, 3]); [s.named_children.keys, s.size, norm(s.forward(x)), s.pretty_print] } },
    'module_list' => -> { guarded { l = N::ModuleListImpl.new(N::LinearImpl.new(2, 2), N::ReLUImpl.new); l.insert(1, N::TanhImpl.new); l.push_back(N::SigmoidImpl.new); [l.size, l.begin.map(&:name), l.ptr(1).name, l.pretty_print] } },
    'module_dict' => -> { guarded { md = N::ModuleDictImpl.new({ 'a' => N::LinearImpl.new(2, 2) }); md.update([['b', N::ReLUImpl.new]]); popped = md.pop('a'); [md.keys, popped.name, md.contains('b'), md.size, md.pretty_print] } },
    'parameter_dict' => -> { guarded { p = N::ParameterDictImpl.new; p.insert('w', T.ones([2])); p.insert('v', T.zeros([1])); popped = p.pop('w'); [p.keys, norm(popped), p.contains('v'), p.size, p.pretty_print] } },
    'register_and_modes' => -> { guarded { m = N::Module.new('Net'); m.register_parameter('w', T.ones([2])); m.register_buffer('b', T.zeros([1])); m.register_module('lin', N::LinearImpl.new(2, 1)); m.eval; [m.named_parameters.keys, m.named_buffers.keys, m.named_modules.keys, m.is_training, m.children[0].is_training, m.name] } },
    'init_functions' => -> { guarded { T.manual_seed(0); w = T.empty([3, 4]); N::Init.kaiming_uniform_(w, 0.1, 'fan_out', 'relu'); o = T.empty([3, 3]); N::Init.orthogonal_(o, 2.0); x = T.empty([2, 5]); N::Init.xavier_normal_(x, 0.5); [norm(w), norm(o), norm(x), N::Init.calculate_gain('leaky_relu', 0.2), N::Init._calculate_fan_in_and_fan_out(T.empty([4, 3, 2]))] } },
    'clip_and_vector' => -> { guarded { T.manual_seed(0); l = N::LinearImpl.new(3, 2); l.forward(T.randn([4, 3])).sum.backward; total = N::Utils.clip_grad_norm_(l.parameters, 0.5, 1.0); v = N::Utils.parameters_to_vector(l.parameters); N::Utils.vector_to_parameters(v.mul(2), l.parameters); [total, norm(l.parameters[0].grad), norm(v), norm(l.parameters[0])] } },
    'rnn_utils' => -> { guarded { a = T.ones([3, 2]); b = T.full([1, 2], 2.0); padded = N::Utils::Rnn.pad_sequence([a, b], true, -1.0); packed = N::Utils::Rnn.pack_sequence([a, b]); data, lengths = N::Utils::Rnn.pad_packed_sequence(packed, false, 0.5); [norm(padded), norm(packed.data), norm(packed.batch_sizes), norm(data), norm(lengths)] } },
    'module_errors' => -> { guarded { l = N::LinearImpl.new(3, 2); [guarded { l.forward(T.ones([2, 4])) }, guarded { N::Conv2dImpl.new(N::Conv2dOptions.new(2, 3, 3).padding(:same).stride(2)) }, guarded { N::MultiheadAttentionImpl.new(5, 2) }] } },
    'functional_module' => -> { guarded { f = N::FunctionalImpl.new { |t| T.relu(t) }; x = T.randn([3]); [norm(f.call(x)), f.is_serializable, f.pretty_print] } },
    'embedding_from_pretrained' => -> { guarded { w = T.arange(6, dtype: :float32).reshape([3, 2]); e = N::Embedding.from_pretrained(w, N::EmbeddingFromPretrainedOptions.new.freeze_(false).padding_idx(1)); b = N::EmbeddingBag.from_pretrained(w, N::EmbeddingBagFromPretrainedOptions.new.mode(:max)); [e.parameters[0].requires_grad, norm(e.forward(T.tensor([2, 1], dtype: :int64))), e.pretty_print, norm(b.forward(T.tensor([[0, 2]], dtype: :int64)))] } },
    'archive_roundtrip' => -> { guarded { T.manual_seed(0); a = N::LinearImpl.new(3, 2); b = N::LinearImpl.new(3, 2); out = T::Serialize::OutputArchive.new; out << a; path = File.join(Dir.tmpdir, "rbtorch_nn_#{Process.pid}.pt"); out.save_to(path); input = T::Serialize::InputArchive.new; input.load_from(path); input >> b; File.delete(path); [T.equal(a.parameters[0], b.parameters[0]), norm(b.parameters[0])] } },
  }.freeze
end
