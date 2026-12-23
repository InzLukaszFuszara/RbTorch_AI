# frozen_string_literal: true

require 'json'

# Each row describes the implementation, constructor, optional setters and forward.
class Layer
  TYPES = { 'num_layers' => 'int64_t', 'need_weights' => 'bool', 'average_attn_weights' => 'bool',
            'output_size' => 'std::optional<std::vector<int64_t>>' }.freeze

  def initialize(name, fields, methods)
    @name = name
    @required, @optional, @inputs = fields.map { |field| field.to_s.split }
    @inputs ||= ['input']
    @methods = methods | fields.fetch(3, '').split
  end

  def render
    forward = @inputs.empty? ? '' : forward_code
    <<~CPP
      {
          using Layer = nn::#{@name}Impl;
          Binding spec{"#{@name}Impl", [](Call& args) -> Ptr {
              #{constructor}
          }, #{forward.empty? ? 'nullptr' : forward}, [](nn::Module& base) { static_cast<Layer&>(base).reset(); }};
          #{extras}
          add_layer(typeid(Layer), spec);
      }
    CPP
  end

  def doc
    keys = @required + @optional.map { |key| "#{key}: ..." }
    lines = ["    # torch::nn::#{@name}Impl", "    class #{@name}Impl < Cloneable"]
    lines.concat(entry('new', keys))
    lines.concat(entry('forward', @inputs)) unless @inputs.empty?
    lines.concat(entry('reset', []))
    (@methods & %w[reset_parameters _reset_parameters forward_with_indices forward_with_packed_input]).each do |method|
      lines += entry(method, method.start_with?('forward') ? @inputs : [])
    end
    lines.push('    end').join("\n")
  end

  private

  def entry(method, keys)
    tag = method == 'new' ? 'singleton-method' : 'method'
    ['      ##', "      # :#{tag}: #{method}", '      #', "      #   #{method}(#{keys.join(', ')})"]
  end

  def constructor
    count = @required.size
    return 'args.check(0); return std::make_shared<Layer>();' if count.zero? && @optional.empty?

    fields = @required.each_with_index.map { |key, index| setting(key, index) }
    init = fields.empty? ? '' : "(#{fields.join(', ')})"
    lines = ["using Options = nn::#{@name}Options;", "Options options#{init};"]
    lines += @optional.map { |key| "SET(#{key});" }
    lines.push("args.check(#{count});", 'return std::make_shared<Layer>(options);').join("\n        ")
  end

  def setting(key, index)
    return "nn::#{@name}Layer(args.layer<nn::#{@name}LayerImpl>(#{index}, \"#{key}\"))" if key.end_with?('_layer')

    "ARG(#{index}, #{key})"
  end

  def input(key, index)
    return "args.state(#{index})" if key == 'hx_pair?'
    return 'args.take(0, "input")' if index.zero? && @methods.include?('forward_with_packed_input')

    name = key.delete_suffix('?')
    type = TYPES.fetch(name, 'Tensor')
    default = type == 'bool' ? 'true' : "#{type}{}"
    fallback = key.end_with?('?') ? ", #{default}" : ''
    %(args.read<#{type}>(#{index}, "#{name}"#{fallback}))
  end

  def forward_code
    lines = ['[](nn::Module& base, Call& args, ID id) -> VALUE {', 'auto& layer = static_cast<Layer&>(base);']
    @inputs.each_with_index { |key, i| lines << "auto x#{i} = #{input(key, i)};" }
    lines << "args.check(#{@inputs.size});"
    args = @inputs.each_index.map { |i| "x#{i}" }.join(', ')
    lines.concat(calls(args))
    "#{lines.join("\n        ")}\n    }"
  end

  def calls(args)
    return packed_calls if @methods.include?('forward_with_packed_input')

    lines = [call('forward', args)]
    return lines unless @methods.include?('forward_with_indices')

    lines.unshift("if (id == rb_intern(\"forward_with_indices\")) #{call('forward_with_indices', args)}")
  end

  # Ruby values are converted before run, which may release the GVL.
  def packed_calls
    ['if (id == rb_intern("forward_with_packed_input")) {',
     '    const Packed input = packed(x0);',
     "    #{call('forward_with_packed_input', 'input, x1')}",
     '}',
     'const Tensor input = argument(x0, c10::TensorType::get()).toTensor();',
     call('forward', 'input, x1')]
  end

  def call(method, args)
    "return output(run(layer, [&] { return layer.#{method}(#{args}); }, #{args}));"
  end

  def extras
    lines = []
    options = OPTIONS[@name]
    lines << "with_options<Layer, nn::#{options}>(spec);" if options
    reset = (@methods & %w[reset_parameters _reset_parameters]).first
    lines << "spec.parameters = [](nn::Module& m) { static_cast<Layer&>(m).#{reset}(); };" if reset
    if @inputs == ['input']
      lines << 'spec.erase = [](Ptr m) { return nn::AnyModule(std::static_pointer_cast<Layer>(m)); };'
    end
    lines.join("\n    ")
  end
end

# Options classes of stage 1.6 (tools/nn_options.py): the layer constructor taking an options object.
OPTIONS = JSON.parse(File.read('audit/nn-options.json', encoding: 'UTF-8')).each_with_object({}) do |entry, map|
  ([entry['ruby']] + entry['aliases']).reject { |name| name.start_with?('Functional::') }.each do |name|
    map[name.delete_suffix('Options')] = name
  end
end
section = File.read('ROADMAP.md', encoding: 'UTF-8').split('## 0.6').fetch(1).split('## 0.7').first
layers = DATA.each_line.flat_map do |row|
  name, *fields = row.strip.split('|', -1)
  (name.include?('Nd') ? (1..3) : [nil]).map do |dim|
    klass = name.sub('Nd', "#{dim}d")
    methods = section.scan(/Nn::#{klass}Impl[.#](\w+)/).flatten
    Layer.new(klass, fields, methods)
  end
end
File.write('ext/rbtorch_ai/layers.inc', layers.map(&:render).join("\n").gsub(/[[:blank:]]+$/, ''))
File.write('lib/rbtorch_ai/layers.rb', <<~DOC)
  # frozen_string_literal: true

  # Generated by tools/generate_modules.rb
  module RbTorchAI
    # Warstwy sieci neuronowych w LibTorch.
    module Nn
  #{layers.map(&:doc).join("\n\n")}
    end
  end
DOC

__END__
AdaptiveAvgPoolNd|output_size|
AdaptiveMaxPoolNd|output_size|
AvgPoolNd|kernel_size|stride padding ceil_mode count_include_pad divisor_override
MaxPoolNd|kernel_size|stride padding dilation ceil_mode
MaxUnpoolNd|kernel_size|stride padding|input indices output_size?
LPPoolNd|norm_type kernel_size|stride ceil_mode
FractionalMaxPool2d|kernel_size|output_size output_ratio _random_samples
FractionalMaxPool3d|kernel_size|output_size output_ratio _random_samples
ConvNd|in_channels out_channels kernel_size|stride padding dilation groups bias padding_mode|input|reset_parameters
ConvTransposeNd|in_channels out_channels kernel_size|stride padding output_padding groups bias dilation padding_mode|input|reset_parameters
Linear|in_features out_features|bias
Bilinear|in1_features in2_features out_features|bias|input1 input2
Flatten||start_dim end_dim
Unflatten|dim sizes|
Identity||
Dropout||p inplace
Dropout2d||p inplace
Dropout3d||p inplace
AlphaDropout||p inplace
FeatureAlphaDropout||p inplace
Embedding|num_embeddings embedding_dim|padding_idx max_norm norm_type scale_grad_by_freq sparse _weight
EmbeddingBag|num_embeddings embedding_dim|padding_idx max_norm norm_type scale_grad_by_freq mode sparse _weight include_last_offset|input offsets? per_sample_weights?
LayerNorm|normalized_shape|eps elementwise_affine
GroupNorm|num_groups num_channels|eps affine
LocalResponseNorm|size|alpha beta k
CELU||alpha inplace
ELU||alpha inplace
GELU||approximate
GLU||dim
Hardshrink||lambda
Hardtanh||min_val max_val inplace
LeakyReLU||negative_slope inplace
LogSigmoid||
LogSoftmax|dim|
Mish||
PReLU||num_parameters init
RReLU||lower upper inplace
ReLU||inplace
ReLU6||inplace
SELU||inplace
SiLU||
Sigmoid||
Softmax|dim|
Softmax2d||
Softmin|dim|
Softplus||beta threshold
Softshrink||lambda
Softsign||
Tanh||
Tanhshrink||
Threshold|threshold value|inplace
BCELoss||weight reduction|input target
BCEWithLogitsLoss||weight reduction pos_weight|input target
CTCLoss||blank reduction zero_infinity|log_probs targets input_lengths target_lengths
CosineEmbeddingLoss||margin reduction|input1 input2 target
CrossEntropyLoss||weight ignore_index reduction label_smoothing|input target
HingeEmbeddingLoss||margin reduction|input target
HuberLoss||reduction delta|input target
KLDivLoss||reduction log_target|input target
L1Loss||reduction|input target
MSELoss||reduction|input target
MarginRankingLoss||margin reduction|input1 input2 target
MultiLabelMarginLoss||reduction|input target
MultiLabelSoftMarginLoss||weight reduction|input target
MultiMarginLoss||p margin weight reduction|input target
NLLLoss||weight ignore_index reduction|input target
PoissonNLLLoss||log_input full eps reduction|input target
SmoothL1Loss||reduction beta|input target
SoftMarginLoss||reduction|input target
TripletMarginLoss||margin p eps swap reduction|anchor positive negative
TripletMarginWithDistanceLoss||margin swap reduction|anchor positive negative
GRUCell|input_size hidden_size|bias|input hx?
GRU|input_size hidden_size|num_layers bias batch_first dropout bidirectional|input hx?
LSTMCell|input_size hidden_size|bias|input hx_pair?
LSTM|input_size hidden_size|num_layers bias batch_first dropout bidirectional proj_size|input hx_pair?
RNNCell|input_size hidden_size|bias nonlinearity|input hx?
RNN|input_size hidden_size|num_layers bias batch_first dropout bidirectional nonlinearity|input hx?
MultiheadAttention|embed_dim num_heads|dropout bias add_bias_kv add_zero_attn kdim vdim|query key value key_padding_mask? need_weights? attn_mask? average_attn_weights?
TransformerEncoderLayer|d_model nhead|dim_feedforward dropout activation|src src_mask? src_key_padding_mask?
TransformerDecoderLayer|d_model nhead|dim_feedforward dropout activation|tgt memory tgt_mask? memory_mask? tgt_key_padding_mask? memory_key_padding_mask?|reset_parameters
TransformerEncoder|encoder_layer num_layers||src src_mask? src_key_padding_mask?
TransformerDecoder|decoder_layer num_layers||tgt memory tgt_mask? memory_mask? tgt_key_padding_mask? memory_key_padding_mask?
Transformer|d_model nhead|num_encoder_layers num_decoder_layers dim_feedforward dropout activation|src tgt src_mask? tgt_mask? memory_mask? src_key_padding_mask? tgt_key_padding_mask? memory_key_padding_mask?
ParameterDict|||
ParameterList|||
Fold|output_size kernel_size|dilation padding stride
Unfold|kernel_size|dilation padding stride
PixelShuffle|upscale_factor|
PixelUnshuffle|downscale_factor|
Upsample||size scale_factor mode align_corners
BatchNormNd|num_features|eps momentum affine track_running_stats|input|reset_parameters
InstanceNormNd|num_features|eps momentum affine track_running_stats|input|reset_parameters
ConstantPadNd|padding value|
ReflectionPadNd|padding|
ReplicationPadNd|padding|
ZeroPadNd|padding|
CosineSimilarity||dim eps|input1 input2
PairwiseDistance||p eps keepdim|input1 input2
CrossMapLRN2d|size|alpha beta k
AdaptiveLogSoftmaxWithLoss|in_features n_classes cutoffs|div_value head_bias|input target|reset_parameters
