"""C++ reference program and Ruby cases of stage 1.6 (torch::nn), generated from one table.

Writes tools/nn_reference.cpp and test/nn_api_cases.rb. Every case prints one value in Ruby
inspect notation; the C++ output is kept in audit/nn-reference.tsv and test/nn_api_test.rb
compares it with the Ruby result.

* options_<Class>: every field of every Options class (139 classes, tools/nn_options.py) after a
  constructor call, then after the chained setter with a changed value (bool negated, integer + 1,
  double * 2 + 0.25, other types set to their own value through Ruby).
* module_<name>: the same seed, options, inputs and mode in C++ and Ruby: pretty_print, parameter
  names and sums, forward output, gradients of inputs and parameters after backward of the sum,
  eval output where the mode matters, clone (equal values, separate storage) and float64 output
  after Module#to.
* functional_<name>: functions with FuncOptions objects, output and input gradients.
* other cases: containers, init, utils, serialization and errors.

Build: python3 -B tools/nn_reference.py && c++ -std=c++20 -O1 -I$LIBTORCH/include \\
  -I$LIBTORCH/include/torch/csrc/api/include tools/nn_reference.cpp -L$LIBTORCH/lib \\
  -Wl,-rpath,$LIBTORCH/lib -ltorch_cpu -lc10 -o /tmp/nn_reference && /tmp/nn_reference > audit/nn-reference.tsv
"""
import json
import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
import nn_options  # noqa: E402


class Raw:
    """A literal written separately for C++ and Ruby."""

    def __init__(self, cpp, ruby):
        self.cpp, self.ruby = cpp, ruby


def cpp_lit(value):
    if isinstance(value, Raw):
        return value.cpp
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, str) and value.startswith(":"):
        label = value[1:]
        tag = {"batchmean": "BatchMean", "nearest_exact": "NearestExact", "relu": "ReLU", "gelu": "GELU",
               "tanh": "Tanh"}.get(label, label.capitalize())
        return f"torch::k{tag}"
    if isinstance(value, str):
        return json.dumps(value)
    if isinstance(value, float):
        return repr(value)
    if isinstance(value, list):
        return "{" + ", ".join(cpp_lit(v) for v in value) + "}"
    return str(value)


def rb_lit(value):
    if isinstance(value, Raw):
        return value.ruby
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, str) and value.startswith(":"):
        return value
    if isinstance(value, str):
        return json.dumps(value)
    if isinstance(value, list):
        return "[" + ", ".join(rb_lit(v) for v in value) + "]"
    return repr(value) if isinstance(value, float) else str(value)


# ---------------------------------------------------------------------------------------------
# Options classes

SAMPLES = {
    "int64_t": ("2", "2"), "double": ("0.5", "0.5"), "bool": ("true", "true"),
    "std::vector<int64_t>": ("std::vector<int64_t>{2, 3}", "[2, 3]"), "std::string": ('"x"', "'x'"),
    "namedshape_t": ('torch::nn::UnflattenOptions::namedshape_t{{"a", 2}, {"b", 3}}', "[['a', 2], ['b', 3]]"),
    "const TransformerEncoderLayerOptions &": ("torch::nn::TransformerEncoderLayerOptions(4, 2)",
                                               "N::TransformerEncoderLayerOptions.new(4, 2)"),
    "const TransformerDecoderLayerOptions &": ("torch::nn::TransformerDecoderLayerOptions(4, 2)",
                                               "N::TransformerDecoderLayerOptions.new(4, 2)"),
    "Tensor": ("torch::ones({2})", "T.ones([2])"),
}


def sample(param):
    param = param.strip()
    if param in SAMPLES:
        return SAMPLES[param]
    if param.startswith("ExpandingArray"):
        return ("2", "2")
    return None


def option_cases():
    entries = nn_options.classes(nn_options.scope_rows())
    cases = []
    for entry in entries:
        args = None
        for signature in entry["family"]["ctors"]:
            text = nn_options.substitute(signature, entry)
            inner = text[text.index("(") + 1:text.rindex(")")].strip()
            params = nn_options.split_params(inner) if inner else []
            values = [sample(p) for p in params]
            if all(values) and "enumtype" not in inner:
                args = values
                break
        if args is None:
            args = []
        ruby_class = ("F::" if entry["namespace"].endswith("functional") else "N::") + entry["name"]
        cases.append({"name": f"options_{entry['name']}", "cpp": entry["cpp"], "ruby": ruby_class,
                      "cpp_args": ", ".join(a[0] for a in args), "rb_args": ", ".join(a[1] for a in args),
                      "fields": list(dict.fromkeys(entry["family"]["fields"]))})
    return cases


def render_option_cpp(case):
    init = f"({case['cpp_args']})" if case["cpp_args"] else ""
    lines = [f"    case_(\"{case['name']}\", [] {{", f"        using O = {case['cpp']};", f"        O o{init};",
             "        std::vector<std::string> items;"]
    for field in case["fields"]:
        lines.append(f"        {{ auto copy = o; copy.{field}(bump(copy.{field}())); "
                     f"items.push_back(list({{show(std::string(\"{field}\")), show(o.{field}()), show(copy.{field}())}})); }}")
    lines.append("        return list(items);")
    lines.append("    });")
    return "\n".join(lines)


def render_option_rb(case):
    return f"    '{case['name']}' => -> {{ options({case['ruby']}.new({case['rb_args']})) }},"


# ---------------------------------------------------------------------------------------------
# Modules: (case, class without Impl, options args or None for no options, setters, inputs, modes)

def M(name, cls, args=None, sets=None, inputs=(("n", [2, 5]),), modes=("train",)):
    return {"name": name, "cls": cls, "args": args, "sets": sets or {}, "inputs": list(inputs), "modes": modes}


n23 = (("n", [2, 3]),)
n25 = (("n", [2, 5]),)
loss2 = (("n", [3, 4]), ("n", [3, 4]))
TEL = Raw("torch::nn::TransformerEncoderLayerOptions(4, 2).dropout(0.0)",
          "N::TransformerEncoderLayerOptions.new(4, 2).dropout(0.0)")
TDL = Raw("torch::nn::TransformerDecoderLayerOptions(4, 2).dropout(0.0)",
          "N::TransformerDecoderLayerOptions.new(4, 2).dropout(0.0)")
MODULES = [
    M("celu", "CELU", [], {"alpha": 0.5}), M("elu", "ELU", [], {"alpha": 0.7}),
    M("gelu", "GELU", [], {"approximate": "tanh"}), M("glu", "GLU", [-1], inputs=(("n", [2, 6]),)),
    M("hardshrink", "Hardshrink", [0.3]), M("hardtanh", "Hardtanh", [], {"min_val": -0.5, "max_val": 0.5}),
    M("leaky_relu", "LeakyReLU", [], {"negative_slope": 0.2}), M("log_sigmoid", "LogSigmoid"),
    M("log_softmax", "LogSoftmax", [1]), M("mish", "Mish"), M("prelu", "PReLU", [], {"num_parameters": 5, "init": 0.1}),
    M("relu", "ReLU", [False]), M("relu6", "ReLU6", []), M("rrelu", "RReLU", [], {"lower": 0.1, "upper": 0.3},
                                                          modes=("train", "eval")),
    M("selu", "SELU", []), M("silu", "SiLU"), M("sigmoid", "Sigmoid"), M("softmax", "Softmax", [1]),
    M("softmax2d", "Softmax2d", inputs=(("n", [1, 2, 3, 3]),)), M("softmin", "Softmin", [0]),
    M("softplus", "Softplus", [], {"beta": 2.0, "threshold": 1.0}), M("softshrink", "Softshrink", [0.3]),
    M("softsign", "Softsign"), M("tanh", "Tanh"), M("tanhshrink", "Tanhshrink"),
    M("threshold", "Threshold", [0.1, 20.0]), M("identity", "Identity"),
    M("linear", "Linear", [3, 4], inputs=n23), M("linear_no_bias", "Linear", [3, 2], {"bias": False}, inputs=n23),
    M("bilinear", "Bilinear", [3, 2, 4], inputs=(("n", [2, 3]), ("n", [2, 2]))),
    M("flatten", "Flatten", [], {"start_dim": 0}, inputs=(("n", [2, 3, 4]),)),
    M("unflatten", "Unflatten", [1, [2, 3]], inputs=(("n", [2, 6]),)),
    M("conv1d", "Conv1d", [2, 3, 3], {"stride": 2, "padding": [1]}, inputs=(("n", [1, 2, 7]),)),
    M("conv2d", "Conv2d", [2, 3, [3, 3]], {"padding": [1, 1], "padding_mode": ":circular", "dilation": [1, 1]},
      inputs=(("n", [1, 2, 5, 5]),)),
    M("conv2d_same", "Conv2d", [2, 2, 3], {"padding": ":same", "bias": False, "groups": 2},
      inputs=(("n", [1, 2, 4, 4]),)),
    M("conv3d", "Conv3d", [1, 2, 2], inputs=(("n", [1, 1, 3, 3, 3]),)),
    M("conv_transpose1d", "ConvTranspose1d", [2, 3, 3], {"stride": 2, "output_padding": 1},
      inputs=(("n", [1, 2, 4]),)),
    M("conv_transpose2d", "ConvTranspose2d", [2, 1, 2], {"dilation": 2}, inputs=(("n", [1, 2, 3, 3]),)),
    M("conv_transpose3d", "ConvTranspose3d", [1, 1, 2], inputs=(("n", [1, 1, 2, 2, 2]),)),
    M("avg_pool1d", "AvgPool1d", [2], {"stride": 1}, inputs=(("n", [1, 2, 6]),)),
    M("avg_pool2d", "AvgPool2d", [3], {"padding": 1, "count_include_pad": False, "ceil_mode": True},
      inputs=(("n", [1, 1, 5, 5]),)),
    M("avg_pool3d", "AvgPool3d", [2], {"divisor_override": 3}, inputs=(("n", [1, 1, 4, 4, 4]),)),
    M("max_pool1d", "MaxPool1d", [2], inputs=(("n", [1, 2, 6]),)),
    M("max_pool2d", "MaxPool2d", [2], {"dilation": 2, "padding": 1}, inputs=(("n", [1, 1, 6, 6]),)),
    M("max_pool3d", "MaxPool3d", [2], inputs=(("n", [1, 1, 4, 4, 4]),)),
    M("adaptive_avg_pool1d", "AdaptiveAvgPool1d", [3], inputs=(("n", [1, 2, 7]),)),
    M("adaptive_avg_pool2d", "AdaptiveAvgPool2d", [[2, 3]], inputs=(("n", [1, 2, 5, 7]),)),
    M("adaptive_avg_pool3d", "AdaptiveAvgPool3d", [2], inputs=(("n", [1, 1, 3, 4, 5]),)),
    M("adaptive_max_pool1d", "AdaptiveMaxPool1d", [3], inputs=(("n", [1, 2, 7]),)),
    M("adaptive_max_pool2d", "AdaptiveMaxPool2d", [[2, 2]], inputs=(("n", [1, 2, 5, 7]),)),
    M("adaptive_max_pool3d", "AdaptiveMaxPool3d", [2], inputs=(("n", [1, 1, 3, 4, 5]),)),
    M("lp_pool1d", "LPPool1d", [2.0, 2], inputs=(("u", [1, 2, 6]),)),
    M("lp_pool2d", "LPPool2d", [1.5, 2], {"stride": 1}, inputs=(("u", [1, 1, 4, 4]),)),
    M("lp_pool3d", "LPPool3d", [2.0, 2], inputs=(("u", [1, 1, 4, 4, 4]),)),
    M("fractional_max_pool2d", "FractionalMaxPool2d", [2], {"output_size": Raw("torch::ExpandingArray<2>(2)", "2")},
      inputs=(("n", [1, 1, 5, 5]),)),
    M("fractional_max_pool3d", "FractionalMaxPool3d", [2],
      {"output_ratio": Raw("torch::ExpandingArray<3, double>(0.5)", "0.5")}, inputs=(("n", [1, 1, 5, 5, 5]),)),
    M("max_unpool1d", "MaxUnpool1d", [2], inputs=(("f", [[[5.0, 6.0]]]), ("l", [[[1, 2]]]))),
    M("max_unpool2d", "MaxUnpool2d", [2], inputs=(("f", [[[[1.0, 2.0], [3.0, 4.0]]]]), ("l", [[[[0, 3], [8, 15]]]]))),
    M("max_unpool3d", "MaxUnpool3d", [2], {"stride": 2}, inputs=(("f", [[[[[7.0]]]]]), ("l", [[[[[5]]]]]))),
    M("constant_pad1d", "ConstantPad1d", [[1, 2], 0.5], inputs=(("n", [1, 2, 3]),)),
    M("constant_pad2d", "ConstantPad2d", [[1, 1, 2, 0], 1.0], inputs=(("n", [1, 2, 3]),)),
    M("constant_pad3d", "ConstantPad3d", [1, -1.0], inputs=(("n", [1, 1, 2, 2, 2]),)),
    M("reflection_pad1d", "ReflectionPad1d", [[2, 1]], inputs=(("n", [1, 2, 4]),)),
    M("reflection_pad2d", "ReflectionPad2d", [1], inputs=(("n", [1, 1, 3, 3]),)),
    M("reflection_pad3d", "ReflectionPad3d", [1], inputs=(("n", [1, 1, 2, 3, 3]),)),
    M("replication_pad1d", "ReplicationPad1d", [[0, 2]], inputs=(("n", [1, 2, 3]),)),
    M("replication_pad2d", "ReplicationPad2d", [[1, 0, 2, 1]], inputs=(("n", [1, 1, 3, 3]),)),
    M("replication_pad3d", "ReplicationPad3d", [1], inputs=(("n", [1, 1, 2, 2, 2]),)),
    M("zero_pad1d", "ZeroPad1d", [[1, 3]], inputs=(("n", [1, 2, 3]),)),
    M("zero_pad2d", "ZeroPad2d", [[1, 1, 0, 2]], inputs=(("n", [1, 1, 3, 3]),)),
    M("zero_pad3d", "ZeroPad3d", [1], inputs=(("n", [1, 1, 2, 2, 2]),)),
    M("batch_norm1d", "BatchNorm1d", [3], {"momentum": 0.3}, inputs=(("n", [4, 3]),), modes=("train", "eval")),
    M("batch_norm2d", "BatchNorm2d", [2], {"affine": False}, inputs=(("n", [2, 2, 3, 3]),), modes=("train", "eval")),
    M("batch_norm3d", "BatchNorm3d", [2], {"eps": 0.001}, inputs=(("n", [2, 2, 2, 2, 2]),), modes=("train", "eval")),
    M("instance_norm1d", "InstanceNorm1d", [3], {"affine": True}, inputs=(("n", [2, 3, 4]),), modes=("train", "eval")),
    M("instance_norm2d", "InstanceNorm2d", [2], {"track_running_stats": True}, inputs=(("n", [2, 2, 3, 3]),),
      modes=("train", "eval")),
    M("instance_norm3d", "InstanceNorm3d", [2], inputs=(("n", [1, 2, 2, 2, 2]),)),
    M("layer_norm", "LayerNorm", [[4]], {"eps": 1e-3}, inputs=(("n", [2, 4]),)),
    M("group_norm", "GroupNorm", [2, 4], inputs=(("n", [2, 4, 3]),)),
    M("local_response_norm", "LocalResponseNorm", [2], {"alpha": 0.01}, inputs=(("n", [1, 4, 3]),)),
    M("cross_map_lrn2d", "CrossMapLRN2d", [3], inputs=(("n", [1, 3, 2, 2]),)),
    M("dropout", "Dropout", [0.5], inputs=(("n", [4, 5]),), modes=("train", "eval")),
    M("dropout2d", "Dropout2d", [0.5], inputs=(("n", [2, 3, 2, 2]),), modes=("train", "eval")),
    M("dropout3d", "Dropout3d", [0.3], inputs=(("n", [2, 3, 2, 2, 2]),), modes=("train", "eval")),
    M("alpha_dropout", "AlphaDropout", [0.5], inputs=(("n", [4, 5]),), modes=("train", "eval")),
    M("feature_alpha_dropout", "FeatureAlphaDropout", [0.5], inputs=(("n", [2, 3, 4]),), modes=("train", "eval")),
    M("cosine_similarity", "CosineSimilarity", [], {"dim": 0}, inputs=(("n", [3, 4]), ("n", [3, 4]))),
    M("pairwise_distance", "PairwiseDistance", [], {"p": 1.0, "keepdim": True}, inputs=(("n", [3, 4]), ("n", [3, 4]))),
    M("embedding", "Embedding", [10, 3], {"padding_idx": 0}, inputs=(("l", [[0, 2], [4, 9]]),)),
    M("embedding_max_norm", "Embedding", [10, 3], {"max_norm": 0.5}, inputs=(("l", [1, 2, 4]),)),
    M("embedding_bag", "EmbeddingBag", [10, 3], {"mode": ":max"}, inputs=(("l", [[1, 2, 4], [4, 3, 2]]),)),
    M("embedding_bag_offsets", "EmbeddingBag", [10, 3], {"include_last_offset": True},
      inputs=(("l", [1, 2, 4, 5, 4, 3]), ("l", [0, 3, 6]))),
    M("fold", "Fold", [[4, 4], [2, 2]], inputs=(("n", [1, 4, 9]),)),
    M("unfold", "Unfold", [[2, 2]], {"stride": 2}, inputs=(("n", [1, 1, 4, 4]),)),
    M("pixel_shuffle", "PixelShuffle", [2], inputs=(("n", [1, 4, 2, 2]),)),
    M("pixel_unshuffle", "PixelUnshuffle", [2], inputs=(("n", [1, 1, 4, 4]),)),
    M("upsample", "Upsample", [], {"scale_factor": Raw("std::vector<double>{2.0, 2.0}", "[2.0, 2.0]"),
                                   "mode": ":bilinear", "align_corners": True}, inputs=(("n", [1, 1, 2, 3]),)),
    M("upsample_size", "Upsample", [], {"size": Raw("std::vector<int64_t>{5}", "[5]"), "mode": ":linear"},
      inputs=(("n", [1, 1, 3]),)),
    M("l1_loss", "L1Loss", [], {"reduction": ":sum"}, inputs=loss2),
    M("mse_loss", "MSELoss", [":none"], inputs=loss2),
    M("smooth_l1_loss", "SmoothL1Loss", [], {"beta": 0.5}, inputs=loss2),
    M("huber_loss", "HuberLoss", [], {"delta": 0.5}, inputs=loss2),
    M("bce_loss", "BCELoss", [], inputs=(("u", [3, 4]), ("u", [3, 4]))),
    M("bce_with_logits_loss", "BCEWithLogitsLoss", [], {"pos_weight": Raw("torch::full({4}, 2.0)", "T.full([4], 2.0)")},
      inputs=(("n", [3, 4]), ("u", [3, 4]))),
    M("kl_div_loss", "KLDivLoss", [":batchmean"], {"log_target": True}, inputs=loss2),
    M("cross_entropy_loss", "CrossEntropyLoss", [], {"label_smoothing": 0.1}, inputs=(("n", [3, 4]), ("l", [1, 0, 3]))),
    M("nll_loss", "NLLLoss", [], {"ignore_index": 1}, inputs=(("n", [3, 4]), ("l", [1, 0, 3]))),
    M("cosine_embedding_loss", "CosineEmbeddingLoss", [], {"margin": 0.2},
      inputs=(("n", [3, 4]), ("n", [3, 4]), ("f", [1.0, -1.0, 1.0]))),
    M("hinge_embedding_loss", "HingeEmbeddingLoss", [], {"margin": 0.5},
      inputs=(("n", [3]), ("f", [1.0, -1.0, 1.0]))),
    M("margin_ranking_loss", "MarginRankingLoss", [], {"margin": 0.1},
      inputs=(("n", [3]), ("n", [3]), ("f", [1.0, -1.0, 1.0]))),
    M("multilabel_margin_loss", "MultiLabelMarginLoss", [],
      inputs=(("n", [2, 4]), ("l", [[3, 0, -1, 1], [0, 1, 2, 3]]))),
    M("multilabel_soft_margin_loss", "MultiLabelSoftMarginLoss", [],
      inputs=(("n", [2, 4]), ("f", [[0.0, 1.0, 0.0, 1.0], [1.0, 0.0, 0.0, 1.0]]))),
    M("multi_margin_loss", "MultiMarginLoss", [], {"p": 2, "margin": 0.5}, inputs=(("n", [3, 4]), ("l", [1, 0, 3]))),
    M("poisson_nll_loss", "PoissonNLLLoss", [], {"full": True, "log_input": False}, inputs=(("u", [3, 4]), ("u", [3, 4]))),
    M("soft_margin_loss", "SoftMarginLoss", [], inputs=(("n", [3]), ("f", [1.0, -1.0, 1.0]))),
    M("triplet_margin_loss", "TripletMarginLoss", [], {"swap": True, "margin": 0.5},
      inputs=(("n", [3, 4]), ("n", [3, 4]), ("n", [3, 4]))),
    M("triplet_margin_with_distance_loss", "TripletMarginWithDistanceLoss", [], {"margin": 0.3},
      inputs=(("n", [3, 4]), ("n", [3, 4]), ("n", [3, 4]))),
    M("ctc_loss", "CTCLoss", [], {"zero_infinity": True},
      inputs=(("n", [5, 1, 3]), ("l", [[1, 2]]), ("l", [5]), ("l", [2]))),
    # The constructor creates both layers of a tail projection as arguments of one call, so the order in which
    # they draw their weights depends on the compiler (x86_64 and aarch64 differ); reset_parameters is ordered.
    M("adaptive_log_softmax", "AdaptiveLogSoftmaxWithLoss", [16, 10, [4, 8]], {"div_value": 2.0},
      inputs=(("n", [3, 16]), ("l", [1, 5, 9])), modes=("train", "reset")),
    M("rnn", "RNN", [3, 4], {"num_layers": 2, "nonlinearity": ":relu"}, inputs=(("n", [5, 2, 3]),)),
    M("lstm", "LSTM", [3, 4], {"bidirectional": True}, inputs=(("n", [5, 2, 3]),)),
    M("lstm_proj", "LSTM", [3, 4], {"proj_size": 2, "batch_first": True}, inputs=(("n", [2, 5, 3]),)),
    M("gru", "GRU", [3, 4], {"batch_first": True, "bias": False}, inputs=(("n", [2, 5, 3]),)),
    M("rnn_cell", "RNNCell", [3, 4], {"nonlinearity": ":relu"}, inputs=n23),
    M("lstm_cell", "LSTMCell", [3, 4], inputs=n23), M("gru_cell", "GRUCell", [3, 4], inputs=n23),
    M("multihead_attention", "MultiheadAttention", [4, 2], {"dropout": 0.0, "add_bias_kv": True},
      inputs=(("n", [3, 1, 4]), ("n", [3, 1, 4]), ("n", [3, 1, 4]))),
    M("transformer_encoder_layer", "TransformerEncoderLayer", [4, 2], {"dropout": 0.0, "dim_feedforward": 8},
      inputs=(("n", [3, 1, 4]),)),
    M("transformer_decoder_layer", "TransformerDecoderLayer", [4, 2],
      {"dropout": 0.0, "dim_feedforward": 8, "activation": ":gelu"}, inputs=(("n", [2, 1, 4]), ("n", [3, 1, 4]))),
    M("transformer_encoder", "TransformerEncoder", [TEL, 2], inputs=(("n", [3, 1, 4]),)),
    M("transformer_decoder", "TransformerDecoder", [TDL, 2], inputs=(("n", [2, 1, 4]), ("n", [3, 1, 4]))),
    M("transformer", "Transformer", [4, 2, 1, 1], {"dropout": 0.0, "dim_feedforward": 8},
      inputs=(("n", [3, 1, 4]), ("n", [2, 1, 4]))),
]


def tensor_input(spec, index):
    kind = spec[0]
    if kind == "n":
        return (f"torch::randn({cpp_lit(spec[1])}).requires_grad_()", f"T.randn({rb_lit(spec[1])}).requires_grad_")
    if kind == "u":
        return (f"(torch::rand({cpp_lit(spec[1])}) * 0.8 + 0.1).detach().requires_grad_()",
                f"T.rand({rb_lit(spec[1])}).mul(0.8).add(0.1).detach.requires_grad_")
    if kind == "f":
        return (f"tensor_of({nested(spec[1])}, torch::kFloat)", f"T.tensor({rb_lit(spec[1])}, dtype: :float32)")
    return (f"tensor_of({nested(spec[1])}, torch::kLong)", f"T.tensor({rb_lit(spec[1])}, dtype: :int64)")


def nested(values):
    """Flat C++ vector and shape for tensor_of(values, shape...)."""
    shape, flat = [], values
    while isinstance(flat, list):
        shape.append(len(flat))
        flat = flat[0] if flat else 0
    items = []

    def walk(v):
        if isinstance(v, list):
            for x in v:
                walk(x)
        else:
            items.append(float(v))
    walk(values)
    return "std::vector<double>{" + ", ".join(repr(x) for x in items) + "}, std::vector<int64_t>{" + \
        ", ".join(str(s) for s in shape) + "}"


def cpp_ctor(mod):
    impl = f"torch::nn::{mod['cls']}Impl"
    if mod["args"] is None:
        return f"std::make_shared<{impl}>()"
    opts = f"torch::nn::{mod['cls']}Options({', '.join(cpp_lit(a) for a in mod['args'])})"
    if not mod["args"]:
        opts = f"torch::nn::{mod['cls']}Options()"
    for key, value in mod["sets"].items():
        opts += f".{key}({cpp_lit(value)})"
    return f"std::make_shared<{impl}>({opts})"


def rb_ctor(mod):
    impl = f"N::{mod['cls']}Impl"
    if mod["args"] is None:
        return f"{impl}.new"
    opts = f"N::{mod['cls']}Options.new({', '.join(rb_lit(a) for a in mod['args'])})"
    for key, value in mod["sets"].items():
        opts += f".{key}({rb_lit(value)})"
    return f"{impl}.new({opts})"


def render_module_cpp(mod):
    inputs = [tensor_input(spec, i) for i, spec in enumerate(mod["inputs"])]
    lines = [f"    case_(\"module_{mod['name']}\", [] {{", "        torch::manual_seed(0);",
             f"        auto m = {cpp_ctor(mod)};"]
    if "reset" in mod["modes"]:
        lines += ["        torch::manual_seed(0);", "        m->reset_parameters();"]
    for i, (cpp, _) in enumerate(inputs):
        lines.append(f"        auto x{i} = {cpp};")
    args = ", ".join(f"x{i}" for i in range(len(inputs)))
    lines += [f"        std::vector<torch::Tensor> xs{{{args}}};",
              "        std::vector<std::string> items{show(pretty(*m)), params(*m)};",
              f"        auto out = m->forward({args});",
              "        items.push_back(show(out));",
              "        backward(collect(out));",
              "        items.push_back(grads(xs, *m));"]
    if "eval" in mod["modes"]:
        lines += ["        m->eval();", "        { torch::NoGradGuard guard;",
                  f"          items.push_back(show(m->forward({args}))); }}"]
    lines += ["        auto copy = std::dynamic_pointer_cast<decltype(m)::element_type>(m->clone());",
              "        items.push_back(cloned(*m, *copy));",
              "        m->to(torch::kFloat64);",
              "        { torch::NoGradGuard guard;",
              "          std::vector<torch::Tensor> ys;",
              "          for (auto& x : xs) ys.push_back(x.is_floating_point() ? x.detach().to(torch::kFloat64) : x);",
              f"          items.push_back(show(m->forward({', '.join(f'ys[{i}]' for i in range(len(inputs)))}))); }}",
              "        return list(items);", "    });"]
    return "\n".join(lines)


def render_module_rb(mod):
    inputs = [tensor_input(spec, i)[1] for i, spec in enumerate(mod["inputs"])]
    build = rb_ctor(mod)
    if "reset" in mod["modes"]:
        build = f"m = {build}; T.manual_seed(0); m.reset_parameters; m"
    return (f"    'module_{mod['name']}' => -> {{ layer_case(-> {{ {build} }}, "
            f"-> {{ [{', '.join(inputs)}] }}, eval: {str('eval' in mod['modes']).lower()}) }},")


# ---------------------------------------------------------------------------------------------
# Functional and other cases: (name, C++ body returning std::string, Ruby expression)

FUNCTIONAL = [
    ("conv2d", "auto x = torch::randn({1, 2, 5, 5}).requires_grad_(); auto w = torch::randn({3, 2, 3, 3}).requires_grad_();"
     " return fcase({x, w}, F::conv2d(x, w, F::Conv2dFuncOptions().stride(2).padding(1)));",
     "x = T.randn([1, 2, 5, 5]).requires_grad_; w = T.randn([3, 2, 3, 3]).requires_grad_; "
     "fcase([x, w], F.conv2d(x, w, F::Conv2dFuncOptions.new.stride(2).padding(1)))"),
    ("conv_transpose1d", "auto x = torch::randn({1, 2, 4}).requires_grad_(); auto w = torch::randn({2, 3, 3}).requires_grad_();"
     " return fcase({x, w}, F::conv_transpose1d(x, w, F::ConvTranspose1dFuncOptions().stride(2).output_padding(1)));",
     "x = T.randn([1, 2, 4]).requires_grad_; w = T.randn([2, 3, 3]).requires_grad_; "
     "fcase([x, w], F.conv_transpose1d(x, w, F::ConvTranspose1dFuncOptions.new.stride(2).output_padding(1)))"),
    ("max_pool2d_with_indices", "auto x = torch::randn({1, 1, 4, 4}).requires_grad_();"
     " return fcase({x}, F::max_pool2d_with_indices(x, F::MaxPool2dFuncOptions(2)));",
     "x = T.randn([1, 1, 4, 4]).requires_grad_; fcase([x], F.max_pool2d_with_indices(x, F::MaxPool2dFuncOptions.new(2)))"),
    ("adaptive_max_pool2d_with_indices", "auto x = torch::randn({1, 1, 5, 4}).requires_grad_();"
     " return fcase({x}, F::adaptive_max_pool2d_with_indices(x, F::AdaptiveMaxPool2dFuncOptions({2, c10::nullopt})));",
     "x = T.randn([1, 1, 5, 4]).requires_grad_; "
     "fcase([x], F.adaptive_max_pool2d_with_indices(x, F::AdaptiveMaxPool2dFuncOptions.new([2, nil])))"),
    ("adaptive_max_pool1d_with_indices", "auto x = torch::randn({1, 2, 7}).requires_grad_();"
     " return fcase({x}, F::adaptive_max_pool1d_with_indices(x, F::AdaptiveMaxPool1dFuncOptions(3)));",
     "x = T.randn([1, 2, 7]).requires_grad_; fcase([x], F.adaptive_max_pool1d_with_indices(x, 3))"),
    ("adaptive_max_pool3d_with_indices", "auto x = torch::randn({1, 1, 3, 4, 5}).requires_grad_();"
     " return fcase({x}, F::adaptive_max_pool3d_with_indices(x, F::AdaptiveMaxPool3dFuncOptions(2)));",
     "x = T.randn([1, 1, 3, 4, 5]).requires_grad_; "
     "fcase([x], F.adaptive_max_pool3d_with_indices(x, F::AdaptiveMaxPool3dFuncOptions.new(2)))"),
    ("fractional_max_pool2d_with_indices", "auto x = torch::randn({1, 1, 5, 5}).requires_grad_();"
     " return fcase({x}, F::fractional_max_pool2d_with_indices(x, F::FractionalMaxPool2dFuncOptions(2).output_size(3)));",
     "x = T.randn([1, 1, 5, 5]).requires_grad_; "
     "fcase([x], F.fractional_max_pool2d_with_indices(x, F::FractionalMaxPool2dFuncOptions.new(2).output_size(3)))"),
    ("fractional_max_pool3d_with_indices", "auto x = torch::randn({1, 1, 5, 5, 5}).requires_grad_();"
     " return fcase({x}, F::fractional_max_pool3d_with_indices(x, F::FractionalMaxPool3dFuncOptions(2).output_ratio(0.5)));",
     "x = T.randn([1, 1, 5, 5, 5]).requires_grad_; "
     "fcase([x], F.fractional_max_pool3d_with_indices(x, 2, output_ratio: 0.5))"),
    ("interpolate", "auto x = torch::randn({1, 1, 2, 3}).requires_grad_(); return fcase({x}, F::interpolate(x, "
     "F::InterpolateFuncOptions().size(std::vector<int64_t>{4, 5}).mode(torch::kBicubic).align_corners(false)));",
     "x = T.randn([1, 1, 2, 3]).requires_grad_; "
     "fcase([x], F.interpolate(x, F::InterpolateFuncOptions.new.size([4, 5]).mode(:bicubic).align_corners(false)))"),
    ("grid_sample", "auto x = torch::randn({1, 1, 3, 3}).requires_grad_(); auto g = (torch::rand({1, 2, 2, 2}) * 2 - 1).requires_grad_();"
     " return fcase({x, g}, F::grid_sample(x, g, F::GridSampleFuncOptions().mode(torch::kNearest).padding_mode(torch::kBorder).align_corners(true)));",
     "x = T.randn([1, 1, 3, 3]).requires_grad_; g = T.rand([1, 2, 2, 2]).mul(2).sub(1).requires_grad_; "
     "fcase([x, g], F.grid_sample(x, g, F::GridSampleFuncOptions.new.mode(:nearest).padding_mode(:border).align_corners(true)))"),
    ("pad", "auto x = torch::randn({1, 2, 4}).requires_grad_();"
     " return fcase({x}, F::pad(x, F::PadFuncOptions({2, 1}).mode(torch::kReflect)));",
     "x = T.randn([1, 2, 4]).requires_grad_; fcase([x], F.pad(x, F::PadFuncOptions.new([2, 1]).mode(:reflect)))"),
    ("normalize", "auto x = torch::randn({3, 4}).requires_grad_();"
     " return fcase({x}, F::normalize(x, F::NormalizeFuncOptions().p(1).dim(0).eps(1e-3)));",
     "x = T.randn([3, 4]).requires_grad_; fcase([x], F.normalize(x, F::NormalizeFuncOptions.new.p(1).dim(0).eps(1e-3)))"),
    ("layer_norm", "auto x = torch::randn({2, 4}).requires_grad_(); auto w = torch::randn({4}).requires_grad_();"
     " return fcase({x, w}, F::layer_norm(x, F::LayerNormFuncOptions({4}).weight(w)));",
     "x = T.randn([2, 4]).requires_grad_; w = T.randn([4]).requires_grad_; "
     "fcase([x, w], F.layer_norm(x, F::LayerNormFuncOptions.new([4]).weight(w)))"),
    ("group_norm", "auto x = torch::randn({2, 4, 3}).requires_grad_();"
     " return fcase({x}, F::group_norm(x, F::GroupNormFuncOptions(2).eps(1e-3)));",
     "x = T.randn([2, 4, 3]).requires_grad_; fcase([x], F.group_norm(x, F::GroupNormFuncOptions.new(2).eps(1e-3)))"),
    ("batch_norm", "auto x = torch::randn({4, 3}).requires_grad_(); auto mean = torch::zeros({3}); auto var = torch::ones({3});"
     " auto out = F::batch_norm(x, mean, var, F::BatchNormFuncOptions().training(true).momentum(0.5));"
     " return list({fcase({x}, out), show(mean), show(var)});",
     "x = T.randn([4, 3]).requires_grad_; mean = T.zeros([3]); var = T.ones([3]); "
     "out = F.batch_norm(x, mean, var, F::BatchNormFuncOptions.new.training(true).momentum(0.5)); "
     "[fcase([x], out), norm(mean), norm(var)]"),
    ("instance_norm", "auto x = torch::randn({2, 3, 4}).requires_grad_();"
     " return fcase({x}, F::instance_norm(x, F::InstanceNormFuncOptions().eps(1e-3)));",
     "x = T.randn([2, 3, 4]).requires_grad_; fcase([x], F.instance_norm(x, F::InstanceNormFuncOptions.new.eps(1e-3)))"),
    ("embedding", "auto w = torch::randn({5, 3}).requires_grad_(); auto i = torch::tensor({0, 2, 4}, torch::kLong);"
     " return fcase({w}, F::embedding(i, w, F::EmbeddingFuncOptions().padding_idx(2)));",
     "w = T.randn([5, 3]).requires_grad_; i = T.tensor([0, 2, 4], dtype: :int64); "
     "fcase([w], F.embedding(i, w, F::EmbeddingFuncOptions.new.padding_idx(2)))"),
    ("embedding_bag", "auto w = torch::randn({5, 3}).requires_grad_(); auto i = torch::tensor({0, 2, 4, 1}, torch::kLong);"
     " return fcase({w}, F::embedding_bag(i, w, F::EmbeddingBagFuncOptions().offsets(torch::tensor({0, 1}, torch::kLong)).mode(torch::kMean)));",
     "w = T.randn([5, 3]).requires_grad_; i = T.tensor([0, 2, 4, 1], dtype: :int64); "
     "fcase([w], F.embedding_bag(i, w, F::EmbeddingBagFuncOptions.new.offsets(T.tensor([0, 1], dtype: :int64)).mode(:mean)))"),
    ("dropout", "auto x = torch::randn({4, 5}).requires_grad_();"
     " return fcase({x}, F::dropout(x, F::DropoutFuncOptions().p(0.3).training(true)));",
     "x = T.randn([4, 5]).requires_grad_; fcase([x], F.dropout(x, F::DropoutFuncOptions.new.p(0.3).training(true)))"),
    ("alpha_dropout", "auto x = torch::randn({4, 5}).requires_grad_();"
     " return fcase({x}, F::alpha_dropout(x, F::AlphaDropoutFuncOptions().p(0.3).training(true)));",
     "x = T.randn([4, 5]).requires_grad_; fcase([x], F.alpha_dropout(x, F::AlphaDropoutFuncOptions.new.p(0.3).training(true)))"),
    ("gumbel_softmax", "auto x = torch::randn({2, 5}).requires_grad_();"
     " return fcase({x}, F::gumbel_softmax(x, F::GumbelSoftmaxFuncOptions().tau(0.5).hard(true)));",
     "x = T.randn([2, 5]).requires_grad_; fcase([x], F.gumbel_softmax(x, F::GumbelSoftmaxFuncOptions.new.tau(0.5).hard(true)))"),
    ("softmax_dtype", "auto x = torch::randn({2, 5}).requires_grad_();"
     " return fcase({x}, F::softmax(x, F::SoftmaxFuncOptions(1).dtype(torch::kFloat64)));",
     "x = T.randn([2, 5]).requires_grad_; fcase([x], F.softmax(x, F::SoftmaxFuncOptions.new(1).dtype(:float64)))"),
    ("rrelu", "auto x = torch::randn({2, 5}).requires_grad_();"
     " return fcase({x}, F::rrelu(x, F::RReLUFuncOptions().lower(0.2).upper(0.4).training(true)));",
     "x = T.randn([2, 5]).requires_grad_; fcase([x], F.rrelu(x, F::RReLUFuncOptions.new.lower(0.2).upper(0.4).training(true)))"),
    ("max_unpool2d", "auto x = torch::randn({1, 1, 2, 2}).requires_grad_(); auto i = torch::tensor({0, 3, 8, 15}, torch::kLong).reshape({1, 1, 2, 2});"
     " return fcase({x}, F::max_unpool2d(x, i, F::MaxUnpool2dFuncOptions(2).output_size(std::vector<int64_t>{4, 4})));",
     "x = T.randn([1, 1, 2, 2]).requires_grad_; i = T.tensor([0, 3, 8, 15], dtype: :int64).reshape([1, 1, 2, 2]); "
     "fcase([x], F.max_unpool2d(x, i, F::MaxUnpool2dFuncOptions.new(2).output_size([4, 4])))"),
    ("fold_unfold", "auto x = torch::randn({1, 1, 4, 4}).requires_grad_(); auto u = F::unfold(x, F::UnfoldFuncOptions(2).stride(2));"
     " return fcase({x}, F::fold(u, F::FoldFuncOptions({4, 4}, {2, 2}).stride(2)));",
     "x = T.randn([1, 1, 4, 4]).requires_grad_; u = F.unfold(x, F::UnfoldFuncOptions.new(2).stride(2)); "
     "fcase([x], F.fold(u, F::FoldFuncOptions.new([4, 4], [2, 2]).stride(2)))"),
    ("cross_entropy", "auto x = torch::randn({3, 4}).requires_grad_(); auto t = torch::tensor({1, 0, 3}, torch::kLong);"
     " return fcase({x}, F::cross_entropy(x, t, F::CrossEntropyFuncOptions().reduction(torch::kSum).ignore_index(0)));",
     "x = T.randn([3, 4]).requires_grad_; t = T.tensor([1, 0, 3], dtype: :int64); "
     "fcase([x], F.cross_entropy(x, t, F::CrossEntropyFuncOptions.new.reduction(:sum).ignore_index(0)))"),
    ("smooth_l1_loss_beta", "auto x = torch::randn({3, 4}).requires_grad_(); auto t = torch::randn({3, 4});"
     " return fcase({x}, F::smooth_l1_loss(x, t, F::SmoothL1LossFuncOptions(torch::kSum), 0.3));",
     "x = T.randn([3, 4]).requires_grad_; t = T.randn([3, 4]); "
     "fcase([x], F.smooth_l1_loss(x, t, F::SmoothL1LossFuncOptions.new(:sum), 0.3))"),
    ("private_smooth_l1_loss", "auto x = torch::randn({3}).requires_grad_(); auto t = torch::randn({3});"
     " return fcase({x}, F::_smooth_l1_loss(x, t, 0.4));",
     "x = T.randn([3]).requires_grad_; t = T.randn([3]); fcase([x], F._smooth_l1_loss(x, t, 0.4))"),
    ("triplet_distance", "auto a = torch::randn({3, 4}).requires_grad_(); auto p = torch::randn({3, 4}); auto n = torch::randn({3, 4});"
     " auto fn = [](const torch::Tensor& x, const torch::Tensor& y) { return (x - y).abs().sum(1); };"
     " return fcase({a}, F::triplet_margin_with_distance_loss(a, p, n, F::TripletMarginWithDistanceLossFuncOptions().distance_function(fn).margin(0.7)));",
     "a = T.randn([3, 4]).requires_grad_; p = T.randn([3, 4]); n = T.randn([3, 4]); "
     "fn = ->(x, y) { x.sub(y).abs.sum([1]) }; "
     "fcase([a], F.triplet_margin_with_distance_loss(a, p, n, F::TripletMarginWithDistanceLossFuncOptions.new.distance_function(fn).margin(0.7)))"),
    ("multi_head_attention_forward",
     "auto q = torch::randn({3, 1, 4}).requires_grad_(); auto w = torch::randn({12, 4}); auto b = torch::zeros({12});"
     " auto ow = torch::randn({4, 4}); auto ob = torch::zeros({4});"
     " auto o = F::MultiheadAttentionForwardFuncOptions(4, 2, w, b, torch::Tensor(), torch::Tensor(), false, 0.0, ow, ob).training(false);"
     " return fcase({q}, F::multi_head_attention_forward(q, q, q, o));",
     "q = T.randn([3, 1, 4]).requires_grad_; w = T.randn([12, 4]); b = T.zeros([12]); ow = T.randn([4, 4]); ob = T.zeros([4]); "
     "o = F::MultiheadAttentionForwardFuncOptions.new(4, 2, w, b, nil, nil, false, 0.0, ow, ob).training(false); "
     "fcase([q], F.multi_head_attention_forward(q, q, q, o))"),
    ("interp_output_size", "auto x = torch::randn({1, 1, 3, 5});"
     " return show(F::_interp_output_size(2, std::make_tuple(x, std::optional<std::vector<int64_t>>(), "
     "std::optional<std::vector<double>>(std::vector<double>{1.5, 2.0}), std::optional<bool>())));",
     "x = T.randn([1, 1, 3, 5]); F._interp_output_size(2, [x, nil, [1.5, 2.0], nil])"),
    ("unpool_output_size", "auto x = torch::randn({1, 1, 3, 3});"
     " return show(F::_unpool_output_size(x, {2, 2}, {2, 2}, {1, 0}, std::nullopt));",
     "x = T.randn([1, 1, 3, 3]); F._unpool_output_size(x, [2, 2], [2, 2], [1, 0], nil)"),
    ("one_hot_pdist", "auto i = torch::tensor({0, 2}, torch::kLong); auto x = torch::randn({3, 2}).requires_grad_();"
     " return list({show(F::one_hot(i, 4)), fcase({x}, F::pdist(x, 1.0))});",
     "i = T.tensor([0, 2], dtype: :int64); x = T.randn([3, 2]).requires_grad_; [norm(F.one_hot(i, 4)), fcase([x], F.pdist(x, 1.0))]"),
]

OTHER = [
    ("sequential_named",
     "torch::manual_seed(0); auto s = torch::nn::Sequential({{\"lin\", torch::nn::Linear(3, 2)}, {\"act\", torch::nn::Tanh()}});"
     " s->push_back(\"out\", torch::nn::Linear(2, 1)); auto x = torch::randn({2, 3});"
     " std::vector<std::string> keys; for (auto& c : s->named_children()) keys.push_back(show(c.key()));"
     " return list({list(keys), show((int64_t)s->size()), show(s->forward(x)), show(pretty(*s))});",
     "T.manual_seed(0); s = N::Sequential.new([['lin', N::LinearImpl.new(3, 2)], N::NamedAnyModule.new('act', N::TanhImpl.new)]); "
     "s.push_back('out', N::LinearImpl.new(2, 1)); x = T.randn([2, 3]); "
     "[s.named_children.keys, s.size, norm(s.forward(x)), s.pretty_print]"),
    ("module_list",
     "auto l = torch::nn::ModuleList(torch::nn::Linear(2, 2), torch::nn::ReLU()); l->insert(1, torch::nn::Tanh());"
     " l->push_back(torch::nn::Sigmoid()); std::vector<std::string> names; for (auto& m : *l) names.push_back(show(m->name()));"
     " return list({show((int64_t)l->size()), list(names), show(l->ptr(1)->name()), show(pretty(*l))});",
     "l = N::ModuleListImpl.new(N::LinearImpl.new(2, 2), N::ReLUImpl.new); l.insert(1, N::TanhImpl.new); "
     "l.push_back(N::SigmoidImpl.new); [l.size, l.begin.map(&:name), l.ptr(1).name, l.pretty_print]"),
    ("module_dict",
     "torch::OrderedDict<std::string, std::shared_ptr<torch::nn::Module>> d; d.insert(\"a\", torch::nn::Linear(2, 2).ptr());"
     " auto md = torch::nn::ModuleDict(d); md->update(std::vector<std::pair<std::string, std::shared_ptr<torch::nn::Module>>>{{\"b\", torch::nn::ReLU().ptr()}});"
     " auto popped = md->pop(\"a\"); std::vector<std::string> keys; for (auto& k : md->keys()) keys.push_back(show(k));"
     " return list({list(keys), show(popped->name()), show(md->contains(\"b\")), show((int64_t)md->size()), show(pretty(*md))});",
     "md = N::ModuleDictImpl.new({ 'a' => N::LinearImpl.new(2, 2) }); md.update([['b', N::ReLUImpl.new]]); "
     "popped = md.pop('a'); [md.keys, popped.name, md.contains('b'), md.size, md.pretty_print]"),
    ("parameter_dict",
     "torch::nn::ParameterDict p; p->insert(\"w\", torch::ones({2})); p->insert(\"v\", torch::zeros({1}));"
     " auto popped = p->pop(\"w\"); std::vector<std::string> keys; for (auto& k : p->keys()) keys.push_back(show(k));"
     " return list({list(keys), show(popped), show(p->contains(\"v\")), show((int64_t)p->size()), show(pretty(*p))});",
     "p = N::ParameterDictImpl.new; p.insert('w', T.ones([2])); p.insert('v', T.zeros([1])); popped = p.pop('w'); "
     "[p.keys, norm(popped), p.contains('v'), p.size, p.pretty_print]"),
    ("register_and_modes",
     "auto m = std::make_shared<torch::nn::Module>(\"Net\"); m->register_parameter(\"w\", torch::ones({2}));"
     " m->register_buffer(\"b\", torch::zeros({1})); m->register_module(\"lin\", torch::nn::Linear(2, 1)); m->eval();"
     " std::vector<std::string> keys; for (auto& k : m->named_parameters().keys()) keys.push_back(show(k));"
     " std::vector<std::string> buffers; for (auto& k : m->named_buffers().keys()) buffers.push_back(show(k));"
     " std::vector<std::string> mods; for (auto& k : m->named_modules().keys()) mods.push_back(show(k));"
     " return list({list(keys), list(buffers), list(mods), show(m->is_training()), show(m->children()[0]->is_training()), show(m->name())});",
     "m = N::Module.new('Net'); m.register_parameter('w', T.ones([2])); m.register_buffer('b', T.zeros([1])); "
     "m.register_module('lin', N::LinearImpl.new(2, 1)); m.eval; "
     "[m.named_parameters.keys, m.named_buffers.keys, m.named_modules.keys, m.is_training, m.children[0].is_training, m.name]"),
    ("init_functions",
     "torch::manual_seed(0); auto w = torch::empty({3, 4}); torch::nn::init::kaiming_uniform_(w, 0.1, torch::kFanOut, torch::kReLU);"
     " auto o = torch::empty({3, 3}); torch::nn::init::orthogonal_(o, 2.0); auto x = torch::empty({2, 5}); torch::nn::init::xavier_normal_(x, 0.5);"
     " auto [fi, fo] = torch::nn::init::_calculate_fan_in_and_fan_out(torch::empty({4, 3, 2}));"
     " return list({show(w), show(o), show(x), show(torch::nn::init::calculate_gain(torch::kLeakyReLU, 0.2)), list({show(fi), show(fo)})});",
     "T.manual_seed(0); w = T.empty([3, 4]); N::Init.kaiming_uniform_(w, 0.1, 'fan_out', 'relu'); "
     "o = T.empty([3, 3]); N::Init.orthogonal_(o, 2.0); x = T.empty([2, 5]); N::Init.xavier_normal_(x, 0.5); "
     "[norm(w), norm(o), norm(x), N::Init.calculate_gain('leaky_relu', 0.2), N::Init._calculate_fan_in_and_fan_out(T.empty([4, 3, 2]))]"),
    ("clip_and_vector",
     "torch::manual_seed(0); auto l = torch::nn::Linear(3, 2); l(torch::randn({4, 3})).sum().backward();"
     " auto total = torch::nn::utils::clip_grad_norm_(l->parameters(), 0.5, 1.0);"
     " auto v = torch::nn::utils::parameters_to_vector(l->parameters()); torch::nn::utils::vector_to_parameters(v * 2, l->parameters());"
     " return list({show(total), show(l->weight.grad()), show(v), show(l->weight)});",
     "T.manual_seed(0); l = N::LinearImpl.new(3, 2); l.forward(T.randn([4, 3])).sum.backward; "
     "total = N::Utils.clip_grad_norm_(l.parameters, 0.5, 1.0); v = N::Utils.parameters_to_vector(l.parameters); "
     "N::Utils.vector_to_parameters(v.mul(2), l.parameters); [total, norm(l.parameters[0].grad), norm(v), norm(l.parameters[0])]"),
    ("rnn_utils",
     "auto a = torch::ones({3, 2}); auto b = torch::full({1, 2}, 2.0);"
     " auto padded = torch::nn::utils::rnn::pad_sequence({a, b}, true, -1.0);"
     " auto packed = torch::nn::utils::rnn::pack_sequence({a, b});"
     " auto [data, lengths] = torch::nn::utils::rnn::pad_packed_sequence(packed, false, 0.5);"
     " return list({show(padded), show(packed.data()), show(packed.batch_sizes()), show(data), show(lengths)});",
     "a = T.ones([3, 2]); b = T.full([1, 2], 2.0); padded = N::Utils::Rnn.pad_sequence([a, b], true, -1.0); "
     "packed = N::Utils::Rnn.pack_sequence([a, b]); data, lengths = N::Utils::Rnn.pad_packed_sequence(packed, false, 0.5); "
     "[norm(padded), norm(packed.data), norm(packed.batch_sizes), norm(data), norm(lengths)]"),
    ("module_errors",
     "auto l = torch::nn::Linear(3, 2); std::vector<std::string> items;"
     " try { l(torch::ones({2, 4})); } catch (const c10::Error& e) { items.push_back(error(e)); }"
     " try { torch::nn::Conv2d(torch::nn::Conv2dOptions(2, 3, 3).padding(torch::kSame).stride(2)); } catch (const c10::Error& e) { items.push_back(error(e)); }"
     " try { torch::nn::MultiheadAttention(5, 2); } catch (const c10::Error& e) { items.push_back(error(e)); }"
     " return list(items);",
     "l = N::LinearImpl.new(3, 2); "
     "[guarded { l.forward(T.ones([2, 4])) }, guarded { N::Conv2dImpl.new(N::Conv2dOptions.new(2, 3, 3).padding(:same).stride(2)) }, "
     "guarded { N::MultiheadAttentionImpl.new(5, 2) }]"),
    ("functional_module",
     "auto f = torch::nn::Functional(torch::relu); auto x = torch::randn({3});"
     " return list({show(f(x)), show(f->is_serializable()), show(pretty(*f))});",
     "f = N::FunctionalImpl.new { |t| T.relu(t) }; x = T.randn([3]); [norm(f.call(x)), f.is_serializable, f.pretty_print]"),
    ("embedding_from_pretrained",
     "auto w = torch::arange(6, torch::kFloat).reshape({3, 2});"
     " auto e = torch::nn::Embedding::from_pretrained(w, torch::nn::EmbeddingFromPretrainedOptions().freeze(false).padding_idx(1));"
     " auto b = torch::nn::EmbeddingBag::from_pretrained(w, torch::nn::EmbeddingBagFromPretrainedOptions().mode(torch::kMax));"
     " return list({show(e->weight.requires_grad()), show(e(torch::tensor({2, 1}, torch::kLong))), show(pretty(*e)),"
     " show(b(torch::tensor({{0, 2}}, torch::kLong)))});",
     "w = T.arange(6, dtype: :float32).reshape([3, 2]); "
     "e = N::Embedding.from_pretrained(w, N::EmbeddingFromPretrainedOptions.new.freeze_(false).padding_idx(1)); "
     "b = N::EmbeddingBag.from_pretrained(w, N::EmbeddingBagFromPretrainedOptions.new.mode(:max)); "
     "[e.parameters[0].requires_grad, norm(e.forward(T.tensor([2, 1], dtype: :int64))), e.pretty_print, "
     "norm(b.forward(T.tensor([[0, 2]], dtype: :int64)))]"),
    ("archive_roundtrip",
     "torch::manual_seed(0); auto a = torch::nn::Linear(3, 2); auto b = torch::nn::Linear(3, 2);"
     " torch::serialize::OutputArchive out; out << a; std::ostringstream stream; out.save_to(stream);"
     " torch::serialize::InputArchive in; std::istringstream input(stream.str()); in.load_from(input); in >> b;"
     " return list({show(torch::equal(a->weight, b->weight)), show(b->weight)});",
     "T.manual_seed(0); a = N::LinearImpl.new(3, 2); b = N::LinearImpl.new(3, 2); out = T::Serialize::OutputArchive.new; "
     "out << a; path = File.join(Dir.tmpdir, \"rbtorch_nn_#{Process.pid}.pt\"); out.save_to(path); "
     "input = T::Serialize::InputArchive.new; input.load_from(path); input >> b; File.delete(path); "
     "[T.equal(a.parameters[0], b.parameters[0]), norm(b.parameters[0])]"),
]

HEADER = r'''// LibTorch CPU results for test/nn_api_test.rb (stage 1.6, torch::nn). Generated by
// tools/nn_reference.py; each line holds a case name and the value in Ruby inspect notation.
// Errors are given as [:error, "first line of the message"]. Output: audit/nn-reference.tsv.
#include <torch/nn.h>
#include <torch/serialize.h>
#include <torch/nn/utils.h>
#include <charconv>
#include <functional>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

namespace F = torch::nn::functional;
using torch::ExpandingArray;
using torch::ExpandingArrayWithOptionalElem;

std::string show(bool v) { return v ? "true" : "false"; }
template<class T, std::enable_if_t<std::is_integral_v<T>, int> = 0> std::string show(T v) { return std::to_string(v); }
// Float#inspect: shortest digits, fixed notation for -4 < decimal exponent <= 16.
std::string show(double v) {
    if (std::isnan(v)) return "NaN";
    if (std::isinf(v)) return v > 0 ? "Infinity" : "-Infinity";
    if (v == 0) return std::signbit(v) ? "-0.0" : "0.0";
    char buffer[64];
    auto end = std::to_chars(buffer, buffer + sizeof(buffer), v, std::chars_format::scientific).ptr;
    std::string text(buffer, end), sign;
    if (text[0] == '-') { sign = "-"; text = text.substr(1); }
    auto e = text.find('e');
    int exponent = std::stoi(text.substr(e + 1));
    std::string digits = text.substr(0, 1) + (e > 2 ? text.substr(2, e - 2) : "");
    int point = exponent + 1;
    if (point > 0 && point <= 16) {
        if ((int)digits.size() <= point) return sign + digits + std::string(point - digits.size(), '0') + ".0";
        return sign + digits.substr(0, point) + "." + digits.substr(point);
    }
    if (point <= 0 && point > -4) return sign + "0." + std::string(-point, '0') + digits;
    char exp[16];
    snprintf(exp, sizeof(exp), "e%+03d", exponent);
    return sign + digits.substr(0, 1) + "." + (digits.size() > 1 ? digits.substr(1) : "0") + exp;
}
std::string show(float v) { return show(static_cast<double>(v)); }
std::string show(const std::string& v) {
    std::string text = "\"";
    for (char c : v) {
        if (c == '\n') text += "\\n";
        else if (c == '"' || c == '\\') text += std::string("\\") + c;
        else text += c;
    }
    return text + "\"";
}
std::string show(const char* v) { return show(std::string(v)); }
std::string list(const std::vector<std::string>& items) {
    std::string text = "[";
    for (size_t i = 0; i < items.size(); ++i) text += (i ? ", " : "") + items[i];
    return text + "]";
}
std::string label(std::string name) {
    name = name.substr(1);
    if (name == "NearestExact") return "nearest_exact";
    for (auto& c : name) c = std::tolower(c);
    return name;
}
std::string show(const torch::Tensor& t) {
    if (!t.defined()) return "nil";
    std::vector<std::string> sizes;
    for (auto s : t.sizes()) sizes.push_back(std::to_string(s));
    return list({list(sizes), show(t.detach().to(torch::kFloat64).sum().item<double>())});
}
std::string show(at::ScalarType type) {
    switch (type) {
    case torch::kFloat: return ":float32";
    case torch::kDouble: return ":float64";
    case torch::kLong: return ":int64";
    case torch::kInt: return ":int32";
    case torch::kHalf: return ":float16";
    case torch::kBFloat16: return ":bfloat16";
    default: return ":other";
    }
}
std::string show(const torch::nn::AnyModule& m) { return m.is_empty() ? "nil" : show(m.ptr()->name()); }
std::string show(const torch::nn::ASMoutput& r) { return list({show(r.output), show(r.loss)}); }
template<class T> std::string show(const std::optional<T>& v);
template<class T> std::string show(const std::vector<T>& v);
template<size_t N, class T> std::string show(const torch::ExpandingArray<N, T>& v);
template<size_t N, class T> std::string show(const torch::ExpandingArrayWithOptionalElem<N, T>& v);
template<class A, class B> std::string show(const std::pair<A, B>& v);
template<class... A> std::string show(const std::tuple<A...>& v);
template<class R, class... A> std::string show(const std::function<R(A...)>& f);
template<class... T> std::string show(const std::variant<T...>& v);
template<class T> std::string show(const std::optional<T>& v) { return v ? show(*v) : "nil"; }
template<class T> std::string show(const std::vector<T>& v) {
    std::vector<std::string> items;
    for (const auto& x : v) items.push_back(show(x));
    return list(items);
}
template<size_t N, class T> std::string show(const torch::ExpandingArray<N, T>& v) { return show(std::vector<T>((*v).begin(), (*v).end())); }
template<size_t N, class T> std::string show(const torch::ExpandingArrayWithOptionalElem<N, T>& v) {
    return show(std::vector<std::optional<T>>((*v).begin(), (*v).end()));
}
template<class A, class B> std::string show(const std::pair<A, B>& v) { return list({show(v.first), show(v.second)}); }
template<class... A> std::string show(const std::tuple<A...>& v) {
    return std::apply([](const auto&... x) { return list({show(x)...}); }, v);
}
template<class R, class... A> std::string show(const std::function<R(A...)>& f) { return f ? ":function" : "nil"; }
template<class T, class = void> struct is_tag : std::false_type {};
template<class T> struct is_tag<T, std::void_t<decltype(torch::enumtype::_compute_enum_name{}(std::declval<T&>()))>> : std::true_type {};
template<class T, std::enable_if_t<is_tag<T>::value, int> = 0> std::string show(const T& v) {
    return ":" + label(torch::enumtype::_compute_enum_name{}(v));
}
template<class... T> std::string show(const std::variant<T...>& v) {
    return std::visit([](const auto& x) { return show(x); }, v);
}
template<class M, std::enable_if_t<std::is_base_of_v<torch::nn::ModuleHolder<typename M::ContainedType>, M>, int> = 0>
std::string show(const M& m) { return m.is_empty() ? "nil" : show(m->name()); }

template<class T> T bump(const T& v) {
    if constexpr (std::is_same_v<T, bool>) return !v;
    else if constexpr (std::is_integral_v<T>) return v + 1;
    else if constexpr (std::is_floating_point_v<T>) return v * 2 + 0.25;
    else return v;
}
template<class T> std::optional<T> bump(const std::optional<T>& v) { return v ? std::optional<T>(bump(*v)) : v; }

torch::Tensor tensor_of(std::vector<double> values, std::vector<int64_t> shape, torch::ScalarType type) {
    return torch::tensor(values, torch::kFloat64).reshape(shape).to(type);
}
std::string pretty(const torch::nn::Module& m) { std::ostringstream s; m.pretty_print(s); return s.str(); }
std::string params(const torch::nn::Module& m) {
    std::vector<std::string> items;
    for (const auto& p : m.named_parameters()) items.push_back(list({show(p.key()), show(p.value())}));
    for (const auto& b : m.named_buffers()) items.push_back(list({show(b.key()), show(b.value())}));
    return list(items);
}
void tensors(const torch::Tensor& t, std::vector<torch::Tensor>& out) { out.push_back(t); }
void tensors(const torch::nn::ASMoutput& r, std::vector<torch::Tensor>& out) { out.push_back(r.output); }
template<class... A> void tensors(const std::tuple<A...>& v, std::vector<torch::Tensor>& out) {
    std::apply([&](const auto&... x) { (tensors(x, out), ...); }, v);
}
template<class T> std::vector<torch::Tensor> collect(const T& value) {
    std::vector<torch::Tensor> out;
    tensors(value, out);
    return out;
}
void backward(const std::vector<torch::Tensor>& outputs) {
    torch::Tensor total;
    for (const auto& t : outputs)
        if (t.defined() && t.requires_grad()) total = total.defined() ? total + t.sum() : t.sum();
    if (total.defined()) total.backward();
}
std::string grads(const std::vector<torch::Tensor>& xs, const torch::nn::Module& m) {
    std::vector<std::string> items;
    for (const auto& x : xs) items.push_back(x.requires_grad() ? show(x.grad()) : "nil");
    for (const auto& p : m.named_parameters()) items.push_back(show(p.value().grad()));
    return list(items);
}
std::string cloned(const torch::nn::Module& a, const torch::nn::Module& b) {
    std::vector<std::string> items;
    bool shared = false;
    auto pa = a.parameters(), pb = b.parameters();
    for (size_t i = 0; i < pb.size(); ++i) {
        items.push_back(show(pb[i]));
        shared = shared || pa[i].is_same(pb[i]);
    }
    return list({list(items), show(shared), show(b.is_training())});
}
std::string error(const c10::Error& e) {
    std::string text = e.what_without_backtrace();
    return list({":error", show(text.substr(0, text.find('\n')))});
}
template<class T> std::string fcase(std::vector<torch::Tensor> xs, const T& out) {
    auto outputs = collect(out);
    std::vector<std::string> shown;
    for (auto& t : outputs) shown.push_back(show(t));
    backward(outputs);
    std::vector<std::string> g;
    for (auto& x : xs) g.push_back(show(x.grad()));
    return list({list(shown), list(g)});
}

void case_(const char* name, const std::function<std::string()>& body) {
    std::string value;
    try {
        value = body();
    } catch (const c10::Error& e) {
        value = error(e);
    }
    std::cout << name << "\t" << value << "\n";
}

int main() {
    torch::set_num_threads(1);
'''

RUBY_HEADER = '''# frozen_string_literal: true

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
'''


def main():
    options = option_cases()
    cpp = [HEADER]
    rb = [RUBY_HEADER]
    for case in options:
        cpp.append(render_option_cpp(case))
        rb.append(render_option_rb(case))
    for mod in MODULES:
        cpp.append(render_module_cpp(mod))
        rb.append(render_module_rb(mod))
    for name, body, ruby in FUNCTIONAL:
        cpp.append(f"    case_(\"functional_{name}\", [] {{ torch::manual_seed(0); {body} }});")
        rb.append(f"    'functional_{name}' => -> {{ guarded {{ seeded {{ {ruby} }} }} }},")
    for name, body, ruby in OTHER:
        cpp.append(f"    case_(\"{name}\", [] {{ {body} }});")
        rb.append(f"    '{name}' => -> {{ guarded {{ {ruby} }} }},")
    cpp.append("}\n")
    rb.append("  }.freeze\nend\n")
    (ROOT / "tools/nn_reference.cpp").write_text("\n".join(cpp), encoding="utf-8")
    (ROOT / "test/nn_api_cases.rb").write_text("\n".join(rb), encoding="utf-8")
    print(f"options {len(options)}, modules {len(MODULES)}, functional {len(FUNCTIONAL)}, other {len(OTHER)}")


if __name__ == "__main__":
    os.environ.setdefault("LIBTORCH", "")
    main()
