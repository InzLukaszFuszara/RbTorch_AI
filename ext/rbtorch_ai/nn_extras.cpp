// Stage 1.6: torch::nn functions without a generated binding. Functions with a FuncOptions
// argument take the options object or the fields of its constructor; the result is the
// direct C++ call.
#include "modules.hpp"
#include <torch/nn/modules/_functions.h>
#include <c10/util/irange.h>
#include <torch/csrc/autograd/functions/utils.h>
#include <torch/nn/modules/utils.h>
#include <torch/nn/utils/convert_parameters.h>

// replicate and replicate_grad_edges of torch/nn/parallel/data_parallel.h (LibTorch v2.15.0, BSD-3-Clause),
// without the CUDA headers that file includes. replicate_grad_edges is the friend template of nn::Module.
namespace torch::nn {
namespace {
struct ReduceAdd : public autograd::Node {
  explicit ReduceAdd(const at::Device& destination_device)
      : destination_device_(destination_device) {};
  ~ReduceAdd() override = default;

  // NOLINTNEXTLINE(cppcoreguidelines-rvalue-reference-param-not-moved)
  autograd::variable_list apply(autograd::variable_list&& inputs) override {
    TORCH_CHECK(
        !torch::autograd::compute_requires_grad(inputs),
        "ReduceAdd can only be used during the backward pass of data parallel.");

    Tensor output = torch::zeros_like(inputs[0], {destination_device_});

    for (auto& input : inputs) {
      TORCH_CHECK(
          input.sizes() == inputs[0].sizes(),
          "All inputs of ReduceAdd must have the same size, but got ",
          input.sizes(),
          " and ",
          inputs[0].sizes());

      TORCH_CHECK(
          input.dtype() == inputs[0].dtype(),
          "All inputs of ReduceAdd must have the same dtype, but got ",
          input.dtype(),
          " and ",
          inputs[0].dtype());

      // TODO: use nccl reduce
      output.add_(input.to(destination_device_));
    }

    return {std::move(output)};
  }

 private:
  at::Device destination_device_;
};

} // namespace

template <typename ModuleType>
void replicate_grad_edges(
    const std::shared_ptr<Module>& module,
    const std::vector<std::shared_ptr<ModuleType>>& replicas,
    const std::vector<Device>& devices) {
  for (auto& parameter : module->named_parameters(/*recurse=*/false)) {
    auto grad_fn = c10::make_intrusive<ReduceAdd>((*parameter).device());
    grad_fn->set_next_edges(autograd::collect_next_edges(*parameter));

    for (const auto i : c10::irange(devices.size())) {
      autograd::set_history(replicas[i]->parameters_[parameter.key()], grad_fn);
    }
    autograd::fire_node_creation_hooks(grad_fn);
  }

  for (auto& buffer : module->named_buffers(/*recurse=*/false)) {
    if (buffer.value().requires_grad()) {
      auto grad_fn = c10::make_intrusive<ReduceAdd>((*buffer).device());
      grad_fn->set_next_edges(autograd::collect_next_edges(*buffer));

      for (const auto i : c10::irange(devices.size())) {
        autograd::set_history(replicas[i]->buffers_[buffer.key()], grad_fn);
      }
      autograd::fire_node_creation_hooks(grad_fn);
    }
  }

  for (auto& child : module->children_) {
    std::vector<std::shared_ptr<Module>> child_replicas;
    child_replicas.reserve(devices.size());
    for (auto& replica : replicas) {
      child_replicas.push_back(replica->children_[child.key()]);
    }

    // recursively set gradient edges for all children
    replicate_grad_edges(*child, child_replicas, devices);
  }
}

namespace parallel {

/// Replicates a module on the given list of devices.
/// A replica is created by calling `clone()` on the module. For this, the
/// module must inherit from `nn::Cloneable`, or define its own `clone()`
/// method, which is expected to perform a deep copy of the module.
template <typename ModuleType>
std::vector<std::shared_ptr<ModuleType>> replicate_module(
    const std::shared_ptr<ModuleType>& module,
    const std::vector<Device>& devices) {
  std::vector<std::shared_ptr<ModuleType>> replicas;
  replicas.reserve(devices.size());
  for (const auto& device : devices) {
    replicas.push_back(
        std::dynamic_pointer_cast<ModuleType>(module->clone(device)));
  }
  // Configure gradient edges to point from replica parameters to original
  // module parameters. See [Replicating Modules]
  replicate_grad_edges(module, replicas, devices);
  return replicas;
}


} // namespace parallel
} // namespace torch::nn

namespace rbtorch::layers {
namespace F = torch::nn::functional;

// torch::nn::functions::CrossMapLRN2d::forward and ::backward are not exported by libtorch_cpu.so:
// copied from torch/csrc/api/src/nn/modules/_functions.cpp of LibTorch v2.15.0 (BSD-3-Clause).
using torch::autograd::Variable;
using torch::autograd::AutogradContext;
using torch::nn::CrossMapLRN2dOptions;
struct CrossMapLRN2dFunction : torch::autograd::Function<CrossMapLRN2dFunction> {
    static torch::autograd::Variable forward(torch::autograd::AutogradContext* ctx,
                                             const torch::autograd::Variable& input,
                                             const torch::nn::CrossMapLRN2dOptions& options);
    static torch::autograd::variable_list backward(torch::autograd::AutogradContext* ctx,
                                                   torch::autograd::variable_list grad_outputs);
};

torch::autograd::Variable CrossMapLRN2dFunction::forward(
    torch::autograd::AutogradContext* ctx,
    const Variable& input,
    const CrossMapLRN2dOptions& options) {
  ctx->saved_data["size"] = options.size();
  ctx->saved_data["alpha"] = options.alpha();
  ctx->saved_data["beta"] = options.beta();
  ctx->saved_data["k"] = options.k();
  ctx->saved_data["scale"] = torch::Tensor();

  TORCH_CHECK(input.dim() == 4);

  ctx->saved_data["scale"] = ctx->saved_data["scale"].toTensor().defined()
      ? ctx->saved_data["scale"]
      : torch::empty({0}, input.options());

  torch::Tensor output = torch::empty({0}, input.options());

  int64_t channels = input.size(1);

  output.resize_as_(input);
  ctx->saved_data["scale"].toTensor().resize_as_(input);

  /// use output storage as temporary buffer
  auto input_square = output;
  torch::pow_out(input_square, input, 2);

  int64_t pre_pad =
      static_cast<int64_t>((ctx->saved_data["size"].toInt() - 1) / 2 + 1);
  int64_t pre_pad_crop = pre_pad > channels ? channels : pre_pad;

  auto scale_first = ctx->saved_data["scale"].toTensor().select(1, 0);
  scale_first.zero_();

  /// compute first feature map normalization
  for (const auto c : c10::irange(pre_pad_crop)) {
    scale_first.add_(input_square.select(1, c));
  }

  /// reuse computations for next feature maps normalization
  /// by adding the next feature map and removing the previous
  torch::Tensor scale_previous, scale_current, square_next, square_previous;

  for (const auto c : c10::irange(1, channels)) {
    scale_previous = ctx->saved_data["scale"].toTensor().select(1, c - 1);
    scale_current = ctx->saved_data["scale"].toTensor().select(1, c);
    scale_current.copy_(scale_previous);

    if (c < channels - pre_pad + 1) {
      square_next = input_square.select(1, c + pre_pad - 1);
      scale_current.add_(square_next, 1);
    }

    if (c > pre_pad) {
      square_previous = input_square.select(1, c - pre_pad);
      scale_current.add_(square_previous, -1);
    }
  }

  ctx->saved_data["scale"]
      .toTensor()
      .mul_(
          ctx->saved_data["alpha"].toDouble() /
          static_cast<double>(ctx->saved_data["size"].toInt()))
      .add_(ctx->saved_data["k"].toInt());

  torch::pow_out(
      output,
      ctx->saved_data["scale"].toTensor(),
      -ctx->saved_data["beta"].toDouble());
  output.mul_(input);

  ctx->save_for_backward({input, output});
  return output;
}

torch::autograd::variable_list CrossMapLRN2dFunction::backward(
    torch::autograd::AutogradContext* ctx,
    torch::autograd::variable_list grad_outputs) {
  auto const& grad_output = grad_outputs[0];
  auto input = ctx->get_saved_variables()[0];
  auto output = ctx->get_saved_variables()[1];
  auto grad_input = torch::empty({0}, grad_output.options());

  int64_t batch_size = input.size(0);
  int64_t channels = input.size(1);
  int64_t input_height = input.size(2);
  int64_t input_width = input.size(3);

  auto padded_ratio = torch::empty(
      {channels + ctx->saved_data["size"].toInt() - 1,
       input_height,
       input_width},
      input.options());
  auto accum_ratio = torch::empty({input_height, input_width}, input.options());
  double cache_ratio_value = 2 * ctx->saved_data["alpha"].toDouble() *
      ctx->saved_data["beta"].toDouble() /
      static_cast<double>(ctx->saved_data["size"].toInt());
  int64_t inversePrePad =
      (ctx->saved_data["size"].toInt() -
       (ctx->saved_data["size"].toInt() - 1) / 2);

  grad_input.resize_as_(input);
  torch::pow_out(
      grad_input,
      ctx->saved_data["scale"].toTensor(),
      -ctx->saved_data["beta"].toDouble())
      .mul_(grad_output);

  padded_ratio.zero_();
  auto padded_ratio_center = padded_ratio.narrow(0, inversePrePad, channels);

  for (const auto n : c10::irange(batch_size)) {
    torch::mul_out(padded_ratio_center, grad_output[n], output[n]);
    padded_ratio_center.div_(ctx->saved_data["scale"].toTensor()[n]);
    torch::sum_out(
        accum_ratio,
        padded_ratio.narrow(0, 0, ctx->saved_data["size"].toInt() - 1),
        0,
        /*keepdim=*/false);
    for (const auto c : c10::irange(channels)) {
      accum_ratio.add_(padded_ratio[c + ctx->saved_data["size"].toInt() - 1]);
      grad_input[n][c].addcmul_(input[n][c], accum_ratio, -cache_ratio_value);
      accum_ratio.add_(padded_ratio[c], -1);
    }
  }

  return torch::autograd::variable_list{
      grad_input, Variable(), Variable(), Variable(), Variable()};
}



namespace {
VALUE output(const std::vector<int64_t>& list) {
    VALUE array = rb_ary_new_capa(static_cast<long>(list.size()));
    for (auto value : list) rb_ary_push(array, LL2NUM(value));
    return array;
}
using layers::output;

Call call_args(int& argc, VALUE* argv) {
    VALUE kwargs = argc && rb_keyword_given_p() ? argv[--argc] : Qnil;
    return Call{{argc, argv, kwargs, NIL_P(kwargs) ? 0 : RHASH_SIZE(kwargs)}};
}

// Options object at a position or an object built from the first constructor field.
template<class O, class Field>
O options_at(Call& args, int index, const char* key) {
    if (auto given = args.options_object<O>(index)) return *given;
    return O(args.read<Field>(index, key));
}

template<class O, class Field, std::tuple<Tensor, Tensor> (*Fn)(const Tensor&, const O&)>
VALUE with_indices(int argc, VALUE* argv, VALUE) {
    return checked([&] {
        auto args = call_args(argc, argv);
        auto input = args.read<Tensor>(0, "input");
        auto options = options_at<O, Field>(args, 1, "output_size");
        args.check(2);
        return output(Fn(input, options));
    });
}

template<class O, std::tuple<Tensor, Tensor> (*Fn)(const Tensor&, const O&)>
VALUE fractional_indices(int argc, VALUE* argv, VALUE) {
    return checked([&] {
        auto args = call_args(argc, argv);
        auto input = args.read<Tensor>(0, "input");
        auto options = args.options_object<O>(1) ? *args.options_object<O>(1)
                                                 : O(args.read<Field<decltype(std::declval<O>().kernel_size())>>(1, "kernel_size"));
#define SET(key) if (VALUE v = args.option(#key); v != Qundef) options.key(Read<Field<decltype(options.key())>>::get(v))
        SET(output_size);
        SET(output_ratio);
        SET(_random_samples);
#undef SET
        args.check(2);
        return output(Fn(input, options));
    });
}

VALUE multi_head_attention_forward(int argc, VALUE* argv, VALUE) {
    return checked([&] {
        auto args = call_args(argc, argv);
        auto query = args.read<Tensor>(0, "query");
        auto key = args.read<Tensor>(1, "key");
        auto value = args.read<Tensor>(2, "value");
        auto options = args.options_object<F::MultiheadAttentionForwardFuncOptions>(3);
        if (!options) throw Mismatch{};
        args.check(4);
        return output(F::multi_head_attention_forward(query, key, value, *options));
    });
}

VALUE interp_output_size(int argc, VALUE* argv, VALUE) {
    return checked([&] {
        auto args = call_args(argc, argv);
        auto dim = args.read<int64_t>(0, "dim");
        VALUE closed = args.take(1, "closed_over_args");
        args.check(2);
        if (!RB_TYPE_P(closed, T_ARRAY) || RARRAY_LEN(closed) != 4) throw Mismatch{};
        auto tuple = std::make_tuple(Read<Tensor>::get(rb_ary_entry(closed, 0)),
                                     Read<std::optional<std::vector<int64_t>>>::get(rb_ary_entry(closed, 1)),
                                     Read<std::optional<std::vector<double>>>::get(rb_ary_entry(closed, 2)),
                                     Read<std::optional<bool>>::get(rb_ary_entry(closed, 3)));
        return output(F::_interp_output_size(dim, std::move(tuple)));
    });
}

VALUE unpool_output_size(int argc, VALUE* argv, VALUE) {
    return checked([&] {
        auto args = call_args(argc, argv);
        auto input = args.read<Tensor>(0, "input");
        auto kernel = args.read<std::vector<int64_t>>(1, "kernel_size");
        auto stride = args.read<std::vector<int64_t>>(2, "stride");
        auto padding = args.read<std::vector<int64_t>>(3, "padding");
        auto size = args.read<std::optional<std::vector<int64_t>>>(4, "output_size", std::nullopt);
        args.check(5);
        return output(F::_unpool_output_size(input, kernel, stride, padding, size));
    });
}

VALUE private_smooth_l1_loss(int argc, VALUE* argv, VALUE) {
    return checked([&] {
        auto args = call_args(argc, argv);
        auto input = args.read<Tensor>(0, "input");
        auto target = args.read<Tensor>(1, "target");
        auto beta = args.read<double>(2, "beta", 1.0);
        args.check(3);
        return output(F::_smooth_l1_loss(input, target, beta));
    });
}

// smooth_l1_loss(input, target, options, beta): the deprecated overload with a separate beta.
VALUE smooth_l1_loss_beta(VALUE, VALUE input, VALUE target, VALUE options, VALUE beta) {
    return checked([&] {
        auto& given = unbox<F::SmoothL1LossFuncOptions>(options);
        return output(F::smooth_l1_loss(Read<Tensor>::get(input), Read<Tensor>::get(target), given,
                                        Read<double>::get(beta)));
    });
}

VALUE fan_in_and_fan_out(VALUE, VALUE tensor) {
    return checked([&] {
        auto [fan_in, fan_out] = torch::nn::init::_calculate_fan_in_and_fan_out(Read<Tensor>::get(tensor));
        return rb_assoc_new(LL2NUM(fan_in), LL2NUM(fan_out));
    });
}

VALUE check_param_device(VALUE, VALUE param, VALUE old) {
    return checked([&]() -> VALUE {
        auto result = torch::nn::utils::_check_param_device(Read<Tensor>::get(param),
                                                             Read<std::optional<int64_t>>::get(old));
        return result ? LL2NUM(*result) : Qnil;
    });
}

VALUE list_with_default(VALUE, VALUE sizes, VALUE defaults) {
    return checked([&] {
        auto out = Read<std::vector<std::optional<int64_t>>>::get(sizes);
        auto base = Read<std::vector<int64_t>>::get(defaults);
        return output(torch::nn::modules::utils::_list_with_default(out, base));
    });
}

VALUE reverse_repeat_vector(VALUE, VALUE values, VALUE count) {
    return checked([&] {
        auto list = Read<std::vector<int64_t>>::get(values);
        auto n = Read<int64_t>::get(count);
        TORCH_CHECK(n >= 0, "Expected a non-negative repeat count");
        return output(torch::nn::modules::utils::_reverse_repeat_vector(list, n));
    });
}

// torch::nn::functions::CrossMapLRN2d is an autograd Function: apply runs forward and records backward.
VALUE cross_map_lrn2d(VALUE, VALUE input, VALUE options) {
    return checked([&] {
        auto& given = unbox<torch::nn::CrossMapLRN2dOptions>(options);
        return output(CrossMapLRN2dFunction::apply(Read<Tensor>::get(input), given));
    });
}

std::vector<c10::Device> devices(VALUE list) {
    if (!RB_TYPE_P(list, T_ARRAY)) throw Mismatch{};
    std::vector<c10::Device> result;
    for (long i = 0; i < RARRAY_LEN(list); ++i) result.push_back(as_device(rb_ary_entry(list, i)));
    return result;
}

// Replicas share gradient edges with the original parameters (ReduceAdd), as in data_parallel.
VALUE replicate(VALUE, VALUE module, VALUE list) {
    return checked([&] {
        require_cloneable(*get(module));
        auto replicas = torch::nn::parallel::replicate_module(get(module), devices(list));
        return output(std::vector<Ptr>(replicas.begin(), replicas.end()));
    });
}

VALUE replicate_grad_edges(VALUE, VALUE module, VALUE list, VALUE places) {
    return checked([&] {
        if (!RB_TYPE_P(list, T_ARRAY)) throw Mismatch{};
        std::vector<Ptr> replicas;
        for (long i = 0; i < RARRAY_LEN(list); ++i) replicas.push_back(get(rb_ary_entry(list, i)));
        auto targets = devices(places);
        TORCH_CHECK(replicas.size() >= targets.size(), "Expected one replica for each device");
        torch::nn::replicate_grad_edges(get(module), replicas, targets);
        return Qnil;
    });
}

VALUE packed_new(int argc, VALUE* argv, VALUE) {
    return checked([&] {
        auto args = call_args(argc, argv);
        auto data = args.read<Tensor>(0, "data");
        auto sizes = args.read<Tensor>(1, "batch_sizes", Tensor());
        auto sorted = args.read<Tensor>(2, "sorted_indices", Tensor());
        auto unsorted = args.read<Tensor>(3, "unsorted_indices", Tensor());
        args.check(4);
        return output(Packed(data, sizes, sorted, unsorted));
    });
}
} // namespace

void bind_extras(VALUE mod) {
    VALUE nn = rb_define_module_under(mod, "Nn");
    VALUE functional = rb_define_module_under(nn, "Functional");
    rb_define_singleton_method(functional, "adaptive_max_pool1d_with_indices",
        RUBY_METHOD_FUNC((with_indices<F::AdaptiveMaxPool1dFuncOptions, torch::ExpandingArray<1>,
                          F::adaptive_max_pool1d_with_indices>)), -1);
    rb_define_singleton_method(functional, "adaptive_max_pool2d_with_indices",
        RUBY_METHOD_FUNC((with_indices<F::AdaptiveMaxPool2dFuncOptions, torch::ExpandingArrayWithOptionalElem<2>,
                          F::adaptive_max_pool2d_with_indices>)), -1);
    rb_define_singleton_method(functional, "adaptive_max_pool3d_with_indices",
        RUBY_METHOD_FUNC((with_indices<F::AdaptiveMaxPool3dFuncOptions, torch::ExpandingArrayWithOptionalElem<3>,
                          F::adaptive_max_pool3d_with_indices>)), -1);
    rb_define_singleton_method(functional, "fractional_max_pool2d_with_indices",
        RUBY_METHOD_FUNC((fractional_indices<F::FractionalMaxPool2dFuncOptions, F::fractional_max_pool2d_with_indices>)), -1);
    rb_define_singleton_method(functional, "fractional_max_pool3d_with_indices",
        RUBY_METHOD_FUNC((fractional_indices<F::FractionalMaxPool3dFuncOptions, F::fractional_max_pool3d_with_indices>)), -1);
    rb_define_singleton_method(functional, "multi_head_attention_forward", RUBY_METHOD_FUNC(multi_head_attention_forward), -1);
    rb_define_singleton_method(functional, "_interp_output_size", RUBY_METHOD_FUNC(interp_output_size), -1);
    rb_define_singleton_method(functional, "_unpool_output_size", RUBY_METHOD_FUNC(unpool_output_size), -1);
    rb_define_singleton_method(functional, "_smooth_l1_loss", RUBY_METHOD_FUNC(private_smooth_l1_loss), -1);
    rb_define_singleton_method(functional, "smooth_l1_loss_beta", RUBY_METHOD_FUNC(smooth_l1_loss_beta), 4);
    VALUE init = rb_define_module_under(nn, "Init");
    rb_define_singleton_method(init, "_calculate_fan_in_and_fan_out", RUBY_METHOD_FUNC(fan_in_and_fan_out), 1);
    VALUE utils = rb_define_module_under(nn, "Utils");
    rb_define_singleton_method(utils, "_check_param_device", RUBY_METHOD_FUNC(check_param_device), 2);
    VALUE modules = rb_define_module_under(rb_define_module_under(nn, "Modules"), "Utils");
    rb_define_singleton_method(modules, "_list_with_default", RUBY_METHOD_FUNC(list_with_default), 2);
    rb_define_singleton_method(modules, "_reverse_repeat_vector", RUBY_METHOD_FUNC(reverse_repeat_vector), 2);
    VALUE functions = rb_define_module_under(nn, "Functions");
    VALUE lrn = rb_define_class_under(functions, "CrossMapLRN2d", rb_cObject);
    rb_undef_alloc_func(lrn);
    rb_define_singleton_method(lrn, "apply", RUBY_METHOD_FUNC(cross_map_lrn2d), 2);
    VALUE parallel = rb_define_module_under(nn, "Parallel");
    rb_define_singleton_method(parallel, "replicate", RUBY_METHOD_FUNC(replicate), 2);
    rb_define_singleton_method(nn, "replicate_grad_edges", RUBY_METHOD_FUNC(replicate_grad_edges), 3);
    VALUE packed = rb_path2class("RbTorchAI::Nn::Utils::Rnn::PackedSequence");
    rb_define_singleton_method(packed, "new", RUBY_METHOD_FUNC(packed_new), -1);
}
} // namespace rbtorch::layers
