#include <torch/nn/init.h>
#include <torch/nested.h>
#include <torch/nn/utils/clip_grad.h>
#include <torch/nn/utils/convert_parameters.h>
#include <torch/nn/utils/rnn.h>
#include "api.hpp"

namespace rbtorch {
VALUE storage_class;
namespace layers {
using Packed = torch::nn::utils::rnn::PackedSequence;
Packed& packed(VALUE);
VALUE output(const Packed&);
}

namespace frontend {
using Gen = Owned<at::Generator>;
using Store = Owned<c10::Storage>;
using functional::Args;
using at::Tensor;
namespace init = torch::nn::init;
namespace utils = torch::nn::utils;
namespace rnn = torch::nn::utils::rnn;

VALUE flag(bool value) { return value ? Qtrue : Qfalse; }

VALUE generator(VALUE self) {
    return checked([&]() -> VALUE {
        auto& g = Gen::get(self);
        auto op = rb_frame_this_func();
        if (op == rb_intern("device")) return wrap_device(g.device());
        if (op == rb_intern("clone")) return Gen::create(generator_class, g.clone());
        if (op == rb_intern("defined")) return flag(g.defined());
        if (op == rb_intern("get_state")) return wrap_tensor(g.get_state());
        if (op == rb_intern("get_offset")) return ULL2NUM(g.get_offset());
        if (op == rb_intern("seed")) return ULL2NUM(g.seed());
        return ULL2NUM(g.current_seed());
    });
}

VALUE change_generator(VALUE self, VALUE value) {
    return checked([&]() -> VALUE {
        auto& g = Gen::get(self);
        auto op = rb_frame_this_func();
        if (op == rb_intern("=="))
            return flag(rb_typeddata_is_kind_of(value, &Gen::type) && g == Gen::get(value));
        if (op == rb_intern("set_state")) g.set_state(require_tensor(value));
        else {
            if (!RB_INTEGER_TYPE_P(value)) throw Mismatch{};
            uint64_t n;
            auto convert = [&]() -> VALUE { n = NUM2ULL(value); return Qnil; };
            protect(convert);
            if (op == rb_intern("set_offset")) g.set_offset(n);
            else g.set_current_seed(n);
        }
        return Qnil;
    });
}

VALUE storage(VALUE self) {
    return checked([&]() -> VALUE {
        auto& value = Store::get(self);
        auto op = rb_frame_this_func();
        if (op == rb_intern("use_count")) return SIZET2NUM(value.use_count());
        TORCH_CHECK(value, "Empty storage");
        if (op == rb_intern("sym_nbytes")) return LL2NUM(value.sym_nbytes().expect_int());
        if (op == rb_intern("nbytes")) return SIZET2NUM(value.nbytes());
        if (op == rb_intern("data")) return ULL2NUM(reinterpret_cast<uintptr_t>(value.data()));
        if (op == rb_intern("resizable")) return flag(value.resizable());
        if (op == rb_intern("unique")) return flag(value.unique());
        return wrap_device(value.device());
    });
}

VALUE storage_alias(VALUE self, VALUE other) {
    return checked([&] { TORCH_CHECK(Store::get(self) && Store::get(other), "Undefined storage"); return flag(Store::get(self).is_alias_of(Store::get(other))); });
}

VALUE tensor_value(VALUE self) {
    return checked([&]() -> VALUE {
        auto& t = tensor(self);
        auto op = rb_frame_this_func();
        if (op == rb_intern("defined")) return flag(t.defined());
        TORCH_CHECK(t.defined(), "Undefined tensor");
        if (op == rb_intern("itemsize")) return SIZET2NUM(t.itemsize());
        if (op == rb_intern("ndimension")) return LL2NUM(t.ndimension());
        if (op == rb_intern("get_device")) return INT2NUM(t.get_device());
        if (op == rb_intern("sym_numel")) return LL2NUM(t.sym_numel().expect_int());
        if (op == rb_intern("sym_nbytes")) return LL2NUM(t.sym_nbytes().expect_int());
        if (op == rb_intern("sym_storage_offset")) return LL2NUM(t.sym_storage_offset().expect_int());
        if (op == rb_intern("sym_sizes") || op == rb_intern("sym_strides")) {
            auto values = op == rb_intern("sym_sizes") ? t.sym_sizes() : t.sym_strides();
            VALUE array = rb_ary_new_capa(values.size());
            for (const auto& value : values) rb_ary_push(array, LL2NUM(value.expect_int()));
            return array;
        }
        if (op == rb_intern("output_nr")) return INT2NUM(t.output_nr());
        if (op == rb_intern("retain_grad")) {
            t.retain_grad();
            return Qnil;
        }
        if (op == rb_intern("storage")) return Store::create(storage_class, t.storage());
        if (op == rb_intern("storage_offset")) return LL2NUM(t.storage_offset());
        if (op == rb_intern("element_size")) return LL2NUM(t.element_size());
        if (op == rb_intern("numel")) return LL2NUM(t.numel());
        if (op == rb_intern("nbytes")) return SIZET2NUM(t.nbytes());
        if (op == rb_intern("const_data_ptr")) return ULL2NUM(reinterpret_cast<uintptr_t>(t.const_data_ptr()));
        if (op == rb_intern("mutable_data_ptr")) return ULL2NUM(reinterpret_cast<uintptr_t>(t.mutable_data_ptr()));
        throw Mismatch{};
    });
}

VALUE tensor_argument(VALUE self, VALUE value) {
    return checked([&]() -> VALUE {
        auto& t = tensor(self);
        TORCH_CHECK(t.defined(), "Undefined tensor");
        ID op = rb_frame_this_func();
        if (op == rb_intern("sym_size")) return LL2NUM(t.sym_size(integer(value)).expect_int());
        if (op == rb_intern("sym_stride")) return LL2NUM(t.sym_stride(integer(value)).expect_int());
        if (op == rb_intern("set_requires_grad")) {
            t.set_requires_grad(boolean(value));
            return self;
        }
        if (op == rb_intern("[]") && !rb_typeddata_is_kind_of(value, &type_descriptor))
            return wrap_tensor(t[argument(value, c10::NumberType::get()).toScalar()]);
        auto& other = tensor(value);
        if (op == rb_intern("is_same")) return flag(t.is_same(other));
        TORCH_CHECK(other.defined(), "Undefined tensor");
        if (op == rb_intern("is_alias_of")) return flag(t.is_alias_of(other));
        if (op == rb_intern("[]")) return wrap_tensor(t[other]);
        throw Mismatch{};
    });
}

VALUE contiguous(int argc, VALUE* argv, VALUE self) {
    rb_check_arity(argc, 0, 1);
    return checked([&] {
        auto format = argc ? argument(argv[0], c10::MemoryFormatType::get()).toMemoryFormat()
                           : at::MemoryFormat::Contiguous;
        return flag(tensor(self).is_contiguous(format));
    });
}

init::NonlinearityType activation(const std::string& value) {
    if (value == "linear") return torch::kLinear;
    if (value == "sigmoid") return torch::kSigmoid;
    if (value == "tanh") return torch::kTanh;
    if (value == "relu") return torch::kReLU;
    if (value == "leaky_relu") return torch::kLeakyReLU;
    if (value == "conv1d") return torch::kConv1D;
    if (value == "conv2d") return torch::kConv2D;
    if (value == "conv3d") return torch::kConv3D;
    if (value == "conv_transpose1d") return torch::kConvTranspose1D;
    if (value == "conv_transpose2d") return torch::kConvTranspose2D;
    if (value == "conv_transpose3d") return torch::kConvTranspose3D;
    throw Mismatch{};
}

struct Inputs : Args {
    void check(int count) const {
        if (argc > count) throw Mismatch{};
        validate();
    }
};

VALUE initialize_weights(int argc, VALUE* argv, VALUE) {
    VALUE kwargs = rb_keyword_given_p() ? argv[--argc] : Qnil;
    return checked([&]() -> VALUE {
        Inputs a{{argc, argv, kwargs, NIL_P(kwargs) ? 0 : RHASH_SIZE(kwargs)}};
        auto op = rb_frame_this_func();
        if (op == rb_intern("calculate_gain")) {
            auto kind = activation(a.read<std::string>(0, "nonlinearity"));
            double param = a.read<double>(1, "param", 0.01);
            a.check(2);
            return DBL2NUM(init::calculate_gain(kind, param));
        }
        auto x = a.read<Tensor>(0, op == rb_intern("eye_") ? "matrix" : "tensor");
        if (op == rb_intern("constant_")) {
            VALUE v = argc > 1 ? argv[1] : a.option("value");
            if (v == Qundef) throw Mismatch{};
            auto scalar = argument(v, c10::NumberType::get()).toScalar();
            a.check(2);
            init::constant_(x, scalar);
        } else if (op == rb_intern("normal_") || op == rb_intern("uniform_") || op == rb_intern("sparse_")) {
            bool uniform = op == rb_intern("uniform_"), sparse = op == rb_intern("sparse_");
            auto first = sparse ? a.read<double>(1,"sparsity") : a.read<double>(1, uniform ? "low" : "mean", 0);
            auto second = a.read<double>(2, uniform ? "high" : "std", sparse ? 0.01 : 1);
            a.check(3);
            if (uniform) init::uniform_(x, first, second);
            else if (sparse) init::sparse_(x, first, second);
            else init::normal_(x, first, second);
        } else if (op == rb_intern("kaiming_normal_") || op == rb_intern("kaiming_uniform_")) {
            auto slope = a.read<double>(1, "a", 0);
            auto mode = a.read<std::string>(2, "mode", "fan_in");
            if (mode != "fan_in" && mode != "fan_out") throw Mismatch{};
            auto fan = mode == "fan_in" ? init::FanModeType(torch::kFanIn) : init::FanModeType(torch::kFanOut);
            auto kind = activation(a.read<std::string>(3, "nonlinearity", "leaky_relu"));
            a.check(4);
            if (op == rb_intern("kaiming_normal_")) init::kaiming_normal_(x, slope, fan, kind);
            else init::kaiming_uniform_(x, slope, fan, kind);
        } else if (op == rb_intern("orthogonal_") || op == rb_intern("xavier_normal_") || op == rb_intern("xavier_uniform_")) {
            auto gain = a.read<double>(1, "gain", 1.0);
            a.check(2);
            if (op == rb_intern("orthogonal_")) init::orthogonal_(x, gain);
            else if (op == rb_intern("xavier_normal_")) init::xavier_normal_(x, gain);
            else init::xavier_uniform_(x, gain);
        } else {
            a.check(1);
            if (op == rb_intern("zeros_")) init::zeros_(x);
            else if (op == rb_intern("ones_")) init::ones_(x);
            else if (op == rb_intern("dirac_")) init::dirac_(x);
            else init::eye_(x);
        }
        return a.result(x);
    });
}

VALUE utilities(int argc, VALUE* argv, VALUE) {
    VALUE kwargs = rb_keyword_given_p() ? argv[--argc] : Qnil;
    return checked([&]() -> VALUE {
        Inputs a{{argc, argv, kwargs, NIL_P(kwargs) ? 0 : RHASH_SIZE(kwargs)}};
        auto op = rb_frame_this_func();
        if (op == rb_intern("vector_to_parameters")) {
            auto vec = a.read<Tensor>(0, "vec");
            auto values = a.read<std::vector<Tensor>>(1, "parameters");
            a.check(2);
            utils::vector_to_parameters(vec, values);
            return Qnil;
        }
        VALUE input = argc ? argv[0] : a.option("parameters");
        if (input == Qundef) throw Mismatch{};
        auto params = RB_TYPE_P(input, T_ARRAY) ? functional::Read<std::vector<Tensor>>::get(input)
                                               : std::vector<Tensor>{require_tensor(input)};
        for (auto& p : params) TORCH_CHECK(p.defined(), "Expected a tensor");
        if (op == rb_intern("parameters_to_vector")) {
            a.check(1);
            return wrap_tensor(utils::parameters_to_vector(params));
        }
        if (op == rb_intern("clip_grad_value_")) {
            auto limit = a.read<double>(1, "clip_value");
            a.check(2);
            utils::clip_grad_value_(params, limit);
            return Qnil;
        }
        auto limit = a.read<double>(1, "max_norm");
        auto norm = a.read<double>(2, "norm_type", 2);
        auto strict = a.read<bool>(3, "error_if_nonfinite", false);
        a.check(4);
        return DBL2NUM(utils::clip_grad_norm_(params, limit, norm, strict));
    });
}

VALUE sequence(int argc, VALUE* argv, VALUE) {
    VALUE kwargs = rb_keyword_given_p() ? argv[--argc] : Qnil;
    return checked([&]() -> VALUE {
        Inputs a{{argc, argv, kwargs, NIL_P(kwargs) ? 0 : RHASH_SIZE(kwargs)}};
        auto op = rb_frame_this_func();
        if (op == rb_intern("invert_permutation")) {
            auto p = a.read<Tensor>(0, "permutation");
            a.check(1);
            return wrap_tensor(rnn::invert_permutation(p));
        }
        if (op == rb_intern("pad_packed_sequence")) {
            auto& seq = layers::packed(argc ? argv[0] : a.option("sequence"));
            auto batch = a.read<bool>(1, "batch_first", false);
            auto pad = a.read<double>(2, "padding_value", 0);
            auto length = a.read<std::optional<int64_t>>(3, "total_length", std::optional<int64_t>{});
            a.check(4);
            auto result = rnn::pad_packed_sequence(seq, batch, pad, length);
            VALUE data = wrap_tensor(std::get<0>(result));
            VALUE lengths = wrap_tensor(std::get<1>(result));
            auto pair = [&] { return rb_ary_new_from_args(2, data, lengths); };
            return protect(pair);
        }
        auto list = a.read<std::vector<Tensor>>(0, "sequences");
        TORCH_CHECK(!list.empty(), "Expected at least one sequence");
        for (auto& x : list) TORCH_CHECK(x.defined() && x.dim() > 0, "Invalid sequence");
        if (op == rb_intern("pack_sequence")) {
            auto sorted = a.read<bool>(1, "enforce_sorted", true);
            a.check(2);
            return layers::output(rnn::pack_sequence(list, sorted));
        }
        auto batch = a.read<bool>(1, "batch_first", false);
        auto pad = a.read<double>(2, "padding_value", 0);
        auto side = a.read<std::string>(3, "padding_side", "right");
        a.check(4);
        return wrap_tensor(rnn::pad_sequence(list, batch, pad, side));
    });
}

VALUE packed_action(VALUE self) {
    return checked([&]() -> VALUE {
        const auto& seq = layers::packed(self);
        auto op = rb_frame_this_func();
        if (op == rb_intern("is_cuda")) return flag(seq.is_cuda());
        if (op == rb_intern("is_pinned")) return flag(seq.is_pinned());
        if (op == rb_intern("pin_memory")) return layers::output(seq.pin_memory());
        if (op == rb_intern("cuda")) return layers::output(seq.cuda());
        return layers::output(seq.cpu());
    });
}

VALUE nested(int argc, VALUE* argv, VALUE) {
    VALUE kwargs = rb_keyword_given_p() ? argv[--argc] : Qnil;
    return checked([&] {
        Inputs a{{argc, argv, kwargs, NIL_P(kwargs) ? 0 : RHASH_SIZE(kwargs)}};
        auto op = rb_frame_this_func();
        if (op == rb_intern("to_padded_tensor")) {
            auto x = a.read<Tensor>(0, "self");
            auto padding = a.read<double>(1, "padding");
            auto size = a.read<std::optional<std::vector<int64_t>>>(2, "output_size", std::optional<std::vector<int64_t>>{});
            a.check(3);
            return wrap_tensor(torch::nested::to_padded_tensor(x, padding,
                size ? at::OptionalIntArrayRef(*size) : at::OptionalIntArrayRef{}));
        }
        auto list = a.read<std::vector<Tensor>>(0, "list");
        for (auto& x : list) TORCH_CHECK(x.defined(), "Expected a tensor");
        std::optional<at::ScalarType> dtype;
        std::optional<c10::Device> device;
        VALUE type = a.option("dtype"), location = a.option("device");
        if (type != Qundef && !NIL_P(type)) dtype = functional::Read<at::ScalarType>::get(type);
        if (location != Qundef && !NIL_P(location)) device = as_device(location);
        if (op == rb_intern("as_nested_tensor")) {
            a.check(1);
            return wrap_tensor(torch::nested::as_nested_tensor(list, dtype, device));
        }
        auto options = at::TensorOptions().dtype(dtype).device(device);
        if (VALUE pin = a.option("pin_memory"); pin != Qundef) options = options.pinned_memory(boolean(pin));
        if (VALUE grad = a.option("requires_grad"); grad != Qundef) options = options.requires_grad(boolean(grad));
        a.check(1);
        return wrap_tensor(torch::nested::nested_tensor(at::TensorList(list), options));
    });
}

void bind_tensor(VALUE klass) {
    for (auto name : {"defined","storage","storage_offset","element_size","numel","nbytes",
                      "mutable_data_ptr","const_data_ptr","itemsize","ndimension","get_device",
                      "sym_numel","sym_nbytes","sym_storage_offset","sym_sizes","sym_strides",
                      "output_nr","retain_grad"})
        rb_define_method(klass, name, RUBY_METHOD_FUNC(tensor_value), 0);
    rb_define_method(klass, "is_contiguous", RUBY_METHOD_FUNC(contiguous), -1);
#define PROPERTY(name) do { \
    VALUE (*callback)(VALUE) = [](VALUE self) -> VALUE { \
    return checked([&] { auto& t = tensor(self); TORCH_CHECK(t.defined(), "Undefined tensor"); \
                         return flag(t.name()); }); }; \
    rb_define_method(klass, #name, RUBY_METHOD_FUNC(callback), 0); \
    } while (false)
    for (auto name : {"sym_size", "sym_stride", "set_requires_grad", "is_same", "is_alias_of", "[]"})
        rb_define_method(klass, name, RUBY_METHOD_FUNC(tensor_argument), 1);
#define TENSOR_RESULT(name) do { \
    VALUE (*callback)(VALUE) = [](VALUE self) -> VALUE { \
    return wrap([&] { auto& t = tensor(self); TORCH_CHECK(t.defined(), "Undefined tensor"); \
                       return t.name(); }); }; \
    rb_define_method(klass, #name, RUBY_METHOD_FUNC(callback), 0); \
    } while (false)
    TENSOR_RESULT(cpu);
    TENSOR_RESULT(conj);
    TENSOR_RESULT(tensor_data);
    TENSOR_RESULT(variable_data);
#undef TENSOR_RESULT
    PROPERTY(is_leaf);
    PROPERTY(retains_grad);
    PROPERTY(has_names);
    PROPERTY(is_complex);
    PROPERTY(is_floating_point);
    PROPERTY(is_signed);
    PROPERTY(is_conj);
    PROPERTY(is_neg);
    PROPERTY(is_inference);
    PROPERTY(is_nested);
    PROPERTY(is_sparse);
    PROPERTY(is_sparse_csr);
    PROPERTY(is_quantized);
    PROPERTY(is_non_overlapping_and_dense);
    PROPERTY(is_view);
    PROPERTY(has_storage);
    PROPERTY(is_xpu);
    PROPERTY(is_meta);
    PROPERTY(is_hip);
    PROPERTY(is_mps);
    PROPERTY(is_mkldnn);
    PROPERTY(is_hpu);
    PROPERTY(is_ipu);
    PROPERTY(is_lazy);
    PROPERTY(is_maia);
    PROPERTY(is_metal);
    PROPERTY(is_mtia);
    PROPERTY(is_privateuseone);
    PROPERTY(is_ve);
    PROPERTY(is_vulkan);
    PROPERTY(is_xla);
#undef PROPERTY
}
} // namespace frontend

void register_frontend(VALUE mod, VALUE core, VALUE tensors) {
    using namespace frontend;
    bind_tensor(tensors);
    storage_class = rb_define_class_under(core, "Storage", rb_cObject);
    rb_global_variable(&storage_class);
    rb_undef_alloc_func(storage_class);
    for (auto name : {"use_count","sym_nbytes","nbytes","data","resizable","unique","device"})
        rb_define_method(storage_class, name, RUBY_METHOD_FUNC(storage), 0);
    rb_define_method(storage_class, "is_alias_of", RUBY_METHOD_FUNC(storage_alias), 1);
    rb_define_const(mod, "Generator", generator_class);
    for (auto name : {"device","defined","clone","seed","current_seed","get_state","get_offset"})
        rb_define_method(generator_class, name, RUBY_METHOD_FUNC(generator), 0);
    for (auto name : {"==","set_current_seed","set_state","set_offset"})
        rb_define_method(generator_class, name, RUBY_METHOD_FUNC(change_generator), 1);
    auto nn = rb_define_module_under(mod, "Nn");
    auto weights = rb_define_module_under(nn, "Init");
    for (auto name : {"calculate_gain","constant_","dirac_","eye_","normal_","ones_","orthogonal_","sparse_",
                      "uniform_","kaiming_normal_","kaiming_uniform_","xavier_normal_","xavier_uniform_","zeros_"})
        rb_define_singleton_method(weights, name, RUBY_METHOD_FUNC(initialize_weights), -1);
    auto helpers = rb_define_module_under(nn, "Utils");
    for (auto name : {"clip_grad_norm_","clip_grad_value_","parameters_to_vector","vector_to_parameters"})
        rb_define_singleton_method(helpers, name, RUBY_METHOD_FUNC(utilities), -1);
    auto nest = rb_define_module_under(mod, "Nested");
    for (auto name : {"nested_tensor","as_nested_tensor","to_padded_tensor"})
        rb_define_singleton_method(nest, name, RUBY_METHOD_FUNC(nested), -1);
    auto sequences = rb_define_module_under(helpers, "Rnn");
    auto packed = rb_const_get(sequences, rb_intern("PackedSequence"));
    for (auto name : {"is_cuda","is_pinned","pin_memory","cpu","cuda"})
        rb_define_method(packed, name, RUBY_METHOD_FUNC(packed_action), 0);
    for (auto name : {"invert_permutation","pad_packed_sequence","pad_sequence","pack_sequence"})
        rb_define_singleton_method(sequences, name, RUBY_METHOD_FUNC(sequence), -1);
}
} // namespace rbtorch
