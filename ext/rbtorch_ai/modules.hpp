#pragma once
#include <torch/nn.h>
#include <torch/serialize/archive.h>
#include <typeindex>
#include "ruby_headers.hpp"
#include "bridge.hpp"

namespace rbtorch {
torch::serialize::OutputArchive* output_archive(VALUE value);
torch::serialize::InputArchive* input_archive(VALUE value);
}

namespace rbtorch::layers {
namespace nn = torch::nn;
using namespace functional;
using Ptr = std::shared_ptr<nn::Module>;
using Tensor = at::Tensor;
using Packed = nn::utils::rnn::PackedSequence;
using Pair = std::tuple<Tensor, Tensor>;
using State = std::optional<Pair>;

Ptr get(VALUE obj);
Packed& packed(VALUE obj);
VALUE output(const Tensor& tensor);
VALUE output(const Packed& seq);
VALUE output(const Ptr& ptr);
VALUE output(const std::string& str);
VALUE output(const std::vector<Ptr>& list);
VALUE output(const nn::ASMoutput& result);
nn::AnyModule any_module(VALUE obj);

// Module of a Ruby class inheriting directly from Nn::Module; forward calls the Ruby method.
struct RubyModule : nn::Module {
    using nn::Module::Module;
    Tensor forward(Tensor input);
};
// Ruby subclasses of native modules (ruby_modules.cpp).
bool native_class(VALUE klass);
void remember_object(VALUE obj, const Ptr& ptr);
void forget_object(const Ptr* handle);
VALUE ruby_object(const nn::Module& module);
void mark_module(void* data);
void require_native_forward(const nn::Module& module);
void require_cloneable(const nn::Module& module);
void init_ruby_modules();

// Options objects (nn_options.cpp): copy of a C++ options value in its Ruby class.
VALUE box_options(const void* value, const std::type_info& type);
template<class O> const O& unbox(VALUE value) {
    auto payload = options_payload(value, typeid(O));
    if (!payload) throw Mismatch{};
    return *static_cast<const O*>(payload);
}

template<class L, class = void> struct OptionsField { using type = void; };
template<class L> struct OptionsField<L, std::void_t<decltype(std::declval<L&>().options)>> {
    using type = std::decay_t<decltype(std::declval<L&>().options)>;
};
template<class A, class B>
VALUE output(const std::tuple<A, B>& pair) {
    VALUE a = output(std::get<0>(pair));
    VALUE b = output(std::get<1>(pair));
    auto convert = [&] { return rb_ary_new_from_args(2, a, b); };
    return protect(convert);
}

// Elements of all parameters, counted at the first call for the module.
int64_t parameter_elements(const nn::Module& module);
// Runs a forward pass, without the GVL when the inputs and parameters are large.
inline int64_t size(const Packed& seq) { return gvl::elements(seq.data()); }
template<class T> int64_t size(const T& value) { return gvl::elements(value); }
template<class F, class... Inputs>
auto run(const nn::Module& layer, F forward, const Inputs&... inputs) {
    int64_t total = 0;
    ((total = gvl::add_elements(total, size(inputs))), ...);
    if (!gvl::large(total)) total = gvl::add_elements(total, parameter_elements(layer));
    return gvl::compute(total, std::move(forward));
}

struct Call : Args {
    void check(int limit) const {
        if (argc > limit) throw Mismatch{};
        validate();
    }
    VALUE take(int index, const char* name) {
        VALUE value = index < argc ? argv[index] : option(name);
        if (value == Qundef) throw Mismatch{};
        return value;
    }
    State state(int index) {
        VALUE value = index < argc ? argv[index] : option("hx");
        if (value == Qundef || NIL_P(value)) return {};
        if (!RB_TYPE_P(value, T_ARRAY) || RARRAY_LEN(value) != 2) throw Mismatch{};
        return Pair{Read<Tensor>::get(rb_ary_entry(value, 0)), Read<Tensor>::get(rb_ary_entry(value, 1))};
    }
    template<class T> std::shared_ptr<T> layer(int index, const char* name) {
        auto ptr = std::dynamic_pointer_cast<T>(get(take(index, name)));
        if (!ptr) throw Mismatch{};
        require_native_forward(*ptr);
        return ptr;
    }
};

struct Binding {
    const char* name;
    Ptr (*create)(Call&);
    VALUE (*forward)(nn::Module&, Call&, ID);
    void (*reset)(nn::Module&);
    void (*parameters)(nn::Module&) = nullptr;
    nn::AnyModule (*erase)(Ptr) = nullptr;
    Ptr (*from_options)(VALUE) = nullptr;
    VALUE (*options)(nn::Module&) = nullptr;
};

// Constructor from an options object of type O (the public constructor's parameter);
// the options getter exists when the options field has the same type.
template<class L, class O> void with_options(Binding& spec) {
    spec.from_options = [](VALUE value) -> Ptr { return std::make_shared<L>(unbox<O>(value)); };
    if constexpr (std::is_same_v<typename OptionsField<L>::type, O>)
        spec.options = [](nn::Module& base) { return box_options(&static_cast<L&>(base).options, typeid(O)); };
}

void add_layer(std::type_index type, Binding binding);
void bind_layers();
} // namespace rbtorch::layers

namespace rbtorch::functional {
template<class H> H holder(VALUE v) {
    auto ptr = std::dynamic_pointer_cast<typename H::ContainedType>(layers::get(v));
    if (!ptr) throw Mismatch{};
    layers::require_native_forward(*ptr);
    return H(ptr);
}
template<> struct Read<torch::nn::TransformerEncoderLayer> {
    static torch::nn::TransformerEncoderLayer get(VALUE v) { return holder<torch::nn::TransformerEncoderLayer>(v); }
};
template<> struct Read<torch::nn::TransformerDecoderLayer> {
    static torch::nn::TransformerDecoderLayer get(VALUE v) { return holder<torch::nn::TransformerDecoderLayer>(v); }
};
template<> struct Read<torch::nn::AnyModule> {
    static torch::nn::AnyModule get(VALUE v) { return layers::any_module(v); }
};
} // namespace rbtorch::functional
