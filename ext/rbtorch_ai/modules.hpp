#pragma once
#include <torch/nn.h>
#include <torch/serialize/archive.h>
#include <typeindex>
#include <ruby.h>
#include "bridge.hpp"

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
template<class A, class B>
VALUE output(const std::tuple<A, B>& pair) {
    VALUE a = output(std::get<0>(pair));
    VALUE b = output(std::get<1>(pair));
    auto convert = [&] { return rb_ary_new_from_args(2, a, b); };
    return protect(convert);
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
};

void add_layer(std::type_index type, Binding binding);
void bind_layers();
}
