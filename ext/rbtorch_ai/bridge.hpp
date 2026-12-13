#pragma once

// Shared declarations for the ATen and torch::nn translation units.
namespace rbtorch {
extern const rb_data_type_t type_descriptor;
extern VALUE array_class;
at::Tensor& tensor(VALUE);
bool boolean(VALUE);
int64_t integer(VALUE);
std::string string_arg(VALUE);
c10::IValue argument(VALUE, const c10::TypePtr&);
c10::Device as_device(VALUE);
void register_modules(VALUE);
using Writes = std::vector<std::pair<at::Tensor, VALUE>>;

struct Mismatch {};
struct RubyError { int state; };

// Raise only after C++ exception objects have been destroyed.
template<class F>
VALUE checked(F call) {
    int state = 0;
    bool mismatch = false;
    char message[2048];
    try {
        return call();
    } catch (const RubyError& error) {
        state = error.state;
    } catch (const Mismatch&) {
        mismatch = true;
    } catch (const std::exception& error) {
        snprintf(message, sizeof(message), "%s", error.what());
    } catch (...) {
        snprintf(message, sizeof(message), "Unknown LibTorch exception");
    }
    if (state) rb_jump_tag(state);
    if (mismatch) rb_raise(rb_eTypeError, "Invalid arguments for %s", rb_id2name(rb_frame_this_func()));
    rb_raise(rb_eRuntimeError, "%s", message);
}

VALUE wrap_tensor(const at::Tensor& value);
template<class F>
VALUE wrap(F operation) {
    return checked([&] { return wrap_tensor(operation()); });
}

template<class F>
VALUE protect(F& callback) {
    int state = 0;
    VALUE result = rb_protect([](VALUE address) {
        return (*reinterpret_cast<F*>(address))();
    }, reinterpret_cast<VALUE>(&callback), &state);
    if (state) throw RubyError{state};
    return result;
}

namespace functional {

template<class T> using Field = std::decay_t<T>;

// Use the actual getter types from FuncOptions so LibTorch owns the defaults.
template<class T>
struct Read {
    static T get(VALUE v) {
        if constexpr (std::is_same_v<T, at::Tensor>) {
            if (NIL_P(v)) return {};
            return argument(v, c10::TensorType::get()).toTensor();
        } else if constexpr (std::is_same_v<T, bool>) return boolean(v);
        else if constexpr (std::is_integral_v<T>) {
            auto n = integer(v);
            TORCH_CHECK(n >= std::numeric_limits<T>::min() && n <= std::numeric_limits<T>::max(),
                        "Integer out of range");
            return static_cast<T>(n);
        } else if constexpr (std::is_same_v<T, double>) return argument(v, c10::FloatType::get()).toDouble();
        else if constexpr (std::is_same_v<T, std::string>) return string_arg(v);
        else if constexpr (std::is_same_v<T, at::ScalarType>)
            return argument(v, c10::ScalarTypeType::get()).toScalarType();
        else static_assert(!sizeof(T), "Unsupported FuncOptions field");
    }
};

template<class T>
struct Read<std::optional<T>> {
    static std::optional<T> get(VALUE v) {
        if (NIL_P(v)) return std::nullopt;
        return Read<T>::get(v);
    }
};

template<class T>
struct Read<std::vector<T>> {
    static std::vector<T> get(VALUE v) {
        if (rb_obj_is_kind_of(v, array_class)) v = rb_iv_get(v, "@values");
        if (!RB_TYPE_P(v, T_ARRAY)) throw Mismatch{};
        std::vector<T> result;
        for (long i = 0; i < RARRAY_LEN(v); ++i)
            result.push_back(Read<T>::get(rb_ary_entry(v, i)));
        return result;
    }
};

template<size_t N, class T>
struct Read<torch::ExpandingArray<N, T>> {
    static torch::ExpandingArray<N, T> get(VALUE v) {
        if (RB_TYPE_P(v, T_ARRAY) || rb_obj_is_kind_of(v, array_class))
            return Read<std::vector<T>>::get(v);
        return Read<T>::get(v);
    }
};

template<size_t N, class T>
struct Read<torch::ExpandingArrayWithOptionalElem<N, T>> {
    static torch::ExpandingArrayWithOptionalElem<N, T> get(VALUE v) {
        if (RB_INTEGER_TYPE_P(v)) return Read<T>::get(v);
        return Read<std::vector<std::optional<T>>>::get(v);
    }
};

template<class... Ts>
struct Read<std::variant<Ts...>> {
    using Variant = std::variant<Ts...>;
    static Variant get(VALUE v) {
        using First = std::variant_alternative_t<0, Variant>;
        if constexpr (std::is_constructible_v<First, int64_t>) {
            if (!SYMBOL_P(v) && !RB_TYPE_P(v, T_STRING)) return Read<First>::get(v);
        }
        auto key = string_arg(v);
#define CHOICE(label, tag) if constexpr (std::is_constructible_v<Variant, decltype(torch::k##tag)>) \
        { if (key == label) return torch::k##tag; }
        CHOICE("relu", ReLU)
        CHOICE("gelu", GELU)
        CHOICE("tanh", Tanh)
        CHOICE("mean", Mean)
        CHOICE("sum", Sum)
        CHOICE("none", None)
        CHOICE("batchmean", BatchMean)
        CHOICE("max", Max)
        CHOICE("same", Same)
        CHOICE("valid", Valid)
        CHOICE("constant", Constant)
        CHOICE("reflect", Reflect)
        CHOICE("replicate", Replicate)
        CHOICE("circular", Circular)
        CHOICE("zeros", Zeros)
        CHOICE("border", Border)
        CHOICE("reflection", Reflection)
        CHOICE("nearest", Nearest)
        CHOICE("nearest_exact", NearestExact)
        CHOICE("linear", Linear)
        CHOICE("bilinear", Bilinear)
        CHOICE("bicubic", Bicubic)
        CHOICE("trilinear", Trilinear)
        CHOICE("area", Area)
#undef CHOICE
        throw Mismatch{};
    }
};

using Distance = std::function<at::Tensor(const at::Tensor&, const at::Tensor&)>;
template<> struct Read<Distance> {
    static Distance get(VALUE proc) {
        if (!rb_obj_is_proc(proc)) throw Mismatch{};
        return [proc](const at::Tensor& a, const at::Tensor& b) {
            auto call = [&] {
                VALUE x = wrap_tensor(a);
                VALUE y = wrap_tensor(b);
                return rb_funcall(proc, rb_intern("call"), 2, x, y);
            };
            return argument(protect(call), c10::TensorType::get()).toTensor();
        };
    }
};

struct Args {
    int argc;
    VALUE* argv;
    VALUE kwargs;
    size_t unused;
    Writes tensors;

    VALUE option(const char* key) {
        if (!unused) return Qundef;
        VALUE value = rb_hash_lookup2(kwargs, ID2SYM(rb_intern(key)), Qundef);
        if (value != Qundef) {
            --unused;
            remember(value);
        }
        return value;
    }

    void remember(VALUE value) {
        if (rb_typeddata_is_kind_of(value, &type_descriptor))
            tensors.emplace_back(tensor(value), value);
    }

    template<class T>
    T read(int index, const char* key, std::optional<T> fallback = std::nullopt) {
        VALUE value = index < argc ? argv[index] : option(key);
        if (value == Qundef) {
            if (fallback) return *fallback;
            throw Mismatch{};
        }
        if (index < argc) remember(value);
        if constexpr (std::is_same_v<T, at::Tensor>) {
            if (NIL_P(value) && !fallback && std::string_view(key) != "running_mean" &&
                std::string_view(key) != "running_var") throw Mismatch{};
        }
        return Read<T>::get(value);
    }

    void validate() const {
        if (unused) throw Mismatch{};
    }

    VALUE result(const at::Tensor& output) const {
        for (const auto& entry : tensors)
            if (entry.first.is_same(output)) return entry.second;
        return wrap([&] { return output; });
    }
};

} // namespace functional
} // namespace rbtorch
