#include "api.hpp"
#include <limits>

namespace rbtorch {
namespace utilities { uint64_t unsigned_word(VALUE); }
namespace numbers {
using namespace c10;
using Int = Owned<SymInt>;
using Real = Owned<SymFloat>;
VALUE int_class, real_class, single_class;

// RbTorchAI::C10::Float32 selects the C++ float overloads; Ruby Float selects double.
bool single(VALUE value, float& number) {
    if (!rb_obj_is_kind_of(value, single_class)) return false;
    number = static_cast<float>(RFLOAT_VALUE(rb_iv_get(value, "@value")));
    return true;
}

template<class T>
VALUE klass;

template<class T>
VALUE reduced(T number) {
    return Owned<T>::create(klass<T>, number);
}

template<class T>
VALUE construct(int argc, VALUE* argv, VALUE) {
    rb_check_arity(argc, 0, 2);
    return checked([&] {
        if (!argc) return reduced(T{});
        if (argc == 1) return reduced(T(static_cast<float>(argument(argv[0], FloatType::get()).toDouble())));
        if (argv[1] != klass<T>) throw Mismatch{};
        const auto bits = integer(argv[0]);
        using Bits = decltype(T{}.x);
        TORCH_CHECK(bits >= 0 && bits <= std::numeric_limits<Bits>::max(), "Invalid bit pattern");
        return reduced(T(static_cast<Bits>(bits), T::from_bits()));
    });
}

template<class T>
VALUE read(VALUE obj) {
    return checked([&]() -> VALUE {
        const auto value = Owned<T>::get(obj);
        if constexpr (std::is_same_v<T, Float8_e5m2> || std::is_same_v<T, Float8_e5m2fnuz>)
            if (rb_frame_this_func() == rb_intern("isinf")) return value.isinf() ? Qtrue : Qfalse;
        if constexpr (sizeof(T) == 1)
            if (rb_frame_this_func() == rb_intern("isnan")) return value.isnan() ? Qtrue : Qfalse;
        return DBL2NUM(static_cast<float>(value));
    });
}

template<class T>
VALUE result(T value) {
    if constexpr (std::is_same_v<T, double> || std::is_same_v<T, float>) return DBL2NUM(value);
    else if constexpr (std::is_same_v<T, SymInt>) return Int::create(int_class, value);
    else if constexpr (std::is_same_v<T, SymFloat>) return Real::create(real_class, value);
    else return reduced(value);
}

template<class A, class B>
VALUE arithmetic(ID op, const A& a, const B& b) {
    if (op == rb_intern("+")) return result(a + b);
    if (op == rb_intern("-")) return result(a - b);
    if (op == rb_intern("*")) return result(a * b);
    if (op == rb_intern("/")) return result(a / b);
    throw Mismatch{};
}

template<class T, class N>
VALUE mixed(ID op, T a, N b, bool reverse) {
    return reverse ? arithmetic(op, b, a) : arithmetic(op, a, b);
}

template<class T>
VALUE calculate(VALUE obj, VALUE other, bool reverse) {
    ID op = rb_frame_this_func();
    auto a = Owned<T>::get(obj);
    if (rb_typeddata_is_kind_of(other, &Owned<T>::type)) {
        auto b = Owned<T>::get(other);
        if constexpr (std::is_same_v<T, BFloat16>) {
            if (op == rb_intern("<")) return a < b ? Qtrue : Qfalse;
            if (op == rb_intern(">")) return a > b ? Qtrue : Qfalse;
        }
        return arithmetic(op, a, b);
    }
    if (RB_FLOAT_TYPE_P(other)) return mixed(op, a, RFLOAT_VALUE(other), reverse);
    float f;
    if (single(other, f)) return mixed(op, a, f, reverse);
    const auto n = integer(other);
    if (n >= INT_MIN && n <= INT_MAX) return mixed(op, a, static_cast<int>(n), reverse);
    return mixed(op, a, n, reverse);
}

template<class T>
VALUE binary(VALUE self, VALUE other) {
    return checked([&] { return calculate<T>(self, other, false); });
}

template<class T>
VALUE negate(VALUE self) {
    return checked([&] { return reduced(-Owned<T>::get(self)); });
}

template<class T>
VALUE update(VALUE self, VALUE other) {
    rb_check_frozen(self);
    return checked([&] {
        auto& a = Owned<T>::get(self);
        const auto& b = Owned<T>::get(other);
        ID op = rb_frame_this_func();
        if (op == rb_intern("add!")) a += b;
        else if (op == rb_intern("sub!")) a -= b;
        else if (op == rb_intern("mul!")) a *= b;
        else if (op == rb_intern("div!")) a /= b;
        else if constexpr (std::is_same_v<T, BFloat16>) {
            if (op == rb_intern("&")) a & b;
            if (op == rb_intern("|")) a | b;
            if (op == rb_intern("^")) a ^ b;
        }
        return self;
    });
}

VALUE bits_tag(VALUE self) { return self; }

template<class T>
void bind(VALUE core, const char* name) {
    auto k = klass<T> = rb_define_class_under(core, name, rb_cObject);
    rb_global_variable(&klass<T>);
    rb_undef_alloc_func(k);
    rb_define_singleton_method(k, "new", RUBY_METHOD_FUNC(construct<T>), -1);
    rb_define_singleton_method(k, "from_bits", RUBY_METHOD_FUNC(bits_tag), 0);
    rb_define_method(k, "to_float", RUBY_METHOD_FUNC(read<T>), 0);
    if constexpr (sizeof(T) == 1) rb_define_method(k, "isnan", RUBY_METHOD_FUNC(read<T>), 0);
    if constexpr (std::is_same_v<T, Float8_e5m2> || std::is_same_v<T, Float8_e5m2fnuz>)
        rb_define_method(k, "isinf", RUBY_METHOD_FUNC(read<T>), 0);
    if constexpr (!std::is_same_v<T, Float8_e8m0fnu>) {
        for (auto op : {"add!", "sub!", "mul!", "div!"})
            rb_define_method(k, op, RUBY_METHOD_FUNC(update<T>), 1);
        rb_define_method(k, "-@", RUBY_METHOD_FUNC(negate<T>), 0);
        for (auto op : {"+", "-", "*", "/"}) rb_define_method(k, op, RUBY_METHOD_FUNC(binary<T>), 1);
    }
    if constexpr (std::is_same_v<T, BFloat16>)
        for (auto op : {"&", "|", "^"}) rb_define_method(k, op, RUBY_METHOD_FUNC(update<T>), 1);
    if constexpr (std::is_same_v<T, BFloat16>)
        for (auto op : {"<", ">"}) rb_define_method(k, op, RUBY_METHOD_FUNC(binary<T>), 1);
}

// Reject undefined signed arithmetic before entering a concrete SymInt operation.
void check_range(ID op, int64_t a, int64_t b) {
    if (op == rb_intern("/") || op == rb_intern("%")) {
        TORCH_CHECK(b != 0, "Division by zero");
        TORCH_CHECK(a != INT64_MIN || b != -1, "SymInt overflow");
    } else if (op == rb_intern("+")) {
        TORCH_CHECK(b > 0 ? a <= INT64_MAX - b : a >= INT64_MIN - b, "SymInt overflow");
    } else if (op == rb_intern("-")) {
        TORCH_CHECK(b > 0 ? a >= INT64_MIN + b : a <= INT64_MAX + b, "SymInt overflow");
    } else if (op == rb_intern("*") && a && b) {
        auto magnitude = [](int64_t n) { return n < 0 ? uint64_t(0) - uint64_t(n) : uint64_t(n); };
        const uint64_t limit = uint64_t(INT64_MAX) + ((a < 0) != (b < 0));
        TORCH_CHECK(magnitude(a) <= limit / magnitude(b), "SymInt overflow");
    }
}

template<class A, class B>
VALUE symbolic(ID op, const A& a, const B& b) {
    if (op == rb_intern("<")) return a < b ? Qtrue : Qfalse;
    if (op == rb_intern(">")) return a > b ? Qtrue : Qfalse;
    if (op == rb_intern("<=")) return a <= b ? Qtrue : Qfalse;
    if (op == rb_intern(">=")) return a >= b ? Qtrue : Qfalse;
    if (op == rb_intern("==")) return a == b ? Qtrue : Qfalse;
    if (op == rb_intern("!=")) return a != b ? Qtrue : Qfalse;
    if constexpr (!std::is_floating_point_v<A> && !std::is_floating_point_v<B> &&
                  !std::is_same_v<A, SymFloat>) {
        auto x = SymInt(a).maybe_as_int(), y = SymInt(b).maybe_as_int();
        if (x && y) check_range(op, *x, *y);
        if (op == rb_intern("%")) return result(a % b);
    }
    return arithmetic(op, a, b);
}

VALUE sym_operation(VALUE obj, VALUE other, bool reverse) {
    ID op = rb_frame_this_func();
    if (rb_typeddata_is_kind_of(obj, &Real::type)) {
        if (!rb_typeddata_is_kind_of(other, &Real::type)) {
            if (op == rb_intern("==")) return Qfalse;
            if (op == rb_intern("!=")) return Qtrue;
            throw Mismatch{};
        }
        return symbolic(op, Real::get(obj), Real::get(other));
    }
    const auto& a = Int::get(obj);
    if (rb_typeddata_is_kind_of(other, &Int::type)) return symbolic(op, a, Int::get(other));
    if (RB_FLOAT_TYPE_P(other)) {
        double n = RFLOAT_VALUE(other);
        return reverse ? symbolic(op, n, a) : symbolic(op, a, n);
    }
    float f;
    if (single(other, f)) return reverse ? symbolic(op, f, a) : symbolic(op, a, f);
    // Integers above INT64_MAX select the uint64_t overloads.
    if (RB_INTEGER_TYPE_P(other) && RTEST(rb_funcall(other, rb_intern(">"), 1, LL2NUM(INT64_MAX)))) {
        uint64_t u = utilities::unsigned_word(other);
        return reverse ? symbolic(op, u, a) : symbolic(op, a, u);
    }
    if (!RB_INTEGER_TYPE_P(other)) {
        if (op == rb_intern("==")) return Qfalse;
        if (op == rb_intern("!=")) return Qtrue;
        throw Mismatch{};
    }
    int64_t n = integer(other);
    if (n >= INT32_MIN && n <= INT32_MAX)
        return reverse ? symbolic(op, int32_t(n), a) : symbolic(op, a, int32_t(n));
    return reverse ? symbolic(op, n, a) : symbolic(op, a, n);
}

VALUE sym_binary(VALUE self, VALUE other) {
    return checked([&] { return sym_operation(self, other, false); });
}

VALUE sym_negative(VALUE self) {
    return checked([&] {
        const auto& x = Int::get(self);
        TORCH_CHECK(x.maybe_as_int() != INT64_MIN, "SymInt overflow");
        return result(-x);
    });
}

// float on the left: operator+(float, Half), operator<(float, const SymInt &)...
VALUE single_left(VALUE self, VALUE other);

void register_all(VALUE core) {
    int_class = rb_const_get(core, rb_intern("SymInt"));
    real_class = rb_const_get(core, rb_intern("SymFloat"));
    single_class = rb_define_class_under(core, "Float32", rb_cObject);
    rb_global_variable(&single_class);
    for (auto op : {"+", "-", "*", "/", "<", ">", "<=", ">="})
        rb_define_method(single_class, op, RUBY_METHOD_FUNC(single_left), 1);
    rb_global_variable(&int_class);
    rb_global_variable(&real_class);
    for (auto k : {int_class, real_class})
        for (auto op : {"<", ">", "<=", ">=", "==", "!="})
            rb_define_method(k, op, RUBY_METHOD_FUNC(sym_binary), 1);
    for (auto op : {"+", "-", "*", "/", "%"})
        rb_define_method(int_class, op, RUBY_METHOD_FUNC(sym_binary), 1);
    rb_define_method(int_class, "-@", RUBY_METHOD_FUNC(sym_negative), 0);
    VALUE boolean_class = rb_const_get(core, rb_intern("SymBool"));
    rb_define_alias(boolean_class, "&", "sym_and");
    rb_define_alias(boolean_class, "|", "sym_or");
    rb_define_alias(boolean_class, "~", "sym_not");
    bind<Half>(core, "Half");
    bind<BFloat16>(core, "BFloat16");
    bind<Float8_e4m3fn>(core, "Float8E4M3FN");
    bind<Float8_e4m3fnuz>(core, "Float8E4M3FNUZ");
    bind<Float8_e5m2>(core, "Float8E5M2");
    bind<Float8_e5m2fnuz>(core, "Float8E5M2FNUZ");
    bind<Float8_e8m0fnu>(core, "Float8E8M0FNU");
}
}

VALUE reverse_number(VALUE a, VALUE b) {
    using namespace numbers;
    return checked([&]() -> VALUE {
        if (rb_typeddata_is_kind_of(b, &Int::type)) return sym_operation(b, a, true);
#define REVERSE(T) if (rb_typeddata_is_kind_of(b, &Owned<c10::T>::type)) return calculate<c10::T>(b, a, true)
        REVERSE(Half);
        REVERSE(BFloat16);
        REVERSE(Float8_e4m3fn);
        REVERSE(Float8_e4m3fnuz);
        REVERSE(Float8_e5m2);
        REVERSE(Float8_e5m2fnuz);
#undef REVERSE
        throw Mismatch{};
    });
}

bool reduced_number(VALUE obj, double& value) {
#define READ(T) if (rb_typeddata_is_kind_of(obj, &Owned<c10::T>::type)) { \
    value = static_cast<float>(Owned<c10::T>::get(obj)); return true; }
    READ(Half)
    READ(BFloat16)
    READ(Float8_e4m3fn)
    READ(Float8_e4m3fnuz)
    READ(Float8_e5m2)
    READ(Float8_e5m2fnuz)
    READ(Float8_e8m0fnu)
#undef READ
    return false;
}

namespace numbers {
VALUE single_left(VALUE self, VALUE other) { return reverse_number(self, other); }
}
}
