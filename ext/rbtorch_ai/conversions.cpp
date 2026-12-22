// SPDX-License-Identifier: GPL-3.0-only
#include <c10/core/DynamicCast.h>
#include <c10/util/TypeSafeSignMath.h>
#include <c10/util/Float4_e2m1fn_x2.h>
#include "api.hpp"

namespace rbtorch {
namespace ext { VALUE static_cast_complex(c10::ScalarType, VALUE); }
namespace utilities { uint64_t unsigned_word(VALUE); c10::complex<double> number(VALUE); double real_arg(VALUE); }
namespace functions { c10::ScalarType dtype_arg(VALUE); }
namespace conversions {
using namespace c10;
using utilities::unsigned_word;
using utilities::real_arg;
using utilities::number;
using functions::dtype_arg;
using H = complex<Half>;
using Z = complex<double>;
using F = complex<float>;
VALUE half_class, small_class, float_class, complex_class;
#define IS(k) (id == rb_intern(#k))
#define LOW(M) M(Half) M(BFloat16) M(Float8_e4m3fn) M(Float8_e4m3fnuz) M(Float8_e5m2) M(Float8_e5m2fnuz)
VALUE flag(bool v) { return v ? Qtrue : Qfalse; }
template<class T> bool holds(VALUE v) { return rb_typeddata_is_kind_of(v, &Owned<T>::type); }
template<class T> float compound(ID id, float lhs, T rhs) {
    if (id == rb_intern("add!")) lhs += rhs;
    else if (id == rb_intern("sub!")) lhs -= rhs;
    else if (id == rb_intern("mul!")) lhs *= rhs;
    else lhs /= rhs;
    return lhs;
}
VALUE arithmetic(VALUE, VALUE first, VALUE second) {
    ID id = rb_frame_this_func();
    return checked([&] {
        // Ruby Float is immutable. A one-element Array represents float&.
        if (!RB_TYPE_P(first, T_ARRAY) || RARRAY_LEN(first) != 1) throw Mismatch{};
        float x = real_arg(rb_ary_entry(first, 0));
#define APPLY(T) if (holds<T>(second)) x = compound(id, x, Owned<T>::get(second)); else
        LOW(APPLY) throw Mismatch{};
#undef APPLY
        auto store = [&] { VALUE y = DBL2NUM(x); rb_ary_store(first, 0, y); return y; };
        return protect(store);
    });
}
VALUE small_new(int argc, VALUE* args, VALUE klass) {
    rb_check_arity(argc, 1, 2);
    return checked([&] {
        if (argc == 2) return Owned<H>::create(klass, Owned<Half>::get(args[0]), Owned<Half>::get(args[1]));
        return Owned<H>::create(klass, Owned<F>::get(args[0]));
    });
}
VALUE small_read(VALUE self) {
    ID id = rb_frame_this_func();
    return checked([&] {
        auto& z = Owned<H>::get(self);
        if (IS(to_complex)) return Owned<F>::create(float_class, static_cast<F>(z));
        return Owned<Half>::create(half_class, IS(real) ? z.real() : z.imag());
    });
}
VALUE small_write(VALUE self, VALUE rhs) {
    ID id = rb_frame_this_func();
    return checked([&] {
        auto& z = Owned<H>::get(self);
        auto other = Owned<H>::get(rhs);
        if (id == rb_intern("add!")) z += other;
        else if (id == rb_intern("sub!")) z -= other;
        else z *= other;
        return self;
    });
}
VALUE float_new(VALUE klass, VALUE v) {
    return checked([&] { return Owned<F>::create(klass, F(number(v))); });
}
VALUE float_read(VALUE self) {
    ID id = rb_frame_this_func();
    return checked([&] {
        auto z = Owned<F>::get(self);
        return DBL2NUM(IS(real) ? z.real() : z.imag());
    });
}
VALUE literal(VALUE, VALUE v) {
    ID id = rb_frame_this_func();
    return checked([&] {
        using namespace c10::complex_literals;
        if (IS(id)) {
            auto z = RB_INTEGER_TYPE_P(v) ? operator""_id((unsigned long long)unsigned_word(v))
                                          : operator""_id((long double)real_arg(v));
            return Owned<Z>::create(complex_class, z);
        }
        auto z = RB_INTEGER_TYPE_P(v) ? operator""_if((unsigned long long)unsigned_word(v))
                                      : operator""_if((long double)real_arg(v));
        return Owned<F>::create(float_class, z);
    });
}
VALUE polar_value(VALUE, VALUE radius, VALUE angle) {
    return checked([&] { return Owned<Z>::create(complex_class, c10::polar(real_arg(radius), real_arg(angle))); });
}
VALUE packed(int argc, VALUE* args, VALUE klass) {
    rb_check_arity(argc, 0, 1);
    return checked([&] {
        if (!argc) return Owned<Float4_e2m1fn_x2>::create(klass);
        auto byte = unsigned_word(args[0]);
        TORCH_CHECK(byte < 256, "Expected byte");
        return Owned<Float4_e2m1fn_x2>::create(klass, uint8_t(byte));
    });
}
VALUE packed_byte(VALUE self) {
    return checked([&] { return INT2NUM(Owned<Float4_e2m1fn_x2>::get(self).val_); });
}

template<class T, class U> VALUE limits(ID id, U x, bool strict) {
    if (IS(greater_than_max)) return flag(c10::greater_than_max<T>(x));
    if (IS(less_than_lowest)) return flag(c10::less_than_lowest<T>(x));
    return flag(c10::overflows<T>(x, strict));
}
template<class T> VALUE range(ID id, VALUE v, bool strict, bool uns) {
    if (uns) return limits<T>(id, unsigned_word(v), strict);
    if (RB_TYPE_P(v, T_COMPLEX) || holds<Z>(v)) {
        if (!IS(overflows)) throw Mismatch{};
        return flag(c10::overflows<T>(number(v), strict));
    }
    if (v == Qtrue || v == Qfalse) return flag(false);
    if (RB_FLOAT_TYPE_P(v)) return limits<T>(id, real_arg(v), strict);
    return limits<T>(id, integer(v), strict);
}
VALUE check(int argc, VALUE* args, VALUE) {
    ID id = rb_frame_this_func();
    rb_check_arity(argc, 2, 4);
    return checked([&] {
        bool strict = argc > 2 && boolean(args[2]);
        bool uns = argc > 3 && boolean(args[3]);
#define CASE(k, T) case ScalarType::k: return range<T>(id, args[1], strict, uns);
        switch (dtype_arg(args[0])) {
            CASE(Byte, uint8_t) CASE(Char, int8_t) CASE(Short, int16_t)
            CASE(Int, int32_t) CASE(Long, int64_t) CASE(UInt64, uint64_t)
            default: throw Mismatch{};
        }
#undef CASE
    });
}
VALUE sign(VALUE, VALUE lhs, VALUE rhs) {
    return checked([&] { return flag(signs_differ(integer(lhs), integer(rhs))); });
}
VALUE convert_value(int argc, VALUE* args, VALUE) {
    ID id = rb_frame_this_func();
    rb_check_arity(argc, 2, IS(checked_convert) ? 3 : 2);
    return checked([&]() -> VALUE {
        auto t = dtype_arg(args[0]);
        auto v = args[1];
        if (!IS(checked_convert) && (t == ScalarType::BComplex32 || t == ScalarType::BFloat16 || t == ScalarType::Half ||
                                     holds<c10::complex<c10::BFloat16>>(v)))
            return ext::static_cast_complex(t, v);
        if (t == ScalarType::ComplexHalf) {
#define APPLY(T) if (holds<T>(v)) return Owned<H>::create(small_class, c10::convert<H>(Owned<T>::get(v)));
            LOW(APPLY) APPLY(Float8_e8m0fnu)
#undef APPLY
            return Owned<H>::create(small_class, c10::convert<H>(number(v)));
        }
        if (t == ScalarType::Bool) return flag(c10::convert<bool>(number(v)));
        if (t == ScalarType::Double) return DBL2NUM(c10::convert<double>(real_arg(v)));
        if (t == ScalarType::Float) return DBL2NUM(c10::convert<float>(real_arg(v)));
        auto x = integer(v);
        std::string label = argc == 3 ? string_arg(args[2]) : "integer";
#define CAST(k, T) case ScalarType::k: return LL2NUM(IS(checked_convert) ?     c10::checked_convert<T>(x, label.c_str()) : c10::convert<T>(x));
        switch (t) {
            CAST(Byte, uint8_t) CAST(Char, int8_t) CAST(Short, int16_t)
            CAST(Int, int32_t) CAST(Long, int64_t)
            default: throw Mismatch{};
        }
#undef CAST
    });
}
template<class T> VALUE binary(ScalarType dtype, VALUE data, bool store) {
    T value{};
    if (store) {
        if constexpr (std::is_floating_point_v<T>) c10::cast_and_store(dtype, &value, real_arg(data));
        else if constexpr (std::is_integral_v<T>) c10::cast_and_store(dtype, &value, integer(data));
        else {
            using Raw = decltype(value.val_);
            auto raw = c10::checked_convert<Raw>(integer(data), "quantized value");
            c10::cast_and_store(dtype, &value, T(raw));
        }
        auto bytes = [&] { return rb_str_new(reinterpret_cast<const char*>(&value), sizeof(T)); };
        return protect(bytes);
    }
    if (!RB_TYPE_P(data, T_STRING) || RSTRING_LEN(data) != sizeof(T)) throw Mismatch{};
    std::memcpy(&value, RSTRING_PTR(data), sizeof(T));
    if constexpr (std::is_floating_point_v<T>) return DBL2NUM(c10::fetch_and_cast<double>(dtype, &value));
    else if constexpr (std::is_integral_v<T>) return LL2NUM(c10::fetch_and_cast<int64_t>(dtype, &value));
    else return LL2NUM(c10::fetch_and_cast<T>(dtype, &value).val_);
}
VALUE buffer(VALUE, VALUE kind, VALUE data) {
    ID id = rb_frame_this_func();
    return checked([&] {
        auto t = dtype_arg(kind);
#define STORE(k, T) case ScalarType::k: return binary<T>(t, data, IS(cast_and_store));
        switch (t) {
            STORE(Byte, uint8_t) STORE(Char, int8_t) STORE(Short, int16_t)
            STORE(Int, int32_t) STORE(Long, int64_t) STORE(Float, float) STORE(Double, double)
            STORE(QInt8, qint8) STORE(QUInt8, quint8) STORE(QInt32, qint32)
            STORE(QUInt4x2, quint4x2) STORE(QUInt2x4, quint2x4)
            default: throw Mismatch{};
        }
#undef STORE
    });
}
void register_all(VALUE core) {
#define CLASS(k, name) k = rb_define_class_under(core, name, rb_cObject); rb_undef_alloc_func(k)
#define METHODS(k, fn, n, ...) for (auto m : {__VA_ARGS__}) rb_define_method(k, m, RUBY_METHOD_FUNC(fn), n)
#define FACTORY(k, fn, n, ...) for (auto m : {__VA_ARGS__}) rb_define_singleton_method(k, m, RUBY_METHOD_FUNC(fn), n)
    CLASS(small_class, "ComplexHalf");
    CLASS(float_class, "ComplexFloat");
    VALUE packed_class;
    CLASS(packed_class, "Float4E2M1FNX2");
    half_class = rb_const_get(core, rb_intern("Half"));
    complex_class = rb_const_get(core, rb_intern("Complex"));
    for (auto addr : {&half_class, &small_class, &float_class, &complex_class}) rb_global_variable(addr);
    FACTORY(small_class, small_new, -1, "new");
    METHODS(small_class, small_read, 0, "real", "imag", "to_complex");
    METHODS(small_class, small_write, 1, "add!", "sub!", "mul!");
    FACTORY(float_class, float_new, 1, "new");
    METHODS(float_class, float_read, 0, "real", "imag");
    FACTORY(packed_class, packed, -1, "new");
    METHODS(packed_class, packed_byte, 0, "val_");
    FACTORY(core, arithmetic, 2, "add!", "sub!", "mul!", "div!");
    FACTORY(core, polar_value, 2, "polar");
    FACTORY(core, sign, 2, "signs_differ");
    FACTORY(core, check, -1, "less_than_lowest", "greater_than_max", "overflows");
    FACTORY(core, convert_value, -1, "convert", "checked_convert");
    FACTORY(core, buffer, 2, "cast_and_store", "fetch_and_cast");
    VALUE literals = rb_define_module_under(core, "ComplexLiterals");
    FACTORY(literals, literal, 1, "id", "if_float");
    VALUE casts = rb_define_module_under(core, "StaticCastWithInterType");
    FACTORY(casts, convert_value, -1, "apply");
}
}
}
