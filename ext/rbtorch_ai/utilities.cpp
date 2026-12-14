#include <ATen/core/function_schema.h>
#include <ATen/core/dynamic_type.h>
#include <c10/util/llvmMathExtras.h>
#include <c10/util/string_view.h>
#include "api.hpp"

namespace rbtorch {
namespace value_types { VALUE wrap_type(const c10::TypePtr&); }
namespace shapes { void register_all(VALUE); }
namespace utilities {
using View = c10::basic_string_view<char>;
struct Bytes { std::string data; };
using Text = Owned<Bytes>;
using Descriptor = Owned<c10::TypePtr>;
VALUE view_class, dynamic_class;
VALUE flag(bool b) { return b ? Qtrue : Qfalse; }
#define IS(x) (op == rb_intern(#x))

size_t position(VALUE v) {
    auto n = integer(v);
    TORCH_CHECK(n >= 0, "Negative position");
    return static_cast<size_t>(n);
}

std::string bytes(VALUE v) {
    if (rb_typeddata_is_kind_of(v, &Text::type)) return Text::get(v).data;
    if (RB_INTEGER_TYPE_P(v)) {
        auto n = position(v);
        TORCH_CHECK(n <= 255, "Expected a byte");
        return std::string(1, static_cast<char>(n));
    }
    return string_arg(v);
}

VALUE make_view(int argc, VALUE* argv, VALUE klass) {
    rb_check_arity(argc, 0, 2);
    return checked([&] {
        auto s = argc ? bytes(argv[0]) : std::string{};
        if (argc == 2) {
            auto n = position(argv[1]);
            TORCH_CHECK(n <= s.size(), "View exceeds input");
            s.resize(n);
        }
        return Text::create(klass, Bytes{std::move(s)});
    });
}

VALUE view_read(VALUE self) {
    return checked([&]() -> VALUE {
        const auto& s = Text::get(self).data;
        View v(s);
        auto op = rb_frame_this_func();
        if (IS(empty)) return flag(v.empty());
        if (IS(length)) return SIZET2NUM(v.length());
        if (IS(size)) return SIZET2NUM(v.size());
        if (IS(max_size)) return SIZET2NUM(v.max_size());
        if (IS(data) || IS(to_s)) return ruby_string(s);
        TORCH_CHECK(!v.empty(), "Empty string view");
        return UINT2NUM(static_cast<unsigned char>(IS(front) ? v.front() : v.back()));
    });
}

VALUE view_at(VALUE self, VALUE index) {
    return checked([&]() -> VALUE {
        View v(Text::get(self).data);
        auto i = position(index);
        TORCH_CHECK(i < v.size(), "Invalid byte index");
        return UINT2NUM(static_cast<unsigned char>(v.at(i)));
    });
}

VALUE view_write(VALUE self, VALUE arg) {
    rb_check_frozen(self);
    auto op = rb_frame_this_func();
    if (IS(swap)) rb_check_frozen(arg);
    return checked([&] {
        auto& s = Text::get(self).data;
        if (IS(swap)) s.swap(Text::get(arg).data);
        else if (IS(assign)) s = bytes(arg);
        else {
            auto n = position(arg);
            View v(s);
            TORCH_CHECK(n <= v.size(), "Invalid removal size");
            if (IS(remove_prefix)) v.remove_prefix(n);
            else v.remove_suffix(n);
            s = std::string(v.data(), v.size());
        }
        return Qnil;
    });
}

VALUE view_slice(int argc, VALUE* argv, VALUE self) {
    rb_check_arity(argc, 0, 2);
    return checked([&] {
        View v(Text::get(self).data);
        auto start = argc ? position(argv[0]) : 0;
        TORCH_CHECK(start <= v.size(), "Invalid substring position");
        auto sub = v.substr(start, argc == 2 ? position(argv[1]) : View::npos);
        return Text::create(view_class, Bytes{std::string(sub.data(), sub.size())});
    });
}

VALUE view_compare(int argc, VALUE* argv, VALUE self) {
    rb_check_arity(argc, 1, 5);
    return checked([&]() -> VALUE {
        View a(Text::get(self).data);
        if (argc == 2) throw Mismatch{};
        auto s = bytes(argv[argc == 1 ? 0 : 2]);
        View b(s);
        if (argc == 1) return INT2NUM(a.compare(b));
        auto i = position(argv[0]), count = position(argv[1]);
        TORCH_CHECK(i <= a.size(), "Invalid compare position");
        if (argc == 3) return INT2NUM(a.compare(i, count, b));
        auto j = position(argv[3]);
        TORCH_CHECK(j <= b.size(), "Invalid compare position");
        if (argc == 4) return INT2NUM(a.compare(i, count, s.data(), j));
        return INT2NUM(a.compare(i, count, b, j, position(argv[4])));
    });
}

VALUE view_search(int argc, VALUE* argv, VALUE self) {
    auto op = rb_frame_this_func();
    rb_check_arity(argc, 1, IS(starts_with) || IS(ends_with) ? 1 : 3);
    return checked([&]() -> VALUE {
        View a(Text::get(self).data);
        auto s = bytes(argv[0]);
        size_t n = argc == 3 ? position(argv[2]) : s.size();
        TORCH_CHECK(n <= s.size(), "Pattern exceeds input");
        View pattern(s.data(), n);
        if (IS(starts_with)) return flag(a.starts_with(pattern));
        if (IS(ends_with)) return flag(a.ends_with(pattern));
        bool reverse = IS(rfind) || IS(find_last_of) || IS(find_last_not_of);
        size_t i = argc >= 2 ? position(argv[1]) : reverse ? View::npos : 0;
        size_t found = View::npos;
#define SEARCH(name) if (IS(name)) found = a.name(pattern, i)
        SEARCH(find); SEARCH(rfind); SEARCH(find_first_of); SEARCH(find_last_of);
        SEARCH(find_first_not_of); SEARCH(find_last_not_of);
#undef SEARCH
        return found == View::npos ? Qnil : SIZET2NUM(found);
    });
}

using Dynamic = c10::DynamicType;
VALUE wrap_dynamic(const c10::DynamicTypePtr& d) {
    return Descriptor::create(dynamic_class, c10::TypePtr(d));
}
VALUE dynamic_new(VALUE, VALUE type) {
    return checked([&] { return wrap_dynamic(Dynamic::create(*Descriptor::get(type))); });
}
VALUE dynamic_read(VALUE self) {
    return checked([&]() -> VALUE {
        auto d = Descriptor::get(self)->cast<Dynamic>();
        if (!d) throw Mismatch{};
        auto op = rb_frame_this_func();
        if (IS(name)) return d->name() ? ruby_string(*d->name()) : Qnil;
        if (IS(fallback)) return value_types::wrap_type(d->fallback());
        if (IS(dynamic_kind)) return ID2SYM(rb_intern(c10::typeKindToString(d->dynamicKind())));
        return ULL2NUM(static_cast<uint64_t>(d->tag()));
    });
}

VALUE trait(VALUE, VALUE type) {
    return checked([&]() -> VALUE {
        auto name = string_arg(type);
        auto op = rb_frame_this_func();
#define TRAIT(T, bits, base) if (name == #T "Type") { \
    if (IS(tag_value)) return ULL2NUM(static_cast<uint64_t>(c10::DynamicTypeTrait<c10::T##Type>::tagValue())); \
    BASE_##base(T) }
#define BASE_0(T) throw Mismatch{};
#define BASE_1(T) return wrap_dynamic(Dynamic::create(*c10::T##Type::get()));
        FORALL_DYNAMIC_TYPES(TRAIT)
        FORALL_DYNAMIC_TYPES_FAKE(TRAIT)
#undef BASE_0
#undef BASE_1
#undef TRAIT
        throw Mismatch{};
    });
}
uint64_t unsigned_word(VALUE value) {
    if (!RB_INTEGER_TYPE_P(value)) throw Mismatch{};
    uint64_t word;
    auto convert = [&] {
        if (RTEST(rb_funcall(value, rb_intern("negative?"), 0))) rb_raise(rb_eRangeError, "Unsigned value required");
        word = NUM2ULL(value);
        return Qnil;
    };
    protect(convert);
    return word;
}

VALUE math_call(int argc, VALUE* argv, VALUE) {
    using namespace c10::llvm;
    ID op = rb_frame_this_func();
    bool skew = IS(align_to) || IS(align_down);
    int count = IS(saturating_multiply_add) ? 3 :
        skew || IS(divide_ceil) || IS(absolute_difference) || IS(greatest_common_divisor64) ||
        IS(is_int_n) || IS(is_uint_n) || IS(make_64) || IS(min_align) || IS(offset_to_alignment) ||
        IS(saturating_add) || IS(saturating_multiply) || IS(sign_extend32) || IS(sign_extend64) ? 2 : 1;
    rb_check_arity(argc, count, skew ? 3 : count);
    return checked([&]() -> VALUE {
        if (IS(log2) || IS(float_to_bits) || IS(double_to_bits)) {
            auto x = argument(argv[0], c10::FloatType::get()).toDouble();
            if (IS(log2)) return DBL2NUM(Log2(x));
            if (IS(float_to_bits)) return UINT2NUM(FloatToBits(static_cast<float>(x)));
            return ULL2NUM(DoubleToBits(x));
        }
        auto x = unsigned_word(argv[0]);
        if (IS(is_int_n) || IS(is_uint_n) || IS(max_int_n) || IS(min_int_n) || IS(max_uint_n)) {
            TORCH_CHECK(x > 0 && x <= 64, "Width must be in 1..64");
            if (IS(is_int_n)) return flag(isIntN(x, integer(argv[1])));
            if (IS(is_uint_n)) return flag(isUIntN(x, unsigned_word(argv[1])));
            if (IS(max_int_n)) return LL2NUM(maxIntN(x));
            if (IS(min_int_n)) return LL2NUM(minIntN(x));
            return ULL2NUM(maxUIntN(x));
        }
        auto y = argc >= 2 ? unsigned_word(argv[1]) : 0;
        auto z = argc == 3 ? unsigned_word(argv[2]) : 0;
        if (skew || IS(offset_to_alignment) || IS(divide_ceil)) TORCH_CHECK(y != 0, "Zero divisor");
        if (IS(bits_to_float) || IS(log2_32) || IS(log2_32_ceil) || IS(is_mask_32) || IS(is_power_of2_32) ||
            IS(is_shifted_mask_32) || IS(sign_extend32) || IS(make_64))
            TORCH_CHECK(x <= UINT32_MAX, "Expected uint32");
        if (IS(make_64)) TORCH_CHECK(y <= UINT32_MAX, "Expected uint32");
        if (IS(sign_extend32) || IS(sign_extend64)) {
            TORCH_CHECK(y >= 1 && y <= (IS(sign_extend32) ? 32 : 64), "Invalid sign width");
            return LL2NUM(IS(sign_extend32) ? SignExtend32(x, y) : SignExtend64(x, y));
        }
        if (IS(bits_to_double)) return DBL2NUM(BitsToDouble(x));
        if (IS(bits_to_float)) return DBL2NUM(BitsToFloat(x));
        if (IS(mask_leading_ones) || IS(mask_leading_zeros) || IS(mask_trailing_ones) || IS(mask_trailing_zeros))
            TORCH_CHECK(x <= 64, "Invalid mask width");
#define WORD(name, expression) if (IS(name)) return ULL2NUM(expression)
#define BOOL_OP(name, fn) if (IS(name)) return flag(fn(x))
        BOOL_OP(is_mask_32, isMask_32); BOOL_OP(is_mask_64, isMask_64);
        BOOL_OP(is_power_of2_32, isPowerOf2_32); BOOL_OP(is_power_of2_64, isPowerOf2_64);
        BOOL_OP(is_shifted_mask_32, isShiftedMask_32); BOOL_OP(is_shifted_mask_64, isShiftedMask_64);
        WORD(absolute_difference, AbsoluteDifference(x, y));
        WORD(greatest_common_divisor64, GreatestCommonDivisor64(x, y));
        WORD(hi_32, Hi_32(x)); WORD(lo_32, Lo_32(x)); WORD(make_64, Make_64(x, y));
        WORD(log2_32, Log2_32(x)); WORD(log2_32_ceil, Log2_32_Ceil(x));
        WORD(log2_64, Log2_64(x)); WORD(log2_64_ceil, Log2_64_Ceil(x));
        WORD(min_align, MinAlign(x, y)); WORD(next_power_of2, NextPowerOf2(x));
        WORD(offset_to_alignment, OffsetToAlignment(x, y)); WORD(power_of2_ceil, PowerOf2Ceil(x));
        WORD(power_of2_floor, PowerOf2Floor(x)); WORD(saturating_add, SaturatingAdd(x, y));
        WORD(saturating_multiply, SaturatingMultiply(x, y));
        WORD(saturating_multiply_add, SaturatingMultiplyAdd(x, y, z));
        WORD(align_down, alignDown(x, y, z)); WORD(align_to, alignTo(x, y, z));
        WORD(count_leading_ones, countLeadingOnes(x)); WORD(count_leading_zeros, countLeadingZeros(x));
        WORD(count_population, countPopulation(x)); WORD(count_trailing_ones, countTrailingOnes(x));
        WORD(count_trailing_zeros, countTrailingZeros(x)); WORD(divide_ceil, divideCeil(x, y));
        WORD(find_first_set, findFirstSet(x)); WORD(find_last_set, findLastSet(x));
        WORD(mask_leading_ones, maskLeadingOnes<uint64_t>(x)); WORD(mask_leading_zeros, maskLeadingZeros<uint64_t>(x));
        WORD(mask_trailing_ones, maskTrailingOnes<uint64_t>(x)); WORD(mask_trailing_zeros, maskTrailingZeros<uint64_t>(x));
        WORD(reverse_bits, reverseBits(x));
#undef WORD
#undef BOOL_OP
        throw Mismatch{};
    });
}
using Vector = c10::SmallVector<int64_t, 4>;
using Vec = Owned<Vector>;
VALUE vector_class;

Vector vector_arg(VALUE arg) {
    if (rb_typeddata_is_kind_of(arg, &Vec::type)) return Vec::get(arg);
    if (!RB_TYPE_P(arg, T_ARRAY)) throw Mismatch{};
    Vector out;
    for (long i = 0; i < RARRAY_LEN(arg); ++i) out.push_back(integer(rb_ary_entry(arg, i)));
    return out;
}

size_t vector_size(VALUE n, size_t used = 0) {
    auto count = position(n);
    TORCH_CHECK(count <= Vector{}.max_size() - used, "Vector length overflow");
    return count;
}

VALUE vector_new(int argc, VALUE* argv, VALUE klass) {
    rb_check_arity(argc, 0, 2);
    return checked([&] {
        if (!argc) return Vec::create(klass);
        if (argc == 1 && !RB_INTEGER_TYPE_P(argv[0])) return Vec::create(klass, vector_arg(argv[0]));
        return Vec::create(klass, vector_size(argv[0]), argc == 2 ? integer(argv[1]) : 0);
    });
}

VALUE vector_read(VALUE self) {
    return checked([&]() -> VALUE {
        const auto& v = Vec::get(self);
        auto op = rb_frame_this_func();
        if (IS(empty)) return flag(v.empty());
        if (IS(size)) return SIZET2NUM(v.size());
        if (IS(size_in_bytes)) return SIZET2NUM(v.size_in_bytes());
        if (IS(capacity)) return SIZET2NUM(v.capacity());
        if (IS(capacity_in_bytes)) return SIZET2NUM(v.capacity_in_bytes());
        if (IS(max_size)) return SIZET2NUM(v.max_size());
        if (IS(data)) {
            VALUE result = rb_ary_new_capa(v.size());
            for (auto item : v) rb_ary_push(result, LL2NUM(item));
            return result;
        }
        TORCH_CHECK(!v.empty(), "Empty vector");
        return LL2NUM(IS(front) ? v.front() : v.back());
    });
}

VALUE vector_get(VALUE self, VALUE arg) {
    return checked([&]() -> VALUE {
        const auto& v = Vec::get(self);
        ID op = rb_frame_this_func();
        if (IS(==) || IS(!=) || IS(<)) {
            if (!rb_typeddata_is_kind_of(arg, &Vec::type) && !IS(<)) return flag(IS(!=));
            const auto& w = Vec::get(arg);
            return flag(IS(==) ? v == w : IS(!=) ? v != w : v < w);
        }
        auto i = position(arg);
        TORCH_CHECK(i < v.size(), "Invalid vector index");
        return LL2NUM(v.at(i));
    });
}

VALUE vector_write(int argc, VALUE* argv, VALUE self) {
    rb_check_frozen(self);
    auto op = rb_frame_this_func();
    int minimum = IS(clear) || IS(pop_back) || IS(pop_back_val) ? 0 : IS(insert) ? 2 : 1;
    rb_check_arity(argc, minimum, minimum + (IS(insert) || IS(append) || IS(assign) || IS(erase) || IS(resize)));
    if (IS(swap)) rb_check_frozen(argv[0]);
    return checked([&]() -> VALUE {
        auto& v = Vec::get(self);
        if (IS(clear)) v.clear();
        else if (IS(swap)) {
            if (self != argv[0]) v.swap(Vec::get(argv[0]));
        } else if (IS(reserve)) v.reserve(vector_size(argv[0]));
        else if (IS(resize)) v.resize(vector_size(argv[0]), argc == 2 ? integer(argv[1]) : 0);
        else if (IS(pop_back) || IS(pop_back_val) || IS(pop_back_n)) {
            size_t n = argc ? position(argv[0]) : 1;
            TORCH_CHECK(n <= v.size(), "Not enough elements");
            if (IS(pop_back_val)) return LL2NUM(v.pop_back_val());
            if (IS(pop_back)) v.pop_back();
            else v.pop_back_n(n);
        } else if (IS(push_back) || IS(emplace_back)) {
            auto item = integer(argv[0]);
            if (IS(emplace_back)) return LL2NUM(v.emplace_back(item));
            v.push_back(item);
        } else if (IS(assign) || IS(append)) {
            if (argc == 2) {
                auto n = vector_size(argv[0], IS(assign) ? 0 : v.size());
                if (IS(assign)) v.assign(n, integer(argv[1]));
                else v.append(n, integer(argv[1]));
            } else {
                auto src = vector_arg(argv[0]);
                if (IS(assign)) v.assign(src.begin(), src.end());
                else v.append(src.begin(), src.end());
            }
        } else {
            auto i = position(argv[0]);
            TORCH_CHECK(i <= v.size(), "Invalid vector position");
            if (IS(erase)) {
                auto end = argc == 2 ? position(argv[1]) : i + 1;
                TORCH_CHECK(i <= end && end <= v.size(), "Invalid erase range");
                v.erase(v.begin() + i, v.begin() + end);
            } else if (argc == 3) {
                v.insert(v.begin() + i, vector_size(argv[1], v.size()), integer(argv[2]));
            } else if (RB_INTEGER_TYPE_P(argv[1])) v.insert(v.begin() + i, integer(argv[1]));
            else {
                auto src = vector_arg(argv[1]);
                v.insert(v.begin() + i, src.begin(), src.end());
            }
            return SIZET2NUM(i);
        }
        return Qnil;
    });
}

using Number = c10::complex<double>;
using Complex = Owned<Number>;
VALUE complex_class;
double real_arg(VALUE v) {
    return argument(v, c10::FloatType::get()).toDouble();
}
Number number(VALUE v) {
    if (rb_typeddata_is_kind_of(v, &Owned<c10::complex<float>>::type)) return Number(Owned<c10::complex<float>>::get(v));
    if (rb_typeddata_is_kind_of(v, &Complex::type)) return Complex::get(v);
    if (RB_TYPE_P(v, T_COMPLEX)) return argument(v, c10::ComplexType::get()).toComplexDouble();
    return Number(real_arg(v), 0);
}
VALUE complex_new(int argc, VALUE* argv, VALUE klass) {
    rb_check_arity(argc, 0, 2);
    return checked([&] {
        if (!argc) return Complex::create(klass, 0.0, 0.0);
        if (argc == 1) return Complex::create(klass, number(argv[0]));
        return Complex::create(klass, real_arg(argv[0]), real_arg(argv[1]));
    });
}
VALUE complex_read(int argc, VALUE* argv, VALUE self) {
    auto op = rb_frame_this_func();
    rb_check_arity(argc, 0, IS(real) || IS(imag) ? 1 : 0);
    if (argc) rb_check_frozen(self);
    return checked([&]() -> VALUE {
        auto& z = Complex::get(self);
        if (argc) {
            if (IS(real)) z.real(real_arg(argv[0]));
            else z.imag(real_arg(argv[0]));
            return Qnil;
        }
        if (IS(real)) return DBL2NUM(z.real());
        if (IS(imag)) return DBL2NUM(z.imag());
        if (IS(to_bool)) return flag(static_cast<bool>(z));
        if (IS(to_c)) {
            auto result = [&] { return rb_complex_new(DBL2NUM(z.real()), DBL2NUM(z.imag())); };
            return protect(result);
        }
        if (IS(-@)) return Complex::create(complex_class, -z);
        return Complex::create(complex_class, +z);
    });
}
VALUE complex_binary(VALUE self, VALUE arg) {
    auto op = rb_frame_this_func();
    if (IS(add!) || IS(sub!) || IS(mul!) || IS(div!) || IS(assign)) rb_check_frozen(self);
    return checked([&]() -> VALUE {
        auto& z = Complex::get(self);
        if ((IS(==) || IS(!=)) && !rb_typeddata_is_kind_of(arg, &Complex::type) &&
            !RB_TYPE_P(arg, T_COMPLEX) && !RB_INTEGER_TYPE_P(arg) && !RB_FLOAT_TYPE_P(arg)) return flag(IS(!=));
        auto apply = [&](const auto& other) -> VALUE {
            if (IS(==)) return flag(z == other);
            if (IS(!=)) return flag(z != other);
            if (IS(+)) return Complex::create(complex_class, z + other);
            if (IS(-)) return Complex::create(complex_class, z - other);
            if (IS(*)) return Complex::create(complex_class, z * other);
            if (IS(/)) return Complex::create(complex_class, z / other);
            if (IS(add!)) z += other;
            else if (IS(sub!)) z -= other;
            else if (IS(mul!)) z *= other;
            else if (IS(div!)) z /= other;
            else z = other;
            return self;
        };
        if (RB_FLOAT_TYPE_P(arg) || RB_INTEGER_TYPE_P(arg)) return apply(real_arg(arg));
        return apply(number(arg));
    });
}

void register_values(VALUE core) {
    vector_class = rb_define_class_under(core, "SmallVector", rb_cObject);
    rb_global_variable(&vector_class);
    rb_undef_alloc_func(vector_class);
    rb_define_singleton_method(vector_class, "new", RUBY_METHOD_FUNC(vector_new), -1);
    for (auto name : {"size", "size_in_bytes", "empty", "capacity", "capacity_in_bytes", "max_size", "data", "front", "back"})
        rb_define_method(vector_class, name, RUBY_METHOD_FUNC(vector_read), 0);
    for (auto name : {"at", "[]", "==", "!=", "<"})
        rb_define_method(vector_class, name, RUBY_METHOD_FUNC(vector_get), 1);
    for (auto name : {"clear", "swap", "reserve", "resize", "pop_back", "pop_back_n", "pop_back_val",
                      "push_back", "emplace_back", "insert", "erase", "append", "assign"})
        rb_define_method(vector_class, name, RUBY_METHOD_FUNC(vector_write), -1);
    complex_class = rb_define_class_under(core, "Complex", rb_cObject);
    rb_global_variable(&complex_class);
    rb_undef_alloc_func(complex_class);
    rb_define_singleton_method(complex_class, "new", RUBY_METHOD_FUNC(complex_new), -1);
    for (auto name : {"real", "imag", "to_bool", "to_c", "-@", "+@"})
        rb_define_method(complex_class, name, RUBY_METHOD_FUNC(complex_read), -1);
    for (auto name : {"==", "!=", "+", "-", "*", "/", "add!", "sub!", "mul!", "div!", "assign"})
        rb_define_method(complex_class, name, RUBY_METHOD_FUNC(complex_binary), 1);
}
template<class T> VALUE display(VALUE self) {
    return checked([&] {
        std::ostringstream stream;
        stream << Owned<T>::get(self);
        return ruby_string(stream.str());
    });
}
template<class T> VALUE compare(VALUE self, VALUE other) {
    return checked([&] {
        bool ne = rb_frame_this_func() == rb_intern("!=");
        if (!rb_typeddata_is_kind_of(other, &Owned<T>::type)) return flag(ne);
        return flag((Owned<T>::get(self) == Owned<T>::get(other)) != ne);
    });
}
VALUE type_display(VALUE self) {
    return checked([&] {
        std::ostringstream stream;
        stream << *Descriptor::get(self);
        return ruby_string(stream.str());
    });
}
void operators(VALUE core) {
#define SHOW(type, name) rb_define_method(rb_const_get(core, rb_intern(name)), "to_s", RUBY_METHOD_FUNC(display<type>), 0)
#define COMPARE(type, name) for (auto op : {"==", "!="}) rb_define_method(rb_const_get(core, rb_intern(name)), op, RUBY_METHOD_FUNC(compare<type>), 1)
    SHOW(c10::AliasInfo, "AliasInfo");
    SHOW(c10::Argument, "Argument");
    SHOW(c10::FunctionSchema, "FunctionSchema");
    SHOW(c10::OperatorName, "OperatorName");
    SHOW(c10::DispatchKeySet, "DispatchKeySet");
    SHOW(c10::SymInt, "SymInt");
    SHOW(c10::SymBool, "SymBool");
    SHOW(c10::SymFloat, "SymFloat");
    SHOW(c10::Half, "Half");
    SHOW(c10::BFloat16, "BFloat16");
    SHOW(c10::Float8_e4m3fn, "Float8E4M3FN");
    SHOW(c10::Float8_e5m2, "Float8E5M2");
    SHOW(c10::Float8_e4m3fnuz, "Float8E4M3FNUZ");
    SHOW(c10::Float8_e5m2fnuz, "Float8E5M2FNUZ");
    SHOW(c10::Float8_e8m0fnu, "Float8E8M0FNU");
    SHOW(Vector, "SmallVector");
    SHOW(Number, "Complex");
    COMPARE(c10::AliasInfo, "AliasInfo");
    COMPARE(c10::Argument, "Argument");
    COMPARE(c10::FunctionSchema, "FunctionSchema");
    COMPARE(c10::OperatorName, "OperatorName");
    COMPARE(c10::Symbol, "Symbol");
    COMPARE(c10::impl::GenericDict, "Dict");
    COMPARE(c10::impl::GenericList, "List");
    rb_define_method(rb_const_get(core, rb_intern("Type")), "to_s", RUBY_METHOD_FUNC(type_display), 0);
#undef COMPARE
#undef SHOW
}
#undef IS

void register_all(VALUE core) {
    register_values(core);
    operators(core);
    shapes::register_all(core);
    view_class = rb_define_class_under(core, "StringView", rb_cObject);
    rb_global_variable(&view_class);
    rb_undef_alloc_func(view_class);
    rb_define_singleton_method(view_class, "new", RUBY_METHOD_FUNC(make_view), -1);
    for (auto name : {"size", "empty", "length", "max_size", "data", "to_s", "front", "back"})
        rb_define_method(view_class, name, RUBY_METHOD_FUNC(view_read), 0);
    for (auto name : {"at", "[]"}) rb_define_method(view_class, name, RUBY_METHOD_FUNC(view_at), 1);
    for (auto name : {"remove_prefix", "remove_suffix", "assign", "swap"})
        rb_define_method(view_class, name, RUBY_METHOD_FUNC(view_write), 1);
    rb_define_method(view_class, "compare", RUBY_METHOD_FUNC(view_compare), -1);
    rb_define_method(view_class, "substr", RUBY_METHOD_FUNC(view_slice), -1);
    for (auto name : {"starts_with", "ends_with", "find", "rfind", "find_first_of", "find_first_not_of",
                      "find_last_of", "find_last_not_of"})
        rb_define_method(view_class, name, RUBY_METHOD_FUNC(view_search), -1);
    dynamic_class = rb_define_class_under(core, "DynamicType", rb_const_get(core, rb_intern("Type")));
    rb_global_variable(&dynamic_class);
    rb_undef_alloc_func(dynamic_class);
    rb_define_singleton_method(dynamic_class, "create", RUBY_METHOD_FUNC(dynamic_new), 1);
    for (auto name : {"name", "tag", "fallback", "dynamic_kind"})
        rb_define_method(dynamic_class, name, RUBY_METHOD_FUNC(dynamic_read), 0);
    auto traits = rb_define_module_under(core, "DynamicTypeTrait");
    for (auto name : {"tag_value", "get_base_type"})
        rb_define_singleton_method(traits, name, RUBY_METHOD_FUNC(trait), 1);
    auto math = rb_define_module_under(core, "LLVM");
    for (auto name : {"log2", "float_to_bits", "double_to_bits", "bits_to_float", "bits_to_double",
                      "is_int_n", "is_uint_n", "max_int_n", "min_int_n", "max_uint_n", "sign_extend32",
                      "sign_extend64", "is_mask_32", "is_mask_64", "is_power_of2_32", "is_power_of2_64",
                      "is_shifted_mask_32", "is_shifted_mask_64", "absolute_difference", "greatest_common_divisor64",
                      "hi_32", "lo_32", "make_64", "log2_32", "log2_32_ceil", "log2_64", "log2_64_ceil",
                      "min_align", "next_power_of2", "offset_to_alignment", "power_of2_ceil", "power_of2_floor",
                      "saturating_add", "saturating_multiply", "saturating_multiply_add", "align_down", "align_to",
                      "count_leading_ones", "count_leading_zeros", "count_population", "count_trailing_ones",
                      "count_trailing_zeros", "divide_ceil", "find_first_set", "find_last_set", "mask_leading_ones",
                      "mask_leading_zeros", "mask_trailing_ones", "mask_trailing_zeros", "reverse_bits"})
        rb_define_singleton_method(math, name, RUBY_METHOD_FUNC(math_call), -1);
}
}
}
