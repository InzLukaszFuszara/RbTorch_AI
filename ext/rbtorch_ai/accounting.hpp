#pragma once
#include <c10/core/Allocator.h>
#include <c10/util/ConstexprCrc.h>
#include <c10/util/env.h>
#include <c10/util/error.h>
#include <c10/util/safe_numerics.h>
#include <c10/util/Bitset.h>
#include "api.hpp"

namespace rbtorch::utilities { uint64_t unsigned_word(VALUE); }

namespace rbtorch::accounting {
using namespace c10::CachingAllocator;
using utilities::unsigned_word;
using Crc = Owned<c10::util::crc64_t>;
VALUE crc_class;

template<class T> VALUE create(VALUE klass) {
    return checked([&] { return Owned<T>::create(klass); });
}

template<class T> VALUE update(VALUE self, VALUE value) {
    ID op = rb_frame_this_func();
    return checked([&] {
        auto n = integer(value);
        auto& stat = Owned<T>::get(self);
        if constexpr (std::is_same_v<T, Stat>) {
            TORCH_CHECK(n >= 0 && uint64_t(n) <= SIZE_MAX, "Expected size_t");
            if (op == rb_intern("decrease")) {
                TORCH_CHECK(n <= stat.current && stat.freed <= INT64_MAX - n, "Invalid decrement");
                stat.decrease(n);
            } else {
                TORCH_CHECK(std::max(stat.current, stat.allocated) <= INT64_MAX - n, "Counter overflow");
                stat.increase(n);
            }
        } else {
            TORCH_CHECK(stat.count < INT64_MAX && (n >= 0 ? stat.total <= INT64_MAX - n :
                        stat.total >= INT64_MIN - n), "Duration overflow");
            stat.increase(n);
        }
        return Qnil;
    });
}

template<class T> VALUE field(VALUE self) {
    ID op = rb_frame_this_func();
    return checked([&]() -> VALUE {
        auto& stat = Owned<T>::get(self);
        if (op == rb_intern("reset_peak")) stat.reset_peak();
        else if (op == rb_intern("reset_accumulated")) stat.reset_accumulated();
        else if constexpr (std::is_same_v<T, Stat>) {
            if (op == rb_intern("current")) return LL2NUM(stat.current);
            if (op == rb_intern("peak")) return LL2NUM(stat.peak);
            if (op == rb_intern("allocated")) return LL2NUM(stat.allocated);
            return LL2NUM(stat.freed);
        } else {
            if (op == rb_intern("total")) return LL2NUM(stat.total);
            if (op == rb_intern("count")) return LL2NUM(stat.count);
            if (op == rb_intern("min")) return LL2NUM(stat.min);
            return LL2NUM(stat.max);
        }
        return Qnil;
    });
}

VALUE selected(VALUE, VALUE values) {
    rb_need_block();
    return checked([&] {
        StatTypes mask{};
        if (!RB_TYPE_P(values, T_ARRAY) || RARRAY_LEN(values) != long(mask.size())) throw Mismatch{};
        for (size_t i = 0; i < mask.size(); ++i) mask[i] = boolean(rb_ary_entry(values, i));
        for_each_selected_stat_type(mask, [](size_t index) {
            auto yield = [&] { return rb_yield(SIZET2NUM(index)); };
            protect(yield);
        });
        return Qnil;
    });
}

VALUE format(VALUE, VALUE value) {
    return checked([&] { return ruby_string(format_size(unsigned_word(value))); });
}

VALUE crc(int argc, VALUE* argv, VALUE) {
    rb_check_arity(argc, 1, 2);
    return checked([&] {
        auto bytes = string_arg(argv[0]);
        auto n = argc == 2 ? unsigned_word(argv[1]) : bytes.size();
        TORCH_CHECK(n <= bytes.size(), "Length exceeds input");
        return Crc::create(crc_class, argc == 1 ? c10::util::crc64(std::string_view(bytes)) :
                           c10::util::crc64(bytes.data(), n));
    });
}
VALUE crc_new(VALUE klass, VALUE value) {
    return checked([&] { return Crc::create(klass, unsigned_word(value)); });
}
VALUE checksum(VALUE self) {
    return checked([&] { return ULL2NUM(Crc::get(self).checksum()); });
}

VALUE environment(VALUE, VALUE key) {
    ID op = rb_frame_this_func();
    return checked([&]() -> VALUE {
        if (op == rb_intern("str_error")) {
            auto n = integer(key);
            TORCH_CHECK(n >= INT_MIN && n <= INT_MAX, "Invalid errno");
            return ruby_string(c10::utils::str_error(n));
        }
        auto name = string_arg(key);
        TORCH_CHECK(name.find('\0') == std::string::npos, "Invalid name");
        if (op == rb_intern("has_env")) return c10::utils::has_env(name.c_str()) ? Qtrue : Qfalse;
        if (op == rb_intern("check_env")) {
            auto flag = c10::utils::check_env(name.c_str());
            return flag ? (*flag ? Qtrue : Qfalse) : Qnil;
        }
        auto value = c10::utils::get_env(name.c_str());
        return value ? ruby_string(*value) : Qnil;
    });
}

template<class T> VALUE pair_result(bool overflow, T result) {
    auto pack = [&] {
        VALUE value = std::is_signed_v<T> ? LL2NUM(result) : ULL2NUM(result);
        return rb_ary_new_from_args(2, overflow ? Qtrue : Qfalse, value);
    };
    return protect(pack);
}

VALUE arithmetic(int argc, VALUE* argv, VALUE) {
    bool add = rb_frame_this_func() == rb_intern("add_overflows");
    rb_check_arity(argc, 2, add ? 2 : 3);
    return checked([&] {
        if (argc == 3 && boolean(argv[2])) {
            int64_t result = 0;
            bool overflow = c10::mul_overflows(integer(argv[0]), integer(argv[1]), &result);
            return pair_result(overflow, result);
        }
        uint64_t a = unsigned_word(argv[0]), b = unsigned_word(argv[1]), result = 0;
        bool overflow = add ? c10::add_overflows(a, b, &result) : c10::mul_overflows(a, b, &result);
        return pair_result(overflow, result);
    });
}

VALUE product(int argc, VALUE* argv, VALUE) {
    rb_check_arity(argc, 1, 3);
    if (argc == 2) rb_error_arity(argc, 3, 3);
    return checked([&] {
        if (!RB_TYPE_P(argv[0], T_ARRAY)) throw Mismatch{};
        uint64_t first = argc == 3 ? unsigned_word(argv[1]) : 0;
        uint64_t last = argc == 3 ? unsigned_word(argv[2]) : RARRAY_LEN(argv[0]);
        TORCH_CHECK(first <= last && last <= uint64_t(RARRAY_LEN(argv[0])), "Invalid iterator range");
        std::vector<uint64_t> data;
        for (auto i = first; i < last; ++i) data.push_back(unsigned_word(rb_ary_entry(argv[0], i)));
        uint64_t result = 0;
        bool overflow = argc == 3 ? c10::safe_multiplies_u64(data.begin(), data.end(), &result)
                                  : c10::safe_multiplies_u64(data, &result);
        return pair_result(overflow, result);
    });
}

template<class T> void define_stat(VALUE mod, const char* name, std::initializer_list<const char*> fields) {
    VALUE klass = rb_define_class_under(mod, name, rb_cObject);
    rb_undef_alloc_func(klass);
    rb_define_singleton_method(klass, "new", RUBY_METHOD_FUNC(create<T>), 0);
    rb_define_method(klass, "increase", RUBY_METHOD_FUNC(update<T>), 1);
    if constexpr (std::is_same_v<T, Stat>) rb_define_method(klass, "decrease", RUBY_METHOD_FUNC(update<T>), 1);
    for (auto key : fields) rb_define_method(klass, key, RUBY_METHOD_FUNC(field<T>), 0);
    for (auto key : {"reset_peak", "reset_accumulated"}) rb_define_method(klass, key, RUBY_METHOD_FUNC(field<T>), 0);
}

VALUE different(VALUE self, VALUE other) {
    using Bits = Owned<c10::utils::bitset>;
    return checked([&] { return Bits::get(self) != Bits::get(other) ? Qtrue : Qfalse; });
}

VALUE subtype(int argc, VALUE* argv, VALUE self) {
    rb_check_arity(argc, 1, 2);
    return checked([&] {
        using Descriptor = Owned<c10::TypePtr>;
        auto& type = Descriptor::get(self);
        auto& other = Descriptor::get(argv[0]);
        bool explain = argc == 2 && !NIL_P(argv[1]);
        if (explain && !RB_TYPE_P(argv[1], T_STRING)) throw Mismatch{};
        std::ostringstream stream;
        bool result = type->isSubtypeOfExt(*other, explain ? &stream : nullptr);
        if (explain) {
            auto text = stream.str();
            auto append = [&] { return rb_str_cat(argv[1], text.data(), text.size()); };
            protect(append);
        }
        return result ? Qtrue : Qfalse;
    });
}

void register_all(VALUE core) {
    rb_define_method(rb_const_get(core, rb_intern("Type")), "is_subtype_of_ext", RUBY_METHOD_FUNC(subtype), -1);
    rb_define_method(rb_const_get(core, rb_intern("Bitset")), "!=", RUBY_METHOD_FUNC(different), 1);
    rb_global_variable(&crc_class);
    VALUE mod = rb_define_module_under(core, "CachingAllocator");
    define_stat<Stat>(mod, "Stat", {"current", "peak", "allocated", "freed"});
    define_stat<DurationStat>(mod, "DurationStat", {"total", "count", "min", "max"});
    rb_define_singleton_method(mod, "format_size", RUBY_METHOD_FUNC(format), 1);
    rb_define_singleton_method(mod, "for_each_selected_stat_type", RUBY_METHOD_FUNC(selected), 1);
    VALUE util = rb_define_module_under(core, "Util");
    crc_class = rb_define_class_under(util, "Crc64T", rb_cObject);
    rb_undef_alloc_func(crc_class);
    rb_define_singleton_method(crc_class, "new", RUBY_METHOD_FUNC(crc_new), 1);
    rb_define_method(crc_class, "checksum", RUBY_METHOD_FUNC(checksum), 0);
    rb_define_singleton_method(util, "crc64", RUBY_METHOD_FUNC(crc), -1);
    VALUE utils = rb_define_module_under(core, "Utils");
    for (auto key : {"get_env", "has_env", "check_env", "str_error"})
        rb_define_singleton_method(utils, key, RUBY_METHOD_FUNC(environment), 1);
    for (auto key : {"add_overflows", "mul_overflows"})
        rb_define_singleton_method(core, key, RUBY_METHOD_FUNC(arithmetic), -1);
    rb_define_singleton_method(core, "safe_multiplies_u64", RUBY_METHOD_FUNC(product), -1);
}
}
