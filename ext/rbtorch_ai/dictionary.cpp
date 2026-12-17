#include <c10/util/Exception.h>
#include <torch/ordered_dict.h>
#include "api.hpp"

namespace rbtorch {
using Dict = torch::OrderedDict<std::string, VALUE>;
using Dictionary = Owned<Dict>;

// Pin Ruby values while LibTorch owns the ordered key/value pairs.
template<> const rb_data_type_t Dictionary::type = {
    "RbTorchAI::OrderedDict", {
        [](void* p) {
            if (p) for (auto& item : *static_cast<Dict*>(p)) rb_gc_mark(item.value());
        },
        [](void* p) { delete static_cast<Dict*>(p); }
    }, nullptr, nullptr, RUBY_TYPED_FREE_IMMEDIATELY
};

namespace ordered {
// OrderedDict(std::string key_description), OrderedDict(const OrderedDict&) and
// OrderedDict(std::initializer_list<Item>) (Array of [key, value] pairs or Items).
VALUE create(int argc, VALUE* argv, VALUE klass) {
    rb_check_arity(argc, 0, 1);
    return checked([&] {
        if (argc && rb_typeddata_is_kind_of(argv[0], &Dictionary::type))
            return Dictionary::create(klass, Dict(Dictionary::get(argv[0])));
        if (argc && RB_TYPE_P(argv[0], T_ARRAY)) {
            VALUE result = Dictionary::create(klass, "Key");
            auto& dict = Dictionary::get(result);
            for (long i = 0; i < RARRAY_LEN(argv[0]); ++i) {
                VALUE item = rb_ary_entry(argv[0], i);
                if (!RB_TYPE_P(item, T_ARRAY)) item = rb_funcall(item, rb_intern("pair"), 0);
                TORCH_CHECK(RARRAY_LEN(item) == 2, "Expected [key, value] pairs");
                dict.insert(string_arg(rb_ary_entry(item, 0)), rb_ary_entry(item, 1));
            }
            return result;
        }
        return Dictionary::create(klass, argc ? string_arg(argv[0]) : "Key");
    });
}

VALUE insert(VALUE self, VALUE key, VALUE value) {
    return checked([&] { return Dictionary::get(self).insert(string_arg(key), value); });
}

VALUE read(VALUE self) {
    return checked([&]() -> VALUE {
        auto& dict = Dictionary::get(self);
        auto op = rb_frame_this_func();
        if (op == rb_intern("size")) return SIZET2NUM(dict.size());
        if (op == rb_intern("is_empty")) return dict.is_empty() ? Qtrue : Qfalse;
        if (op == rb_intern("key_description")) return ruby_string(dict.key_description());
        if (op == rb_intern("clear")) {
            dict.clear();
            return Qnil;
        }
        auto convert = [&] {
            auto result = rb_ary_new_capa(dict.size());
            for (auto& item : dict) {
                VALUE key = rb_utf8_str_new(item.key().data(), item.key().size());
                rb_ary_push(result, rb_ary_new_from_args(2, key, item.value()));
            }
            return result;
        };
        return protect(convert);
    });
}

VALUE modify(VALUE self, VALUE value) {
    return checked([&]() -> VALUE {
        auto& dict = Dictionary::get(self);
        auto op = rb_frame_this_func();
        if (op == rb_intern("assign")) {
            if (self != value) dict = Dictionary::get(value);
            return self;
        }
        if (op == rb_intern("update")) {
            TORCH_CHECK(self != value, "Cannot update a dictionary from itself");
            dict.update(Dictionary::get(value));
        } else if (op == rb_intern("reserve")) {
            auto capacity = integer(value);
            TORCH_CHECK(capacity >= 0, "Negative capacity");
            dict.reserve(capacity);
        } else {
            auto key = string_arg(value);
            if (op == rb_intern("contains")) return dict.contains(key) ? Qtrue : Qfalse;
            if (op == rb_intern("find")) {
                auto p = dict.find(key);
                return p ? *p : Qnil;
            }
            if (op == rb_intern("fetch_key")) return dict[key];
            dict.erase(key);
        }
        return Qnil;
    });
}
} // namespace ordered

void register_dictionary(VALUE mod) {
    auto klass = rb_define_class_under(mod, "OrderedDict", rb_cObject);
    rb_undef_alloc_func(klass);
    rb_define_singleton_method(klass, "new", RUBY_METHOD_FUNC(ordered::create), -1);
    rb_define_method(klass, "close", RUBY_METHOD_FUNC(Dictionary::close), 0);
    rb_define_method(klass, "insert", RUBY_METHOD_FUNC(ordered::insert), 2);
    rb_define_private_method(klass, "fetch_key", RUBY_METHOD_FUNC(ordered::modify), 1);
    for (auto name : {"clear","size","is_empty","key_description","pairs"})
        rb_define_method(klass, name, RUBY_METHOD_FUNC(ordered::read), 0);
    for (auto name : {"contains","find","erase","reserve","update","assign"})
        rb_define_method(klass, name, RUBY_METHOD_FUNC(ordered::modify), 1);
}
}
