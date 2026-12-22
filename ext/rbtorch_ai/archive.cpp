#include <torch/serialize.h>
#include <torch/expanding_array.h>
#include <torch/enum.h>
#include "ruby_headers.hpp"
#include "bridge.hpp"

namespace rbtorch {
VALUE unpack(const c10::IValue&);

namespace serialization {
using Input = torch::serialize::InputArchive;
using Output = torch::serialize::OutputArchive;
using Unit = std::shared_ptr<torch::jit::CompilationUnit>;
using at::Tensor;
static VALUE unit_class;

template<class T>
struct Object {
    static const rb_data_type_t type;
    static void release_archive(void* p) { delete static_cast<T*>(p); }

    static T& ref(VALUE obj) {
        if (!rb_typeddata_is_kind_of(obj, &type)) throw Mismatch{};
        auto p = static_cast<T*>(RTYPEDDATA_DATA(obj));
        TORCH_CHECK(p, "Archive closed or moved");
        return *p;
    }

    template<class... Args>
    static VALUE create(VALUE klass, Args&&... args) {
        auto alloc = [&] { return TypedData_Wrap_Struct(klass, &type, nullptr); };
        VALUE obj = protect(alloc);
        RTYPEDDATA_DATA(obj) = new T(std::forward<Args>(args)...);
        return obj;
    }

    static VALUE close(VALUE self) {
        delete static_cast<T*>(RTYPEDDATA_DATA(self));
        RTYPEDDATA_DATA(self) = nullptr;
        return Qnil;
    }

    static VALUE assign(VALUE self, VALUE other) {
        return checked([&] {
            ref(other);
            if (self != other) {
                close(self);
                RTYPEDDATA_DATA(self) = std::exchange(RTYPEDDATA_DATA(other), nullptr);
            }
            return self;
        });
    }
};

template<class T>
const rb_data_type_t Object<T>::type = {
    "RbTorchAI::Serialize", {nullptr, Object<T>::release_archive},
    nullptr, nullptr, RUBY_TYPED_FREE_IMMEDIATELY
};

} // namespace serialization

// Archives passed to Module#save and Module#load (torch::nn::operator<< and operator>>).
torch::serialize::OutputArchive* output_archive(VALUE value) {
    if (!rb_typeddata_is_kind_of(value, &serialization::Object<serialization::Output>::type)) return nullptr;
    return &serialization::Object<serialization::Output>::ref(value);
}

torch::serialize::InputArchive* input_archive(VALUE value) {
    if (!rb_typeddata_is_kind_of(value, &serialization::Object<serialization::Input>::type)) return nullptr;
    return &serialization::Object<serialization::Input>::ref(value);
}

namespace serialization {
VALUE input_new(VALUE klass) {
    return checked([&] { return Object<Input>::create(klass); });
}

VALUE output_new(int argc, VALUE* argv, VALUE klass) {
    rb_check_arity(argc, 0, 1);
    return checked([&] {
        if (!argc) return Object<Output>::create(klass);
        return Object<Output>::create(klass, Object<Unit>::ref(argv[0]));
    });
}

VALUE compilation_unit(VALUE self) {
    return checked([&] {
        return Object<Unit>::create(unit_class, Object<Output>::ref(self).compilation_unit());
    });
}

std::string path(VALUE v) {
    auto s = string_arg(v);
    TORCH_CHECK(s.find('\0') == std::string::npos, "Null byte in path");
    return s;
}

std::optional<c10::Device> device(VALUE v) {
    if (NIL_P(v)) return std::nullopt;
    return as_device(v);
}

VALUE load_from(VALUE self, VALUE source, VALUE location, VALUE bytes) {
    return checked([&] {
        auto& in = Object<Input>::ref(self);
        auto target = device(location);
        if (boolean(bytes)) {
            if (!RB_TYPE_P(source, T_STRING)) throw Mismatch{};
            in.load_from(RSTRING_PTR(source), RSTRING_LEN(source), target);
        } else in.load_from(path(source), target);
        return self;
    });
}

VALUE save_to(VALUE self, VALUE destination) {
    return checked([&] {
        auto& out = Object<Output>::ref(self);
        if (!NIL_P(destination)) {
            out.save_to(path(destination));
            return Qnil;
        }
        std::ostringstream stream;
        out.save_to(stream);
        auto data = stream.str();
        auto convert = [&] { return rb_str_new(data.data(), data.size()); };
        return protect(convert);
    });
}

c10::IValue scalar(VALUE v) {
    if (RB_INTEGER_TYPE_P(v)) return integer(v);
    if (RB_FLOAT_TYPE_P(v)) return RFLOAT_VALUE(v);
    if (RB_TYPE_P(v, T_STRING)) return string_arg(v);
    if (v == Qtrue || v == Qfalse) return boolean(v);
    throw Mismatch{};
}

VALUE write_entry(VALUE self, VALUE name, VALUE value, VALUE buffer) {
    return checked([&] {
        auto& out = Object<Output>::ref(self);
        auto key = string_arg(name);
        TORCH_CHECK(value != self, "Cannot nest an archive in itself");
        if (rb_typeddata_is_kind_of(value, &type_descriptor))
            out.write(key, tensor(value), boolean(buffer));
        else if (rb_typeddata_is_kind_of(value, &Object<Output>::type))
            out.write(key, Object<Output>::ref(value));
        else out.write(key, scalar(value));
        return Qnil;
    });
}

template<class T, class... Args>
bool read_into(Input& in, bool optional, const std::string& key, T& result, Args... args) {
    if (optional) return in.try_read(key, result, args...);
    in.read(key, result, args...);
    return true;
}

VALUE read_entry(VALUE self, VALUE name, VALUE target, VALUE buffer, VALUE missing) {
    return checked([&]() -> VALUE {
        auto& in = Object<Input>::ref(self);
        auto key = string_arg(name);
        bool optional = boolean(missing);
        if (target == ID2SYM(rb_intern("value"))) {
            c10::IValue value;
            if (!read_into(in, optional, key, value)) return Qnil;
            auto convert = [&] {
                if (!value.isString()) return unpack(value);
                const auto& text = value.toStringRef();
                return rb_str_new(text.data(), text.size());
            };
            return protect(convert);
        }
        if (rb_typeddata_is_kind_of(target, &Object<Input>::type)) {
            TORCH_CHECK(self != target, "Expected a distinct nested archive");
            return read_into(in, optional, key, Object<Input>::ref(target)) ? target : Qnil;
        }
        Tensor result;
        if (!NIL_P(target) && !rb_typeddata_is_kind_of(target, &type_descriptor)) throw Mismatch{};
        auto& dest = NIL_P(target) ? result : tensor(target);
        if (!read_into(in, optional, key, dest, boolean(buffer))) return Qnil;
        return NIL_P(target) ? wrap_tensor(result) : target;
    });
}

VALUE keys(VALUE self) {
    return checked([&] {
        auto names = Object<Input>::ref(self).keys();
        auto convert = [&] {
            VALUE result = rb_ary_new();
            for (auto& s : names) rb_ary_push(result, rb_str_new(s.data(), s.size()));
            return result;
        };
        return protect(convert);
    });
}

VALUE save(VALUE, VALUE obj, VALUE file) {
    return checked([&] {
        auto filename = path(file);
        if (rb_typeddata_is_kind_of(obj, &type_descriptor)) torch::save(tensor(obj), filename);
        else {
            if (!RB_TYPE_P(obj, T_ARRAY)) throw Mismatch{};
            std::vector<Tensor> list;
            for (long i = 0; i < RARRAY_LEN(obj); i++) {
                VALUE item = rb_ary_entry(obj, i);
                if (!rb_typeddata_is_kind_of(item, &type_descriptor)) throw Mismatch{};
                list.push_back(tensor(item));
            }
            torch::save(list, filename);
        }
        return Qnil;
    });
}

VALUE load(VALUE, VALUE obj, VALUE file, VALUE location) {
    return checked([&]() -> VALUE {
        auto filename = path(file);
        auto target = device(location);
        if (RB_TYPE_P(obj, T_ARRAY)) {
            std::vector<Tensor> list;
            torch::load(list, filename, target);
            for (auto& item : list) {
                VALUE wrapped = wrap_tensor(item);
                auto append = [&] { return rb_ary_push(obj, wrapped); };
                protect(append);
            }
            return obj;
        }
        Tensor result;
        if (!NIL_P(obj) && !rb_typeddata_is_kind_of(obj, &type_descriptor)) throw Mismatch{};
        torch::load(NIL_P(obj) ? result : tensor(obj), filename, target);
        return NIL_P(obj) ? wrap_tensor(result) : obj;
    });
}
} // namespace serialization

void register_archive(VALUE mod) {
    using namespace serialization;
    auto ns = rb_define_module_under(mod, "Serialize");
    unit_class = rb_define_class_under(ns, "CompilationUnit", rb_cObject);
    rb_global_variable(&unit_class);
    auto in = rb_define_class_under(ns, "InputArchive", rb_cObject);
    auto out = rb_define_class_under(ns, "OutputArchive", rb_cObject);
    for (auto klass : {in, out, unit_class}) rb_undef_alloc_func(klass);
    rb_define_singleton_method(in, "new", RUBY_METHOD_FUNC(input_new), 0);
    rb_define_singleton_method(out, "new", RUBY_METHOD_FUNC(output_new), -1);
    rb_define_method(in, "assign", RUBY_METHOD_FUNC(Object<Input>::assign), 1);
    rb_define_method(out, "assign", RUBY_METHOD_FUNC(Object<Output>::assign), 1);
    rb_define_method(in, "close", RUBY_METHOD_FUNC(Object<Input>::close), 0);
    rb_define_method(in, "keys", RUBY_METHOD_FUNC(keys), 0);
    rb_define_method(out, "compilation_unit", RUBY_METHOD_FUNC(compilation_unit), 0);
    rb_define_private_method(in, "load_native", RUBY_METHOD_FUNC(load_from), 3);
    rb_define_private_method(in, "read_native", RUBY_METHOD_FUNC(read_entry), 4);
    rb_define_private_method(out, "save_native", RUBY_METHOD_FUNC(save_to), 1);
    rb_define_private_method(out, "write_native", RUBY_METHOD_FUNC(write_entry), 3);
    rb_define_singleton_method(ns, "save_native", RUBY_METHOD_FUNC(serialization::save), 2);
    rb_define_singleton_method(ns, "load_native", RUBY_METHOD_FUNC(serialization::load), 3);
}
} // namespace rbtorch
