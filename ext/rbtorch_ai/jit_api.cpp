// SPDX-License-Identifier: GPL-3.0-only
// Stage 1.8: shared conversions, script modules and objects, methods, compilation units,
// functions, model import and export, pickling.
#include <ATen/core/builtin_function.h>
#include <torch/csrc/jit/serialization/import.h>
#include <torch/csrc/jit/serialization/pickle.h>
#include <torch/csrc/jit/serialization/pickler.h>
#include <torch/csrc/jit/serialization/unpickler.h>
#include <caffe2/serialize/read_adapter_interface.h>
#include <c10/core/impl/alloc_cpu.h>
#include <torch/jit.h>
#include <fstream>
#include "jit_common.hpp"

namespace rbtorch {
namespace descriptors {
// Same definition as in descriptors.cpp: RbTorchAI::C10::JitFunction handles.
struct Method { std::shared_ptr<torch::jit::CompilationUnit> owner; torch::jit::Function* function; };
}  // namespace descriptors
namespace jit {
namespace {
using ModuleH = Owned<tj::Module>;  // Jit::Object and Jit::Module (Module adds no state to Object)
using MethodH = Owned<tj::Method>;
using FunctionH = Owned<FunctionRef>;
using UnitH = Owned<UnitP>;
using PropertyH = Owned<tj::Object::Property>;
using SelfH = Owned<std::shared_ptr<tj::Self>>;
using ReaderH = Owned<std::shared_ptr<caffe2::serialize::ReadAdapterInterface>>;
struct PicklerRef {
    std::shared_ptr<gvl::Held> writer;
    std::vector<at::Tensor> tensors;
    std::unique_ptr<tj::Pickler> pickler;
};
struct UnpicklerRef {
    std::shared_ptr<gvl::Held> reader;
    std::string data;
    size_t pos = 0;
    std::vector<at::Tensor> tensors;
    std::unique_ptr<tj::Unpickler> unpickler;
};
struct WriteableRef { at::Tensor tensor; tj::WriteableTensorData data; };

VALUE jit_module, object_class, module_class, method_class, function_class, graph_function_class,
    builtin_class, strong_class, unit_class, property_class, self_class, reader_class, vector_reader_class,
    string_reader_class, pickler_class, unpickler_class, writeable_class, attr_error_class;
std::unordered_map<std::string, VALUE>& classes() {
    static std::unordered_map<std::string, VALUE> map;
    return map;
}
}  // namespace

VALUE klass(const char* name) {
    auto& map = classes();
    auto found = map.find(name);
    if (found != map.end()) return found->second;
    VALUE k = rb_const_get(jit_module, rb_intern(name));
    rb_gc_register_mark_object(k);
    map.emplace(name, k);
    return k;
}
VALUE define_class(VALUE under, const char* name, VALUE super) {
    VALUE k = rb_define_class_under(under, name, super);
    rb_undef_alloc_func(k);
    return k;
}
VALUE array(long capacity) {
    auto make = [&] { return rb_ary_new_capa(capacity); };
    return protect(make);
}
void push(VALUE a, VALUE item) { rb_ary_push(a, item); }
std::string path_arg(VALUE v) {
    auto s = str(v);
    TORCH_CHECK(s.find('\0') == std::string::npos, "Null byte in path");
    return s;
}
std::vector<std::string> strings(VALUE v) {
    if (!RB_TYPE_P(v, T_ARRAY)) throw Mismatch{};
    std::vector<std::string> result;
    for (long i = 0; i < RARRAY_LEN(v); ++i) result.push_back(str(rb_ary_entry(v, i)));
    return result;
}
VALUE strings_value(const std::vector<std::string>& values) { return list(values, [](const std::string& s) { return rstr(s); }); }
std::vector<int64_t> ints(VALUE v) {
    if (!RB_TYPE_P(v, T_ARRAY)) throw Mismatch{};
    std::vector<int64_t> result;
    for (long i = 0; i < RARRAY_LEN(v); ++i) result.push_back(i64(rb_ary_entry(v, i)));
    return result;
}
std::vector<size_t> sizes(VALUE v) {
    if (!RB_TYPE_P(v, T_ARRAY)) throw Mismatch{};
    std::vector<size_t> result;
    for (long i = 0; i < RARRAY_LEN(v); ++i) result.push_back(size_arg(rb_ary_entry(v, i)));
    return result;
}
VALUE ints_value(c10::ArrayRef<int64_t> values) { return list(values, [](int64_t x) { return rint(x); }); }

c10::Symbol symbol(VALUE v) {
    if (rb_typeddata_is_kind_of(v, &Owned<c10::Symbol>::type)) return Owned<c10::Symbol>::get(v);
    std::string text = SYMBOL_P(v) ? std::string(rb_id2name(SYM2ID(v))) : str(v);
    return c10::Symbol::fromQualString(text);
}
VALUE wrap_symbol(c10::Symbol s) { return Owned<c10::Symbol>::create(path_class("RbTorchAI::C10::Symbol"), s); }
c10::QualifiedName qualified(VALUE v) {
    if (rb_typeddata_is_kind_of(v, &Owned<c10::QualifiedName>::type)) return Owned<c10::QualifiedName>::get(v);
    return c10::QualifiedName(str(v));
}
VALUE wrap_qualified(const c10::QualifiedName& q) { return Owned<c10::QualifiedName>::create(path_class("RbTorchAI::C10::QualifiedName"), q); }
c10::IValue ivalue(VALUE v) {
    if (rb_typeddata_is_kind_of(v, &Owned<c10::IValue>::type)) return Owned<c10::IValue>::get(v);
    if (rb_typeddata_is_kind_of(v, &Owned<tj::Module>::type)) return Owned<tj::Module>::get(v)._ivalue();
    if (RB_TYPE_P(v, T_STRING)) return str(v);
    return argument(v, c10::AnyType::get());
}
c10::IValue ivalue_as(VALUE v, const c10::TypePtr& type) {
    if (rb_typeddata_is_kind_of(v, &Owned<c10::IValue>::type)) return Owned<c10::IValue>::get(v);
    if (rb_typeddata_is_kind_of(v, &Owned<tj::Module>::type)) return Owned<tj::Module>::get(v)._ivalue();
    return argument(v, type);
}
VALUE wrap_ivalue(const c10::IValue& v) {
    if (v.isObject()) {
        auto obj = v.toObject();
        if (obj->type()->is_module()) return wrap_module(tj::Module(obj));
        return wrap_object(tj::Object(obj));
    }
    if (v.isTuple()) return list(v.toTupleRef().elements(), [](const c10::IValue& x) { return wrap_ivalue(x); });
    if (v.isString()) return rstr(v.toStringRef());
    return unpack(v);
}
VALUE box_ivalue(const c10::IValue& v) { return Owned<c10::IValue>::create(path_class("RbTorchAI::C10::IValue"), v); }
c10::TypePtr type_arg(VALUE v) { return Owned<c10::TypePtr>::get(v); }
VALUE wrap_type(const c10::TypePtr& t) { return t ? value_types::wrap_type(t) : Qnil; }
c10::FunctionSchema& schema_arg(VALUE v) { return Owned<c10::FunctionSchema>::get(v); }
VALUE wrap_schema(const c10::FunctionSchema& s) { return Owned<c10::FunctionSchema>::create(path_class("RbTorchAI::C10::FunctionSchema"), s); }
c10::OperatorName operator_name(VALUE v) {
    if (rb_typeddata_is_kind_of(v, &Owned<c10::OperatorName>::type)) return Owned<c10::OperatorName>::get(v);
    auto text = str(v);
    auto dot = text.find('.');
    if (dot == std::string::npos) return c10::OperatorName(text, "");
    return c10::OperatorName(text.substr(0, dot), text.substr(dot + 1));
}
VALUE wrap_operator_name(const c10::OperatorName& n) { return Owned<c10::OperatorName>::create(path_class("RbTorchAI::C10::OperatorName"), n); }
std::optional<c10::Device> device_opt(VALUE v) {
    if (NIL_P(v)) return std::nullopt;
    return as_device(v);
}
at::ScalarType dtype(VALUE v) { return argument(v, c10::ScalarTypeType::get()).toScalarType(); }
VALUE wrap_dtype(at::ScalarType t) { return unpack(c10::IValue(t)); }
VALUE wrap_future(c10::intrusive_ptr<c10::ivalue::Future> f) { return lifetime::wrap_future(c10::IValue(std::move(f))); }
at::Tensor tensor_arg(VALUE v) {
    if (!rb_typeddata_is_kind_of(v, &type_descriptor)) throw Mismatch{};
    return tensor(v);
}
std::vector<at::Tensor> tensors(VALUE v) {
    if (!RB_TYPE_P(v, T_ARRAY)) throw Mismatch{};
    std::vector<at::Tensor> result;
    for (long i = 0; i < RARRAY_LEN(v); ++i) result.push_back(tensor_arg(rb_ary_entry(v, i)));
    return result;
}
VALUE tensors_value(c10::ArrayRef<at::Tensor> values) { return list(values, [](const at::Tensor& t) { return wrap_tensor(t); }); }
c10::ClassTypePtr class_type(VALUE v) {
    auto t = type_arg(v)->cast<c10::ClassType>();
    TORCH_CHECK(t, "Expected a ClassType");
    return t;
}
tj::Kwargs kwargs(VALUE hash) {
    tj::Kwargs result;
    if (NIL_P(hash)) return result;
    if (!RB_TYPE_P(hash, T_HASH)) throw Mismatch{};
    VALUE keys = rb_funcall(hash, rb_intern("keys"), 0);
    for (long i = 0; i < RARRAY_LEN(keys); ++i) {
        VALUE key = rb_ary_entry(keys, i);
        std::string name = SYMBOL_P(key) ? rb_id2name(SYM2ID(key)) : str(key);
        result.emplace(name, ivalue(rb_hash_aref(hash, key)));
    }
    return result;
}
Stack ivalues(VALUE a) {
    if (!RB_TYPE_P(a, T_ARRAY)) throw Mismatch{};
    Stack result;
    for (long i = 0; i < RARRAY_LEN(a); ++i) result.push_back(ivalue(rb_ary_entry(a, i)));
    return result;
}
VALUE ivalues_value(c10::ArrayRef<c10::IValue> values) { return list(values, [](const c10::IValue& v) { return wrap_ivalue(v); }); }
tj::ExtraFilesMap extra_files(VALUE hash) {
    tj::ExtraFilesMap result;
    if (NIL_P(hash)) return result;
    if (!RB_TYPE_P(hash, T_HASH)) throw Mismatch{};
    VALUE keys = rb_funcall(hash, rb_intern("keys"), 0);
    for (long i = 0; i < RARRAY_LEN(keys); ++i) {
        VALUE key = rb_ary_entry(keys, i);
        VALUE value = rb_hash_aref(hash, key);
        result[str(key)] = NIL_P(value) ? std::string() : str(value);
    }
    return result;
}
void fill_extra_files(VALUE hash, const tj::ExtraFilesMap& files) {
    if (NIL_P(hash)) return;
    for (auto& [name, content] : files) rb_hash_aset(hash, rstr(name), bytes(content.data(), content.size()));
}
c10::intrusive_ptr<c10::ivalue::Object> object_ptr(VALUE v) {
    if (rb_typeddata_is_kind_of(v, &ModuleH::type)) return ModuleH::get(v)._ivalue();
    auto value = ivalue(v);
    TORCH_CHECK(value.isObject(), "Expected a script object");
    return value.toObject();
}
VALUE call_proc(VALUE proc, int argc, const VALUE* argv) {
    struct Call { VALUE proc; int argc; const VALUE* argv; } call{proc, argc, argv};
    auto body = [&] { return rb_funcallv(call.proc, rb_intern("call"), call.argc, call.argv); };
    return gvl::callback([&] { return protect(body); });
}

// Functions, modules, units.
UnitP& unit(VALUE v) {
    auto& u = UnitH::get(v);
    TORCH_CHECK(u, "Empty compilation unit");
    return u;
}
VALUE wrap_unit(UnitP u) { return u ? UnitH::create(unit_class, std::move(u)) : Qnil; }
tj::Function& function(VALUE v) {
    if (rb_typeddata_is_kind_of(v, &Owned<descriptors::Method>::type)) return *Owned<descriptors::Method>::get(v).function;
    auto& f = FunctionH::get(v);
    TORCH_CHECK(f.ptr && !dead().count(f.ptr), "Function was removed from its compilation unit");
    return *f.ptr;
}
tj::GraphFunction& graph_function(VALUE v) {
    auto* g = tj::tryToGraphFunction(function(v));
    TORCH_CHECK(g, "Expected a GraphFunction");
    return *g;
}
VALUE wrap_function(tj::Function* f, UnitP u, std::shared_ptr<tj::Function> own, c10::intrusive_ptr<c10::ivalue::Object> object) {
    if (!f) return Qnil;
    revive(f);
    VALUE k = f->isGraphFunction() ? graph_function_class
            : dynamic_cast<tj::BuiltinOpFunction*>(f) ? builtin_class : function_class;
    return FunctionH::create(k, FunctionRef{std::move(u), std::move(own), std::move(object), f});
}
tj::Module& module(VALUE v) { return ModuleH::get(v); }
VALUE wrap_module(tj::Module m) { return ModuleH::create(module_class, std::move(m)); }
VALUE wrap_object(tj::Object o) {
    if (o._ivalue() && o.type()->is_module()) return wrap_module(tj::Module(o._ivalue()));
    return ModuleH::create(object_class, tj::Module(o._ivalue()));
}
VALUE wrap_method(tj::Method m) { return MethodH::create(method_class, std::move(m)); }
tj::Method& method(VALUE v) { return MethodH::get(v); }
VALUE wrap_property(const tj::Object::Property& p) { return PropertyH::create(property_class, p); }
tj::Self* self_arg(VALUE v) {
    if (NIL_P(v)) return nullptr;
    return SelfH::get(v).get();
}

namespace {
VALUE functions_value(const std::vector<tj::Function*>& fs, const UnitP& u) {
    return list(fs, [&](tj::Function* f) { return wrap_function(f, u); });
}
std::optional<c10::QualifiedName> prefix(VALUE v) {
    if (NIL_P(v)) return std::nullopt;
    return qualified(v);
}
std::unordered_set<std::string> string_set(VALUE v) {
    std::unordered_set<std::string> result;
    if (NIL_P(v)) return result;
    for (auto& s : strings(v)) result.insert(s);
    return result;
}
UnitP unit_of(const c10::intrusive_ptr<c10::ivalue::Object>& o) { return o->type()->compilation_unit(); }
VALUE method_function(const tj::Method& m) {
    auto obj = m.raw_owner();
    return wrap_function(&m.function(), unit_of(obj), {}, obj);
}

// Callable passed to BuiltinOpFunction and similar: receives a Jit::Stack view.
std::function<void(Stack&)> stack_callable(VALUE proc) {
    auto held = std::make_shared<gvl::Held>(proc);
    return [held](Stack& s) {
        gvl::callback([&] {
            VALUE view = borrow_stack(s);
            struct Args { VALUE p; VALUE v; } a{held->get(), view};
            int state = 0;
            rb_protect([](VALUE d) -> VALUE {
                auto* x = reinterpret_cast<Args*>(d);
                return rb_funcall(x->p, rb_intern("call"), 1, x->v);
            }, reinterpret_cast<VALUE>(&a), &state);
            close_stack(view);
            if (state) throw RubyError{state};
        });
    };
}

// ReadAdapterInterface implemented by a Ruby object with size and read(pos, n).
struct RubyReader final : caffe2::serialize::ReadAdapterInterface {
    std::shared_ptr<gvl::Held> object;
    explicit RubyReader(VALUE v) : object(std::make_shared<gvl::Held>(v)) {}
    size_t size() const override {
        return gvl::callback([&] {
            VALUE obj = object->get();
            auto body = [&] { return rb_funcall(obj, rb_intern("size"), 0); };
            return static_cast<size_t>(NUM2ULL(protect(body)));
        });
    }
    size_t read(uint64_t pos, void* buf, size_t n, const char* what) const override {
        return gvl::callback([&] {
            VALUE obj = object->get();
            VALUE out = Qnil;
            auto body = [&] { return rb_funcall(obj, rb_intern("read"), 3, ULL2NUM(pos), ULL2NUM(n), rb_str_new_cstr(what ? what : "")); };
            out = protect(body);
            if (!RB_TYPE_P(out, T_STRING)) throw std::runtime_error("ReadAdapter#read must return a String");
            size_t got = std::min(n, static_cast<size_t>(RSTRING_LEN(out)));
            memcpy(buf, RSTRING_PTR(out), got);
            return got;
        });
    }
};
std::shared_ptr<caffe2::serialize::ReadAdapterInterface> reader(VALUE v) {
    if (rb_typeddata_is_kind_of(v, &ReaderH::type)) return ReaderH::get(v);
    return std::make_shared<RubyReader>(v);
}
bool is_reader(VALUE v) { return rb_typeddata_is_kind_of(v, &ReaderH::type) || (!RB_TYPE_P(v, T_STRING) && rb_respond_to(v, rb_intern("size")) && rb_respond_to(v, rb_intern("read")) && !rb_respond_to(v, rb_intern("readpartial"))); }

// Model sources: path String, IO-like (read), or a reader.
enum class Source { path, stream, reader };
Source source_kind(VALUE v) {
    if (RB_TYPE_P(v, T_STRING)) return Source::path;
    if (is_reader(v)) return Source::reader;
    if (rb_respond_to(v, rb_intern("read"))) return Source::stream;
    throw Mismatch{};
}
std::string read_all(VALUE io) {
    VALUE data = rb_funcall(io, rb_intern("read"), 0);
    if (!RB_TYPE_P(data, T_STRING)) throw Mismatch{};
    return std::string(RSTRING_PTR(data), RSTRING_LEN(data));
}

// TypeResolver from a Proc returning [CompilationUnit, Type], or a unit looked up by name.
tj::TypeResolver type_resolver(VALUE v) {
    if (NIL_P(v)) return nullptr;
    if (rb_typeddata_is_kind_of(v, &UnitH::type)) {
        UnitP u = unit(v);
        return [u](const c10::QualifiedName& name) {
            auto t = u->get_type(name);
            TORCH_CHECK(t, "Unknown type ", name.qualifiedName());
            return c10::StrongTypePtr(u, t);
        };
    }
    auto held = std::make_shared<gvl::Held>(v);
    return [held](const c10::QualifiedName& name) {
        return gvl::callback([&] {
            VALUE arg = rstr(name.qualifiedName());
            VALUE pair = call_proc(held->get(), 1, &arg);
            if (!RB_TYPE_P(pair, T_ARRAY) || RARRAY_LEN(pair) != 2) throw std::runtime_error("type resolver must return [unit, type]");
            return c10::StrongTypePtr(unit(rb_ary_entry(pair, 0)), type_arg(rb_ary_entry(pair, 1)));
        });
    };
}
tj::ObjLoader obj_loader(VALUE v) {
    if (NIL_P(v)) return nullptr;
    if (v == ID2SYM(rb_intern("default"))) return tj::ObjLoaderFunc;
    auto held = std::make_shared<gvl::Held>(v);
    return [held](const c10::StrongTypePtr& type, c10::IValue input) {
        return gvl::callback([&] {
            VALUE args[] = {wrap_unit(type.cu_), wrap_type(type.type_), box_ivalue(input)};
            return object_ptr(call_proc(held->get(), 3, args));
        });
    };
}

VALUE load_module(VALUE src, VALUE location, VALUE files, VALUE debug, VALUE cu) {
    auto device = device_opt(location);
    bool load_debug = NIL_P(debug) ? true : boolean(debug);
    bool with_files = !NIL_P(files);
    auto extra = extra_files(files);
    tj::Module result;
    switch (source_kind(src)) {
    case Source::path: {
        auto path = path_arg(src);
        if (!NIL_P(cu)) result = with_files ? tj::import_ir_module(unit(cu), path, device, extra, load_debug)
                                            : tj::import_ir_module(unit(cu), path, device, load_debug);
        else result = with_files ? tj::load(path, device, extra, load_debug) : tj::load(path, device, load_debug);
        break;
    }
    case Source::stream: {
        std::istringstream in(read_all(src));
        if (!NIL_P(cu)) result = with_files ? tj::import_ir_module(unit(cu), in, device, extra, load_debug)
                                            : tj::import_ir_module(unit(cu), in, device, load_debug);
        else result = with_files ? tj::load(in, device, extra, load_debug) : tj::load(in, device, load_debug);
        break;
    }
    case Source::reader: {
        auto rai = reader(src);
        result = with_callbacks([&] {
            if (!NIL_P(cu)) return tj::import_ir_module(unit(cu), rai, device, extra, load_debug);
            return with_files ? tj::load(rai, device, extra, load_debug) : tj::load(rai, device, load_debug);
        });
        break;
    }
    }
    fill_extra_files(files, extra);
    return wrap_module(std::move(result));
}

void define_module_loading(VALUE jit) {
    // load(source, device = nil, extra_files = nil, load_debug_files = true, unit = nil)
    JSDEF(jit, "_load", 5, 5, return load_module(argv[0], argv[1], argv[2], argv[3], argv[4]););
    JSDEF(jit, "_load_script", 4, 4, {
        auto device = device_opt(argv[1]);
        auto data = str(argv[0]);
        if (boolean(argv[2])) {
            std::istringstream input(data);
            return wrap_module(tj::load(input, device, boolean(argv[3])));
        }
        TORCH_CHECK(data.find('\0') == std::string::npos, "Invalid path");
        return wrap_module(tj::load(data, device, boolean(argv[3])));
    });
    JSDEF(jit, "import_ir_module", 2, 6, {
        // (unit, source, device = nil, extra_files = nil, load_debug_files = true, restore_shapes = false)
        auto cu = unit(argv[0]);
        auto device = device_opt(JARG(2, Qnil));
        VALUE files = JARG(3, Qnil);
        bool debug = argc > 4 && !NIL_P(argv[4]) ? boolean(argv[4]) : true;
        bool shapes = argc > 5 && boolean(argv[5]);
        auto extra = extra_files(files);
        tj::Module m;
        switch (source_kind(argv[1])) {
        case Source::path:
            m = NIL_P(files) && !shapes ? tj::import_ir_module(cu, path_arg(argv[1]), device, debug)
                                        : tj::import_ir_module(cu, path_arg(argv[1]), device, extra, debug, shapes);
            break;
        case Source::stream: {
            std::istringstream in(read_all(argv[1]));
            m = NIL_P(files) && !shapes ? tj::import_ir_module(cu, in, device, debug)
                                        : tj::import_ir_module(cu, in, device, extra, debug, shapes);
            break;
        }
        case Source::reader: {
            auto rai = reader(argv[1]);
            m = with_callbacks([&] {
                if (rb_typeddata_is_kind_of(argv[1], &ReaderH::type) && NIL_P(files)) {
                    // unique_ptr overload: a private copy of the in-memory reader
                    return tj::import_ir_module(cu, rai, device, extra, debug);
                }
                return tj::import_ir_module(cu, rai, device, extra, debug);
            });
            break;
        }
        }
        fill_extra_files(files, extra);
        return wrap_module(std::move(m));
    });
    JSDEF(jit, "load_jit_module_from_file", 1, 3, {
        VALUE files = JARG(1, Qnil);
        auto extra = extra_files(files);
        auto m = tj::load_jit_module_from_file(path_arg(argv[0]), extra, device_opt(JARG(2, Qnil)));
        fill_extra_files(files, extra);
        return wrap_module(std::move(m));
    });
    JSDEF(jit, "load_jit_module_from_stream", 1, 3, {
        VALUE files = JARG(1, Qnil);
        auto extra = extra_files(files);
        std::istringstream in(source_kind(argv[0]) == Source::stream ? read_all(argv[0]) : str(argv[0]));
        auto m = tj::load_jit_module_from_stream(in, extra, device_opt(JARG(2, Qnil)));
        fill_extra_files(files, extra);
        return wrap_module(std::move(m));
    });
    JSDEF(jit, "parse_and_initialize_jit_module", 1, 3, {
        auto data = str(argv[0]);
        std::shared_ptr<char> buffer(static_cast<char*>(c10::alloc_cpu(data.size() ? data.size() : 1)), c10::free_cpu);
        memcpy(buffer.get(), data.data(), data.size());
        VALUE files = JARG(1, Qnil);
        auto extra = extra_files(files);
        auto m = tj::parse_and_initialize_jit_module(buffer, data.size(), extra, device_opt(JARG(2, Qnil)));
        fill_extra_files(files, extra);
        return wrap_module(std::move(m));
    });
    JSDEF(jit, "jit_module_from_source_and_constants", 4, 4, {
        auto m = tj::jitModuleFromSourceAndConstants(ivalue(argv[0]), extra_files(argv[1]), ivalues(argv[2]), static_cast<int32_t>(i64(argv[3])));
        return wrap_module(std::move(m));
    });
    JSDEF(jit, "obj_loader_func", 3, 3, {
        auto obj = tj::ObjLoaderFunc(c10::StrongTypePtr(unit(argv[0]), type_arg(argv[1])), ivalue(argv[2]));
        return wrap_object(tj::Object(obj));
    });
    // archive_version: file format version of the archive (PyTorchStreamReader#version), 0 when unknown.
    JSDEF(jit, "obj_loader_func_with_version", 4, 4, {
        auto obj = tj::ObjLoaderFuncWithVersion(c10::StrongTypePtr(unit(argv[0]), type_arg(argv[1])), ivalue(argv[2]), size_arg(argv[3]));
        return wrap_object(tj::Object(obj));
    });
    JSDEF(jit, "compile", 1, 1, return wrap_unit(tj::compile(str(argv[0]))););
    JSDEF(jit, "freeze", 1, 3, {
        std::optional<std::vector<std::string>> keep;
        if (argc > 1 && !NIL_P(argv[1])) keep = strings(argv[1]);
        return wrap_module(tj::freeze(module(argv[0]), keep, argc > 2 ? boolean(argv[2]) : true));
    });
    JSDEF(jit, "optimize_for_inference", 1, 2, {
        auto& m = module(argv[0]);
        return wrap_module(tj::optimize_for_inference(m, argc > 1 && !NIL_P(argv[1]) ? strings(argv[1]) : std::vector<std::string>{}));
    });
}

void define_pickle(VALUE jit) {
    JSDEF(jit, "pickle", 1, 2, {
        // pickle(value, tensor_table = nil) -> String; with a block: chunks go to the block
        auto value = ivalue(argv[0]);
        std::vector<at::Tensor> table;
        auto* tp = argc > 1 && !NIL_P(argv[1]) ? &table : nullptr;
        VALUE result = Qnil;
        if (rb_block_given_p()) {
            VALUE proc = rb_block_proc();
            with_callbacks([&] {
                tj::pickle([&](const char* data, size_t n) { VALUE b = bytes(data, n); call_proc(proc, 1, &b); }, value, tp);
            });
        } else {
            auto data = tj::pickle(value, tp);
            result = bytes(data.data(), data.size());
        }
        if (tp) for (auto& t : table) rb_ary_push(argv[1], wrap_tensor(t));
        return result;
    });
    JSDEF(jit, "pickle_save", 1, 1, { auto data = tj::pickle_save(ivalue(argv[0])); return bytes(data.data(), data.size()); });
    JSDEF(jit, "pickle_load", 1, 1, {
        auto s = str(argv[0]);
        return wrap_ivalue(tj::pickle_load(std::vector<char>(s.begin(), s.end())));
    });
    JSDEF(jit, "pickle_load_obj", 1, 1, { auto s = str(argv[0]); return wrap_ivalue(tj::pickle_load_obj(s)); });
    JSDEF(jit, "unpickle", 1, 4, {
        // unpickle(data_or_reader, type_resolver = nil, tensor_table = [], obj_loader = nil)
        auto resolver = type_resolver(JARG(1, Qnil));
        auto table = argc > 2 && !NIL_P(argv[2]) ? tensors(argv[2]) : std::vector<at::Tensor>{};
        VALUE loader = JARG(3, Qnil);
        if (RB_TYPE_P(argv[0], T_STRING)) {
            auto s = str(argv[0]);
            return with_callbacks([&] {
                if (NIL_P(loader)) return wrap_ivalue(tj::unpickle(s.data(), s.size(), resolver, table));
                return wrap_ivalue(tj::unpickle(s.data(), s.size(), obj_loader(loader), resolver, table));
            });
        }
        VALUE proc = argv[0];
        auto read = [proc](char* buf, size_t n) -> size_t {
            return gvl::callback([&] {
                VALUE arg = ULL2NUM(n);
                VALUE out = call_proc(proc, 1, &arg);
                if (NIL_P(out)) return size_t(0);
                if (!RB_TYPE_P(out, T_STRING)) throw std::runtime_error("reader must return a String or nil");
                size_t got = std::min(n, static_cast<size_t>(RSTRING_LEN(out)));
                memcpy(buf, RSTRING_PTR(out), got);
                return got;
            });
        };
        return with_callbacks([&] {
            return wrap_ivalue(tj::unpickle(read, resolver, table, tj::Unpickler::defaultTypeParser, obj_loader(loader)));
        });
    });
    JSDEF(jit, "restore_accurate_type_tags", 2, 2, {
        auto v = ivalue(argv[0]);
        tj::restoreAccurateTypeTags(v, type_arg(argv[1]));
        return wrap_ivalue(v);
    });
    JSDEF(jit, "get_writeable_tensor_data", 1, 2, {
        auto t = tensor_arg(argv[0]);
        auto data = tj::getWriteableTensorData(t, argc > 1 ? boolean(argv[1]) : true);
        return Owned<WriteableRef>::create(writeable_class, WriteableRef{t, std::move(data)});
    });
    JDEF(writeable_class, "data", 0, 0, { auto& w = Owned<WriteableRef>::get(self).data; return bytes(w.data(), w.sizeInBytes()); });
    JDEF(writeable_class, "size_in_bytes", 0, 0, return ruint(Owned<WriteableRef>::get(self).data.sizeInBytes()););
    JDEF(writeable_class, "nbytes", 0, 0, return ruint(Owned<WriteableRef>::get(self).data.nbytes()););
    JDEF(writeable_class, "storage_has_deleter", 0, 0, return flag(Owned<WriteableRef>::get(self).data.storageHasDeleter()););
    JSDEF(jit, "get_tensor_metadata", 1, 1, {
        VALUE h = rb_hash_new();
        for (auto& [k, v] : tj::getTensorMetadata(tensor_arg(argv[0]))) rb_hash_aset(h, rstr(k), flag(v));
        return h;
    });
    JSDEF(jit, "set_tensor_metadata", 2, 2, {
        std::unordered_map<std::string, bool> meta;
        VALUE keys = rb_funcall(argv[1], rb_intern("keys"), 0);
        for (long i = 0; i < RARRAY_LEN(keys); ++i) {
            VALUE key = rb_ary_entry(keys, i);
            meta[str(key)] = boolean(rb_hash_aref(argv[1], key));
        }
        tj::setTensorMetadata(tensor_arg(argv[0]), meta);
        return Qnil;
    });
    JSDEF(jit, "set_tensor_metadata_dict", 2, 2, {
        auto value = ivalue(argv[1]);
        TORCH_CHECK(value.isGenericDict(), "Expected a Dict");
        tj::setTensorMetadata(tensor_arg(argv[0]), value.toGenericDict());
        return Qnil;
    });
    JSDEF(jit, "get_backend_meta_allowlist", 0, 0, {
        return list(tj::GetBackendMetaAllowlist(), [](c10::DeviceType t) { return rstr(c10::DeviceTypeName(t, true)); });
    });
    JSDEF(jit, "get_backend_meta_serialization", 0, 0, {
        auto& table = tj::GetBackendMetaSerialization();
        VALUE result = array();
        for (size_t i = 0; i < table.size(); ++i)
            if (table[i]) push(result, rstr(c10::DeviceTypeName(static_cast<c10::DeviceType>(i), true)));
        return result;
    });
    JSDEF(jit, "tensor_backend_meta_registry", 1, 1, {
        // Ruby cannot provide the C++ function pointers BackendMetaPtr; only the empty pair resets nothing.
        TORCH_CHECK(false, "TensorBackendMetaRegistry requires C++ serialization functions (BackendMetaPtr)");
        return Qnil;
    });
    // Readers (ReadAdapterInterface).
    JSDEF(vector_reader_class, "new", 1, 1, {
        auto s = str(argv[0]);
        std::shared_ptr<caffe2::serialize::ReadAdapterInterface> r = std::make_shared<tj::VectorReader>(std::vector<char>(s.begin(), s.end()));
        return ReaderH::create(self, r);
    });
    JSDEF(string_reader_class, "new", 1, 1, {
        // The view points to a frozen copy kept in @data.
        VALUE copy = rb_str_new_frozen(rb_str_dup(argv[0]));
        std::shared_ptr<caffe2::serialize::ReadAdapterInterface> r =
            std::make_shared<tj::StringViewReader>(std::string_view(RSTRING_PTR(copy), RSTRING_LEN(copy)));
        VALUE obj = ReaderH::create(self, r);
        rb_iv_set(obj, "@data", copy);
        return obj;
    });
    JDEF(reader_class, "size", 0, 0, return ruint(ReaderH::get(self)->size()););
    JDEF(reader_class, "read", 2, 3, {
        auto pos = NUM2ULL(argv[0]);
        auto n = size_arg(argv[1]);
        std::string buf(n, '\0');
        auto got = ReaderH::get(self)->read(pos, buf.data(), n, argc > 2 ? str(argv[2]).c_str() : "");
        return bytes(buf.data(), got);
    });
    // Pickler: writer block receives each chunk.
    JSDEF(pickler_class, "new", 0, 2, {
        VALUE proc = argc && !NIL_P(argv[0]) ? argv[0] : rb_block_given_p() ? rb_block_proc() : Qnil;
        TORCH_CHECK(!NIL_P(proc), "Pickler needs a writer block");
        auto ref = std::make_unique<PicklerRef>();
        ref->writer = std::make_shared<gvl::Held>(proc);
        auto held = ref->writer;
        auto writer = [held](const char* data, size_t n) {
            gvl::callback([&] { VALUE b = bytes(data, n); call_proc(held->get(), 1, &b); });
        };
        bool table = argc > 1 && boolean(argv[1]);
        VALUE obj = Owned<PicklerRef>::create(self);
        auto& r = Owned<PicklerRef>::get(obj);
        r.writer = ref->writer;
        if (table) r.pickler = std::make_unique<tj::Pickler>(writer, &r.tensors, nullptr, nullptr, nullptr, false);
        else r.pickler = std::make_unique<tj::Pickler>(writer);
        return obj;
    });
    auto pk = [](VALUE self) -> tj::Pickler& {
        auto& r = Owned<PicklerRef>::get(self);
        TORCH_CHECK(r.pickler, "Pickler closed");
        return *r.pickler;
    };
    (void)pk;
#define PICKLER(self) (*Owned<PicklerRef>::get(self).pickler)
    JDEF(pickler_class, "protocol", 0, 0, with_callbacks([&] { PICKLER(self).protocol(); }); return Qnil;);
    JDEF(pickler_class, "stop", 0, 0, with_callbacks([&] { PICKLER(self).stop(); }); return Qnil;);
    JDEF(pickler_class, "push_ivalue", 1, 1, with_callbacks([&] { PICKLER(self).pushIValue(ivalue(argv[0])); }); return Qnil;);
    JDEF(pickler_class, "push_dict", 1, 1, with_callbacks([&] { PICKLER(self).pushDict(ivalue(argv[0])); }); return Qnil;);
    JDEF(pickler_class, "push_empty_dict", 0, 0, with_callbacks([&] { PICKLER(self).pushEmptyDict(); }); return Qnil;);
    JDEF(pickler_class, "push_int", 1, 1, with_callbacks([&] { PICKLER(self).pushInt(i64(argv[0])); }); return Qnil;);
    JDEF(pickler_class, "push_long", 1, 1, with_callbacks([&] { PICKLER(self).pushLong(str(argv[0])); }); return Qnil;);
    JDEF(pickler_class, "start_tuple", 0, 0, with_callbacks([&] { PICKLER(self).startTuple(); }); return Qnil;);
    JDEF(pickler_class, "end_tuple", 0, 0, with_callbacks([&] { PICKLER(self).endTuple(); }); return Qnil;);
    JDEF(pickler_class, "tensor_data", 0, 0, return tensors_value(PICKLER(self).tensorData()););
    JDEF(pickler_class, "close", 0, 0, {
        if (RTYPEDDATA_DATA(self)) with_callbacks([&] { Owned<PicklerRef>::get(self).pickler.reset(); });
        return Owned<PicklerRef>::close(self);
    });
    // Unpickler: from a String or a reader block (n -> String).
    JSDEF(unpickler_class, "new", 1, 4, {
        // new(data_or_proc, type_resolver = nil, tensor_table = nil, obj_loader = nil)
        VALUE obj = Owned<UnpicklerRef>::create(self);
        auto& r = Owned<UnpicklerRef>::get(obj);
        std::function<size_t(char*, size_t)> read;
        auto* raw = &r;
        if (RB_TYPE_P(argv[0], T_STRING)) {
            r.data = str(argv[0]);
            read = [raw](char* buf, size_t n) {
                size_t got = std::min(n, raw->data.size() - raw->pos);
                memcpy(buf, raw->data.data() + raw->pos, got);
                raw->pos += got;
                return got;
            };
        } else {
            r.reader = std::make_shared<gvl::Held>(argv[0]);
            auto held = r.reader;
            read = [held](char* buf, size_t n) -> size_t {
                return gvl::callback([&] {
                    VALUE arg = ULL2NUM(n);
                    VALUE out = call_proc(held->get(), 1, &arg);
                    if (NIL_P(out)) return size_t(0);
                    size_t got = std::min(n, static_cast<size_t>(RSTRING_LEN(out)));
                    memcpy(buf, RSTRING_PTR(out), got);
                    return got;
                });
            };
        }
        if (argc > 2 && !NIL_P(argv[2])) r.tensors = tensors(argv[2]);
        auto resolver = type_resolver(JARG(1, Qnil));
        VALUE loader = JARG(3, Qnil);
        if (NIL_P(loader)) r.unpickler = std::make_unique<tj::Unpickler>(read, resolver, r.tensors);
        else r.unpickler = std::make_unique<tj::Unpickler>(read, resolver, r.tensors, obj_loader(loader));
        return obj;
    });
    JDEF(unpickler_class, "parse_ivalue", 0, 0, return with_callbacks([&] { return wrap_ivalue(Owned<UnpicklerRef>::get(self).unpickler->parse_ivalue()); }););
    JDEF(unpickler_class, "set_version", 1, 1, Owned<UnpicklerRef>::get(self).unpickler->set_version(NUM2ULL(argv[0])); return Qnil;);
    JDEF(unpickler_class, "close", 0, 0, return Owned<UnpicklerRef>::close(self););
    JSDEF(unpickler_class, "default_type_parser", 1, 1, return wrap_type(tj::Unpickler::defaultTypeParser(str(argv[0]))););
}

void define_object() {
    VALUE k = object_class;
    JSDEF(k, "new", 0, 3, {
        if (!argc) return ModuleH::create(self, tj::Module());
        if (rb_typeddata_is_kind_of(argv[0], &ModuleH::type)) {
            rb_check_arity(argc, 1, 1);
            return ModuleH::create(self, ModuleH::get(argv[0]));
        }
        if (rb_typeddata_is_kind_of(argv[0], &UnitH::type)) {
            rb_check_arity(argc, 2, 2);
            return ModuleH::create(self, tj::Module(tj::Object(unit(argv[0]), class_type(argv[1]))._ivalue()));
        }
        if (argc == 1 && !RB_TYPE_P(argv[0], T_STRING) && !rb_typeddata_is_kind_of(argv[0], &Owned<c10::QualifiedName>::type))
            return ModuleH::create(self, tj::Module(object_ptr(argv[0])));
        rb_check_arity(argc, 2, 3);
        tj::Object o(qualified(argv[0]), unit(argv[1]), argc > 2 && boolean(argv[2]));
        return ModuleH::create(self, tj::Module(o._ivalue()));
    });
    JDEF(k, "_ivalue", 0, 0, { auto p = module(self)._ivalue(); return p ? box_ivalue(c10::IValue(p)) : Qnil; });
    JDEF(k, "type", 0, 0, return wrap_type(module(self).type()););
    JDEF(k, "setattr", 2, 2, module(self).setattr(str(argv[0]), ivalue(argv[1])); return Qnil;);
    JDEF(k, "attr", 1, 2, {
        auto& m = module(self);
        if (argc == 2) return wrap_ivalue(m.attr(str(argv[0]), ivalue(argv[1])));
        return wrap_ivalue(m.attr(str(argv[0])));
    });
    JDEF(k, "hasattr", 1, 1, return flag(module(self).hasattr(str(argv[0]))););
    JDEF(k, "get_method", 1, 1, return wrap_method(module(self).get_method(str(argv[0]))););
    JDEF(k, "find_method", 1, 1, { auto m = module(self).find_method(str(argv[0])); return m ? wrap_method(*m) : Qnil; });
    JDEF(k, "get_methods", 0, 0, return list(module(self).get_methods(), [](const tj::Method& m) { return wrap_method(m); }););
    JDEF(k, "has_property", 1, 1, return flag(module(self).has_property(str(argv[0]))););
    JDEF(k, "get_property", 1, 1, return wrap_property(module(self).get_property(str(argv[0]))););
    JDEF(k, "get_properties", 0, 0, return list(module(self).get_properties(), [](const tj::Object::Property& p) { return wrap_property(p); }););
    JDEF(k, "define", 1, 2, {
        auto r = resolver(JARG(1, Qnil));
        with_callbacks([&] { module(self).define(str(argv[0]), r); });
        return Qnil;
    });
    JDEF(k, "num_slots", 0, 0, return ruint(module(self).num_slots()););
    JDEF(k, "copy", 0, 0, return wrap_object(module(self).copy()););
    JDEF(k, "deepcopy", 0, 1, {
        auto& m = module(self);
        if (rb_obj_class(self) == module_class || rb_obj_is_kind_of(self, module_class))
            return wrap_module(m.deepcopy(device_opt(JARG(0, Qnil))));
        rb_check_arity(argc, 0, 0);
        return wrap_object(static_cast<tj::Object&>(m).deepcopy());
    });
    JDEF(k, "run_method", 1, UNLIMITED_ARGUMENTS, {
        auto& m = module(self);
        auto method = m.get_method(str(argv[0]));
        Stack inputs;
        for (int i = 1; i < argc; ++i) inputs.push_back(ivalue(argv[i]));
        return with_callbacks([&] { return wrap_ivalue(method(std::move(inputs))); });
    });
    JDEF(k, "assign", 1, 1, { module(self) = module(argv[0]); return self; });
    JDEF(k, "close", 0, 0, return ModuleH::close(self););
    // Property: name, getter and optional setter methods.
    JDEF(property_class, "name", 0, 0, return rstr(PropertyH::get(self).name););
    JDEF(property_class, "getter_func", 0, 0, return wrap_method(PropertyH::get(self).getter_func););
    JDEF(property_class, "setter_func", 0, 0, { auto& s = PropertyH::get(self).setter_func; return s ? wrap_method(*s) : Qnil; });
}

void define_module() {
    VALUE k = module_class;
    JSDEF(k, "new", 0, 3, {
        if (!argc) return ModuleH::create(self, tj::Module());
        if (rb_typeddata_is_kind_of(argv[0], &ModuleH::type)) {
            rb_check_arity(argc, 1, 1);
            return ModuleH::create(self, ModuleH::get(argv[0]));
        }
        if (rb_typeddata_is_kind_of(argv[0], &UnitH::type)) {
            rb_check_arity(argc, 2, 2);
            return ModuleH::create(self, tj::Module(unit(argv[0]), class_type(argv[1])));
        }
        if (argc == 1 && !RB_TYPE_P(argv[0], T_STRING) && !rb_typeddata_is_kind_of(argv[0], &Owned<c10::QualifiedName>::type))
            return ModuleH::create(self, tj::Module(object_ptr(argv[0])));
        if (argc == 1) return ModuleH::create(self, tj::Module(qualified(argv[0])));
        return ModuleH::create(self, tj::Module(qualified(argv[0]), unit(argv[1]), argc > 2 && boolean(argv[2])));
    });
    JDEF(k, "_forward", 2, 2, {
        auto& m = module(self);
        auto method = m.get_method("forward");
        const auto& args = method.function().getSchema().arguments();
        // Extra arguments are passed untyped, so the schema check of LibTorch reports them.
        Stack inputs;
        for (long i = 0; i < RARRAY_LEN(argv[0]); ++i) {
            VALUE item = rb_ary_entry(argv[0], i);
            inputs.push_back(static_cast<size_t>(i) + 1 < args.size() ? ivalue_as(item, args[i + 1].type()) : ivalue(item));
        }
        auto kw = kwargs(argv[1]);
        return with_callbacks([&] { return wrap_ivalue(m.forward(std::move(inputs), kw)); });
    });
    JDEF(k, "call", 0, UNLIMITED_ARGUMENTS, {
        auto& m = module(self);
        auto method = m.get_method("forward");
        const auto& args = method.function().getSchema().arguments();
        TORCH_CHECK(static_cast<size_t>(argc) + 1 <= args.size(), "Too many arguments for forward");
        Stack inputs;
        for (int i = 0; i < argc; ++i) inputs.push_back(ivalue_as(argv[i], args[i + 1].type()));
        return with_callbacks([&] { return wrap_ivalue(m(std::move(inputs))); });
    });
    JDEF(k, "set_optimized", 1, 1, module(self).set_optimized(boolean(argv[0])); return Qnil;);
    JDEF(k, "is_optimized", 0, 0, return flag(module(self).is_optimized()););
    JDEF(k, "register_buffer", 2, 2, module(self).register_buffer(str(argv[0]), tensor_arg(argv[1])); return Qnil;);
    JDEF(k, "register_parameter", 2, 3, module(self).register_parameter(str(argv[0]), tensor_arg(argv[1]), argc > 2 && boolean(argv[2])); return Qnil;);
    JDEF(k, "register_attribute", 3, 5, module(self).register_attribute(str(argv[0]), type_arg(argv[1]), ivalue_as(argv[2], type_arg(argv[1])), argc > 3 && boolean(argv[3]), argc > 4 && boolean(argv[4])); return Qnil;);
    JDEF(k, "register_module", 2, 2, module(self).register_module(str(argv[0]), module(argv[1])); return Qnil;);
    JDEF(k, "apply", 0, 1, {
        VALUE proc = argc ? argv[0] : rb_block_proc();
        with_callbacks([&] {
            module(self).apply([&](tj::Module& m) { VALUE arg = wrap_module(m); call_proc(proc, 1, &arg); });
        });
        return Qnil;
    });
    JDEF(k, "parameters", 0, 1, {
        std::vector<at::Tensor> ts;
        for (auto t : module(self).parameters(argc ? boolean(argv[0]) : true)) ts.push_back(t);
        return tensors_value(ts);
    });
    JDEF(k, "buffers", 0, 1, {
        std::vector<at::Tensor> ts;
        for (auto t : module(self).buffers(argc ? boolean(argv[0]) : true)) ts.push_back(t);
        return tensors_value(ts);
    });
    JDEF(k, "attributes", 0, 1, {
        VALUE result = array();
        for (auto v : module(self).attributes(argc ? boolean(argv[0]) : true)) push(result, wrap_ivalue(v));
        return result;
    });
    JDEF(k, "children", 0, 0, { VALUE r = array(); for (auto m : module(self).children()) push(r, wrap_module(m)); return r; });
    JDEF(k, "modules", 0, 0, { VALUE r = array(); for (auto m : module(self).modules()) push(r, wrap_module(m)); return r; });
    JDEF(k, "named_parameters", 0, 1, {
        VALUE r = rb_hash_new();
        for (const auto& p : module(self).named_parameters(argc ? boolean(argv[0]) : true)) rb_hash_aset(r, rstr(p.name), wrap_tensor(p.value));
        return r;
    });
    JDEF(k, "named_buffers", 0, 1, {
        VALUE r = rb_hash_new();
        for (const auto& p : module(self).named_buffers(argc ? boolean(argv[0]) : true)) rb_hash_aset(r, rstr(p.name), wrap_tensor(p.value));
        return r;
    });
    JDEF(k, "named_attributes", 0, 1, {
        VALUE r = rb_hash_new();
        for (const auto& p : module(self).named_attributes(argc ? boolean(argv[0]) : true)) rb_hash_aset(r, rstr(p.name), wrap_ivalue(p.value));
        return r;
    });
    JDEF(k, "named_children", 0, 0, {
        VALUE r = rb_hash_new();
        for (const auto& p : module(self).named_children()) rb_hash_aset(r, rstr(p.name), wrap_module(p.value));
        return r;
    });
    JDEF(k, "named_modules", 0, 0, {
        VALUE r = rb_hash_new();
        for (const auto& p : module(self).named_modules()) rb_hash_aset(r, rstr(p.name), wrap_module(p.value));
        return r;
    });
    JDEF(k, "dump", 3, 3, module(self).dump(boolean(argv[0]), boolean(argv[1]), boolean(argv[2])); return Qnil;);
    JDEF(k, "dump_to_str", 3, 3, return rstr(module(self).dump_to_str(boolean(argv[0]), boolean(argv[1]), boolean(argv[2]))););
    JDEF(k, "train", 0, 1, module(self).train(argc ? boolean(argv[0]) : true); return Qnil;);
    JDEF(k, "eval", 0, 0, module(self).eval(); return Qnil;);
    JDEF(k, "is_training", 0, 0, return flag(module(self).is_training()););
    JDEF(k, "_to", 3, 3, {
        auto& m = module(self);
        bool nb = boolean(argv[2]);
        if (!NIL_P(argv[0]) && !NIL_P(argv[1])) m.to(as_device(argv[0]), dtype(argv[1]), nb);
        else if (!NIL_P(argv[0])) m.to(as_device(argv[0]), nb);
        else m.to(dtype(argv[1]), nb);
        return Qnil;
    });
    // save(path_or_io, extra_files = nil); _save_for_mobile(path_or_io, extra_files, save_mobile_debug_info, use_flatbuffer)
    JDEF(k, "_save", 3, 3, {
        auto files = extra_files(argv[1]);
        auto& m = module(self);
        if (boolean(argv[2])) {
            std::ostringstream out;
            m.save(out, files);
            auto s = out.str();
            return bytes(s.data(), s.size());
        }
        m.save(path_arg(argv[0]), files);
        return Qnil;
    });
    JDEF(k, "_save_for_mobile_native", 5, 5, {
        auto files = extra_files(argv[1]);
        auto& m = module(self);
        if (boolean(argv[4])) {
            std::ostringstream out;
            m._save_for_mobile(out, files, boolean(argv[2]), boolean(argv[3]));
            auto s = out.str();
            return bytes(s.data(), s.size());
        }
        m._save_for_mobile(path_arg(argv[0]), files, boolean(argv[2]), boolean(argv[3]));
        return Qnil;
    });
    JDEF(k, "copy", 0, 0, return wrap_module(module(self).copy()););
    JDEF(k, "clone", 0, 3, {
        auto& m = module(self);
        bool inplace = argc && boolean(argv[0]);
        if (argc <= 1) return wrap_module(m.clone(inplace));
        return wrap_module(m.clone(inplace, string_set(JARG(1, Qnil)), string_set(JARG(2, Qnil))));
    });
    JDEF(k, "clone_method", 2, 2, module(self).clone_method(module(argv[0]), str(argv[1])); return Qnil;);
    JDEF(k, "create_class", 1, UNLIMITED_ARGUMENTS, {
        auto& m = module(self);
        Stack s;
        if (argc == 2 && RB_TYPE_P(argv[1], T_ARRAY)) s = ivalues(argv[1]);
        else for (int i = 1; i < argc; ++i) s.push_back(ivalue(argv[i]));
        return wrap_ivalue(m.create_class(qualified(argv[0]), std::move(s)));
    });
    JDEF(k, "==", 1, 1, return flag(rb_typeddata_is_kind_of(argv[0], &ModuleH::type) && module(self) == module(argv[0])););
    JDEF(k, "set_delete_memory", 1, 1, {
        // Keeps a copy of the String alive as long as the module (C++ owns the buffer).
        auto s = str(argv[0]);
        std::shared_ptr<char> mem(static_cast<char*>(c10::alloc_cpu(s.size() ? s.size() : 1)), c10::free_cpu);
        memcpy(mem.get(), s.data(), s.size());
        module(self).set_delete_memory(mem);
        return Qnil;
    });
    JDEF(k, "store_traced_inputs", 2, 2, module(self).store_traced_inputs(str(argv[0]), ivalues(argv[1])); return Qnil;);
    JDEF(k, "retrieve_traced_inputs", 0, 0, return wrap_ivalue(c10::IValue(module(self).retrieve_traced_inputs())););
}

void define_method() {
    VALUE k = method_class;
    JSDEF(k, "new", 2, 2, return MethodH::create(self, tj::Method(object_ptr(argv[0]), &function(argv[1]))););
    JDEF(k, "owner", 0, 0, return wrap_module(method(self).owner()););
    JDEF(k, "raw_owner", 0, 0, return box_ivalue(c10::IValue(method(self).raw_owner())););
    JDEF(k, "function", 0, 0, return method_function(method(self)););
    JDEF(k, "graph", 0, 0, return wrap_graph(method(self).graph()););
    JDEF(k, "name", 0, 0, return rstr(method(self).name()););
    JDEF(k, "num_inputs", 0, 0, return ruint(method(self).num_inputs()););
    JDEF(k, "get_executor", 0, 0, return wrap_executor(method(self).get_executor(), self););
    JDEF(k, "run", 1, 1, with_callbacks([&] { method(self).run(stack(argv[0])); }); return Qnil;);
    JDEF(k, "_call", 2, 2, {
        auto inputs = ivalues(argv[0]);
        auto kw = kwargs(argv[1]);
        return with_callbacks([&] { return wrap_ivalue(method(self)(std::move(inputs), kw)); });
    });
    JDEF(k, "run_async", 1, 3, {
        auto inputs = ivalues(argv[0]);
        auto kw = kwargs(JARG(1, Qnil));
        auto launch = launcher(JARG(2, Qnil));
        return with_callbacks([&] { return wrap_future(method(self).run_async(std::move(inputs), kw, launch)); });
    });
}

void define_function() {
    VALUE k = function_class;
    JDEF(k, "name", 0, 0, return rstr(function(self).name()););
    JDEF(k, "qualname", 0, 0, return wrap_qualified(function(self).qualname()););
    JDEF(k, "doc_string", 0, 0, { auto d = function(self).doc_string(); return rstr(std::string(d)); });
    JDEF(k, "is_graph_function", 0, 0, return flag(function(self).isGraphFunction()););
    JDEF(k, "ensure_defined", 0, 0, function(self).ensure_defined(); return Qnil;);
    JDEF(k, "get_schema", 0, 0, return wrap_schema(function(self).getSchema()););
    JDEF(k, "set_schema", 1, 1, function(self).setSchema(schema_arg(argv[0])); return self;);
    JDEF(k, "num_inputs", 0, 0, return ruint(function(self).num_inputs()););
    JDEF(k, "run", 1, 1, with_callbacks([&] { function(self).run(stack(argv[0])); }); return Qnil;);
    JDEF(k, "run_async", 1, 2, {
        auto launch = launcher(JARG(1, Qnil));
        return with_callbacks([&] { return wrap_future(function(self).runAsync(stack(argv[0]), launch)); });
    });
    // call(stack, bailout_depth = nil) { |code| } (Function::call) or call(args, kwargs = {}) (operator()).
    JDEF(k, "call", 1, 2, {
        auto& f = function(self);
        if (RB_TYPE_P(argv[0], T_ARRAY)) {
            auto inputs = ivalues(argv[0]);
            auto kw = kwargs(JARG(1, Qnil));
            return with_callbacks([&] { return wrap_ivalue(f(std::move(inputs), kw)); });
        }
        auto& s = stack(argv[0]);
        VALUE proc = rb_block_given_p() ? rb_block_proc() : Qnil;
        if (argc > 1 && argv[1] == ID2SYM(rb_intern("mobile"))) {
            return with_callbacks([&] {
                return flag(f.call(s, [&](const tj::mobile::Code&) { if (!NIL_P(proc)) call_proc(proc, 0, nullptr); }));
            });
        }
        std::optional<size_t> bailout;
        if (argc > 1 && !NIL_P(argv[1])) bailout = size_arg(argv[1]);
        return with_callbacks([&] {
            return flag(f.call(s, bailout, [&](const tj::Code& c) {
                if (NIL_P(proc)) return;
                VALUE arg = wrap_code(c);
                call_proc(proc, 1, &arg);
            }));
        });
    });
    JDEF(k, "==", 1, 1, return flag(rb_obj_is_kind_of(argv[0], function_class) && &function(self) == &function(argv[0])););
    JDEF(k, "close", 0, 0, return FunctionH::close(self););
    JDEF(k, "assign", 1, 1, { FunctionH::get(self) = FunctionH::get(argv[0]); return self; });
    // GraphFunction.
    VALUE g = graph_function_class;
    JSDEF(g, "new", 2, 4, {
        // new(name, graph, function_creator = nil, executor_execution_mode = nil)
        std::function<void(tj::GraphFunction&)> creator;
        if (argc > 2 && !NIL_P(argv[2])) {
            auto held = std::make_shared<gvl::Held>(argv[2]);
            creator = [held](tj::GraphFunction& fn) {
                gvl::callback([&] { VALUE arg = wrap_function(&fn, nullptr); call_proc(held->get(), 1, &arg); });
            };
        }
        std::optional<tj::ExecutorExecutionMode> mode;
        if (argc > 3 && !NIL_P(argv[3])) mode = str(argv[3]) == "profiling" ? tj::ExecutorExecutionMode::PROFILING : tj::ExecutorExecutionMode::SIMPLE;
        auto fn = std::make_shared<tj::GraphFunction>(qualified(argv[0]), graph(argv[1]), creator, mode);
        return wrap_function(fn.get(), nullptr, fn);
    });
    JDEF(g, "graph", 0, 0, return wrap_graph(graph_function(self).graph()););
    JDEF(g, "optimized_graph", 0, 0, return wrap_graph(graph_function(self).optimized_graph()););
    JDEF(g, "get_executor", 0, 0, return wrap_executor(graph_function(self).get_executor(), self););
    JDEF(g, "get_debug_state", 0, 0, return wrap_graph_executor_state(graph_function(self).getDebugState()););
    JDEF(g, "function_creator", 0, 0, {
        auto creator = graph_function(self).function_creator();
        if (!creator) return Qnil;
        return Owned<std::function<void(tj::GraphFunction&)>>::create(klass("FunctionCreator"), creator);
    });
    JDEF(g, "check_single_output", 0, 0, graph_function(self).check_single_output(); return Qnil;);
    JDEF(g, "clear_optimized_graphs", 0, 0, graph_function(self).clear_optimized_graphs(); return Qnil;);
    JDEF(g, "is_optimized", 0, 0, return flag(graph_function(self).is_optimized()););
    JDEF(g, "_set_ignore_amp", 1, 1, graph_function(self)._set_ignore_amp(boolean(argv[0])); return Qnil;);
    JDEF(g, "_set_initial_executor_execution_mode", 1, 1, {
        graph_function(self)._set_initial_executor_execution_mode(str(argv[0]) == "profiling" ? tj::ExecutorExecutionMode::PROFILING : tj::ExecutorExecutionMode::SIMPLE);
        return Qnil;
    });
    // BuiltinOpFunction: callable receives a Jit::Stack view.
    VALUE creator_class = define_class(jit_module, "FunctionCreator");
    JDEF(creator_class, "call", 1, 1, {
        auto& f = Owned<std::function<void(tj::GraphFunction&)>>::get(self);
        with_callbacks([&] { f(graph_function(argv[0])); });
        return Qnil;
    });
    JSDEF(builtin_class, "new", 3, 4, {
        auto fn = std::make_shared<tj::BuiltinOpFunction>(qualified(argv[0]), schema_arg(argv[1]), stack_callable(argv[2]), argc > 3 ? str(argv[3]) : "");
        return wrap_function(fn.get(), nullptr, fn);
    });
    // StrongFunctionPtr(cu, function): a function handle that keeps its unit alive.
    JSDEF(strong_class, "new", 2, 2, {
        auto u = unit(argv[0]);
        auto& f = function(argv[1]);
        tj::StrongFunctionPtr p(u, &f);
        return FunctionH::create(self, FunctionRef{p.cu_, {}, {}, p.function_});
    });
    JDEF(strong_class, "cu", 0, 0, return wrap_unit(FunctionH::get(self).unit););
    JDEF(strong_class, "function", 0, 0, return wrap_function(&function(self), FunctionH::get(self).unit););
    JSDEF(jit_module, "to_graph_function", 1, 1, { auto& g2 = tj::toGraphFunction(function(argv[0])); return wrap_function(&g2, FunctionH::get(argv[0]).unit, FunctionH::get(argv[0]).own, FunctionH::get(argv[0]).object); });
    JSDEF(jit_module, "try_to_graph_function", 1, 1, {
        auto* g2 = tj::tryToGraphFunction(function(argv[0]));
        if (!g2) return Qnil;
        auto& ref = FunctionH::get(argv[0]);
        return wrap_function(g2, ref.unit, ref.own, ref.object);
    });
}

void mark_functions_dead(const UnitP& u) {
    for (auto* f : u->get_functions()) dead().insert(f);
}

void define_unit() {
    VALUE k = unit_class;
    JSDEF(k, "new", 0, 1, {
        if (!argc) return UnitH::create(self, std::make_shared<tj::CompilationUnit>());
        if (rb_typeddata_is_kind_of(argv[0], &UnitH::type)) {
            auto& other = unit(argv[0]);
            mark_functions_dead(other);  // functions move with the unit; old handles are invalid
            auto moved = std::make_shared<tj::CompilationUnit>(std::move(*other));
            for (auto* f : moved->get_functions()) revive(f);
            return UnitH::create(self, moved);
        }
        return UnitH::create(self, std::make_shared<tj::CompilationUnit>(str(argv[0])));
    });
    JDEF(k, "assign", 1, 1, {
        auto& target = unit(self);
        auto& other = unit(argv[0]);
        if (target != other) {
            mark_functions_dead(target);
            *target = std::move(*other);
            for (auto* f : target->get_functions()) revive(f);
        }
        return self;
    });
    JDEF(k, "find_function", 1, 1, { auto& u = unit(self); return wrap_function(u->find_function(qualified(argv[0])), u); });
    JDEF(k, "get_function", 1, 1, { auto& u = unit(self); return wrap_function(&u->get_function(qualified(argv[0])), u); });
    JDEF(k, "get_functions", 0, 0, { auto& u = unit(self); return functions_value(u->get_functions(), u); });
    JDEF(k, "set_optimized", 1, 1, unit(self)->set_optimized(boolean(argv[0])); return Qnil;);
    JDEF(k, "is_optimized", 0, 0, return flag(unit(self)->is_optimized()););
    // define(prefix, source, resolver = nil, self = nil)
    JDEF(k, "define", 2, 4, {
        auto& u = unit(self);
        auto r = resolver(JARG(2, Qnil));
        auto* s = self_arg(JARG(3, Qnil));
        auto fs = with_callbacks([&] { return u->define(prefix(argv[0]), str(argv[1]), r, s); });
        return functions_value(fs, u);
    });
    // define_definitions(prefix, properties, property_resolvers, defs, def_resolvers, self, should_mangle = false, operator_set_version = nil)
    JDEF(k, "define_definitions", 6, 8, {
        auto& u = unit(self);
        std::vector<tj::Property> props;
        for (long i = 0; i < RARRAY_LEN(argv[1]); ++i) props.push_back(view<tj::Property>(rb_ary_entry(argv[1], i)));
        std::vector<tj::ResolverPtr> prop_r, def_r;
        for (long i = 0; i < RARRAY_LEN(argv[2]); ++i) prop_r.push_back(resolver(rb_ary_entry(argv[2], i)));
        std::vector<tj::Def> defs;
        for (long i = 0; i < RARRAY_LEN(argv[3]); ++i) defs.push_back(view<tj::Def>(rb_ary_entry(argv[3], i)));
        for (long i = 0; i < RARRAY_LEN(argv[4]); ++i) def_r.push_back(resolver(rb_ary_entry(argv[4], i)));
        std::optional<size_t> version;
        if (argc > 7 && !NIL_P(argv[7])) version = size_arg(argv[7]);
        auto fs = with_callbacks([&] { return u->define(prefix(argv[0]), props, prop_r, defs, def_r, self_arg(argv[5]), argc > 6 && boolean(argv[6]), version); });
        return functions_value(fs, u);
    });
    JDEF(k, "define_hooks", 6, 7, {
        auto& u = unit(self);
        std::vector<tj::Def> hooks, pre;
        std::vector<tj::ResolverPtr> hr, pr;
        for (long i = 0; i < RARRAY_LEN(argv[1]); ++i) hooks.push_back(view<tj::Def>(rb_ary_entry(argv[1], i)));
        for (long i = 0; i < RARRAY_LEN(argv[2]); ++i) hr.push_back(resolver(rb_ary_entry(argv[2], i)));
        for (long i = 0; i < RARRAY_LEN(argv[3]); ++i) pre.push_back(view<tj::Def>(rb_ary_entry(argv[3], i)));
        for (long i = 0; i < RARRAY_LEN(argv[4]); ++i) pr.push_back(resolver(rb_ary_entry(argv[4], i)));
        with_callbacks([&] { u->define_hooks(prefix(argv[0]), hooks, hr, pre, pr, self_arg(argv[5]), argc > 6 && boolean(argv[6])); });
        return Qnil;
    });
    JDEF(k, "define_interface", 2, 4, {
        auto r = resolver(JARG(2, Qnil));
        with_callbacks([&] { unit(self)->define_interface(qualified(argv[0]), view<tj::ClassDef>(argv[1]), r, argc > 3 && boolean(argv[3])); });
        return Qnil;
    });
    JDEF(k, "create_function", 2, 3, {
        auto& u = unit(self);
        return wrap_function(u->create_function(qualified(argv[0]), graph(argv[1]), argc > 2 && boolean(argv[2])), u);
    });
    JDEF(k, "run_method", 1, UNLIMITED_ARGUMENTS, {
        auto& u = unit(self);
        auto& f = u->get_function(qualified(argv[0]));
        Stack inputs;
        for (int i = 1; i < argc; ++i) inputs.push_back(ivalue(argv[i]));
        return with_callbacks([&] { return wrap_ivalue(f(std::move(inputs))); });
    });
    JDEF(k, "drop_all_functions", 0, 0, { auto& u = unit(self); mark_functions_dead(u); u->drop_all_functions(); return Qnil; });
    JDEF(k, "register_type", 1, 1, {
        auto t = type_arg(argv[0])->cast<c10::NamedType>();
        TORCH_CHECK(t, "Expected a named type");
        unit(self)->register_type(t);
        return Qnil;
    });
    JDEF(k, "get_type", 1, 1, return wrap_type(unit(self)->get_type(qualified(argv[0]))););
    JDEF(k, "get_class", 1, 1, return wrap_type(unit(self)->get_class(qualified(argv[0]))););
    JDEF(k, "get_interface", 1, 1, return wrap_type(unit(self)->get_interface(qualified(argv[0]))););
    JDEF(k, "get_named_tuple", 1, 1, return wrap_type(unit(self)->get_named_tuple(qualified(argv[0]))););
    JDEF(k, "mangle", 1, 1, return wrap_qualified(unit(self)->mangle(qualified(argv[0]))););
    JDEF(k, "unsafe_remove_method", 1, 1, {
        auto& u = unit(self);
        auto name = qualified(argv[0]);
        if (auto* f = u->find_function(name)) dead().insert(f);
        u->unsafeRemoveMethod(name);
        return Qnil;
    });
    JDEF(k, "_clear_python_cu", 0, 0, { auto& u = unit(self); mark_functions_dead(u); u->_clear_python_cu(); return Qnil; });
    JDEF(k, "close", 0, 0, return UnitH::close(self););
    // SimpleSelf (Self implementation for class methods).
    JSDEF(self_class, "new", 1, 1, {
        std::shared_ptr<tj::Self> s = std::make_shared<tj::SimpleSelf>(class_type(argv[0]));
        return SelfH::create(self, s);
    });
    VALUE base = rb_class_superclass(self_class);
    JDEF(base, "get_class_type", 0, 0, return wrap_type(SelfH::get(self)->getClassType()););
    JDEF(base, "make_sugared", 1, 1, return wrap_sugared(SelfH::get(self)->makeSugared(value(argv[0]))););
    JDEF(base, "close", 0, 0, return SelfH::close(self););
    JSDEF(rb_path2class("RbTorchAI::Jit"), "check_has_valid_set_get_state", 1, 1, return flag(tj::checkHasValidSetGetState(*class_type(argv[0]))););
    JSDEF(rb_path2class("RbTorchAI::Jit"), "ensure_c10_registerer_defined", 0, 0, tj::ensure_c10_registerer_defined(); return Qnil;);
}
}  // namespace

void register_api(VALUE jit) {
    jit_module = jit;
    rb_global_variable(&jit_module);
    object_class = define_class(jit, "Object");
    module_class = define_class(jit, "Module", object_class);
    method_class = define_class(jit, "Method");
    function_class = define_class(jit, "Function");
    graph_function_class = define_class(jit, "GraphFunction", function_class);
    builtin_class = define_class(jit, "BuiltinOpFunction", function_class);
    strong_class = define_class(jit, "StrongFunctionPtr", function_class);
    unit_class = rb_path2class("RbTorchAI::C10::CompilationUnit");
    rb_define_const(jit, "CompilationUnit", unit_class);
    property_class = define_class(object_class, "Property");
    self_class = define_class(jit, "SimpleSelf", define_class(jit, "Self"));
    reader_class = define_class(jit, "ReadAdapter");
    vector_reader_class = define_class(jit, "VectorReader", reader_class);
    string_reader_class = define_class(jit, "StringViewReader", reader_class);
    pickler_class = define_class(jit, "Pickler");
    unpickler_class = define_class(jit, "Unpickler");
    writeable_class = define_class(jit, "WriteableTensorData");
    attr_error_class = rb_define_class_under(jit, "ObjectAttributeError", rb_eRuntimeError);
    for (VALUE* k : {&object_class, &module_class, &method_class, &function_class, &graph_function_class, &builtin_class,
                     &strong_class, &unit_class, &property_class, &self_class, &reader_class, &vector_reader_class,
                     &string_reader_class, &pickler_class, &unpickler_class, &writeable_class, &attr_error_class})
        rb_global_variable(k);
    VALUE box = rb_path2class("RbTorchAI::C10::IValue");
    rb_define_method(box, "to_module", RUBY_METHOD_FUNC(+[](VALUE self) -> VALUE {
        return checked([&] {
            auto& v = Owned<c10::IValue>::get(self);
            TORCH_CHECK(v.isModule());
            return wrap_module(v.toModule());
        });
    }), 0);
    define_object();
    define_module();
    define_method();
    define_function();
    define_unit();
    define_module_loading(jit);
    define_pickle(jit);
}
}  // namespace jit

// Kept for native.cpp: stage 1.8 registration of RbTorchAI::Jit.
void register_jit(VALUE mod) {
    VALUE jit = rb_define_module_under(mod, "Jit");
    jit::register_api(jit);
    jit::register_ir(jit);
    jit::register_runtime(jit);
    jit::register_frontend(jit);
    jit::register_tracer(jit);
}
}  // namespace rbtorch
