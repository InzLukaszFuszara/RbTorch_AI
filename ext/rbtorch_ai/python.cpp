#ifdef RBTORCH_PYTHON
#include <Python.h>
#include <ATen/ATen.h>
#include <torch/csrc/PyInterpreter.h>
#include <ATen/core/dispatch/Dispatcher.h>
#include <torch/csrc/jit/python/python_ivalue.h>
#include <torch/csrc/autograd/python_variable.h>
#include <torch/csrc/Device.h>
#include <torch/csrc/Dtype.h>
#include <torch/csrc/Generator.h>
#include <torch/csrc/Layout.h>
#include <torch/csrc/MemoryFormat.h>
#include <torch/csrc/DynamicTypes.h>
#endif
#include "api.hpp"

namespace rbtorch {
namespace value_types { VALUE wrap_type(const c10::TypePtr&); }
#ifdef RBTORCH_PYTHON
namespace schemas { c10::OperatorHandle resolve(VALUE); }
#endif
namespace python {
#ifdef RBTORCH_PYTHON
static VALUE klass;
static PyObject* module = nullptr;

struct Lock {
    PyGILState_STATE state;
    Lock() {
        if (!Py_IsInitialized()) {
            Py_InitializeEx(0);
            PyEval_SaveThread();
        }
        state = PyGILState_Ensure();
    }
    ~Lock() {
        PyErr_Clear();
        PyGILState_Release(state);
    }
};

struct Object {
    PyObject* value;
    explicit Object(PyObject* v) : value(v) {}
    ~Object() {
        if (!Py_IsInitialized()) return;
        auto state = PyGILState_Ensure();
        Py_DECREF(value);
        PyGILState_Release(state);
    }
};

PyObject* to_python(const std::string& kind, VALUE v) {
    if (kind == "bool") return PyBool_FromLong(boolean(v));
    if (kind == "int64") return PyLong_FromLongLong(integer(v));
    if (kind == "double") return PyFloat_FromDouble(RB_FLOAT_TYPE_P(v) ? RFLOAT_VALUE(v) : integer(v));
    if (kind == "string") {
        auto str = string_arg(v);
        return PyUnicode_FromStringAndSize(str.data(), str.size());
    }
    if (kind == "device") return THPDevice_New(as_device(v));
    if (kind == "tensor") return THPVariable_Wrap(require_tensor(v));
    if (kind == "generator") return THPGenerator_Wrap(Owned<at::Generator>::get(v));
    if (kind == "dtype") {
        auto type = argument(v, c10::ScalarTypeType::get()).toScalarType();
        return Py_NewRef(reinterpret_cast<PyObject*>(torch::getTHPDtype(type)));
    }
    if (kind == "layout") {
        auto layout = argument(v, c10::LayoutType::get()).toLayout();
        return Py_NewRef(reinterpret_cast<PyObject*>(torch::getTHPLayout(layout)));
    }
    if (kind == "memory_format") {
        auto name = string_arg(v);
        if (name == "contiguous" || name == "preserve") name += "_format";
        if (name != "contiguous_format" && name != "preserve_format" &&
            name != "channels_last" && name != "channels_last_3d") throw Mismatch{};
        return PyObject_GetAttrString(module, name.c_str());
    }
    throw Mismatch{};
}

VALUE from_python(const std::string& kind, PyObject* obj) {
    if (kind == "is_tensor") return THPVariable_Check(obj) ? Qtrue : Qfalse;
    if (kind == "bool" && PyBool_Check(obj)) return obj == Py_True ? Qtrue : Qfalse;
    if (kind == "double" && PyFloat_Check(obj)) return DBL2NUM(PyFloat_AsDouble(obj));
    if (kind == "int64" && PyLong_CheckExact(obj)) {
        auto n = PyLong_AsLongLong(obj);
        TORCH_CHECK(!PyErr_Occurred(), "Integer out of range");
        return LL2NUM(n);
    }
    if (kind == "string" && PyUnicode_Check(obj)) {
        Py_ssize_t length;
        auto text = PyUnicode_AsUTF8AndSize(obj, &length);
        TORCH_CHECK(text, "Invalid UTF-8");
        return ruby_string(std::string(text, length));
    }
    if (kind == "device" && THPDevice_Check(obj))
        return wrap_device(reinterpret_cast<THPDevice*>(obj)->device);
    if (kind == "tensor" && THPVariable_Check(obj)) return wrap_tensor(THPVariable_Unpack(obj));
    if (kind == "generator" && THPGenerator_Check(obj))
        return Owned<at::Generator>::create(generator_class, THPGenerator_Unwrap(obj));
    if (kind == "dtype" && THPDtype_Check(obj)) {
        auto dtype = reinterpret_cast<THPDtype*>(obj)->scalar_type;
        auto names = {"float16","float32","float64","int8","int16","int32","int64","uint8",
                      "bool","bfloat16","complex64","complex128"};
        for (auto name : names) {
            VALUE key = ID2SYM(rb_intern(name));
            if (argument(key, c10::ScalarTypeType::get()).toScalarType() == dtype) return key;
        }
    }
    if (kind == "layout" && THPLayout_Check(obj))
        return ID2SYM(rb_intern(reinterpret_cast<THPLayout*>(obj)->layout == at::kStrided ? "strided" : "sparse"));
    if (kind == "memory_format" && THPMemoryFormat_Check(obj)) {
        switch (reinterpret_cast<THPMemoryFormat*>(obj)->memory_format) {
            case at::MemoryFormat::Contiguous: return ID2SYM(rb_intern("contiguous"));
            case at::MemoryFormat::Preserve: return ID2SYM(rb_intern("preserve"));
            case at::MemoryFormat::ChannelsLast: return ID2SYM(rb_intern("channels_last"));
            case at::MemoryFormat::ChannelsLast3d: return ID2SYM(rb_intern("channels_last_3d"));
            default: break;
        }
    }
    throw Mismatch{};
}
using Holder = Owned<c10::intrusive_ptr<c10::ivalue::PyObjectHolder>>;
using Value = Owned<c10::IValue>;
VALUE holder_class,box_class;
VALUE make_holder(VALUE k,VALUE value) {
    return checked([&] {
        auto object = Owned<Object>::get(value).value;
        Lock lock;
        return Holder::create(k,c10::ivalue::ConcretePyObjectHolder::create(py::handle(object)));
    });
}
VALUE holder_read(VALUE self) {
    return checked([&]() -> VALUE {
        auto p = Holder::get(self);
        auto id = rb_frame_this_func();
        Lock lock;
        if (id==rb_intern("get_py_object")) return Owned<Object>::create(klass,Py_NewRef(p->getPyObject()));
        if (id==rb_intern("to_str")) return ruby_string(p->toStr());
        if (id==rb_intern("boxed")) return Value::create(box_class,c10::IValue(p));
        if (id==rb_intern("try_to_infer_type")) {
            auto result = p->tryToInferType();
            VALUE arg = result.success() ? value_types::wrap_type(result.type()) : ruby_string(result.reason());
            auto call = [&] { return rb_class_new_instance(1,&arg,rb_path2class("RbTorchAI::C10::InferredType")); };
            return protect(call);
        }
        auto tensors = p->extractTensors();
        VALUE items = rb_ary_new();
        for (auto& t : tensors) rb_ary_push(items,wrap_tensor(t));
        return items;
    });
}
VALUE convert_holder(int n,VALUE* a,VALUE self) {
    rb_check_arity(n,1,2);
    return checked([&] {
        auto p = Holder::get(self);
        std::optional<int32_t> count;
        if (n==2 && !NIL_P(a[1])) {
            auto size = integer(a[1]);
            TORCH_CHECK(size>=0 && size<=INT32_MAX);
            count = size;
        }
        auto type = Owned<c10::TypePtr>::get(a[0]);
        Lock lock;
        return Value::create(box_class,p->toIValue(type,count));
    });
}
VALUE extract(int n,VALUE* a,VALUE self) {
    rb_check_arity(n,0,1);
    return checked([&] {
        auto& value = Value::get(self);
        if (!value.isPyObject()) throw Mismatch{};
        Lock lock;
        if (rb_frame_this_func()==rb_intern("to_py_object"))
            return Owned<Object>::create(klass,Py_NewRef(value.toPyObject()));
        auto p = n && boolean(a[0]) ? std::move(value).toPyObjectHolder() : value.toPyObjectHolder();
        return Holder::create(holder_class,std::move(p));
    });
}
VALUE python_op(VALUE self) {
    return checked([&] {
        auto op = schemas::resolve(self);
        Lock lock;
        // LibTorch owns the cache and resolves the overload via getPythonOp.
        auto obj = torch::detail::getTorchApiFunction(op).ptr();
        TORCH_CHECK(obj && obj != Py_None,"No Python operator");
        return Owned<Object>::create(klass,Py_NewRef(obj));
    });
}
VALUE report_callback(VALUE self,VALUE value) {
    return checked([&] {
        auto op = schemas::resolve(self);
        Lock lock;
        auto fn = Owned<Object>::get(value).value;
        TORCH_CHECK(PyCallable_Check(fn),"Expected a Python callable");
        auto safe = std::make_unique<c10::SafePyObject>(Py_NewRef(fn),getPyInterpreter());
        op.setReportErrorCallback_(std::move(safe));
        return Qnil;
    });
}
VALUE generator_object(VALUE self,VALUE value) {
    return checked([&] {
        auto& g = Owned<at::Generator>::get(self);
        auto obj = Owned<Object>::get(value).value;
        Lock lock;
        TORCH_CHECK(THPGenerator_Check(obj)==1 && THPGenerator_Unwrap(obj)==g,"Different generator");
        TORCH_CHECK(!g.pyobj() || g.pyobj()==obj);
        g.set_pyobj(obj);
        return Qnil;
    });
}
VALUE interpreter(VALUE self) {
    return checked([&] {
        Lock lock;
        auto obj = Owned<Object>::get(self).value;
        TORCH_CHECK(!THPVariable_Check(obj),"Store tensors via TensorImpl");
        return ULL2NUM(reinterpret_cast<uintptr_t>(PyInterpreterState_Get()));
    });
}
#endif

VALUE convert(VALUE, VALUE tag, VALUE value, VALUE export_value) {
#ifdef RBTORCH_PYTHON
    return checked([&] {
        auto kind = string_arg(tag);
        Lock lock;
        if (!module) module = PyImport_ImportModule("torch");
        TORCH_CHECK(module, "Cannot import torch. Check PYTHONHOME and PYTHONPATH");
        if (!boolean(export_value)) return from_python(kind, Owned<Object>::get(value).value);
        auto result = to_python(kind, value);
        TORCH_CHECK(result, "Cannot convert to PyObject");
        return Owned<Object>::create(klass, result);
    });
#else
    rb_raise(rb_eNotImpError, "Build with --enable-python and the matching torch wheel");
#endif
}
#ifdef RBTORCH_PYTHON
// Used by jit_ir.cpp (PythonOp, Graph#create_python_op); callers hold the GIL via locked().
PyObject* new_reference(VALUE object) { return Py_NewRef(Owned<Object>::get(object).value); }
VALUE wrap_reference(PyObject* owned) { return Owned<Object>::create(klass, owned); }
VALUE locked(const std::function<VALUE()>& body) {
    Lock lock;
    return body();
}
// SafePyObject of a Ruby PyObject (compiled autograd hooks, packed inputs) and borrowed pointers.
c10::SafePyObject safe_object(VALUE object) {
    Lock lock;
    return c10::SafePyObject(Py_NewRef(Owned<Object>::get(object).value), getPyInterpreter());
}
PyObject* borrowed(VALUE object) { return Owned<Object>::get(object).value; }
VALUE wrap_borrowed(PyObject* object) {
    if (!object) return Qnil;
    Lock lock;
    return Owned<Object>::create(klass, Py_NewRef(object));
}
#endif
} // namespace python

void register_python_values(VALUE core) {
#ifdef RBTORCH_PYTHON
    using namespace python;
    auto op = rb_const_get(core,rb_intern("OperatorHandle"));
    rb_define_method(op,"get_python_op",RUBY_METHOD_FUNC(python_op),0);
    rb_define_method(op,"set_report_error_callback_",RUBY_METHOD_FUNC(report_callback),1);
    rb_define_method(generator_class,"set_pyobj",RUBY_METHOD_FUNC(generator_object),1);
    holder_class = rb_define_class_under(core,"PyObjectHolder",rb_cObject);
    rb_global_variable(&holder_class);
    rb_undef_alloc_func(holder_class);
    box_class = rb_const_get(core,rb_intern("IValue"));
    rb_global_variable(&box_class);
    rb_define_singleton_method(holder_class,"new",RUBY_METHOD_FUNC(make_holder),1);
    rb_define_method(holder_class,"close",RUBY_METHOD_FUNC(Holder::close),0);
    rb_define_method(holder_class,"to_i_value",RUBY_METHOD_FUNC(convert_holder),-1);
    for (auto name : {"get_py_object","to_str","try_to_infer_type","extract_tensors","boxed"})
        rb_define_method(holder_class,name,RUBY_METHOD_FUNC(holder_read),0);
    for (auto name : {"to_py_object","to_py_object_holder"})
        rb_define_method(box_class,name,RUBY_METHOD_FUNC(python::extract),-1);
    rb_define_method(python::klass,"interpreter_id",RUBY_METHOD_FUNC(interpreter),0);
#endif
}

void register_python(VALUE ns) {
#ifdef RBTORCH_PYTHON
    python::klass = rb_define_class_under(ns, "PyObject", rb_cObject);
    rb_global_variable(&python::klass);
    rb_undef_alloc_func(python::klass);
#endif
    rb_define_singleton_method(ns, "python_native", RUBY_METHOD_FUNC(python::convert), 3);
}
}
