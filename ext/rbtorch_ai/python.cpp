#ifdef RBTORCH_PYTHON
#include <Python.h>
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
} // namespace python

void register_python(VALUE ns) {
#ifdef RBTORCH_PYTHON
    python::klass = rb_define_class_under(ns, "PyObject", rb_cObject);
    rb_global_variable(&python::klass);
    rb_undef_alloc_func(python::klass);
#endif
    rb_define_singleton_method(ns, "python_native", RUBY_METHOD_FUNC(python::convert), 3);
}
}
