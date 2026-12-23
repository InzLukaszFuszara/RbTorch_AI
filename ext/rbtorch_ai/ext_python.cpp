// Stage 1.9: CPython integration (torch/csrc THP* helpers, DynamicTypes, Exceptions, numpy
// conversions, torch::python module bindings) in the --enable-python variant, and the native
// stack tools (torch::unwind, cpp_stacktraces) that every build has. Python objects are
// RbTorchAI::Stable::PyObject handles; calls hold the GIL (python::locked).
#ifdef RBTORCH_PYTHON
#include <Python.h>
#include <ATen/ATen.h>
#include <torch/csrc/Device.h>
#include <torch/csrc/DynamicTypes.h>
#include <torch/csrc/Dtype.h>
#include <torch/csrc/Exceptions.h>
#include <torch/csrc/Generator.h>
#include <torch/csrc/Layout.h>
#include <torch/csrc/MemoryFormat.h>
#include <torch/csrc/Stream.h>
#include <torch/csrc/autograd/python_variable.h>
#include <torch/csrc/utils/python_numbers.h>
#include <torch/csrc/utils/python_tuples.h>
#include <torch/csrc/utils/tensor_memoryformats.h>
#include <torch/csrc/utils/tensor_numpy.h>
#include <torch/nn/modules/linear.h>
#include <torch/python.h>
#endif
#include <torch/csrc/profiler/unwind/unwind.h>
#include <torch/csrc/utils/cpp_stacktraces.h>
#include "ext_common.hpp"

namespace rbtorch {
c10::Stream stream_value(VALUE);
#ifdef RBTORCH_PYTHON
namespace python {
PyObject* new_reference(VALUE);
VALUE wrap_reference(PyObject*);
VALUE locked(const std::function<VALUE()>&);
PyObject* borrowed(VALUE);
}  // namespace python
#endif
namespace ext {
namespace {

// torch::unwind: frames stay in a handle (addresses are not accepted from Ruby).
using Frames = std::vector<void*>;
VALUE frames_class;
torch::unwind::Mode unwind_mode(VALUE v) {
    if (is_symbol(v, "addr2line")) return torch::unwind::Mode::addr2line;
    if (is_symbol(v, "fast")) return torch::unwind::Mode::fast;
    if (is_symbol(v, "dladdr")) return torch::unwind::Mode::dladdr;
    throw Mismatch{};
}
VALUE mode_value(torch::unwind::Mode m) {
    switch (m) {
        case torch::unwind::Mode::addr2line: return symbol("addr2line");
        case torch::unwind::Mode::fast: return symbol("fast");
        default: return symbol("dladdr");
    }
}
void register_unwind(VALUE mod) {
    VALUE unwind = define_module("Unwind");
    frames_class = define_class("Unwind::Frames");
    rb_gc_register_mark_object(frames_class);
    XSDEF(unwind, "unwind", 0, 0, return Owned<Frames>::create(frames_class, torch::unwind::unwind()););
    XDEF(frames_class, "size", 0, 0, return ULL2NUM(Owned<Frames>::get(self).size()););
    XDEF(frames_class, "addresses", 0, 0, {
        VALUE out = array();
        for (void* p : Owned<Frames>::get(self)) push(out, address(p));
        return out;
    });
    XSDEF(unwind, "symbolize", 1, 2, {
        auto frames = torch::unwind::symbolize(Owned<Frames>::get(argv[0]), argc > 1 ? unwind_mode(argv[1]) : torch::unwind::Mode::fast);
        VALUE out = array();
        for (auto& f : frames) push(out, rb_ary_new_from_args(3, rstr(f.filename), rstr(f.funcname), ULL2NUM(f.lineno)));
        return out;
    });
    // libraryFor(frame i of a Frames handle).
    XSDEF(unwind, "library_for", 2, 2, {
        auto& frames = Owned<Frames>::get(argv[0]);
        auto i = size_arg(argv[1]);
        TORCH_CHECK(i < frames.size(), "Frame index out of range");
        auto lib = torch::unwind::libraryFor(frames[i]);
        return lib ? rb_assoc_new(rstr(lib->first), ULL2NUM(lib->second)) : Qnil;
    });
    // torch::unwind::stats is declared in unwind.h but not exported by libtorch_cpu 2.15.0 (no TORCH_API)
    // and reads the library's internal unwind cache, so it cannot be called or copied faithfully.
    rb_define_singleton_method(unwind, "stats", rbtorch::Method0([](VALUE) -> VALUE {
        rb_raise(rb_eNotImpError, "torch::unwind::stats is not exported by libtorch_cpu 2.15.0");
    }), 0);
    XSDEF(mod, "get_cpp_stacktraces_enabled", 0, 0, return flag(torch::get_cpp_stacktraces_enabled()););
    XSDEF(mod, "get_symbolize_mode", 0, 0, return mode_value(torch::get_symbolize_mode()););
}

#ifdef RBTORCH_PYTHON
PyObject* obj(VALUE v) { return python::borrowed(v); }
VALUE own(PyObject* p) {
    if (!p) {
        PyErr_Clear();
        TORCH_CHECK(false, "CPython call returned NULL");
    }
    return python::wrap_reference(p);
}
VALUE borrow(PyObject* p) { return own(Py_NewRef(p)); }
// Runs body under the GIL after `import torch` (THP types need the torch._C module).
template <class F>
VALUE py(F body) {
    return python::locked([&]() -> VALUE {
        static PyObject* torch_module = nullptr;
        if (!torch_module) torch_module = PyImport_ImportModule("torch");
        if (!torch_module) {
            PyErr_Clear();
            TORCH_CHECK(false, "Cannot import torch. Check PYTHONHOME and PYTHONPATH");
        }
        return body();
    });
}
#define PYDEF(k, name, lo, hi, ...) XSDEF(k, name, lo, hi, return py([&]() -> VALUE { __VA_ARGS__ }););
// Declared TORCH_PYTHON_API functions whose definitions libtorch_python 2.15.0 does not export
// (they initialise or write LibTorch-internal static state, so they are not copied either).
#define UNAVAILABLE(k, name, cpp)                                                              \
    rb_define_singleton_method(k, name, rbtorch::MethodArgs([](int, VALUE*, VALUE) -> VALUE {     \
        rb_raise(rb_eNotImpError, "%s is not exported by libtorch_python 2.15.0", cpp);          \
        return Qnil;                                                                           \
    }), -1)
// Errors raised by CPython calls are fetched and re-raised as Ruby RuntimeError.
std::string fetch_error() {
    PyObject *type = nullptr, *value = nullptr, *trace = nullptr;
    PyErr_Fetch(&type, &value, &trace);
    if (!type) return "";
    PyErr_NormalizeException(&type, &value, &trace);
    std::string name = reinterpret_cast<PyTypeObject*>(type)->tp_name;
    PyObject* text = value ? PyObject_Str(value) : nullptr;
    std::string message = text ? PyUnicode_AsUTF8(text) : "";
    Py_XDECREF(text);
    Py_XDECREF(type);
    Py_XDECREF(value);
    Py_XDECREF(trace);
    return name + ": " + message;
}
template <class R, class F>
R checked_py(F f) {
    try {
        return f();
    } catch (python_error& e) {
        e.restore();
        TORCH_CHECK(false, fetch_error());
    } catch (py::error_already_set& e) {
        e.restore();
        TORCH_CHECK(false, fetch_error());
    }
}
using WarningHandler = torch::PyWarningHandler::InternalHandler;
// nn::Module subclass without forward (bind_module needs a type derived from nn::Module).
struct BoundModule : torch::nn::Module {};

void register_cpython(VALUE m) {
    // Type objects and their module init functions (THPDevice_init etc. add the type to a module).
    PYDEF(m, "thp_device_check", 1, 1, return flag(THPDevice_Check(obj(argv[0]))););
    PYDEF(m, "thp_device_new", 1, 1, return own(THPDevice_New(device(argv[0]))););
    PYDEF(m, "thp_device_init", 1, 1, THPDevice_init(obj(argv[0])); return Qnil;);
    PYDEF(m, "thp_dtype_check", 1, 1, return flag(THPDtype_Check(obj(argv[0]))););
    PYDEF(m, "thp_python_scalar_type_check", 1, 1, return flag(THPPythonScalarType_Check(obj(argv[0]))););
    PYDEF(m, "thp_dtype_new", 2, 2,
          return own(THPDtype_New(argument(argv[0], c10::ScalarTypeType::get()).toScalarType(), str(argv[1]))););
    PYDEF(m, "thp_dtype_init", 1, 1, THPDtype_init(obj(argv[0])); return Qnil;);
    PYDEF(m, "thp_layout_check", 1, 1, return flag(THPLayout_Check(obj(argv[0]))););
    PYDEF(m, "thp_layout_new", 2, 2, return own(THPLayout_New(argument(argv[0], c10::LayoutType::get()).toLayout(), str(argv[1]))););
    PYDEF(m, "thp_layout_init", 1, 1, THPLayout_init(obj(argv[0])); return Qnil;);
    PYDEF(m, "thp_memory_format_check", 1, 1, return flag(THPMemoryFormat_Check(obj(argv[0]))););
    PYDEF(m, "thp_memory_format_new", 2, 2,
          return own(THPMemoryFormat_New(argument(argv[0], c10::MemoryFormatType::get()).toMemoryFormat(), str(argv[1]))););
    PYDEF(m, "thp_memory_format_init", 1, 1, THPMemoryFormat_init(obj(argv[0])); return Qnil;);
    PYDEF(m, "thp_stream_check", 1, 1, return flag(THPStream_Check(obj(argv[0]))););
    PYDEF(m, "thp_stream_wrap", 1, 1, return own(THPStream_Wrap(stream_value(argv[0]))););
    PYDEF(m, "thp_stream_init", 1, 1, checked_py<int>([&] { THPStream_init(obj(argv[0])); return 0; }); return Qnil;);
    // THPStream_dealloc_common frees the object it gets, so it runs on a new Python stream made here.
    PYDEF(m, "thp_stream_dealloc_common", 1, 1, {
        PyObject* stream = THPStream_Wrap(stream_value(argv[0]));
        TORCH_CHECK(stream && Py_REFCNT(stream) == 1, "Expected a new Python stream");
        THPStream_dealloc_common(reinterpret_cast<THPStream*>(stream));
        return Qnil;
    });
    UNAVAILABLE(m, "thp_exception_init", "THPException_init");
    UNAVAILABLE(m, "thp_generator_init", "THPGenerator_init");
    PYDEF(m, "thp_generator_wrap", 1, 1, return own(THPGenerator_Wrap(generator_arg(argv[0]))););
    PYDEF(m, "thp_generator_unwrap", 1, 1, return wrap_generator(THPGenerator_Unwrap(obj(argv[0]))););
    PYDEF(m, "thp_generator_new_with_var", 2, 2, {
        TORCH_CHECK(PyType_Check(obj(argv[0])), "Expected a Python type");
        return own(THPGenerator_NewWithVar(reinterpret_cast<PyTypeObject*>(obj(argv[0])), generator_arg(argv[1])));
    });
    PYDEF(m, "thp_generator_init_default_generator", 1, 1, return own(THPGenerator_initDefaultGenerator(generator_arg(argv[0]))););

    // python_numbers.h / python_tuples.h.
    PYDEF(m, "thp_utils_check_bool", 1, 1, return flag(THPUtils_checkBool(obj(argv[0]))););
    PYDEF(m, "thp_utils_check_double", 1, 1, return flag(THPUtils_checkDouble(obj(argv[0]))););
    PYDEF(m, "thp_utils_check_index", 1, 1, return flag(THPUtils_checkIndex(obj(argv[0]))););
    PYDEF(m, "thp_utils_check_long", 1, 1, return flag(THPUtils_checkLong(obj(argv[0]))););
    PYDEF(m, "thp_utils_check_long_exact", 1, 1, return flag(THPUtils_checkLongExact(obj(argv[0]))););
    PYDEF(m, "thp_utils_pack_device_index", 1, 1, return own(THPUtils_packDeviceIndex(static_cast<c10::DeviceIndex>(NUM2INT(argv[0])))););
    PYDEF(m, "thp_utils_pack_double_as_int", 1, 1, return own(THPUtils_packDoubleAsInt(NUM2DBL(argv[0]))););
    PYDEF(m, "thp_utils_pack_int32", 1, 1, return own(THPUtils_packInt32(NUM2INT(argv[0]))););
    PYDEF(m, "thp_utils_pack_int64", 1, 1, return own(THPUtils_packInt64(NUM2LL(argv[0]))););
    PYDEF(m, "thp_utils_pack_uint32", 1, 1, return own(THPUtils_packUInt32(NUM2UINT(argv[0]))););
    PYDEF(m, "thp_utils_pack_uint64", 1, 1, return own(THPUtils_packUInt64(NUM2ULL(argv[0]))););
    // packInt64Array(size, values) or packInt64Array(tuple, size, values) filling an existing tuple.
    PYDEF(m, "thp_utils_pack_int64_array", 1, 2, {
        if (argc == 1) {
            auto values = jit::ints(argv[0]);
            return own(THPUtils_packInt64Array(values.size(), values.data()));
        }
        auto values = jit::ints(argv[1]);
        PyObject* tuple = obj(argv[0]);
        TORCH_CHECK(PyTuple_Check(tuple) && PyTuple_GET_SIZE(tuple) == static_cast<Py_ssize_t>(values.size()), "Expected a tuple of the same size");
        THPUtils_packInt64Array(tuple, values.size(), values.data());
        return argv[0];
    });
    PYDEF(m, "thp_utils_unpack_bool", 1, 1, return flag(checked_py<bool>([&] { return THPUtils_unpackBool(obj(argv[0])); })););
    PYDEF(m, "thp_utils_unpack_number_as_bool", 1, 1, return flag(checked_py<bool>([&] { return THPUtils_unpackNumberAsBool(obj(argv[0])); })););
    PYDEF(m, "thp_utils_unpack_double", 1, 1, return DBL2NUM(checked_py<double>([&] { return THPUtils_unpackDouble(obj(argv[0])); })););
    PYDEF(m, "thp_utils_unpack_complex_double", 1, 1, {
        auto c = checked_py<c10::complex<double>>([&] { return THPUtils_unpackComplexDouble(obj(argv[0])); });
        return rb_Complex(DBL2NUM(c.real()), DBL2NUM(c.imag()));
    });
    PYDEF(m, "thp_utils_unpack_device_index", 1, 1, return INT2NUM(checked_py<c10::DeviceIndex>([&] { return THPUtils_unpackDeviceIndex(obj(argv[0])); })););
    PYDEF(m, "thp_utils_unpack_index", 1, 1, return LL2NUM(checked_py<int64_t>([&] { return THPUtils_unpackIndex(obj(argv[0])); })););
    PYDEF(m, "thp_utils_unpack_int", 1, 1, return INT2NUM(checked_py<int32_t>([&] { return THPUtils_unpackInt(obj(argv[0])); })););
    PYDEF(m, "thp_utils_unpack_long", 1, 1, return LL2NUM(checked_py<int64_t>([&] { return THPUtils_unpackLong(obj(argv[0])); })););
    // THPUtils_unpackInteger<T>: T is int64_t (default) or uint64_t (:uint64).
    PYDEF(m, "thp_utils_unpack_integer", 1, 2, {
        if (argc < 2 || is_symbol(argv[1], "int64")) return LL2NUM(checked_py<int64_t>([&] { return THPUtils_unpackInteger<int64_t>(obj(argv[0])); }));
        TORCH_CHECK(is_symbol(argv[1], "uint64"), "Expected :int64 or :uint64");
        return ULL2NUM(checked_py<uint64_t>([&] { return THPUtils_unpackInteger<uint64_t>(obj(argv[0])); }));
    });
    PYDEF(m, "thp_utils_unpack_uint32", 1, 1, return UINT2NUM(checked_py<uint32_t>([&] { return THPUtils_unpackUInt32(obj(argv[0])); })););
    PYDEF(m, "thp_utils_unpack_uint64", 1, 1, return ULL2NUM(checked_py<uint64_t>([&] { return THPUtils_unpackUInt64(obj(argv[0])); })););

    // python_variable.h.
    PYDEF(m, "thp_variable_check", 1, 1, return flag(THPVariable_Check(obj(argv[0]))););
    PYDEF(m, "thp_variable_check_exact", 1, 1, return flag(THPVariable_CheckExact(obj(argv[0]))););
    PYDEF(m, "thp_variable_check_type_exact", 1, 1, {
        TORCH_CHECK(PyType_Check(obj(argv[0])), "Expected a Python type");
        return flag(THPVariable_CheckTypeExact(reinterpret_cast<PyTypeObject*>(obj(argv[0]))));
    });
    PYDEF(m, "thp_variable_unpack", 1, 1, {
        TORCH_CHECK(THPVariable_Check(obj(argv[0])), "Expected a torch.Tensor");
        return wrap_tensor(THPVariable_Unpack(obj(argv[0])));
    });
    PYDEF(m, "thp_variable_unpack_variable", 1, 1, {  // THPVariable_Unpack(THPVariable*)
        TORCH_CHECK(THPVariable_Check(obj(argv[0])), "Expected a torch.Tensor");
        return wrap_tensor(THPVariable_Unpack(reinterpret_cast<THPVariable*>(obj(argv[0]))));
    });
    PYDEF(m, "thp_variable_unpack_list", 1, 1, {
        auto list = checked_py<torch::autograd::variable_list>([&] { return THPVariable_UnpackList(obj(argv[0])); });
        VALUE out = array();
        for (auto& t : list) push(out, t.defined() ? wrap_tensor(t) : Qnil);
        return out;
    });
    // thp_variable_wrap(tensor, type = nil): type is a subclass of torch.Tensor.
    PYDEF(m, "thp_variable_wrap", 1, 2, {
        const at::Tensor tensor = jit::tensor_arg(argv[0]);
        if (argc < 2 || NIL_P(argv[1])) return own(THPVariable_Wrap(tensor));
        TORCH_CHECK(PyType_Check(obj(argv[1])), "Expected a Python type");
        auto type = reinterpret_cast<PyTypeObject*>(obj(argv[1]));
        return own(checked_py<PyObject*>([&] { return THPVariable_Wrap(tensor, type); }));
    });
    // THPVariable_Wrap(TensorBase&&): moves a second reference of the tensor; the Ruby handle stays valid.
    PYDEF(m, "thp_variable_wrap_move", 1, 1, {
        at::Tensor tensor = jit::tensor_arg(argv[0]);
        return own(THPVariable_Wrap(at::TensorBase(std::move(tensor))));
    });
    PYDEF(m, "thp_variable_wrap_list", 1, 1, return own(THPVariable_WrapList(jit::tensors(argv[0]))););
    UNAVAILABLE(m, "thp_variable_init_module", "THPVariable_initModule");

    // DynamicTypes.h.
    PYDEF(m, "get_thp_dtype", 1, 1,
          return borrow(reinterpret_cast<PyObject*>(torch::getTHPDtype(argument(argv[0], c10::ScalarTypeType::get()).toScalarType()))););
    PYDEF(m, "get_thp_layout", 1, 1,
          return borrow(reinterpret_cast<PyObject*>(torch::getTHPLayout(argument(argv[0], c10::LayoutType::get()).toLayout()))););
    UNAVAILABLE(m, "register_dtype_object", "torch::registerDtypeObject");
    UNAVAILABLE(m, "register_layout_object", "torch::registerLayoutObject");
    PYDEF(m, "create_py_object", 1, 1, return own(torch::createPyObject(argument(argv[0], c10::StorageType::get()).toStorage())););
    PYDEF(m, "is_storage", 1, 1, return flag(torch::isStorage(obj(argv[0]))););
    PYDEF(m, "create_storage", 1, 1,
          return jit::wrap_ivalue(c10::IValue(checked_py<at::Storage>([&] { return torch::createStorage(obj(argv[0])); }))););
    PYDEF(m, "create_storage_get_type", 1, 1, {
        auto [storage, type, typed] = checked_py<std::tuple<at::Storage, at::ScalarType, bool>>([&] { return torch::createStorageGetType(obj(argv[0])); });
        return rb_ary_new_from_args(3, jit::wrap_ivalue(c10::IValue(storage)), jit::wrap_ivalue(c10::IValue(type)), flag(typed));
    });

    // tensor_memoryformats.h / tensor_numpy.h.
    UNAVAILABLE(m, "initialize_memory_formats", "torch::utils::initializeMemoryFormats");
    PYDEF(m, "get_thp_memory_format", 1, 1,
          return borrow(torch::utils::getTHPMemoryFormat(argument(argv[0], c10::MemoryFormatType::get()).toMemoryFormat())););
    PYDEF(m, "is_numpy_available", 0, 0, return flag(torch::utils::is_numpy_available()););
    PYDEF(m, "is_numpy_int", 1, 1, return flag(torch::utils::is_numpy_int(obj(argv[0]))););
    PYDEF(m, "is_numpy_bool", 1, 1, return flag(torch::utils::is_numpy_bool(obj(argv[0]))););
    PYDEF(m, "is_numpy_scalar", 1, 1, return flag(torch::utils::is_numpy_scalar(obj(argv[0]))););
    PYDEF(m, "is_numpy_dlpack_deleter_bugged", 0, 0, return flag(torch::utils::is_numpy_dlpack_deleter_bugged()););
    PYDEF(m, "validate_numpy_for_dlpack_deleter_bug", 0, 0, torch::utils::validate_numpy_for_dlpack_deleter_bug(); return Qnil;);
    PYDEF(m, "warn_numpy_not_writeable", 0, 0, torch::utils::warn_numpy_not_writeable(); return Qnil;);
    PYDEF(m, "aten_to_numpy_dtype", 1, 1,
          return INT2NUM(torch::utils::aten_to_numpy_dtype(argument(argv[0], c10::ScalarTypeType::get()).toScalarType())););
    PYDEF(m, "numpy_dtype_to_aten", 1, 1, return jit::wrap_ivalue(c10::IValue(torch::utils::numpy_dtype_to_aten(NUM2INT(argv[0])))););
    PYDEF(m, "tensor_to_numpy", 1, 2, return own(torch::utils::tensor_to_numpy(jit::tensor_arg(argv[0]), argc > 1 && RTEST(argv[1]))););
    PYDEF(m, "tensor_from_numpy", 1, 2,
          return wrap_tensor(checked_py<at::Tensor>([&] { return torch::utils::tensor_from_numpy(obj(argv[0]), argc > 1 ? RTEST(argv[1]) : true); })););
    UNAVAILABLE(m, "tensor_from_cuda_array_interface", "torch::utils::tensor_from_cuda_array_interface");

    // Exceptions.h.
    PYDEF(m, "process_error_msg", 1, 1, return rstr(torch::processErrorMsg(str(argv[0]))););
    // translate_exception_to_python: kind (:type_error, :attribute_error, :c10_error, :runtime) and
    // message; returns "PythonType: message" of the Python error it sets.
    PYDEF(m, "translate_exception_to_python", 2, 2, {
        std::exception_ptr e;
        auto message = str(argv[1]);
        try {
            if (is_symbol(argv[0], "type_error")) throw torch::TypeError(message);
            if (is_symbol(argv[0], "attribute_error")) throw torch::AttributeError(message);
            if (is_symbol(argv[0], "c10_error")) TORCH_CHECK(false, message);
            if (is_symbol(argv[0], "index_error")) TORCH_CHECK_INDEX(false, message);
            if (is_symbol(argv[0], "value_error")) TORCH_CHECK_VALUE(false, message);
            throw std::runtime_error(message);
        } catch (...) {
            e = std::current_exception();
        }
        torch::translate_exception_to_python(e);
        return rstr(fetch_error());
    });
    // throw_python_error(message): sets a Python RuntimeError and throws it from C++ (Ruby RuntimeError).
    PYDEF(m, "throw_python_error", 1, 1, {
        auto message = str(argv[0]);
        checked_py<int>([&]() -> int {
            PyErr_SetString(PyExc_RuntimeError, message.c_str());
            torch::throw_python_error();
        });
        return Qnil;
    });
    VALUE error = define_class("Python::PyTorchError");
    using ErrorP = std::shared_ptr<torch::PyTorchError>;
    XSDEF(error, "type_error", 0, 1, {
        if (!argc) return Owned<ErrorP>::create(self, std::make_shared<torch::TypeError>());
        return Owned<ErrorP>::create(self, std::make_shared<torch::TypeError>(str(argv[0])));
    });
    // PyTorchError() and PyTorchError(std::string) through the AttributeError subclass (PyTorchError is abstract).
    XSDEF(error, "attribute_error", 0, 1, {
        if (!argc) return Owned<ErrorP>::create(self, std::make_shared<torch::AttributeError>());
        return Owned<ErrorP>::create(self, std::make_shared<torch::AttributeError>(str(argv[0])));
    });
    XDEF(error, "what", 0, 0, return rb_str_new_cstr(held<ErrorP>(self)->what()););
    XDEF(error, "python_type", 0, 0, return py([&] { return borrow(held<ErrorP>(self)->python_type()); }););
    // PyWarningHandler: collects LibTorch warnings until close, which turns them into Python warnings.
    VALUE handler = define_class("Python::PyWarningHandler");
    using HandlerP = std::unique_ptr<torch::PyWarningHandler>;
    XSDEF(handler, "new", 0, 0, return Owned<HandlerP>::create(self, std::make_unique<torch::PyWarningHandler>()););
    XDEF(handler, "set_in_exception", 0, 0, held<HandlerP>(self)->set_in_exception(); return Qnil;);
    XDEF(handler, "close", 0, 0, {
        return py([&]() -> VALUE {
            try {
                return Owned<HandlerP>::close(self);
            } catch (python_error& e) {
                e.restore();
                TORCH_CHECK(false, fetch_error());
            }
        });
    });
    VALUE internal = define_class("Python::PyWarningHandler::InternalHandler");
    using InternalP = std::unique_ptr<WarningHandler>;
    XSDEF(internal, "new", 0, 0, return Owned<InternalP>::create(self, std::make_unique<WarningHandler>()););
    XDEF(internal, "process", 1, 2, {
        c10::Warning w(argc > 1 && RTEST(argv[1]) ? c10::Warning::warning_variant_t(c10::Warning::DeprecationWarning())
                                                  : c10::Warning::warning_variant_t(c10::Warning::UserWarning()),
                       {"ruby", "ruby", 0}, str(argv[0]), false);
        held<InternalP>(self)->process(w);
        return Qnil;
    });
    XDEF(internal, "warning_buffer", 0, 0, {
        VALUE out = array();
        for (auto& w : held<InternalP>(self)->warning_buffer_) push(out, rstr(w.msg()));
        return out;
    });
    XDEF(internal, "close", 0, 0, return Owned<InternalP>::close(self););
    // wrap_pybind_function(_no_gil): the block runs inside the wrapper (C++ errors become Python errors).
    PYDEF(m, "wrap_pybind_function", 0, 0, {
        VALUE block = rb_block_proc();
        auto wrapped = torch::wrap_pybind_function([block]() { return call(block, {}); });
        try {
            return wrapped();
        } catch (py::error_already_set& e) {
            e.restore();
            TORCH_CHECK(false, fetch_error());
        }
    });
    PYDEF(m, "wrap_pybind_function_no_gil", 0, 0, {
        VALUE block = rb_block_proc();
        auto wrapped = torch::wrap_pybind_function_no_gil([block]() {
            py::gil_scoped_acquire gil;  // the Ruby block needs no GIL, but call() may convert objects
            return call(block, {});
        });
        try {
            return wrapped();
        } catch (py::error_already_set& e) {
            e.restore();
            TORCH_CHECK(false, fetch_error());
        }
    });
    // torch::python::bind_module / add_module_bindings for an nn::Module subclass without forward (default) or
    // nn::Linear (:linear, the overload that also binds forward and __call__).
    PYDEF(m, "bind_module", 2, 3, {
        py::module module = py::reinterpret_borrow<py::module>(obj(argv[0]));
        auto name = str(argv[1]);
        if (argc > 2 && is_symbol(argv[2], "linear")) {
            auto cls = torch::python::bind_module<torch::nn::LinearImpl>(module, name.c_str());
            return borrow(cls.ptr());
        }
        auto cls = torch::python::bind_module<BoundModule>(module, name.c_str());
        return borrow(cls.ptr());
    });
    PYDEF(m, "add_module_bindings", 2, 2, {
        py::module module = py::reinterpret_borrow<py::module>(obj(argv[0]));
        auto name = str(argv[1]);
        torch::python::detail::PyModuleClass<BoundModule> cls(module, name.c_str());
        auto bound = torch::python::add_module_bindings(std::move(cls));
        return borrow(bound.ptr());
    });
}
#endif
}  // namespace

void register_python(VALUE mod) {
    register_unwind(mod);
#ifdef RBTORCH_PYTHON
    register_cpython(define_module("Python"));
#endif
}
}  // namespace ext
}  // namespace rbtorch
