// Stage 1.9: CPython helpers declared in torch/csrc headers whose definitions libtorch_python
// 2.8.0 does not export (hidden visibility). Bodies are copied from the v2.8.0 sources named
// next to each definition; they only touch exported type objects (THPDtypeType etc.).
// Built only in the --enable-python variant. See audit/ext-implemented.tsv (scope column).
#ifdef RBTORCH_PYTHON
#include <Python.h>
#include <torch/csrc/Dtype.h>
#include <torch/csrc/Exceptions.h>
#include <torch/csrc/Generator.h>
#include <torch/csrc/Layout.h>
#include <torch/csrc/MemoryFormat.h>
#include <torch/csrc/jit/frontend/tracer.h>
#include <torch/csrc/utils.h>
#include <torch/csrc/utils/python_numbers.h>
#include <torch/csrc/utils/python_strings.h>
#include <torch/csrc/utils/python_symnode.h>
#include <torch/csrc/utils/tensor_numpy.h>
#include <cstring>

// torch/csrc/Dtype.cpp
void THPDtype_init(PyObject* module) {
    TORCH_INTERNAL_ASSERT(THPDtypeType.tp_dict == nullptr);
    auto dict = THPObjectPtr(PyDict_New());
    if (!dict) throw python_error();
    auto torch = THPUtils_packString("torch");
    if (!torch) throw python_error();
    if (PyDict_SetItemString(dict, "__module__", torch) < 0) throw python_error();
    THPDtypeType.tp_dict = dict.release();
    if (PyType_Ready(&THPDtypeType) < 0) throw python_error();
    Py_INCREF(&THPDtypeType);
    if (PyModule_AddObject(module, "dtype", (PyObject*)&THPDtypeType) != 0) throw python_error();
}

// torch/csrc/Layout.cpp
PyObject* THPLayout_New(at::Layout layout, const std::string& name) {
    auto type = (PyTypeObject*)&THPLayoutType;
    auto self = THPObjectPtr{type->tp_alloc(type, 0)};
    if (!self) throw python_error();
    auto self_ = reinterpret_cast<THPLayout*>(self.get());
    self_->layout = layout;
    std::strncpy(self_->name, name.c_str(), LAYOUT_NAME_LEN);
    self_->name[LAYOUT_NAME_LEN] = '\0';
    return self.release();
}
void THPLayout_init(PyObject* module) {
    if (PyType_Ready(&THPLayoutType) < 0) throw python_error();
    Py_INCREF(&THPLayoutType);
    if (PyModule_AddObject(module, "layout", (PyObject*)&THPLayoutType) != 0) throw python_error();
}

// torch/csrc/MemoryFormat.cpp
PyObject* THPMemoryFormat_New(at::MemoryFormat memory_format, const std::string& name) {
    auto type = (PyTypeObject*)&THPMemoryFormatType;
    auto self = THPObjectPtr{type->tp_alloc(type, 0)};
    if (!self) throw python_error();
    auto self_ = reinterpret_cast<THPMemoryFormat*>(self.get());
    self_->memory_format = memory_format;
    std::strncpy(self_->name, name.c_str(), MEMORY_FORMAT_NAME_LEN);
    self_->name[MEMORY_FORMAT_NAME_LEN] = '\0';
    return self.release();
}
void THPMemoryFormat_init(PyObject* module) {
    if (PyType_Ready(&THPMemoryFormatType) < 0) throw python_error();
    Py_INCREF(&THPMemoryFormatType);
    if (PyModule_AddObject(module, "memory_format", (PyObject*)&THPMemoryFormatType) != 0) throw python_error();
}

// torch/csrc/Generator.cpp
PyObject* THPGenerator_NewWithVar(PyTypeObject* type, at::Generator gen) {
    PyObject* obj = type->tp_alloc(type, 0);
    if (obj) {
        auto g = (THPGenerator*)obj;
        new (&g->cdata) at::Generator(std::move(gen));
        TORCH_CHECK(g->cdata.defined(), "cannot call set_pyobj() on undefined generator");
        g->cdata.set_pyobj(obj);
    }
    return obj;
}

// torch/csrc/utils.cpp
bool THPUtils_checkIndex(PyObject* obj) {
    if (PyBool_Check(obj)) return false;
    if (THPUtils_checkLong(obj)) return true;
    if (torch::is_symint(py::handle(obj))) return true;
    torch::jit::tracer::NoWarn no_warn_guard;
    auto index = THPObjectPtr(PyNumber_Index(obj));
    if (!index) {
        PyErr_Clear();
        return false;
    }
    return true;
}

// torch/csrc/Exceptions.cpp (key function of the vtable)
void torch::PyWarningHandler::InternalHandler::process(const c10::Warning& warning) {
    warning_buffer_.push_back(warning);
}

namespace torch::utils {
// torch/csrc/utils/tensor_numpy.cpp
void warn_numpy_not_writeable() {
    TORCH_WARN_ONCE(
        "The given NumPy array is not writable, and PyTorch does "
        "not support non-writable tensors. This means writing to this tensor "
        "will result in undefined behavior. "
        "You may want to copy the array to protect its data or make it writable "
        "before converting it to a tensor. This type of warning will be "
        "suppressed for the rest of this program.");
}
// The extension's own copy of the flag (LibTorch's is hidden and set during torch import).
static bool numpy_with_dlpack_deleter_bug_installed = false;
void validate_numpy_for_dlpack_deleter_bug() {
    static bool validated = false;
    TORCH_INTERNAL_ASSERT(validated == false);
    validated = true;
    THPObjectPtr numpy_module(PyImport_ImportModule("numpy"));
    if (!numpy_module) {
        PyErr_Clear();
        return;
    }
    THPObjectPtr version_attr(PyObject_GetAttrString(numpy_module.get(), "__version__"));
    if (!version_attr) {
        PyErr_Clear();
        return;
    }
    Py_ssize_t version_utf8_size = 0;
    const char* version_utf8 = PyUnicode_AsUTF8AndSize(version_attr.get(), &version_utf8_size);
    if (!version_utf8_size) {
        PyErr_Clear();
        return;
    }
    std::string version(version_utf8, version_utf8_size);
    if (version_utf8_size < 4) return;
    std::string truncated_version(version.substr(0, 4));
    numpy_with_dlpack_deleter_bug_installed = truncated_version == "1.22" || truncated_version == "1.23";
}
bool is_numpy_dlpack_deleter_bugged() {
    return numpy_with_dlpack_deleter_bug_installed;
}
}  // namespace torch::utils
#endif
