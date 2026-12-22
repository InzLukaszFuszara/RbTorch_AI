#pragma once
// Stage 1.9: extensions and hardware configurations. Shared helpers of ext_misc.cpp,
// ext_c10d.cpp, ext_aoti.cpp, ext_cuda.cpp and ext_python.cpp
// (compiled autograd is autograd_dynamo.hpp in the autograd translation unit).
// tools/ext_api.py assigns every declaration ID of stage 1.9 to one Ruby path
// (audit/ext-implemented.tsv). The conversion helpers of stage 1.8 (jit_common.hpp) are reused.
#include "jit_common.hpp"

namespace rbtorch {
namespace ext {
using jit::array;
using jit::flag;
using jit::i64;
using jit::list;
using jit::push;
using jit::rint;
using jit::rstr;
using jit::ruint;
using jit::size_arg;
using jit::str;

// Ruby module or class under RbTorchAI by constant path ("C10d::Store").
VALUE under(const char* path);
VALUE define_module(const char* path);
VALUE define_class(const char* path, VALUE super = rb_cObject);
// Raw addresses: Integer (never dereferenced from Ruby input unless it came from a handle).
inline VALUE address(const void* p) { return ULL2NUM(reinterpret_cast<uintptr_t>(p)); }
inline std::chrono::milliseconds millis(VALUE v) { return std::chrono::milliseconds(integer(v)); }
inline VALUE millis_value(std::chrono::milliseconds v) { return LL2NUM(v.count()); }
std::vector<uint8_t> byte_vector(VALUE v);  // String (binary) or Array of Integer
VALUE bytes_value(const std::vector<uint8_t>& v);  // binary String
VALUE symbol(const char* name);
bool is_symbol(VALUE v, const char* name);
c10::Device device(VALUE v);
c10::DeviceType device_type(VALUE v);
VALUE wrap_device_type(c10::DeviceType t);
c10::DispatchKey dispatch_key(VALUE v);  // Symbol or String ("CPU", :CompositeImplicitAutograd)
VALUE wrap_generator(const at::Generator& g);
at::Generator generator_arg(VALUE v);
c10::SchemaArgument& schema_argument(VALUE v);
// Ruby block or callable invoked from C++ under the GVL.
VALUE call(VALUE callable, std::initializer_list<VALUE> args);

// Holder for an object owned by a std::shared_ptr or c10::intrusive_ptr.
template <class P>
using Shared = Owned<P>;
template <class P>
P& held(VALUE v) {
    auto& p = Owned<P>::get(v);
    TORCH_CHECK(p, "Empty handle");
    return p;
}

// Method definition with arity check and C++ exception translation (as in stage 1.8).
#define XDEF JDEF
#define XSDEF JSDEF
#define XARG JARG
#define XIS(k) (id == rb_intern(#k))

void register_misc(VALUE mod);
void register_library(VALUE mod);
void register_c10d(VALUE mod);
void register_aoti(VALUE mod);
void register_stable_additions(VALUE mod);
void register_cuda(VALUE mod);
void register_python(VALUE mod);
}  // namespace ext
}  // namespace rbtorch
