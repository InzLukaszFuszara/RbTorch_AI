// Stage 2.7: raw memory exchange with other array libraries (Numo::NArray, later Arrow).
// Nothing here depends on those libraries: Ruby code passes binary Strings, sizes and a dtype.
#include <ATen/ops/empty.h>
#include <ATen/ops/from_blob.h>
#include <c10/core/GradMode.h>
#include <c10/util/safe_numerics.h>
#include <algorithm>
#include <cstring>
#ifdef _WIN32
#include <windows.h>
#else
#include <dlfcn.h>
#endif
#include "api.hpp"
#include "gvl.hpp"

namespace rbtorch {
namespace {
at::ScalarType dtype_of(VALUE v) { return argument(v, c10::ScalarTypeType::get()).toScalarType(); }

std::vector<int64_t> sizes_of(VALUE v) {
    if (!RB_TYPE_P(v, T_ARRAY)) throw Mismatch{};
    std::vector<int64_t> sizes;
    for (long i = 0; i < RARRAY_LEN(v); ++i) {
        sizes.push_back(integer(rb_ary_entry(v, i)));
        TORCH_CHECK(sizes.back() >= 0, "Negative dimension ", sizes.back());
    }
    return sizes;
}

// Bytes needed for the elements (packed when element_bits is 1), checked for overflow.
uint64_t byte_count(at::IntArrayRef sizes, uint64_t element_bits) {
    uint64_t count = 1, bits = 0;
    bool overflow = false;
    if (std::find(sizes.begin(), sizes.end(), 0) != sizes.end()) return 0;
    for (auto size : sizes) overflow |= c10::mul_overflows(count, static_cast<uint64_t>(size), &count);
    overflow |= c10::mul_overflows(count, element_bits, &bits);
    TORCH_CHECK(!overflow && bits <= static_cast<uint64_t>(INT64_MAX) - 7, "Tensor data is too large");
    return (bits + 7) / 8;
}

void check_length(VALUE data, uint64_t expected) {
    if (!RB_TYPE_P(data, T_STRING)) throw Mismatch{};
    auto actual = static_cast<uint64_t>(RSTRING_LEN(data));
    TORCH_CHECK(actual == expected, "Expected ", expected, " bytes of data, got ", actual);
}

VALUE converted(at::Tensor result, VALUE dtype, VALUE device) {
    auto options = result.options();
    if (!NIL_P(dtype)) options = options.dtype(dtype_of(dtype));
    if (!NIL_P(device)) options = options.device(as_device(device));
    result = result.to(options);
    return wrap_tensor(result);
}

// _tensor_from_bytes(data, sizes, source dtype, dtype or nil, device or nil)
VALUE from_bytes(VALUE, VALUE data, VALUE sizes, VALUE source, VALUE dtype, VALUE device) {
    return checked([&] {
        auto shape = sizes_of(sizes);
        auto type = dtype_of(source);
        check_length(data, byte_count(shape, 8 * c10::elementSize(type)));
        auto result = at::empty(shape, type);
        if (auto n = RSTRING_LEN(data)) std::memcpy(result.mutable_data_ptr(), RSTRING_PTR(data), n);
        return converted(std::move(result), dtype, device);
    });
}

// _tensor_from_shared_bytes(data, sizes, dtype): tensor over the memory of the String. The String is
// frozen, so Ruby cannot move, shorten or free its bytes. A String that is not frozen gets its own
// buffer first. The deleter may run in any thread: it only queues the release.
VALUE from_shared_bytes(VALUE, VALUE data, VALUE sizes, VALUE source) {
    return checked([&] {
        auto shape = sizes_of(sizes);
        auto type = dtype_of(source);
        check_length(data, byte_count(shape, 8 * c10::elementSize(type)));
        auto detach = [&] {
            if (!OBJ_FROZEN(data)) rb_str_modify(data);
            return rb_obj_freeze(data);
        };
        protect(detach);
        auto* bytes = RSTRING_PTR(data);
        TORCH_CHECK(reinterpret_cast<uintptr_t>(bytes) % c10::elementSize(type) == 0,
                    "The bytes are not aligned for ", type, " elements; pass share: false or a copy of the String");
        auto held = std::make_shared<gvl::Held>(data);
        return wrap_tensor(at::from_blob(bytes, shape, [held](void*) {}, type));
    });
}

// _tensor_from_bits(data, sizes, dtype or nil, device or nil): bool from bits, least significant first
VALUE from_bits(VALUE, VALUE data, VALUE sizes, VALUE dtype, VALUE device) {
    return checked([&] {
        auto shape = sizes_of(sizes);
        check_length(data, byte_count(shape, 1));
        auto result = at::empty(shape, at::kBool);
        auto* in = reinterpret_cast<const uint8_t*>(RSTRING_PTR(data));
        auto* out = result.mutable_data_ptr<bool>();
        for (int64_t i = 0, n = result.numel(); i < n; ++i) out[i] = (in[i / 8] >> (i % 8)) & 1;
        return converted(std::move(result), dtype, device);
    });
}

// Dense CPU values in row-major order without lazy conjugation and negation.
at::Tensor plain(VALUE self) {
    auto input = require_tensor(self);
    TORCH_CHECK(input.defined() && input.layout() == at::kStrided && input.device().is_cpu(),
                "Expected a dense CPU tensor");
    c10::NoGradGuard guard;
    return input.resolve_conj().resolve_neg().contiguous();
}

VALUE binary(uint64_t length) {
    auto make = [&] { return rb_str_new(nullptr, static_cast<long>(length)); };
    return protect(make);
}

VALUE to_bytes(VALUE, VALUE self) {
    return checked([&] {
        auto input = plain(self);
        VALUE result = binary(input.nbytes());
        if (input.nbytes()) std::memcpy(RSTRING_PTR(result), input.data_ptr(), input.nbytes());
        return result;
    });
}

VALUE to_bits(VALUE, VALUE self) {
    return checked([&] {
        auto input = plain(self);
        TORCH_CHECK(input.scalar_type() == at::kBool, "Expected a bool tensor");
        auto length = byte_count(input.sizes(), 1);
        VALUE result = binary(length);
        auto* out = reinterpret_cast<uint8_t*>(RSTRING_PTR(result));
        std::memset(out, 0, length);
        auto* in = input.data_ptr<bool>();
        for (int64_t i = 0, n = input.numel(); i < n; ++i) out[i / 8] |= static_cast<uint8_t>(in[i]) << (i % 8);
        return result;
    });
}

// C functions of the loaded Numo library. The gem does not link to Numo, so they are looked up
// in the already loaded shared object (nothing is loaded here).
struct Numo {
    char* (*read_write)(VALUE) = nullptr;
    char* (*read)(VALUE) = nullptr;
    size_t (*offset)(VALUE) = nullptr;
} numo;

void* find_symbol(const std::string& path, const char* name) {
#ifdef _WIN32
    auto library = GetModuleHandleA(path.c_str());
    return library ? reinterpret_cast<void*>(GetProcAddress(library, name)) : nullptr;
#else
    void* library = dlopen(path.c_str(), RTLD_LAZY | RTLD_NOLOAD);
    if (!library) return nullptr;
    void* found = dlsym(library, name);
    dlclose(library);  // Ruby keeps the library loaded
    return found;
#endif
}

// _numo_library(path): true when the library exports the functions needed for shared memory
VALUE numo_library(VALUE, VALUE path) {
    return checked([&]() -> VALUE {
        auto name = string_arg(path);
        Numo found;
        found.read_write = reinterpret_cast<char* (*)(VALUE)>(find_symbol(name, "nary_get_pointer_for_read_write"));
        found.read = reinterpret_cast<char* (*)(VALUE)>(find_symbol(name, "nary_get_pointer_for_read"));
        found.offset = reinterpret_cast<size_t (*)(VALUE)>(find_symbol(name, "nary_get_offset"));
        if (!found.read_write || !found.read || !found.offset) return Qfalse;
        numo = found;
        return Qtrue;
    });
}

// Address of the first element. Numo raises Ruby exceptions (frozen or unallocated arrays).
char* numo_address(VALUE narray, bool write) {
    TORCH_CHECK(numo.read, "Numo library is not available");
    char* pointer = nullptr;
    auto call = [&] {
        pointer = (write ? numo.read_write : numo.read)(narray);
        if (pointer) pointer += numo.offset(narray);
        return Qnil;
    };
    protect(call);
    return pointer;
}

// _tensor_from_numo_memory(narray, sizes, dtype). Ruby code checks that narray is a contiguous
// Numo::NArray of this dtype and shape. The deleter may run in any thread: it only queues the release.
VALUE from_numo_memory(VALUE, VALUE narray, VALUE sizes, VALUE dtype) {
    return checked([&] {
        auto shape = sizes_of(sizes);
        auto type = dtype_of(dtype);
        byte_count(shape, 8 * c10::elementSize(type));
        void* data = numo_address(narray, true);
        auto held = std::make_shared<gvl::Held>(narray);
        return wrap_tensor(at::from_blob(data, shape, [held](void*) {}, type));
    });
}

// _tensor_memory(tensor): frozen String over the memory of a contiguous CPU tensor. The String
// keeps the storage alive and the storage can no longer be resized (as Tensor.numpy() in PyTorch).
VALUE memory_string(VALUE, VALUE self) {
    return checked([&] {
        auto input = require_tensor(self);
        TORCH_CHECK(input.defined() && input.layout() == at::kStrided && input.device().is_cpu() &&
                    input.is_contiguous() && !input.is_conj() && !input.is_neg(),
                    "Expected a contiguous CPU tensor");
        auto alias = input.detach();
        VALUE owner = wrap_tensor(alias);
        input.storage().unsafeGetStorageImpl()->set_resizable(false);
        auto make = [&] {
            VALUE string = rb_str_new_static(static_cast<const char*>(alias.data_ptr()), static_cast<long>(alias.nbytes()));
            rb_ivar_set(string, rb_intern("__tensor"), owner);
            return rb_obj_freeze(string);  // String#freeze would copy short strings
        };
        VALUE result = protect(make);
        RB_GC_GUARD(owner);
        return result;
    });
}

// _numo_shares?(narray, tensor): both start at the same address
VALUE shares_memory(VALUE, VALUE narray, VALUE self) {
    return checked([&]() -> VALUE {
        return numo_address(narray, false) == static_cast<const char*>(require_tensor(self).data_ptr()) ? Qtrue : Qfalse;
    });
}
}

void register_interop(VALUE mod) {
    VALUE target = rb_singleton_class(mod);
    rb_define_private_method(target, "_tensor_from_bytes", RUBY_METHOD_FUNC(from_bytes), 5);
    rb_define_private_method(target, "_tensor_from_shared_bytes", RUBY_METHOD_FUNC(from_shared_bytes), 3);
    rb_define_private_method(target, "_tensor_from_bits", RUBY_METHOD_FUNC(from_bits), 4);
    rb_define_private_method(target, "_tensor_to_bytes", RUBY_METHOD_FUNC(to_bytes), 1);
    rb_define_private_method(target, "_tensor_to_bits", RUBY_METHOD_FUNC(to_bits), 1);
    rb_define_private_method(target, "_numo_library", RUBY_METHOD_FUNC(numo_library), 1);
    rb_define_private_method(target, "_tensor_from_numo_memory", RUBY_METHOD_FUNC(from_numo_memory), 3);
    rb_define_private_method(target, "_tensor_memory", RUBY_METHOD_FUNC(memory_string), 1);
    rb_define_private_method(target, "_numo_shares?", RUBY_METHOD_FUNC(shares_memory), 2);
}
}
