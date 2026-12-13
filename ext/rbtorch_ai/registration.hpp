#pragma once
#include <torch/library.h>
#include "api.hpp"

namespace rbtorch {
struct Registration {
    std::vector<std::shared_ptr<VALUE>> roots;
    std::unique_ptr<torch::Library> lib;
    Registration(torch::Library::Kind kind, std::string name, std::optional<c10::DispatchKey> key)
        : lib(std::make_unique<torch::Library>(kind, std::move(name), key, "rbtorch_ai", 0)) {}
};

extern "C" int ruby_thread_has_gvl_p();
inline VALUE ruby_call(VALUE proc, int argc, const VALUE* args) {
    TORCH_CHECK(ruby_thread_has_gvl_p(), "Ruby kernel requires the GVL");
    auto call = [&] { return rb_funcallv(proc, rb_intern("call"), argc, args); };
    return protect(call);
}
}
