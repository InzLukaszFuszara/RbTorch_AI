#pragma once
// LibTorch for Windows declares c10d::HashStore as imported but does not build it (2.15.0).
// There the class is compiled into the extension (hash_store.cpp), so TORCH_API must be empty.
#include <torch/csrc/distributed/c10d/Store.hpp>
#ifdef _WIN32
#pragma push_macro("TORCH_API")
#undef TORCH_API
#define TORCH_API
#endif
#include <torch/csrc/distributed/c10d/HashStore.hpp>
#ifdef _WIN32
#pragma pop_macro("TORCH_API")
#endif
