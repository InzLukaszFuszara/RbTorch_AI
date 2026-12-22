#pragma once
#include <ruby.h>
// Ruby 3.1 defines memcpy as a macro, which breaks std::memcpy.
#ifdef memcpy
#undef memcpy
#endif
