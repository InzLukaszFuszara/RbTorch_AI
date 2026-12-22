#pragma once
// When LibTorch has already included windows.h, its win32-headers.h removed these macros,
// but the Windows socket headers included by ruby.h still need them.
#if defined(_WIN32) && defined(_WINNT_)
#define RBTORCH_WINDOWS_MACROS
#pragma push_macro("IN")
#pragma push_macro("CONST")
#pragma push_macro("VOID")
#undef IN
#undef CONST
#undef VOID
#define IN
#define CONST const
#define VOID void
#endif
#include <ruby.h>
#ifdef RBTORCH_WINDOWS_MACROS
#undef RBTORCH_WINDOWS_MACROS
#pragma pop_macro("IN")
#pragma pop_macro("CONST")
#pragma pop_macro("VOID")
#endif
#ifdef _WIN32
// ruby/win32.h replaces C library names with macros, which breaks C++ members of the same name.
#undef access
#undef open
#undef close
#undef read
#undef write
#undef pread
#undef pwrite
#undef pipe
#undef lseek
#undef stat
#undef fstat
#undef lstat
#undef unlink
#undef rename
#undef mkdir
#undef rmdir
#undef getcwd
#undef getenv
#undef getpid
#undef sleep
#undef times
#undef dup2
#undef accept
#undef bind
#undef connect
#undef select
#undef send
#undef sendto
#undef recv
#undef recvfrom
#undef listen
#undef shutdown
#undef socket
#undef copysign
#undef truncate
#undef ftruncate
#endif
// Ruby 3.1 defines memcpy as a macro, which breaks std::memcpy.
#ifdef memcpy
#undef memcpy
#endif

namespace rbtorch {
// Turns a captureless lambda into a method pointer. MSVC cannot parse a lambda under the C cast
// of RUBY_METHOD_FUNC.
using MethodArgs = VALUE (*)(int, VALUE*, VALUE);
using Method0 = VALUE (*)(VALUE);
using Method1 = VALUE (*)(VALUE, VALUE);
using Method2 = VALUE (*)(VALUE, VALUE, VALUE);
}
