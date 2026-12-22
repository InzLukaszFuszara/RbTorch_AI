#include "api.hpp"

// These functions stay in their own file and are not marked noreturn. MSVC runs C++ destructors
// during the longjmp of rb_raise and picks them by the return address. After a call that cannot
// return there is no code, so the address may belong to another scope and an object destroyed by
// the earlier C++ exception would be destroyed again.
namespace rbtorch {
VALUE raise_failure(const Failure& failure) {
    if (failure.state) rb_jump_tag(failure.state);
    if (failure.mismatch) rb_raise(rb_eTypeError, "Invalid arguments for %s", rb_id2name(rb_frame_this_func()));
    rb_raise(rb_eRuntimeError, "%s", failure.message);
}
VALUE continue_raise(int state) {
    rb_jump_tag(state);
}
}
