#include "modules.hpp"

namespace rbtorch::layers {
void bind_layers() {
#define ARG(index, key) args.read<Field<decltype(std::declval<Options>().key())>>(index, #key)
#define SET(key) if (VALUE v = args.option(#key); v != Qundef) \
    options.key(Read<Field<decltype(options.key())>>::get(v))
#include "layers.inc"
#undef SET
#undef ARG
}
}
