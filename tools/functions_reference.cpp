// SPDX-License-Identifier: GPL-3.0-only
#include <c10/core/MemoryFormat.h>
#include <c10/core/ScalarType.h>
#include <iostream>

int main() {
    for (auto stride : c10::get_channels_last_strides_3d({2, 5, 3, 4, 7}))
        std::cout << stride << ' ';
    std::cout << c10::elementSize(c10::ScalarType::ComplexDouble) << '\n';
}
