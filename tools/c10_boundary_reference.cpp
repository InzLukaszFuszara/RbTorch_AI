// SPDX-License-Identifier: GPL-3.0-only
#include <ATen/core/ivalue.h>
#include <cstdint>
#include <iostream>
#include <limits>

int main() {
    using namespace c10;
    std::cout << std::boolalpha;
    for (unsigned bit = 0; bit < 64; ++bit) {
        const auto pivot = uint64_t{1} << bit;
        for (auto number : {pivot - 1, pivot, pivot + 1}) {
            const Scalar scalar(number);
            std::cout << "scalar " << number << ' ' << scalar.toUInt64() << ' '
                      << scalar.isIntegral(false) << ' ' << scalar.equal(number + 1) << '\n';
        }
    }
    for (auto x : {INT64_MIN + 1, -(int64_t{1} << 62), int64_t{-1}, int64_t{0}, INT64_MAX - 1}) {
        auto tup = ivalue::Tuple::create({IValue(SymInt(x)),IValue(),IValue(false)});
        const auto& items = tup->elements();
        std::cout << "tuple " << x << ' ' << items[0].toSymInt().expect_int() << ' '
                  << items[1].isNone() << ' ' << items[2].toBool() << '\n';
    }
}
