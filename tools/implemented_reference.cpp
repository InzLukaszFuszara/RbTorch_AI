// SPDX-License-Identifier: GPL-3.0-only
#include <c10/core/SymbolicShapeMeta.h>
#include <c10/util/TypeCast.h>
#include <iostream>

template<class T> void emit() {
    T rhs(2.0f);
    float x = 7.5f;
    std::cout << (x += rhs) << ' ' << (x -= rhs) << ' ' << (x *= rhs) << ' ' << (x /= rhs)
              << ' ' << float(c10::convert<c10::complex<c10::Half>>(rhs).real()) << ' ';
}
int main() {
    emit<c10::Half>();
    emit<c10::BFloat16>();
    emit<c10::Float8_e4m3fn>();
    emit<c10::Float8_e4m3fnuz>();
    emit<c10::Float8_e5m2>();
    emit<c10::Float8_e5m2fnuz>();
    c10::SymbolicShapeMeta shape;
    std::cout << shape.dim() << ' ' << shape.numel().expect_int() << ' ' << shape.has_numel() << '\n';
}
