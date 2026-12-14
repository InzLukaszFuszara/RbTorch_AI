// CPU reference for the Ruby conversions in test/scalar_precision_test.rb.
#include <c10/core/Scalar.h>
#include <iomanip>
#include <iostream>

int main() {
    const c10::Scalar value(1.18751);
    std::cout << std::setprecision(17);
#define EMIT(method) std::cout << static_cast<double>(static_cast<float>(value.method())) << '\n'
    EMIT(toFloat);
    EMIT(toHalf);
    EMIT(toBFloat16);
    EMIT(toFloat8_e4m3fn);
    EMIT(toFloat8_e4m3fnuz);
    EMIT(toFloat8_e5m2);
    EMIT(toFloat8_e5m2fnuz);
    EMIT(toFloat8_e8m0fnu);
#undef EMIT
}
