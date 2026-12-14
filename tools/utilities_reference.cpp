#include <ATen/core/qualified_name.h>
#include <c10/util/SmallVector.h>
#include <c10/util/complex.h>
#include <c10/util/llvmMathExtras.h>
#include <c10/util/string_view.h>
#include <iostream>

int main() {
    c10::SmallVector<int64_t, 4> dims{9, 2, 6};
    dims.insert(dims.begin() + 1, 2, 7);
    c10::complex<double> z(3, -2);
    z *= c10::complex<double>(-4, 5);
    c10::basic_string_view<char> text("aab/c", 5);
    c10::QualifiedName path("model.blocks.norm");
    std::cout << dims.size_in_bytes() << ' ' << dims[3] << ' '
              << z.real() << ' ' << z.imag() << ' '
              << text.find_first_not_of('a') << ' ' << path.prefix() << ' '
              << c10::llvm::Log2_64_Ceil(257) << ' '
              << c10::llvm::SaturatingMultiplyAdd<uint64_t>(6, 9, 11) << '\n';
}
