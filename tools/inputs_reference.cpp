// Reference inputs for test/inputs_test.rb. Run only on trusted local files.
#include <torch/script.h>
#include <torch/serialize.h>
#include <ATen/TensorOperators.h>

int main(int argc, char** argv) {
    if (argc != 3) return 1;
    torch::jit::Module model("Scale");
    model.register_parameter("weight", torch::tensor(3.0), false);
    model.register_buffer("bias", torch::tensor(1.0));
    model.register_attribute("training", c10::BoolType::get(), true);
    model.define(R"JIT(
        def forward(self, x: Tensor, factor: int = 1):
            y = self.weight * x * factor + self.bias
            return (y, self.training)
    )JIT");
    model.save(argv[1]);

    auto x = torch::tensor({2, 4, 8});
    const at::Scalar n(10);
    auto y = torch::tensor({2.0, 4.0, 8.0});
    std::vector<at::Tensor> results{
        n + x, n - x, n * x, n / y, n % x, n & x, n | x, n ^ x,
        n < x, n > x, n <= x, n >= x, n == x, n != x,
        torch::tensor({{1, 2}, {3, 4}}), torch::tensor({1.25, 2.5}),
        torch::tensor({true, false}), torch::tensor(3.5, at::kDouble)
    };
    torch::save(results, argv[2]);
}
