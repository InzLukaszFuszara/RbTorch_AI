// The cases of benchmarks/cases.rb in C++: the lower bound for the Ruby bindings.
// Build: see benchmarks/README.md. Prints JSON: name -> shortest time of one operation in microseconds.
#include <torch/torch.h>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <functional>
#include <string>
#include <vector>

namespace {
using Operation = std::function<void()>;
bool first = true;

double seconds(long count, const Operation& operation) {
    auto start = std::chrono::steady_clock::now();
    for (long i = 0; i < count; ++i) operation();
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
}

void measure(const char* name, const Operation& operation) {
    long count = 1;
    while (seconds(count, operation) < 0.05) count *= 2;
    double best = seconds(count, operation);
    for (int i = 1; i < 9; ++i) best = std::min(best, seconds(count, operation));
    std::printf("%s\n  \"%s\": %.3f", first ? "{" : ",", name, best / count * 1e6);
    first = false;
}

torch::nn::Sequential model(int64_t width) {
    return torch::nn::Sequential(torch::nn::Linear(width, 32), torch::nn::ReLU(), torch::nn::Linear(32, 1));
}

std::vector<at::Tensor> parameters_with_gradient() {
    auto parameters = model(16)->parameters();
    for (auto& item : parameters) item.sum().backward();
    return parameters;
}

void training_step(const char* name, int64_t width, int64_t batch) {
    auto net = model(width);
    torch::optim::SGD optimizer(net->parameters(), 1e-3);
    auto x = torch::randn({batch, width}), y = torch::randn({batch, 1});
    measure(name, [&] {
        optimizer.zero_grad();
        torch::nn::functional::mse_loss(net->forward(x), y).backward();
        optimizer.step();
    });
}
}  // namespace

int main() {
    at::set_num_threads(1);
    torch::manual_seed(0);
    auto x = torch::randn({2, 3}), square = torch::randn({2, 2}), one = torch::ones({});
    std::vector<at::Tensor> parts(8, x);
    at::Tensor out;
    measure("add_tensor", [&] { out = x.add(x); });
    measure("add_scalar", [&] { out = x + 1.5; });
    measure("mul_module_function", [&] { out = torch::mul(x, x); });
    measure("add_in_place", [&] { x.add_(x, 0); });
    measure("relu", [&] { out = x.relu(); });
    measure("sum_dim_keepdim", [&] { out = x.sum({1}, true); });
    measure("reshape", [&] { out = x.reshape({3, 2}); });
    measure("select", [&] { out = x.select(0, 1); });
    measure("transpose", [&] { out = x.transpose(0, 1); });
    measure("cat_8", [&] { out = torch::cat(parts, 0); });
    measure("to_dtype", [&] { out = x.to(torch::kDouble); });
    measure("zeros_kwargs", [&] { out = torch::zeros({2, 3}, torch::kDouble); });
    measure("matmul_2x2", [&] { out = square.matmul(square); });
    measure("item", [&] { volatile double value = one.item<double>(); (void)value; });
    measure("functional_relu", [&] { out = torch::nn::functional::relu(x); });
    {
        torch::nn::Linear layer(4, 4);
        auto input = torch::randn({1, 4});
        measure("linear_forward", [&] { out = layer->forward(input); });
        auto net = model(16);
        auto batch = torch::randn({32, 16});
        measure("sequential_forward", [&] { out = net->forward(batch); });
        measure("parameters", [&] { auto list = net->parameters(); });
    }
    torch::optim::SGD sgd(parameters_with_gradient(), 1e-3);
    measure("sgd_step", [&] { sgd.step(); });
    torch::optim::Adam adam(parameters_with_gradient(), 1e-3);
    measure("adam_step", [&] { adam.step(); });
    training_step("train_step_small", 16, 32);
    training_step("train_step_large", 1024, 4096);
    auto large = torch::randn({1 << 20});
    measure("add_4mb", [&] { out = large + 1.0; });
    std::printf("\n}\n");
}
