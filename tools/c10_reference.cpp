// Build a trusted fixture and evaluate it through the public C++ API.
#include <torch/script.h>
#include <iostream>

int main(int argc, char** argv) {
    if (argc != 2) return 1;
    torch::jit::Module model("Nested");
    model.define(R"JIT(
        def forward(self, data: Dict[str, List[int]], pair: Tuple[int, bool]):
            n, enabled = pair
            x = data["scores"][1]
            return {"result": (x + n if enabled else x, enabled)}
    )JIT");
    model.save(argv[1]);
    c10::Dict<std::string, c10::List<int64_t>> data;
    data.insert("scores", c10::List<int64_t>({11, 23}));
    auto pair = c10::ivalue::Tuple::create({int64_t(9), true});
    auto result = model.forward({data, pair}).toGenericDict().at("result").toTuple();
    std::cout << result->elements()[0].toInt() << '\n';
}
