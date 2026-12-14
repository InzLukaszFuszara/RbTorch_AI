#include <ATen/core/dispatch/Dispatcher.h>
#include <iostream>

int main() {
    auto& dispatcher = c10::Dispatcher::singleton();
    for (const auto& pair : {std::make_pair("aten::sort", "stable"),
                             std::make_pair("aten::max", "dim"),
                             std::make_pair("aten::copy_", "")}) {
        auto handle = dispatcher.findSchemaOrThrow(pair.first, pair.second);
        const auto& schema = handle.schema();
        std::cout << schema.name() << '\t' << schema.overload_name() << '\t'
                  << schema.is_vararg() << schema.is_varret() << schema.hasAnyAliasInfo()
                  << handle.hasComputedKernelForDispatchKey(c10::DispatchKey::CPU);
        for (const auto* group : {&schema.arguments(), &schema.returns()}) {
            std::cout << '\t' << group->size();
            for (const auto& arg : *group) {
                std::cout << '\t' << arg.name() << ':' << arg.type()->str() << ':'
                          << arg.real_type()->str() << ':' << arg.kwarg_only()
                          << arg.is_out() << arg.is_inferred_type();
            }
        }
        std::cout << '\n';
    }
}
