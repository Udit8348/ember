#include "tools.hpp"

#include <cstdint>
#include <optional>

namespace {

using ember::mcp::Json;
using ember::mcp::Result;

constexpr std::int64_t operand_limit = 1'000'000'000;

std::optional<std::int64_t> operand(const Json& args, const char* name) {
    const auto field = args.find(name);
    if (field == args.end() || !field->is_number_integer()) {
        return std::nullopt;
    }
    if (field->is_number_unsigned() && field->get<std::uint64_t>() > operand_limit) {
        return std::nullopt;
    }
    const auto value = field->get<std::int64_t>();
    if (value < -operand_limit || value > operand_limit) {
        return std::nullopt;
    }
    return value;
}

Result add(const Json& args) {
    const auto a = operand(args, "a");
    const auto b = operand(args, "b");
    if (args.size() != 2 || !a || !b) {
        return {"expected two integers a and b in [-1000000000, 1000000000]", true};
    }
    return {std::to_string(*a + *b)};
}

}  // namespace

std::vector<ember::mcp::Tool> demo_tools() {
    const Json integer = {{"type", "integer"}, {"minimum", -operand_limit},
                          {"maximum", operand_limit}};
    return {{
        "add",
        "Add two integers.",
        {{"type", "object"},
         {"properties", {{"a", integer}, {"b", integer}}},
         {"required", {"a", "b"}},
         {"additionalProperties", false}},
        add,
    }};
}
