#include "tools.hpp"

#include "ember/vector_index.hpp"

#include <array>
#include <cmath>
#include <limits>
#include <optional>
#include <stdexcept>
#include <utility>

namespace {

using ember::mcp::Json;
using ember::mcp::Result;

constexpr int operand_limit = 1'000'000'000;

std::optional<int> integer_argument(const Json& args, const char* name, int min, int max) {
    const auto field = args.find(name);
    if (field == args.end() || !field->is_number()) {
        return std::nullopt;
    }
    const auto value = field->get<double>();
    if (!(value >= min && value <= max) || std::trunc(value) != value) {
        return std::nullopt;
    }
    return static_cast<int>(value);
}

Result add(const Json& args) {
    const auto a = integer_argument(args, "a", -operand_limit, operand_limit);
    const auto b = integer_argument(args, "b", -operand_limit, operand_limit);
    if (args.size() != 2 || !a || !b) {
        return {"expected two integers a and b in [-1000000000, 1000000000]", true};
    }
    return {std::to_string(*a + *b)};
}

constexpr std::size_t note_dimensions = 3;
constexpr int note_count = 4;

Result find_notes(const ember::VectorIndex& notes, const Json& args) {
    const auto embedding = args.find("embedding");
    const auto k = integer_argument(args, "k", 1, note_count);
    if (args.size() != 2 || embedding == args.end() || !embedding->is_array() ||
        embedding->size() != note_dimensions || !k) {
        return {"expected a three-number embedding and an integer k in [1, 4]", true};
    }

    std::array<float, note_dimensions> query{};
    for (std::size_t i = 0; i < query.size(); ++i) {
        if (!embedding->at(i).is_number()) {
            return {"embedding components must be numbers", true};
        }
        const auto value = embedding->at(i).get<double>();
        if (!std::isfinite(value) || std::abs(value) > std::numeric_limits<float>::max()) {
            return {"embedding components must fit in finite float32", true};
        }
        query[i] = static_cast<float>(value);
    }

    auto matches = Json::array();
    try {
        for (const auto& hit : notes.search(query, static_cast<std::size_t>(*k))) {
            matches.push_back({{"id", hit.id}, {"score", hit.score}});
        }
    } catch (const std::invalid_argument& error) {
        return {error.what(), true};
    }
    return {matches.dump()};
}

ember::mcp::Tool search_notes_tool() {
    // Hand-authored features: inference, tokenization, tool calling.
    ember::VectorIndex notes(note_dimensions);
    notes.upsert("kv-cache", std::array{1.0f, 0.0f, 0.0f});
    notes.upsert("metal", std::array{0.9f, 0.1f, 0.0f});
    notes.upsert("byte-bpe", std::array{0.0f, 1.0f, 0.0f});
    notes.upsert("mcp", std::array{0.0f, 0.0f, 1.0f});

    const Json schema = {
        {"type", "object"},
        {"properties", {
            {"embedding", {{"type", "array"}, {"items", {{"type", "number"}}},
                           {"minItems", note_dimensions}, {"maxItems", note_dimensions}}},
            {"k", {{"type", "integer"}, {"minimum", 1}, {"maximum", note_count}}},
        }},
        {"required", {"embedding", "k"}},
        {"additionalProperties", false},
    };
    return {"search_notes", "Find notes using inference, tokenization, and tool-calling features.",
            schema, [notes = std::move(notes)](const Json& args) { return find_notes(notes, args); }};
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
    }, search_notes_tool()};
}
