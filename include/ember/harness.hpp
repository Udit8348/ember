#pragma once

#include "ember/mcp.hpp"

#include <cstddef>
#include <functional>
#include <span>

namespace ember {

struct ToolCall {
    std::string name;
    mcp::Json arguments;
    mcp::Result result;
};

struct HarnessResult {
    std::string answer;
    std::vector<ToolCall> calls;
};

// The completion function appends each prompt fragment to one model session.
using Complete = std::function<std::string(std::string_view)>;

HarnessResult run_harness(mcp::Client& client, const Complete& complete,
                          std::string_view user, std::span<const std::string_view> allowed,
                          std::size_t max_calls = 3);

}  // namespace ember
