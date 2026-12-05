#include "ember/harness.hpp"

#include <algorithm>
#include <stdexcept>
#include <utility>

namespace ember {

HarnessResult run_harness(mcp::Client& client, const Complete& complete,
                          std::string_view user, std::span<const std::string_view> allowed,
                          std::size_t max_calls) {
    const auto available = client.list_tools();
    std::string prompt = "Tools: ";
    bool first = true;
    for (const auto& tool : available) {
        if (std::ranges::find(allowed, tool.name) == allowed.end()) {
            continue;
        }
        if (!first) {
            prompt += ", ";
        }
        prompt += tool.name;
        first = false;
    }
    prompt += "\nUser: ";
    prompt += user;
    prompt += "\nAssistant: ";

    HarnessResult run;
    for (;;) {
        std::string output = complete(prompt);
        const auto start = output.find_first_not_of(" \t\r\n");
        if (start == std::string::npos) {
            throw std::runtime_error("model returned an empty completion");
        }
        if (output[start] != '{') {
            run.answer = std::move(output);
            return run;
        }

        auto call = mcp::Json::parse(output, nullptr, false);
        if (!call.is_object() || call.size() != 2 || !call.contains("tool") ||
            !call.at("tool").is_string() || !call.contains("arguments") ||
            !call.at("arguments").is_object()) {
            throw std::runtime_error("model emitted an invalid tool call");
        }

        auto name = call.at("tool").get<std::string>();
        if (std::ranges::find(allowed, name) == allowed.end() ||
            std::ranges::find(available, name, &mcp::ToolInfo::name) == available.end()) {
            throw std::runtime_error("model requested an unavailable or disallowed tool: " + name);
        }
        if (run.calls.size() == max_calls) {
            throw std::runtime_error("model reached the tool call limit");
        }
        auto arguments = std::move(call.at("arguments"));
        auto result = client.call_tool(name, arguments);
        const mcp::Json observation = {{"isError", result.is_error}, {"result", result.text}};
        prompt = "\nTool: " + observation.dump() + "\nAssistant: ";
        run.calls.push_back({std::move(name), std::move(arguments), std::move(result)});
    }
}

}  // namespace ember
