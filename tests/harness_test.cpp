#include "ember/harness.hpp"

#include <array>
#include <iostream>
#include <sstream>
#include <stdexcept>

namespace {

using ember::mcp::Json;

struct Fixture {
    std::istringstream input{R"({"jsonrpc":"2.0","id":1,"result":{"protocolVersion":"2025-11-25","capabilities":{"tools":{}},"serverInfo":{"name":"test","version":"1"}}}
{"jsonrpc":"2.0","id":2,"result":{"tools":[{"name":"add","description":"Add","inputSchema":{"type":"object"}},{"name":"hidden","inputSchema":{"type":"object"}}]}}
{"jsonrpc":"2.0","id":3,"result":{"content":[{"type":"text","text":"bad input"}],"isError":true}}
)"};
    std::ostringstream requests;
    ember::mcp::Client client{input, requests};

    Fixture() { client.initialize(); }
};

constexpr std::array<std::string_view, 1> allowed{"add"};

void expect(bool condition, std::string_view message) {
    if (!condition) {
        throw std::runtime_error(std::string(message));
    }
}

void reject_call(std::string_view completion, std::size_t budget, std::string_view reason) {
    Fixture fixture;
    try {
        ember::run_harness(fixture.client, [&](std::string_view) { return std::string(completion); },
                           "test", allowed, budget);
    } catch (const std::runtime_error& error) {
        expect(std::string_view(error.what()).find(reason) != std::string_view::npos, error.what());
        expect(fixture.requests.str().find("tools/call") == std::string::npos,
               "rejected call reached the server");
        return;
    }
    throw std::runtime_error("invalid model call was accepted");
}

}  // namespace

int main() try {
    Fixture fixture;
    int turns = 0;
    const auto run = ember::run_harness(fixture.client, [&](std::string_view prompt) -> std::string {
        if (turns++ == 0) {
            expect(prompt == "Tools: add\nUser: test\nAssistant: ", "incorrect initial prompt");
            return R"({"tool":"add","arguments":{}})";
        }
        expect(prompt == "\nTool: {\"isError\":true,\"result\":\"bad input\"}\nAssistant: ",
               "incorrect observation prompt");
        return "Please provide two numbers.";
    }, "test", allowed);

    expect(turns == 2 && run.calls.size() == 1 && run.calls.front().result.is_error,
           "tool error did not reach the model");
    expect(run.answer == "Please provide two numbers.", "incorrect final answer");
    expect(fixture.requests.str().find("tools/call") != std::string::npos, "tool was not called");

    reject_call(R"({"tool":"hidden","arguments":{}})", 1, "disallowed");
    reject_call(R"({"tool":"add","arguments":[]})", 1, "invalid");
    reject_call(R"({"tool":"add","arguments":{}})", 0, "limit");
    return 0;
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
