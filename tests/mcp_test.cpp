#include "ember/mcp.hpp"

#include <filesystem>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string_view>

namespace {

using ember::mcp::Client;
using ember::mcp::Json;
using ember::mcp::Result;
using ember::mcp::Server;

void check(bool condition, const char* message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

template <typename Function>
void expect_failure(Function function, std::string_view detail) {
    try {
        function();
    } catch (const std::exception& error) {
        check(std::string_view(error.what()).find(detail) != std::string_view::npos, error.what());
        return;
    }
    throw std::runtime_error("expected an MCP error");
}

Server test_server() {
    return Server({{"echo", "Return a text argument",
                    {{"type", "object"}, {"required", Json::array({"text"})},
                     {"properties", {{"text", {{"type", "string"}}}}}},
                    [](const Json& arguments) -> Result {
                        if (!arguments.contains("text") || !arguments.at("text").is_string()) {
                            return {"expected text", true};
                        }
                        return {arguments.at("text").get<std::string>()};
                    }}});
}

std::vector<Json> messages(std::string_view wire) {
    std::istringstream frames{std::string(wire)};
    std::vector<Json> result;
    for (std::string line; std::getline(frames, line);) {
        result.push_back(Json::parse(line));
    }
    return result;
}

void test_server_wire() {
    std::istringstream requests(R"({
{"jsonrpc":"2.0","id":"early","method":"tools/list"}
{"jsonrpc":"2.0","id":"init","method":"initialize","params":{"protocolVersion":"2024-11-05","capabilities":{},"clientInfo":{"name":"test","version":"v1"}}}
{"jsonrpc":"2.0","id":2,"method":"tools/list"}
{"jsonrpc":"2.0","method":"notifications/initialized"}
{"jsonrpc":"2.0","id":3,"method":"tools/list"}
{"jsonrpc":"2.0","id":4,"method":"tools/call","params":{"name":"echo","arguments":[]}}
{"jsonrpc":"2.0","id":5,"method":"tools/call","params":{"name":"echo"}}
{"jsonrpc":"2.0","id":6,"method":"tools/call","params":{"name":"echo","arguments":{"text":"hello\nworld"}}}
{"jsonrpc":"2.0","id":7,"method":"tools/call","params":{"name":"missing"}}
)");
    std::ostringstream output;
    test_server().serve(requests, output);
    const auto replies = messages(output.str());
    check(replies.size() == 9, "one response per request; no notification response");
    check(replies[0]["error"]["code"] == -32700, "malformed JSON should return a parse error");
    check(replies[1]["id"] == "early" && replies[1]["error"]["code"] == -32002, "pre-initialize tools request");
    check(replies[2]["id"] == "init" && replies[2]["result"]["protocolVersion"] == ember::mcp::protocol_version,
          "server should offer its supported protocol version");
    check(replies[3]["error"]["code"] == -32002, "must wait for the initialized notification");
    check(replies[4]["result"]["tools"].at(0)["name"] == "echo", "tool discovery should describe echo");
    check(replies[5]["error"]["code"] == -32602, "malformed arguments should be a protocol error");
    check(replies[6]["result"]["isError"] == true, "tool validation should produce an execution error");
    check(replies[7]["result"]["content"].at(0)["text"] == "hello\nworld", "tool result preserves newlines");
    check(replies[8]["error"]["code"] == -32602, "unknown tool should be a protocol error");
}

void test_client_wire() {
    std::istringstream responses(R"({"jsonrpc":"2.0","method":"ping","id":"check"}
{"jsonrpc":"2.0","id":1,"result":{"protocolVersion":"2025-11-25","capabilities":{"tools":{}},"serverInfo":{"name":"test","version":"v1"}}}
{"jsonrpc":"2.0","id":2,"result":{"tools":[],"nextCursor":"page-2"}}
{"jsonrpc":"2.0","id":3,"result":{"tools":[{"name":"echo","inputSchema":{"type":"object"}}]}}
{"jsonrpc":"2.0","id":4,"result":{"content":[{"type":"text","text":"a"},{"type":"text","text":"b"}]}}
{"jsonrpc":"2.0","id":99,"result":{}}
)");
    std::ostringstream requests;
    Client client(responses, requests);
    client.initialize();
    const auto tools = client.list_tools();
    check(tools.size() == 1 && tools.front().name == "echo", "tool discovery should follow cursor pagination");
    const auto reply = client.call_tool("echo");
    check(!reply.is_error && reply.text == "a\nb", "client should join text blocks and default isError to false");
    const auto frames = messages(requests.str());
    check(frames.size() == 6, "client should send initialize, pong, notification, two list pages, and the tool call");
    check(frames[1]["id"] == "check" && frames[1].contains("result"), "client should answer ping");
    check(frames[2]["method"] == "notifications/initialized" && !frames[2].contains("id"),
          "initialized is a notification");
    check(frames[4]["params"]["cursor"] == "page-2", "second page request should contain the cursor");
    expect_failure([&] { client.call_tool("echo"); }, "does not match request");
}

void test_process(const std::string& path) {
    Client client(path, {"--server"});
    expect_failure([&] { client.list_tools(); }, "initialize MCP client");
    client.initialize();
    check(client.list_tools().size() == 1, "child should list its tool");
    check(client.call_tool("echo", {{"text", "hello\nworld"}}).text == "hello\nworld", "child echo round trip");
    check(client.call_tool("echo").is_error, "child tool validation error");
    expect_failure([&] { client.call_tool("missing"); }, "Unknown tool");
    check(client.call_tool("echo", {{"text", "still connected"}}).text == "still connected",
          "RPC error should leave child usable");
    Client ended(path, {"--close"});
    expect_failure([&] { ended.initialize(); }, "MCP server closed");
}

}  // namespace

int main(int argc, char** argv) {
    try {
        if (argc == 2 && std::string_view(argv[1]) == "--server") {
            test_server().serve(std::cin, std::cout);
            return 0;
        }
        if (argc == 2 && std::string_view(argv[1]) == "--close") {
            return 0;
        }
        test_server_wire();
        test_client_wire();
        test_process(std::filesystem::absolute(argv[0]).string());
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
    return 0;
}
