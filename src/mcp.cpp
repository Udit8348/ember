#include "ember/mcp.hpp"

#include "mcp_process.hpp"

#include <algorithm>
#include <chrono>
#include <istream>
#include <optional>
#include <ostream>
#include <set>
#include <stdexcept>
#include <utility>

namespace ember::mcp {
namespace {

using namespace std::chrono_literals;
constexpr auto request_timeout = 5s;
constexpr int max_tool_pages = 16;

bool is_rpc_id(const Json& id) {
    return id.is_string() || id.is_number_integer();
}

bool field_equals(const Json& object, const char* name, std::string_view value) {
    return object.contains(name) && object.at(name) == value;
}

bool has_string(const Json& object, const char* name) {
    return object.contains(name) && object.at(name).is_string();
}

bool has_object(const Json& object, const char* name) {
    return object.contains(name) && object.at(name).is_object();
}

bool is_implementation_info(const Json& info) {
    return has_string(info, "name") && has_string(info, "version");
}

std::optional<std::string> read_frame(std::istream& input) {
    std::string frame;
    for (int byte = input.get(); byte != std::char_traits<char>::eof(); byte = input.get()) {
        if (byte == '\n') {
            return frame;
        }
        if (frame.size() == max_frame_size) {
            throw std::runtime_error("MCP input exceeds frame limit");
        }
        frame.push_back(static_cast<char>(byte));
    }
    if (input.eof() && !input.bad() && frame.empty()) {
        return std::nullopt;
    }
    throw std::runtime_error("MCP input ended during a frame");
}

std::string encode_frame(const Json& message) {
    std::string frame = message.dump();
    if (frame.size() > max_frame_size) {
        throw std::length_error("MCP output exceeds frame limit");
    }
    frame.push_back('\n');
    return frame;
}

void write_frame(std::ostream& output, std::string_view frame) {
    output << frame << std::flush;
    if (!output) {
        throw std::runtime_error("could not write MCP output");
    }
}

Json parse_frame(std::string_view text) {
    auto check_depth = [](int depth, Json::parse_event_t, Json&) {
        if (depth > 64) {
            throw std::length_error("MCP message nesting limit exceeded");
        }
        return true;
    };
    return Json::parse(text, check_depth);
}

Json response(const Json& id, Json result) {
    return {{"jsonrpc", "2.0"}, {"id", id}, {"result", std::move(result)}};
}

Json error(const Json& id, int code, std::string message) {
    return {{"jsonrpc", "2.0"}, {"id", id}, {"error", {{"code", code}, {"message", std::move(message)}}}};
}

enum class Phase { waiting_for_initialize, waiting_for_initialized, ready };

std::optional<Json> dispatch(const Json& message, Phase& phase, const std::vector<Tool>& tools) {
    const bool notification = !message.contains("id");
    const Json id = message.is_object() ? message.value("id", Json(nullptr)) : Json(nullptr);
    if (!field_equals(message, "jsonrpc", "2.0") || !has_string(message, "method") ||
        (!notification && !is_rpc_id(id))) {
        return error(nullptr, -32600, "Invalid request");
    }

    const auto& method = message.at("method").get_ref<const std::string&>();
    if (notification) {
        if (method == "notifications/initialized" && phase == Phase::waiting_for_initialized &&
            (!message.contains("params") || has_object(message, "params"))) {
            phase = Phase::ready;
        }
        return std::nullopt;
    }

    const Json params = message.value("params", Json::object());
    if (!params.is_object()) {
        return error(id, -32602, "Expected an object for params");
    }
    if (method == "ping") {
        return response(id, Json::object());
    }
    if (method == "initialize") {
        if (phase != Phase::waiting_for_initialize) {
            return error(id, -32600, "Session already initialized");
        }
        if (!has_string(params, "protocolVersion") || !has_object(params, "capabilities") ||
            !has_object(params, "clientInfo") || !is_implementation_info(params.at("clientInfo"))) {
            return error(id, -32602, "Invalid initialization parameters");
        }
        phase = Phase::waiting_for_initialized;
        return response(id, {{"protocolVersion", protocol_version},
                             {"capabilities", {{"tools", Json::object()}}},
                             {"serverInfo", {{"name", "ember"}, {"version", "0.1.0"}}}});
    }
    if (phase != Phase::ready) {
        return error(id, -32002, "Session is waiting for initialization");
    }

    if (method == "tools/list") {
        if (params.contains("cursor")) {
            return error(id, -32602, "Unknown tools cursor");
        }
        Json list = Json::array();
        for (const auto& tool : tools) {
            list.push_back({{"name", tool.name},
                            {"description", tool.description},
                            {"inputSchema", tool.input_schema}});
        }
        return response(id, {{"tools", std::move(list)}});
    }
    if (method != "tools/call") {
        return error(id, -32601, "Method not found");
    }

    const Json arguments = params.value("arguments", Json::object());
    if (!has_string(params, "name") || !arguments.is_object()) {
        return error(id, -32602, "Expected a tool name and object arguments");
    }
    const auto tool = std::ranges::find(tools, params.at("name").get_ref<const std::string&>(), &Tool::name);
    if (tool == tools.end()) {
        return error(id, -32602, "Unknown tool");
    }

    Result result;
    try {
        result = tool->handler(arguments);
    } catch (const std::exception&) {
        result = {"Tool execution failed", true};
    }
    auto content = Json::array({{{"type", "text"}, {"text", std::move(result.text)}}});
    return response(id, {{"content", std::move(content)}, {"isError", result.is_error}});
}

std::string encode_response(const Json& message) {
    try {
        return encode_frame(message);
    } catch (const Json::exception&) {
        return encode_frame(error(message.at("id"), -32603, "Response is not valid UTF-8"));
    } catch (const std::length_error&) {
        return encode_frame(error(message.at("id"), -32603, "Response exceeds frame limit"));
    }
}

}  // namespace

Server::Server(std::vector<Tool> tools) : tools_(std::move(tools)) {
    std::set<std::string> names;
    for (const auto& tool : tools_) {
        if (tool.name.empty() || !names.insert(tool.name).second ||
            !field_equals(tool.input_schema, "type", "object") || !tool.handler) {
            throw std::invalid_argument("invalid or duplicate MCP tool registration");
        }
    }
}

void Server::serve(std::istream& input, std::ostream& output) const {
    Phase phase = Phase::waiting_for_initialize;
    while (const auto frame = read_frame(input)) {
        Json message;
        try {
            message = parse_frame(*frame);
        } catch (const Json::exception&) {
            write_frame(output, encode_frame(error(nullptr, -32700, "Parse error")));
            continue;
        } catch (const std::length_error&) {
            write_frame(output, encode_frame(error(nullptr, -32700, "Message nesting limit exceeded")));
            continue;
        }
        if (const auto reply = dispatch(message, phase, tools_)) {
            write_frame(output, encode_response(*reply));
        }
    }
}

Client::Client(std::string executable, std::vector<std::string> arguments)
    : process_(std::make_unique<Process>(std::move(executable), std::move(arguments))) {}

Client::Client(std::istream& response_input, std::ostream& request_output)
    : response_input_(&response_input), request_output_(&request_output) {}

Client::~Client() = default;

Json Client::request(std::string_view method, const Json& params) {
    const auto deadline = std::chrono::steady_clock::now() + request_timeout;
    auto send = [&](const Json& message) {
        const auto frame = encode_frame(message);
        if (process_) {
            process_->send(frame, deadline);
        } else {
            write_frame(*request_output_, frame);
        }
    };
    auto receive = [&]() -> std::string {
        if (process_) {
            return process_->receive(deadline);
        }
        auto line = read_frame(*response_input_);
        if (!line) {
            throw std::runtime_error("MCP peer closed output before a response");
        }
        return std::move(*line);
    };

    const auto id = next_id_++;
    send({{"jsonrpc", "2.0"}, {"id", id}, {"method", method}, {"params", params}});
    while (std::chrono::steady_clock::now() < deadline) {
        const auto reply = parse_frame(receive());
        if (!field_equals(reply, "jsonrpc", "2.0")) {
            throw std::runtime_error("invalid MCP response envelope");
        }
        if (has_string(reply, "method")) {
            if (!reply.contains("id")) {
                continue;  // This client subscribes to no notifications.
            }
            if (!is_rpc_id(reply.at("id"))) {
                throw std::runtime_error("invalid MCP server request id");
            }
            if (field_equals(reply, "method", "ping")) {
                send(response(reply.at("id"), Json::object()));
            } else {
                send(error(reply.at("id"), -32601, "Method not found"));
            }
            continue;
        }
        if (!reply.contains("id") || !is_rpc_id(reply.at("id")) || reply.at("id") != id ||
            reply.contains("result") == reply.contains("error")) {
            throw std::runtime_error("MCP response does not match request");
        }
        if (reply.contains("error")) {
            const auto& details = reply.at("error");
            if (!details.contains("code") || !details.at("code").is_number_integer() ||
                !has_string(details, "message")) {
                throw std::runtime_error("invalid MCP error response");
            }
            throw std::runtime_error("MCP " + details.at("code").dump() + ": " + details.at("message").get<std::string>());
        }
        if (!has_object(reply, "result")) {
            throw std::runtime_error("invalid MCP result");
        }
        return reply.at("result");
    }
    throw std::runtime_error("MCP request timed out");
}

void Client::initialize() {
    if (ready_) {
        throw std::logic_error("MCP client already initialized");
    }
    const auto result = request("initialize", {{"protocolVersion", protocol_version},
                                               {"capabilities", Json::object()},
                                               {"clientInfo", {{"name", "ember"}, {"version", "0.1.0"}}}});
    if (!field_equals(result, "protocolVersion", protocol_version)) {
        throw std::runtime_error("unsupported MCP protocol version from server");
    }
    if (!has_object(result, "serverInfo") || !is_implementation_info(result.at("serverInfo")) ||
        !has_object(result, "capabilities") || !has_object(result.at("capabilities"), "tools")) {
        throw std::runtime_error("MCP server did not negotiate tools capability");
    }
    const auto frame = encode_frame({{"jsonrpc", "2.0"}, {"method", "notifications/initialized"}});
    if (process_) {
        process_->send(frame, std::chrono::steady_clock::now() + request_timeout);
    } else {
        write_frame(*request_output_, frame);
    }
    ready_ = true;
}

std::vector<ToolInfo> Client::list_tools() {
    if (!ready_) {
        throw std::logic_error("initialize MCP client before listing tools");
    }
    std::vector<ToolInfo> tools;
    std::set<std::string> cursors;
    Json params = Json::object();
    for (int page = 0; page < max_tool_pages; ++page) {
        const auto result = request("tools/list", params);
        if (!result.contains("tools") || !result.at("tools").is_array()) {
            throw std::runtime_error("invalid MCP tools list");
        }
        for (const auto& tool : result.at("tools")) {
            if (!has_string(tool, "name") || !has_object(tool, "inputSchema") ||
                !field_equals(tool.at("inputSchema"), "type", "object") ||
                (tool.contains("description") && !has_string(tool, "description"))) {
                throw std::runtime_error("invalid MCP tool metadata");
            }
            tools.push_back({tool.at("name").get<std::string>(), tool.value("description", ""), tool.at("inputSchema")});
        }
        if (!result.contains("nextCursor")) {
            return tools;
        }
        if (!has_string(result, "nextCursor") || !cursors.insert(result.at("nextCursor").get<std::string>()).second) {
            throw std::runtime_error("invalid MCP tools list cursor");
        }
        params["cursor"] = result.at("nextCursor");
    }
    throw std::runtime_error("MCP tools list exceeds page limit");
}

Result Client::call_tool(std::string_view name, const Json& arguments) {
    if (!ready_) {
        throw std::logic_error("initialize MCP client before calling a tool");
    }
    if (name.empty() || !arguments.is_object()) {
        throw std::invalid_argument("expected an MCP tool name and object arguments");
    }
    const auto result = request("tools/call", {{"name", name}, {"arguments", arguments}});
    if (!result.contains("content") || !result.at("content").is_array() ||
        (result.contains("isError") && !result.at("isError").is_boolean())) {
        throw std::runtime_error("invalid MCP tool result");
    }
    std::string text;
    bool first = true;
    for (const auto& item : result.at("content")) {
        if (!field_equals(item, "type", "text") || !has_string(item, "text")) {
            throw std::runtime_error("MCP tool returned unsupported content");
        }
        if (!first) {
            text.push_back('\n');
        }
        text += item.at("text").get_ref<const std::string&>();
        first = false;
    }
    return {std::move(text), result.value("isError", false)};
}

}  // namespace ember::mcp
