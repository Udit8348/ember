#pragma once

#include <cstdint>
#include <functional>
#include <iosfwd>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include <nlohmann/json.hpp>

namespace ember::mcp {

using Json = nlohmann::json;

inline constexpr std::string_view protocol_version = "2025-11-25";

struct Result {
    std::string text;
    bool is_error = false;
};

struct ToolInfo {
    std::string name;
    std::string description;
    Json input_schema;
};

struct Tool {
    std::string name;
    std::string description;
    Json input_schema;
    // The handler validates arguments against its contract and returns tool errors as Result.
    std::function<Result(const Json&)> handler;
};

class Server {
public:
    explicit Server(std::vector<Tool> tools);
    void serve(std::istream& input, std::ostream& output) const;

private:
    std::vector<Tool> tools_;
};

// Synchronous tools-only client. Each client owns one session.
class Client {
public:
    // Launches the supplied executable directly. Arguments exclude argv[0].
    explicit Client(std::string executable, std::vector<std::string> arguments = {});
    Client(std::istream& response_input, std::ostream& request_output);
    ~Client();

    void initialize();
    std::vector<ToolInfo> list_tools();
    Result call_tool(std::string_view name, const Json& arguments = Json::object());

private:
    class Process;

    Json request(std::string_view method, const Json& params);

    std::unique_ptr<Process> process_;
    std::istream* response_input_ = nullptr;
    std::ostream* request_output_ = nullptr;
    std::uint64_t next_id_ = 1;
    bool ready_ = false;
};

}  // namespace ember::mcp
