#pragma once

#include "ember/mcp.hpp"

#include <chrono>
#include <cstddef>
#include <sys/types.h>

namespace ember::mcp {

inline constexpr std::size_t max_frame_size = 64 * 1024;
using Deadline = std::chrono::steady_clock::time_point;

class Client::Process {
public:
    Process(std::string executable, std::vector<std::string> arguments);
    ~Process();

    void send(std::string_view frame, Deadline deadline);
    std::string receive(Deadline deadline);

private:
    int socket_ = -1;
    pid_t child_ = -1;
    std::string pending_;
};

}  // namespace ember::mcp
