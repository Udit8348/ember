#include "mcp_process.hpp"

#include <array>
#include <cerrno>
#include <csignal>
#include <stdexcept>
#include <system_error>
#include <thread>
#include <utility>

#include <fcntl.h>
#include <poll.h>
#include <spawn.h>
#include <sys/socket.h>
#include <sys/wait.h>
#include <unistd.h>

extern char** environ;

namespace ember::mcp {
namespace {

using namespace std::chrono_literals;

void check_system(int error, const char* message) {
    if (error != 0) {
        throw std::system_error(error, std::generic_category(), message);
    }
}

struct SocketPair {
    int ends[2] = {-1, -1};

    SocketPair() {
        if (::socketpair(AF_UNIX, SOCK_STREAM, 0, ends) < 0) {
            check_system(errno, "MCP socketpair");
        }
    }

    ~SocketPair() {
        for (int fd : ends) {
            if (fd >= 0) {
                ::close(fd);
            }
        }
    }
};

struct SpawnActions {
    posix_spawn_file_actions_t actions;

    SpawnActions() {
        check_system(posix_spawn_file_actions_init(&actions), "MCP spawn setup");
    }

    ~SpawnActions() { posix_spawn_file_actions_destroy(&actions); }
};

void check_deadline(int fd, short event, Deadline deadline) {
    auto remaining = deadline - std::chrono::steady_clock::now();
    while (remaining > 0ms) {
        pollfd descriptor{fd, event, 0};
        const auto milliseconds = std::chrono::ceil<std::chrono::milliseconds>(remaining);
        const int status = ::poll(&descriptor, 1, static_cast<int>(milliseconds.count()));
        if (status > 0) {
            return;  // send/recv handles hangup or error from a closed peer.
        }
        if (status < 0 && errno != EINTR) {
            check_system(errno, "MCP stdio poll");
        }
        remaining = deadline - std::chrono::steady_clock::now();
    }
    throw std::runtime_error("MCP stdio request timed out");
}

bool reap_within(pid_t child, std::chrono::milliseconds grace) {
    const auto until = std::chrono::steady_clock::now() + grace;
    do {
        const pid_t status = ::waitpid(child, nullptr, WNOHANG);
        if (status == child || (status < 0 && errno != EINTR)) {
            return true;
        }
        std::this_thread::sleep_for(10ms);
    } while (std::chrono::steady_clock::now() < until);
    return false;
}

}  // namespace

Client::Process::Process(std::string executable, std::vector<std::string> arguments) {
    if (executable.empty() || executable.find('\0') != std::string::npos) {
        throw std::invalid_argument("invalid MCP server executable path");
    }
    std::vector<char*> argv{executable.data()};
    for (auto& argument : arguments) {
        if (argument.find('\0') != std::string::npos) {
            throw std::invalid_argument("MCP server argument contains a NUL byte");
        }
        argv.push_back(argument.data());
    }
    argv.push_back(nullptr);

    // One full-duplex socket keeps transport ownership simple. The child gets regular stdin/stdout.
    SocketPair pair;
    for (int& fd : pair.ends) {
        const int copy = ::fcntl(fd, F_DUPFD_CLOEXEC, STDERR_FILENO + 1);
        if (copy < 0) {
            check_system(errno, "MCP socket setup");
        }
        ::close(std::exchange(fd, copy));
    }
    const int parent = pair.ends[0];
    const int child = pair.ends[1];
    if (::fcntl(parent, F_SETFL, O_NONBLOCK) < 0) {
        check_system(errno, "MCP nonblocking socket setup");
    }
#ifdef SO_NOSIGPIPE
    const int enabled = 1;
    if (::setsockopt(parent, SOL_SOCKET, SO_NOSIGPIPE, &enabled, sizeof(enabled)) < 0) {
        check_system(errno, "MCP socket SIGPIPE setup");
    }
#endif

    SpawnActions setup;
    check_system(posix_spawn_file_actions_adddup2(&setup.actions, child, STDIN_FILENO),
                 "MCP server stdin setup");
    check_system(posix_spawn_file_actions_adddup2(&setup.actions, child, STDOUT_FILENO),
                 "MCP server stdout setup");
    check_system(posix_spawn(&child_, executable.c_str(), &setup.actions, nullptr, argv.data(), environ),
                 "launch MCP server");
    socket_ = std::exchange(pair.ends[0], -1);
}

Client::Process::~Process() {
    ::close(socket_);
    if (reap_within(child_, 150ms)) {
        return;
    }
    ::kill(child_, SIGTERM);
    if (reap_within(child_, 150ms)) {
        return;
    }
    ::kill(child_, SIGKILL);
    while (::waitpid(child_, nullptr, 0) < 0 && errno == EINTR) {
    }
}

void Client::Process::send(std::string_view frame, Deadline deadline) {
#ifdef MSG_NOSIGNAL
    constexpr int send_flags = MSG_NOSIGNAL;
#else
    constexpr int send_flags = 0;
#endif
    while (!frame.empty()) {
        check_deadline(socket_, POLLOUT, deadline);
        const auto bytes = ::send(socket_, frame.data(), frame.size(), send_flags);
        if (bytes > 0) {
            frame.remove_prefix(static_cast<std::size_t>(bytes));
            continue;
        }
        if (bytes == 0 || (errno != EINTR && errno != EAGAIN && errno != EWOULDBLOCK)) {
            throw std::runtime_error("MCP server closed stdin");
        }
    }
}

std::string Client::Process::receive(Deadline deadline) {
    std::array<char, 4096> buffer;
    while (true) {
        const auto newline = pending_.find('\n');
        if (newline != std::string::npos && newline <= max_frame_size) {
            std::string frame = pending_.substr(0, newline);
            pending_.erase(0, newline + 1);
            return frame;
        }
        if (pending_.size() > max_frame_size) {
            throw std::runtime_error("MCP response exceeds frame limit");
        }

        check_deadline(socket_, POLLIN, deadline);
        const auto bytes = ::recv(socket_, buffer.data(), buffer.size(), 0);
        if (bytes > 0) {
            pending_.append(buffer.data(), static_cast<std::size_t>(bytes));
            continue;
        }
        if (bytes == 0 || (bytes < 0 && errno == ECONNRESET)) {
            throw std::runtime_error("MCP server closed stdout before a complete response");
        }
        if (errno != EINTR && errno != EAGAIN && errno != EWOULDBLOCK) {
            check_system(errno, "read MCP stdio");
        }
    }
}

}  // namespace ember::mcp
