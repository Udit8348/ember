#include "tools.hpp"

#include "ember/backend.hpp"
#include "ember/generator.hpp"
#include "ember/harness.hpp"
#include "ember/tokenizer.hpp"

#include <array>
#include <cstdint>
#include <filesystem>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string_view>

#ifdef __APPLE__
#include <mach-o/dyld.h>
#endif

namespace {

std::unique_ptr<ember::Backend> select_backend(std::string_view name) {
    if (name == "cpu" || name == "scalar") {
        return ember::make_cpu_backend(name == "cpu");
    }
    if (name == "metal") {
#ifdef EMBER_HAS_METAL
        if (auto backend = ember::make_metal_backend()) {
            return backend;
        }
        throw std::runtime_error("no Metal device is available");
#else
        throw std::runtime_error("this build has no Metal backend");
#endif
    }
    throw std::invalid_argument("backend must be cpu, scalar, or metal");
}

struct Inference {
    const ember::Tokenizer tokenizer;
    const std::unique_ptr<ember::Backend> backend;
    const ember::Model model;
    ember::Generator generator;

    Inference(const std::filesystem::path& checkpoint, std::string_view backend_name)
        : tokenizer(ember::Tokenizer::load(std::filesystem::path(checkpoint).replace_extension(".merges"))),
          backend(select_backend(backend_name)), model(ember::Model::load(checkpoint)),
          generator(model, *backend, tokenizer) {}
};

std::string executable_path() {
#ifdef __APPLE__
    std::uint32_t size = 0;
    _NSGetExecutablePath(nullptr, &size);
    std::string path(size, '\0');
    if (_NSGetExecutablePath(path.data(), &size) != 0) {
        throw std::runtime_error("could not locate the Ember executable");
    }
    return std::filesystem::canonical(path.c_str()).string();
#else
    return std::filesystem::read_symlink("/proc/self/exe").string();
#endif
}

void usage() {
    std::cerr << "Usage\n"
              << "  ember tokenize MERGES TEXT\n"
              << "  ember generate CHECKPOINT PROMPT [cpu|scalar|metal]\n"
              << "  ember run CHECKPOINT PROMPT [cpu|scalar|metal]\n"
              << "  ember mcp-serve\n"
              << "  ember mcp-list\n"
              << "  ember mcp-call TOOL ARGUMENTS_JSON\n";
}

}  // namespace

int main(int argc, char** argv) try {
    if (argc >= 2) {
        const std::string_view command = argv[1];
        if (command == "mcp-serve" && argc == 2) {
            ember::mcp::Server(demo_tools()).serve(std::cin, std::cout);
            return 0;
        }
        if (command == "mcp-list" && argc == 2) {
            ember::mcp::Client client(executable_path(), {"mcp-serve"});
            client.initialize();
            auto tools = ember::mcp::Json::array();
            for (const auto& tool : client.list_tools()) {
                tools.push_back({{"name", tool.name}, {"description", tool.description},
                                 {"inputSchema", tool.input_schema}});
            }
            std::cout << tools.dump(2) << '\n';
            return 0;
        }
        if (command == "mcp-call" && argc == 4) {
            const auto arguments = ember::mcp::Json::parse(argv[3]);
            ember::mcp::Client client(executable_path(), {"mcp-serve"});
            client.initialize();
            const auto result = client.call_tool(argv[2], arguments);
            (result.is_error ? std::cerr : std::cout) << result.text << '\n';
            return result.is_error ? 1 : 0;
        }
        if (command == "tokenize" && argc == 4) {
            const auto tokenizer = ember::Tokenizer::load(argv[2]);
            const auto tokens = tokenizer.encode(argv[3]);
            std::cout << "IDs";
            for (const int token : tokens) {
                std::cout << ' ' << token;
            }
            std::cout << '\n' << tokenizer.decode(tokens) << '\n';
            return 0;
        }
        if (command == "run" && (argc == 4 || argc == 5)) {
            Inference inference(argv[2], argc == 5 ? argv[4] : "cpu");
            ember::mcp::Client client(executable_path(), {"mcp-serve"});
            client.initialize();
            constexpr std::array<std::string_view, 1> allowed{"add"};
            const auto result = ember::run_harness(client, [&](std::string_view prompt) {
                auto generated = inference.generator.append_and_generate(prompt);
                if (!generated.reached_eos) {
                    throw std::runtime_error("generation reached its token or context limit");
                }
                return generated.text;
            }, argv[3], allowed);
            for (const auto& call : result.calls) {
                std::cerr << "tool " << call.name << ' ' << call.arguments.dump()
                          << " -> " << call.result.text << '\n';
            }
            std::cout << result.answer << '\n';
            return 0;
        }
        if (command == "generate" && (argc == 4 || argc == 5)) {
            Inference inference(argv[2], argc == 5 ? argv[4] : "cpu");
            const auto generated = inference.generator.append_and_generate(argv[3]);
            std::cout << generated.text << '\n';
            if (!generated.reached_eos) {
                std::cerr << "generation reached its token or context limit\n";
                return 1;
            }
            return 0;
        }
    }
    usage();
    return 2;
} catch (const std::exception& error) {
    std::cerr << "ember: " << error.what() << '\n';
    return 1;
}
