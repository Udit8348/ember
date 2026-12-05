#include "ember/backend.hpp"
#include "ember/generator.hpp"
#include "ember/tokenizer.hpp"

#include <filesystem>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string_view>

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

void usage() {
    std::cerr << "Usage\n"
              << "  ember tokenize MERGES TEXT\n"
              << "  ember generate CHECKPOINT PROMPT [cpu|scalar|metal]\n";
}

}  // namespace

int main(int argc, char** argv) try {
    if (argc >= 2) {
        const std::string_view command = argv[1];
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
