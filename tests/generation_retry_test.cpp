#include "ember/backend.hpp"
#include "ember/generator.hpp"
#include "ember/tokenizer.hpp"

#include <algorithm>
#include <filesystem>
#include <iostream>
#include <stdexcept>

namespace {

struct Interrupted {};

class InterruptOnce final : public ember::Backend {
public:
    explicit InterruptOnce(std::size_t vocabulary) : vocabulary_(vocabulary) {}
    std::string_view name() const noexcept override { return "interrupt-once"; }

    void matvec(std::span<const float> weights, std::span<const float> input,
                std::span<float> output) const override {
        if (first_input_.empty()) {
            first_input_.assign(input.begin(), input.end());
        }
        if (interrupted_) {
            if (!std::ranges::equal(input, first_input_)) {
                throw std::runtime_error("retry did not restart at the BOS projection");
            }
            interrupted_ = false;
        } else if (completed_tokens_ == 2 && !has_thrown_) {
            has_thrown_ = true;
            interrupted_ = true;
            throw Interrupted{};
        }
        cpu_->matvec(weights, input, output);
        if (output.size() == vocabulary_) {
            ++completed_tokens_;
        }
    }

private:
    const std::size_t vocabulary_;
    const std::unique_ptr<ember::Backend> cpu_ = ember::make_cpu_backend();
    mutable std::vector<float> first_input_;
    mutable int completed_tokens_ = 0;
    mutable bool has_thrown_ = false;
    mutable bool interrupted_ = false;
};

}  // namespace

int main(int argc, char** argv) try {
    if (argc != 2) {
        throw std::runtime_error("expected path to demo checkpoint");
    }
    const std::filesystem::path checkpoint(argv[1]);
    const auto tokenizer = ember::Tokenizer::load(std::filesystem::path(checkpoint).replace_extension(".merges"));
    const auto model = ember::Model::load(checkpoint);
    const InterruptOnce backend(model.config().vocabulary);
    ember::Generator generator(model, backend, tokenizer);

    try {
        generator.append_and_generate("say hello");
        throw std::runtime_error("generation did not encounter the injected interruption");
    } catch (const Interrupted&) {
        const auto retried = generator.append_and_generate("say hello");
        if (!retried.reached_eos || retried.text != "Hello!") {
            throw std::runtime_error("retry did not resume from the original prefix");
        }
    }
    return 0;
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
