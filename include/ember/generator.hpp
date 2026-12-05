#pragma once

#include "ember/model.hpp"

#include <string>
#include <string_view>

namespace ember {

class Tokenizer;

struct Generation {
    std::string text;
    bool reached_eos;
};

// One greedy generation session. Each turn appends text to the existing cache.
class Generator {
public:
    Generator(const Model& model, const Backend& backend, const Tokenizer& tokenizer);
    Generation append_and_generate(std::string_view prompt, std::size_t max_tokens = 96);

private:
    Decoder decoder_;
    const Tokenizer& tokenizer_;
    const std::size_t context_;
};

}  // namespace ember
