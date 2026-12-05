#include "ember/generator.hpp"

#include "ember/tokenizer.hpp"

#include <cmath>
#include <limits>
#include <stdexcept>

namespace ember {
namespace {

int greedy_token(std::span<const float> logits) {
    int best = Tokenizer::eos_id;
    float score = -std::numeric_limits<float>::infinity();
    for (std::size_t id = 0; id < logits.size(); ++id) {
        if (!std::isfinite(logits[id])) {
            throw std::runtime_error("decoder emitted non-finite logits");
        }
        if (id != Tokenizer::bos_id && logits[id] > score) {
            best = static_cast<int>(id);
            score = logits[id];
        }
    }
    return best;
}

}  // namespace

Generator::Generator(const Model& model, const Backend& backend, const Tokenizer& tokenizer)
    : decoder_(model, backend), tokenizer_(tokenizer), context_(model.config().context) {
    if (model.config().vocabulary != tokenizer.vocab_size()) {
        throw std::invalid_argument("checkpoint and tokenizer vocabulary sizes differ");
    }
}

Generation Generator::append_and_generate(std::string_view prompt, std::size_t max_tokens) {
    const auto input = tokenizer_.encode(prompt);
    const auto start = decoder_.position();
    const bool first_turn = start == 0;
    if (input.size() + first_turn > context_ - start) {
        throw std::length_error("prompt does not fit in the decoder context");
    }
    if (!first_turn && input.empty()) {
        throw std::invalid_argument("continuation requires new prompt text");
    }

    try {
        std::span<const float> logits;
        if (first_turn) {
            logits = decoder_.step(Tokenizer::bos_id);
        }
        for (const int token : input) {
            logits = decoder_.step(token);
        }

        std::vector<int> output;
        for (;;) {
            const int token = greedy_token(logits);
            if (token == Tokenizer::eos_id) {
                return {tokenizer_.decode(output), true};
            }
            if (output.size() == max_tokens || decoder_.position() == context_) {
                return {tokenizer_.decode(output), false};
            }
            output.push_back(token);
            logits = decoder_.step(token);
        }
    } catch (...) {
        // Steps write KV rows starting at start. The committed prefix is intact.
        decoder_.position_ = start;
        throw;
    }
}

}  // namespace ember
