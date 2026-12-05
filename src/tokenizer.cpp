#include "ember/tokenizer.hpp"

#include <charconv>
#include <fstream>
#include <limits>
#include <optional>
#include <sstream>
#include <stdexcept>

namespace ember {
namespace {

bool parse_token_id(std::string_view field, int& token_id) {
    const auto end = field.data() + field.size();
    const auto [parsed_end, error] = std::from_chars(field.data(), end, token_id);
    return error == std::errc{} && parsed_end == end;
}

}  // namespace

Tokenizer::Tokenizer(std::vector<Merge> merges) : merges_(std::move(merges)) {
    constexpr auto max_merges =
        static_cast<std::size_t>(std::numeric_limits<int>::max() - first_merge_id) + 1;
    if (merges_.size() > max_merges) {
        throw std::invalid_argument("too many tokenizer merges");
    }

    for (std::size_t rank = 0; rank < merges_.size(); ++rank) {
        const auto [left, right] = merges_[rank];
        const int token_id = first_merge_id + static_cast<int>(rank);
        const auto is_valid_operand = [token_id](int id) {
            return id >= 0 && id < token_id && id != bos_id && id != eos_id;
        };
        if (!is_valid_operand(left) || !is_valid_operand(right)) {
            throw std::invalid_argument("invalid tokenizer operands at rank " + std::to_string(rank));
        }
        if (!merge_ids_.emplace(merges_[rank], token_id).second) {
            throw std::invalid_argument("duplicate tokenizer merge at rank " + std::to_string(rank));
        }
    }
}

Tokenizer Tokenizer::load(const std::filesystem::path& path) {
    std::ifstream file(path);
    if (!file) {
        throw std::runtime_error("cannot open tokenizer merges: " + path.string());
    }

    std::vector<Merge> merges;
    std::size_t line_number = 0;
    for (std::string line; std::getline(file, line);) {
        ++line_number;
        if (const auto comment = line.find('#'); comment != std::string::npos) {
            line.resize(comment);
        }
        std::istringstream row(line);
        std::string left_field;
        if (!(row >> left_field)) {
            continue;
        }

        std::string right_field;
        std::string extra_field;
        int left = 0;
        int right = 0;
        if (!(row >> right_field) || (row >> extra_field) ||
            !parse_token_id(left_field, left) || !parse_token_id(right_field, right)) {
            throw std::runtime_error("invalid tokenizer merge in " + path.string() +
                                     " at line " + std::to_string(line_number));
        }
        merges.emplace_back(left, right);
    }
    if (file.bad() || !file.eof()) {
        throw std::runtime_error("cannot read tokenizer merges: " + path.string());
    }
    return Tokenizer(std::move(merges));
}

std::vector<int> Tokenizer::encode(std::string_view text) const {
    std::vector<int> tokens;
    tokens.reserve(text.size());
    for (const char byte : text) {
        tokens.push_back(static_cast<unsigned char>(byte));
    }

    while (tokens.size() > 1) {
        std::optional<int> best_id;
        for (std::size_t i = 1; i < tokens.size(); ++i) {
            const auto match = merge_ids_.find({tokens[i - 1], tokens[i]});
            if (match != merge_ids_.end() && (!best_id || match->second < *best_id)) {
                best_id = match->second;
            }
        }
        if (!best_id) {
            break;
        }

        // Apply the best-ranked pair left to right, consuming each token once.
        const auto [left, right] = merges_[static_cast<std::size_t>(*best_id - first_merge_id)];
        std::size_t write = 0;
        for (std::size_t read = 0; read < tokens.size(); ++read) {
            if (read + 1 < tokens.size() && tokens[read] == left && tokens[read + 1] == right) {
                tokens[write++] = *best_id;
                ++read;
            } else {
                tokens[write++] = tokens[read];
            }
        }
        tokens.resize(write);
    }
    return tokens;
}

std::string Tokenizer::decode(std::span<const int> tokens) const {
    std::string text;
    text.reserve(tokens.size());
    std::vector<int> pending;
    for (const int token : tokens) {
        if (token < 0 || static_cast<std::size_t>(token) >= vocab_size()) {
            throw std::invalid_argument("unknown tokenizer ID: " + std::to_string(token));
        }
        if (token == bos_id || token == eos_id) {
            continue;
        }

        // Expand the merge tree on a stack to avoid recursion and duplicate byte storage.
        pending.push_back(token);
        while (!pending.empty()) {
            const int id = pending.back();
            pending.pop_back();
            if (id < first_merge_id) {
                text.push_back(static_cast<char>(id));
            } else {
                const auto [left, right] = merges_[static_cast<std::size_t>(id - first_merge_id)];
                pending.push_back(right);
                pending.push_back(left);
            }
        }
    }
    return text;
}

std::size_t Tokenizer::vocab_size() const noexcept {
    return first_merge_id + merges_.size();
}

}  // namespace ember
