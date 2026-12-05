#pragma once

#include <cstddef>
#include <filesystem>
#include <map>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace ember {

// Byte IDs occupy 0–255. A merge's position determines its rank and token ID.
class Tokenizer {
public:
    static constexpr int bos_id = 256;
    static constexpr int eos_id = 257;
    using Merge = std::pair<int, int>;

    explicit Tokenizer(std::vector<Merge> merges = {});

    // Each nonempty line holds two token IDs. A # starts an optional comment.
    [[nodiscard]] static Tokenizer load(const std::filesystem::path& path);

    [[nodiscard]] std::vector<int> encode(std::string_view text) const;
    // BOS/EOS markers have no corresponding bytes and are skipped.
    [[nodiscard]] std::string decode(std::span<const int> tokens) const;
    [[nodiscard]] std::size_t vocab_size() const noexcept;

private:
    static constexpr int first_merge_id = eos_id + 1;

    std::vector<Merge> merges_;
    std::map<Merge, int> merge_ids_;
};

}  // namespace ember
