#pragma once

#include <cstddef>
#include <map>
#include <span>
#include <string>
#include <vector>

namespace ember {

struct Neighbor {
    std::string id;
    float score;
};

class VectorIndex {
public:
    explicit VectorIndex(std::size_t dimensions);

    // Replaces any previous vector with the same ID.
    void upsert(std::string id, std::span<const float> embedding);

    // Returns up to k cosine matches, ordered by decreasing score, then ID.
    std::vector<Neighbor> search(std::span<const float> query, std::size_t k) const;

private:
    std::vector<float> normalize(std::span<const float> embedding) const;

    std::size_t dimensions_;
    std::map<std::string, std::vector<float>> rows_;
};

} // namespace ember
