#include "ember/vector_index.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <utility>

namespace ember {

VectorIndex::VectorIndex(std::size_t dimensions) : dimensions_(dimensions) {
    if (dimensions_ == 0) {
        throw std::invalid_argument("vector index dimensions must be positive");
    }
}

std::vector<float> VectorIndex::normalize(std::span<const float> embedding) const {
    if (embedding.size() != dimensions_) {
        throw std::invalid_argument("embedding dimensions do not match index");
    }

    // A float squared in double stays in range, including subnormal values.
    double squared_norm = 0.0;
    for (const double value : embedding) {
        if (!std::isfinite(value)) {
            throw std::invalid_argument("embedding components must be finite");
        }
        squared_norm += value * value;
    }
    if (squared_norm == 0.0) {
        throw std::invalid_argument("embedding norm must be positive");
    }

    const double norm = std::sqrt(squared_norm);
    std::vector<float> normalized;
    normalized.reserve(dimensions_);
    for (const double value : embedding) {
        normalized.push_back(static_cast<float>(value / norm));
    }
    return normalized;
}

void VectorIndex::upsert(std::string id, std::span<const float> embedding) {
    if (id.empty()) {
        throw std::invalid_argument("vector ID must be nonempty");
    }
    auto normalized = normalize(embedding);
    rows_.insert_or_assign(std::move(id), std::move(normalized));
}

std::vector<Neighbor> VectorIndex::search(std::span<const float> query, std::size_t k) const {
    const auto normalized = normalize(query);
    if (rows_.empty() || k == 0) {
        return {};
    }

    std::vector<Neighbor> matches;
    matches.reserve(rows_.size());
    for (const auto& [id, embedding] : rows_) {
        // Cosine similarity reduces to a dot product after normalization.
        double dot = 0.0;
        for (std::size_t i = 0; i < dimensions_; ++i) {
            dot += static_cast<double>(normalized[i]) * embedding[i];
        }
        matches.push_back({id, static_cast<float>(std::clamp(dot, -1.0, 1.0))});
    }

    const auto count = std::min(k, matches.size());
    std::partial_sort(matches.begin(), matches.begin() + static_cast<std::ptrdiff_t>(count),
                      matches.end(), [](const Neighbor& left, const Neighbor& right) {
                          if (left.score == right.score) {
                              return left.id < right.id;
                          }
                          return left.score > right.score;
                      });
    matches.resize(count);
    return matches;
}

} // namespace ember
