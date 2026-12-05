#include "ember/vector_index.hpp"

#include <array>
#include <iostream>
#include <limits>
#include <stdexcept>

namespace {

void require(bool condition, const char* message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

template <typename Operation>
void require_invalid(Operation operation) {
    try {
        operation();
    } catch (const std::invalid_argument&) {
        return;
    }
    throw std::runtime_error("accepted invalid vector index input");
}

void test_vector_index() {
    constexpr std::array positive{1.0F, 0.0F};
    constexpr std::array negative{-1.0F, 0.0F};
    constexpr std::array orthogonal{0.0F, 1.0F};
    constexpr float largest = std::numeric_limits<float>::max();
    constexpr float smallest = std::numeric_limits<float>::denorm_min();

    ember::VectorIndex index(2);
    require(index.search(positive, 1).empty(), "empty index returned a match");
    index.upsert("b", std::array{largest, 0.0F});
    index.upsert("a", positive);
    index.upsert("orthogonal", orthogonal);
    index.upsert("negative", negative);

    const auto top = index.search(std::array{smallest, 0.0F}, 2);
    require(top.size() == 2, "top-k size is incorrect");
    require(top[0].id == "a" && top[1].id == "b", "ties must be ordered by ID");
    require(top[0].score == 1.0F && top[1].score == 1.0F, "scaling changed cosine score");

    index.upsert("a", negative);
    const auto all = index.search(positive, 10);
    require(all.size() == 4, "upsert created a duplicate ID");
    require(all[0].id == "b" && all[1].id == "orthogonal" && all[2].id == "a" &&
                all[3].id == "negative" && all[1].score == 0.0F && all[2].score == -1.0F,
            "incorrect cosine ordering after upsert");
    require(index.search(positive, 0).empty(), "k=0 returned matches");

    require_invalid([] { ember::VectorIndex invalid(0); });
    require_invalid([&] { index.upsert("", positive); });
    require_invalid([&] { index.upsert("b", std::array{0.0F, 0.0F}); });
    require_invalid([&] { index.search(std::array{1.0F}, 1); });
    require_invalid([&] { index.search(std::array{std::numeric_limits<float>::quiet_NaN(), 0.0F}, 1); });
    require_invalid([&] { index.upsert("b", std::array{std::numeric_limits<float>::infinity(), 0.0F}); });
    require(index.search(positive, 1).front().id == "b", "invalid upsert changed the previous row");
}

} // namespace

int main() {
    try {
        test_vector_index();
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
