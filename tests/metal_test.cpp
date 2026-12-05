#include "ember/backend.hpp"

#include <array>
#include <cmath>
#include <iostream>
#include <stdexcept>

int main() {
    try {
        const auto metal = ember::make_metal_backend();
        if (!metal) {
            std::cout << "No default Metal device\n";
            return 77;
        }
        const auto cpu = ember::make_cpu_backend(false);
        constexpr std::size_t rows = 7;
        constexpr std::size_t columns = 73;
        std::array<float, rows * columns> weights{};
        std::array<float, columns> input{};
        for (std::size_t index = 0; index < weights.size(); ++index) {
            weights[index] = static_cast<float>(static_cast<int>(index % 21) - 10) / 7.0F;
        }
        for (std::size_t index = 0; index < input.size(); ++index) {
            input[index] = static_cast<float>(static_cast<int>(index % 13) - 6) / 9.0F;
        }

        std::array<float, rows> expected{};
        std::array<float, rows> output{};
        cpu->matvec(weights, input, expected);
        metal->matvec(weights, input, output);
        for (std::size_t row = 0; row < rows; ++row) {
            const auto tolerance = 2e-5F * (1.0F + std::abs(expected[row]));
            if (!(std::abs(output[row] - expected[row]) <= tolerance)) {
                throw std::runtime_error("Metal result differs from scalar CPU reference");
            }
        }

        std::array<float, 1> single{};
        metal->matvec(std::array{3.0F}, std::array{2.0F}, single);
        if (single[0] != 6.0F) {
            throw std::runtime_error("incorrect Metal result for a single column");
        }
        metal->matvec({}, {}, single);
        if (single[0] != 0.0F) {
            throw std::runtime_error("a zero-column matrix must produce zero");
        }

        try {
            metal->matvec({}, input, single);
        } catch (const std::invalid_argument&) {
            return 0;
        }
        throw std::runtime_error("accepted mismatched matrix dimensions");
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
