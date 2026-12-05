#include "ember/backend.hpp"

#include <array>
#include <cmath>
#include <iostream>
#include <stdexcept>

namespace {

void test_backend(const ember::Backend& backend) {
    // A non-square matrix with one full NEON vector and a scalar tail.
    constexpr std::array weights{1.0F, 2.0F, 3.0F, 4.0F, 5.0F,
                                 -2.0F, 0.0F, 2.0F, 4.0F, 6.0F};
    constexpr std::array input{1.0F, -2.0F, 3.0F, -4.0F, 5.0F};
    constexpr std::array expected{15.0F, 18.0F};
    std::array<float, 2> output{};
    backend.matvec(weights, input, output);
    for (std::size_t row = 0; row < output.size(); ++row) {
        if (!(std::abs(output[row] - expected[row]) < 1e-6F)) {
            throw std::runtime_error("incorrect matrix-vector product");
        }
    }

    backend.matvec({}, input, {});
    backend.matvec({}, {}, output);
    if (output != std::array{0.0F, 0.0F}) {
        throw std::runtime_error("a zero-column matrix must produce zeros");
    }

    try {
        backend.matvec({}, input, output);
    } catch (const std::invalid_argument&) {
        return;
    }
    throw std::runtime_error("accepted mismatched matrix dimensions");
}

} // namespace

int main() {
    try {
        const auto scalar = ember::make_cpu_backend(false);
        const auto native = ember::make_cpu_backend();
#if defined(__aarch64__) && defined(__ARM_NEON)
        if (native->name() != "cpu-neon") {
            throw std::runtime_error("ARM64 backend did not select NEON");
        }
#endif
        test_backend(*scalar);
        test_backend(*native);
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
