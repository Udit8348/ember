#include "ember/backend.hpp"

#include "backend_internal.hpp"

#include <algorithm>

#if defined(__aarch64__) && defined(__ARM_NEON)
#include <arm_neon.h>
#endif

namespace ember {
namespace {

float dot_scalar(std::span<const float> row, std::span<const float> input) {
    float sum = 0.0F;
    for (std::size_t column = 0; column < input.size(); ++column) {
        sum += row[column] * input[column];
    }
    return sum;
}

#if defined(__aarch64__) && defined(__ARM_NEON)
float dot_neon(std::span<const float> row, std::span<const float> input) {
    constexpr std::size_t lanes = 4;
    auto partial = vdupq_n_f32(0.0F);
    std::size_t column = 0;
    for (; input.size() - column >= lanes; column += lanes) {
        const auto weights = vld1q_f32(row.data() + column);
        const auto values = vld1q_f32(input.data() + column);
        partial = vfmaq_f32(partial, weights, values);
    }
    float sum = vaddvq_f32(partial);
    for (; column < input.size(); ++column) {
        sum += row[column] * input[column];
    }
    return sum;
}
#endif

class CpuBackend final : public Backend {
public:
    using Dot = float (*)(std::span<const float>, std::span<const float>);

    CpuBackend(std::string_view name, Dot dot) : name_(name), dot_(dot) {}

    std::string_view name() const noexcept override { return name_; }

    void matvec(std::span<const float> weights, std::span<const float> input,
                std::span<float> output) const override {
        detail::validate_matvec_shape(weights.size(), input.size(), output.size());
        if (input.empty()) {
            std::ranges::fill(output, 0.0F);
            return;
        }
        for (std::size_t row = 0; row < output.size(); ++row) {
            output[row] = dot_(weights.subspan(row * input.size(), input.size()), input);
        }
    }

private:
    std::string_view name_;
    Dot dot_;
};

} // namespace

std::unique_ptr<Backend> make_cpu_backend([[maybe_unused]] bool enable_neon) {
#if defined(__aarch64__) && defined(__ARM_NEON)
    if (enable_neon) {
        return std::make_unique<CpuBackend>("cpu-neon", dot_neon);
    }
#endif
    return std::make_unique<CpuBackend>("cpu-scalar", dot_scalar);
}

} // namespace ember
