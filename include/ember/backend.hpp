#pragma once

#include <memory>
#include <span>
#include <string_view>

namespace ember {

class Backend {
public:
    virtual ~Backend() = default;
    virtual std::string_view name() const noexcept = 0;

    // Multiply a row-major [output.size(), input.size()] matrix by input.
    // The output must not overlap the weights or input.
    virtual void matvec(std::span<const float> weights, std::span<const float> input,
                        std::span<float> output) const = 0;
};

std::unique_ptr<Backend> make_cpu_backend(bool enable_neon = true);

#ifdef EMBER_HAS_METAL
// Returns an empty pointer if the system has no default Metal device.
std::unique_ptr<Backend> make_metal_backend();
#endif

} // namespace ember
