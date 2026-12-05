#include "ember/backend.hpp"
#include "ember/model.hpp"

#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>

namespace {

void write_u32(std::ostream& out, std::uint32_t value) {
    for (int shift = 0; shift < 32; shift += 8) {
        out.put(static_cast<char>((value >> shift) & 0xff));
    }
}

struct Fixture {
    const std::filesystem::path path = std::filesystem::temp_directory_path() /
        ("ember-model-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));

    ~Fixture() {
        std::error_code ignored;
        std::filesystem::remove(path, ignored);
    }

    void write() const {
        std::ofstream out(path, std::ios::binary);
        out << "EMBER001";
        for (const auto dimension : {2u, 2u, 2u, 1u, 2u, 1u}) {
            write_u32(out, dimension);
        }
        // Zero Q/K makes attention average the cached values. Identity V/O,
        // zero FFN and tied identity embeddings keep expected logits simple.
        constexpr float weights[] = {
            1, 0, 0, 1,  // embeddings
            0, 0, 0, 0,  // positions
            1, 1,        // attention norm
            0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 1,  // Q, K, V
            1, 0, 0, 1,  // attention output
            1, 1,        // feed-forward norm
            0, 0, 0, 0,  // up
            0, 0, 0, 0,  // down
            1, 1,        // final norm
        };
        for (const float weight : weights) {
            write_u32(out, std::bit_cast<std::uint32_t>(weight));
        }
        if (!out) {
            throw std::runtime_error("could not write model fixture");
        }
    }
};

void expect_logits(std::span<const float> logits, float x, float y) {
    const float rms = std::sqrt((x * x + y * y) / 2.0f + 1e-5f);
    if (logits.size() != 2 || !(std::abs(logits[0] - x / rms) < 1e-5f) ||
        !(std::abs(logits[1] - y / rms) < 1e-5f)) {
        throw std::runtime_error("unexpected decoder logits");
    }
}

template<class Error, class Operation>
void expect_error(Operation operation) {
    try {
        operation();
    } catch (const Error&) {
        return;
    }
    throw std::runtime_error("decoder accepted invalid input");
}

}  // namespace

int main() try {
    const Fixture checkpoint;
    checkpoint.write();
    const auto backend = ember::make_cpu_backend();
    const auto model = ember::Model::load(checkpoint.path);
    ember::Decoder decoder(model, *backend);

    const float value = 1.0f / std::sqrt(0.5f + 1e-5f);
    expect_error<std::out_of_range>([&] { decoder.step(-1); });
    expect_logits(decoder.step(0), 1.0f + value, 0.0f);
    expect_logits(decoder.step(1), value / 2.0f, 1.0f + value / 2.0f);
    expect_error<std::length_error>([&] { decoder.step(0); });

    decoder.reset();
    if (decoder.position() != 0) {
        throw std::runtime_error("decoder did not reset");
    }
    expect_logits(decoder.step(1), 0.0f, 1.0f + value);

    std::filesystem::resize_file(checkpoint.path, 32);
    expect_error<std::runtime_error>([&] { ember::Model::load(checkpoint.path); });
    return 0;
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
