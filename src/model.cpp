#include "ember/model.hpp"

#include "ember/backend.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string_view>

namespace ember {
namespace {

constexpr std::string_view magic = "EMBER001";
constexpr std::uint64_t max_floats = 64 * 1024 * 1024;
static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559);

std::uint32_t read_u32(std::istream& input) {
    std::array<unsigned char, 4> bytes{};
    if (!input.read(reinterpret_cast<char*>(bytes.data()), bytes.size())) {
        throw std::runtime_error("truncated Ember checkpoint");
    }
    return std::uint32_t{bytes[0]} | (std::uint32_t{bytes[1]} << 8) |
           (std::uint32_t{bytes[2]} << 16) | (std::uint32_t{bytes[3]} << 24);
}

std::vector<float> read_tensor(std::istream& input, std::size_t elements) {
    std::vector<float> tensor(elements);
    if constexpr (std::endian::native == std::endian::little) {
        const auto bytes = static_cast<std::streamsize>(elements * sizeof(float));
        if (!input.read(reinterpret_cast<char*>(tensor.data()), bytes)) {
            throw std::runtime_error("truncated Ember checkpoint");
        }
    } else {
        for (auto& value : tensor) {
            value = std::bit_cast<float>(read_u32(input));
        }
    }
    if (!std::ranges::all_of(tensor, [](float value) { return std::isfinite(value); })) {
        throw std::runtime_error("checkpoint contains a non-finite weight");
    }
    return tensor;
}

void rms_norm(std::span<const float> input, std::span<const float> scale,
              std::span<float> output) {
    float squares = 0;
    for (const float value : input) {
        squares += value * value;
    }
    const float inverse_rms = 1.0f / std::sqrt(squares / static_cast<float>(input.size()) + 1e-5f);
    for (std::size_t i = 0; i < input.size(); ++i) {
        output[i] = (input[i] * inverse_rms) * scale[i];
    }
}

void add_residual(std::span<float> state, std::span<const float> update) {
    for (std::size_t i = 0; i < state.size(); ++i) {
        state[i] += update[i];
    }
}

}  // namespace

Model Model::load(const std::filesystem::path& checkpoint) {
    std::ifstream input(checkpoint, std::ios::binary | std::ios::ate);
    if (!input) {
        throw std::runtime_error("cannot open checkpoint: " + checkpoint.string());
    }
    const auto file_size = input.tellg();
    input.seekg(0);
    std::array<char, magic.size()> signature{};
    if (!input.read(signature.data(), signature.size()) ||
        std::string_view(signature.data(), signature.size()) != magic) {
        throw std::runtime_error("invalid Ember checkpoint signature");
    }

    Model model;
    model.config_ = {read_u32(input), read_u32(input), read_u32(input),
                     read_u32(input), read_u32(input), read_u32(input)};
    const auto [vocabulary, context, width, heads, hidden, layers] = model.config_;
    if (vocabulary == 0 || vocabulary > 65536 || context == 0 || context > 65536 ||
        width == 0 || width > 65536 || heads == 0 || width % heads != 0 ||
        hidden == 0 || hidden > 65536 || layers == 0 || layers > 128) {
        throw std::runtime_error("invalid Ember model dimensions");
    }

    const std::uint64_t d = width;
    const auto floats = (vocabulary + context + 1) * d +
                        layers * (2 * d + 4 * d * d + 2 * d * hidden);
    constexpr auto header_bytes = magic.size() + 6 * sizeof(std::uint32_t);
    if (floats > max_floats || layers * 2 * d * context > max_floats ||
        file_size != static_cast<std::streamoff>(header_bytes + floats * sizeof(float))) {
        throw std::runtime_error("checkpoint size does not match supported model dimensions");
    }

    model.embeddings_ = read_tensor(input, vocabulary * width);
    model.positions_ = read_tensor(input, context * width);
    model.layers_.reserve(layers);
    for (std::size_t i = 0; i < layers; ++i) {
        model.layers_.push_back({
            read_tensor(input, width), read_tensor(input, 3 * width * width),
            read_tensor(input, width * width), read_tensor(input, width),
            read_tensor(input, hidden * width), read_tensor(input, width * hidden),
        });
    }
    model.final_norm_ = read_tensor(input, width);
    return model;
}

Decoder::Decoder(const Model& model, const Backend& backend)
    : model_(model), backend_(backend),
      state_(model.config_.width), norm_(model.config_.width),
      qkv_(3 * model.config_.width), attention_(model.config_.width),
      scores_(model.config_.context), hidden_(model.config_.hidden),
      logits_(model.config_.vocabulary) {
    const auto cache_elements = model.config_.context * model.config_.width;
    caches_.reserve(model.config_.layers);
    for (std::size_t layer = 0; layer < model.config_.layers; ++layer) {
        caches_.push_back({std::vector<float>(cache_elements),
                           std::vector<float>(cache_elements)});
    }
}

void Decoder::apply_attention(const Cache& cache) {
    const auto width = model_.config_.width;
    const auto heads = model_.config_.heads;
    const auto head_width = width / heads;
    const float scale = 1.0f / std::sqrt(static_cast<float>(head_width));

    for (std::size_t head = 0; head < heads; ++head) {
        const auto offset = head * head_width;
        const auto query = std::span(qkv_).subspan(offset, head_width);
        auto scores = std::span(scores_).first(position_ + 1);
        for (std::size_t time = 0; time < scores.size(); ++time) {
            const auto key = std::span(cache.keys).subspan(time * width + offset, head_width);
            float dot = 0;
            for (std::size_t i = 0; i < head_width; ++i) {
                dot += query[i] * key[i];
            }
            scores[time] = dot * scale;
        }

        const float maximum = *std::ranges::max_element(scores);
        float total = 0;
        for (auto& score : scores) {
            score = std::exp(score - maximum);
            total += score;
        }

        auto output = std::span(attention_).subspan(offset, head_width);
        std::ranges::fill(output, 0.0f);
        for (std::size_t time = 0; time < scores.size(); ++time) {
            const auto value = std::span(cache.values).subspan(time * width + offset, head_width);
            const float probability = scores[time] / total;
            for (std::size_t i = 0; i < head_width; ++i) {
                output[i] += probability * value[i];
            }
        }
    }
}

std::span<const float> Decoder::step(int token) {
    const auto width = model_.config_.width;
    if (token < 0 || static_cast<std::size_t>(token) >= model_.config_.vocabulary) {
        throw std::out_of_range("token is outside the checkpoint vocabulary");
    }
    if (position_ == model_.config_.context) {
        throw std::length_error("decoder context is full");
    }
    const auto embedding = std::span(model_.embeddings_).subspan(token * width, width);
    const auto position = std::span(model_.positions_).subspan(position_ * width, width);
    for (std::size_t i = 0; i < width; ++i) {
        state_[i] = embedding[i] + position[i];
    }

    for (std::size_t i = 0; i < model_.layers_.size(); ++i) {
        const auto& layer = model_.layers_[i];
        auto& cache = caches_[i];
        rms_norm(state_, layer.attention_norm, norm_);
        backend_.matvec(layer.qkv, norm_, qkv_);
        auto keys = std::span(cache.keys).subspan(position_ * width, width);
        auto values = std::span(cache.values).subspan(position_ * width, width);
        std::ranges::copy(std::span(qkv_).subspan(width, width), keys.begin());
        std::ranges::copy(std::span(qkv_).subspan(2 * width, width), values.begin());
        apply_attention(cache);
        backend_.matvec(layer.attention_output, attention_, norm_);
        add_residual(state_, norm_);

        rms_norm(state_, layer.feed_forward_norm, norm_);
        backend_.matvec(layer.up, norm_, hidden_);
        for (auto& value : hidden_) {
            value = value / (1.0f + std::exp(-value));
        }
        backend_.matvec(layer.down, hidden_, norm_);
        add_residual(state_, norm_);
    }

    rms_norm(state_, model_.final_norm_, norm_);
    backend_.matvec(model_.embeddings_, norm_, logits_);
    ++position_;
    return logits_;
}

}  // namespace ember
