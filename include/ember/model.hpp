#pragma once

#include <cstddef>
#include <filesystem>
#include <span>
#include <vector>

namespace ember {

class Backend;

struct ModelConfig {
    std::size_t vocabulary;
    std::size_t context;
    std::size_t width;
    std::size_t heads;
    std::size_t hidden;
    std::size_t layers;
};

class Model {
public:
    static Model load(const std::filesystem::path& checkpoint);
    const ModelConfig& config() const noexcept { return config_; }

private:
    struct Layer {
        std::vector<float> attention_norm;
        std::vector<float> qkv;
        std::vector<float> attention_output;
        std::vector<float> feed_forward_norm;
        std::vector<float> up;
        std::vector<float> down;
    };

    Model() = default;
    friend class Decoder;

    ModelConfig config_{};
    std::vector<float> embeddings_;
    std::vector<float> positions_;
    std::vector<Layer> layers_;
    std::vector<float> final_norm_;
};

// A decoder owns one sequence's mutable KV cache. Model and backend outlive it.
class Decoder {
public:
    Decoder(const Model& model, const Backend& backend);

    // Consume one token, then return logits for the next token.
    // The returned span stays valid until the next step or decoder destruction.
    std::span<const float> step(int token);
    void reset() noexcept { position_ = 0; }
    std::size_t position() const noexcept { return position_; }

private:
    friend class Generator;

    struct Cache {
        std::vector<float> keys;
        std::vector<float> values;
    };
    void apply_attention(const Cache& cache);

    const Model& model_;
    const Backend& backend_;
    std::size_t position_ = 0;
    std::vector<Cache> caches_;
    std::vector<float> state_;
    std::vector<float> norm_;
    std::vector<float> qkv_;
    std::vector<float> attention_;
    std::vector<float> scores_;
    std::vector<float> hidden_;
    std::vector<float> logits_;
};

}  // namespace ember
