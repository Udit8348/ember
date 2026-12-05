#include "ember/tokenizer.hpp"

#include <filesystem>
#include <fstream>
#include <iostream>
#include <random>
#include <stdexcept>

namespace {

using ember::Tokenizer;

void require(bool condition, const char* message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

template <typename Exception, typename Function>
void require_throws(Function function, const char* message) {
    try {
        function();
    } catch (const Exception&) {
        return;
    }
    throw std::runtime_error(message);
}

class TempDirectory {
public:
    TempDirectory()
        : path(std::filesystem::temp_directory_path() /
               ("ember-tokenizer-test-" + std::to_string(std::random_device{}()))) {
        require(std::filesystem::create_directory(path), "cannot create tokenizer test directory");
    }

    ~TempDirectory() {
        std::error_code ignored;
        std::filesystem::remove_all(path, ignored);
    }

    const std::filesystem::path path;
};

void test_byte_round_trip() {
    const Tokenizer tokenizer;
    require(tokenizer.vocab_size() == 258, "byte vocabulary includes BOS and EOS");
    require(tokenizer.encode("").empty(), "empty input produces no tokens");

    std::string bytes;
    std::vector<int> ids;
    for (int byte = 0; byte < 256; ++byte) {
        bytes.push_back(static_cast<char>(byte));
        ids.push_back(byte);
    }
    require(tokenizer.encode(bytes) == ids, "every byte keeps its unsigned value");

    ids.insert(ids.begin(), Tokenizer::bos_id);
    ids.push_back(Tokenizer::eos_id);
    require(tokenizer.decode(ids) == bytes, "decoding renders bytes and skips BOS and EOS");
}

void test_ranked_merges() {
    const Tokenizer tokenizer({{'b', 'c'}, {'a', 'b'}, {'a', 258}, {'a', 'a'}, {195, 169}});
    require(tokenizer.vocab_size() == 263, "ranked merges extend the vocabulary");
    require(tokenizer.encode("abc") == std::vector<int>{260}, "best rank wins overlapping pairs");
    require(tokenizer.decode(std::vector<int>{260}) == "abc", "nested merge keeps byte order");
    require(tokenizer.encode("aaaaa") == std::vector<int>{261, 261, 'a'},
            "overlapping identical pairs merge left to right");

    const std::string utf8 = "caf\xC3\xA9";
    require(tokenizer.encode(utf8) == std::vector<int>{'c', 'a', 'f', 262},
            "merge operands can represent UTF-8 bytes");
    require(tokenizer.decode(tokenizer.encode(utf8)) == utf8, "UTF-8 round-trips as bytes");
}

void test_merge_file() {
    const TempDirectory temp;
    const auto path = temp.path / "merges.txt";
    std::ofstream(path) << "# sorted by rank\n\n 97 98 # a + b\r\n258 99";
    require(Tokenizer::load(path).encode("abc") == std::vector<int>{259},
            "merge file sets token IDs in line order");

    std::ofstream(path) << "97 98 99\n";
    require_throws<std::runtime_error>([&] { (void)Tokenizer::load(path); },
                                       "merge file rejects extra fields");
    require_throws<std::runtime_error>([&] { (void)Tokenizer::load(temp.path / "missing.txt"); },
                                       "missing merge file raises an error");
}

void test_invalid_ids() {
    require_throws<std::invalid_argument>([] { Tokenizer({{'a', 258}}); },
                                           "merge cannot refer to itself");
    require_throws<std::invalid_argument>([] { Tokenizer({{Tokenizer::bos_id, 'a'}}); },
                                           "merge cannot consume BOS");
    require_throws<std::invalid_argument>([] { Tokenizer({{'a', 'b'}, {'a', 'b'}}); },
                                           "duplicate pairs cannot have multiple ranks");
    const Tokenizer tokenizer;
    require_throws<std::invalid_argument>([&] { (void)tokenizer.decode(std::vector<int>{-1}); },
                                           "decoding rejects negative token IDs");
    require_throws<std::invalid_argument>([&] { (void)tokenizer.decode(std::vector<int>{258}); },
                                           "decoding rejects IDs beyond the vocabulary");
}

}  // namespace

int main() {
    try {
        test_byte_round_trip();
        test_ranked_merges();
        test_merge_file();
        test_invalid_ids();
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
