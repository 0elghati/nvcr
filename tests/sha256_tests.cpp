#include "common/sha256.hpp"

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <random>
#include <string>
#include <utility>
#include <vector>

// Built twice: with the CPU's SHA instructions where it has them, and with the portable code alone.

namespace {

void require(bool condition, const std::string& message) {
    if (condition) return;
    std::cerr << "FAILED: " << message << '\n';
    std::exit(1);
}

}  // namespace

int main() {
    using nvcr::detail::sha256_files;
    using nvcr::detail::sha256_text;
    // The examples of FIPS 180-2, and lengths around a block, where the padding changes.
    const std::string many(1'000'000, 'a');
    const std::vector<std::pair<std::string, std::string>> known{
        {"", "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"},
        {"abc", "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"},
        {"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq",
         "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"},
        {many.substr(0, 55), "9f4390f8d30c2dd92ec9f095b65e2b9ae9b0a925a5258e241c9f1e910f734318"},
        {many.substr(0, 56), "b35439a4ac6f0948b6d6f9e3c6af0f5f590ce20f1bde7090ef7970686ec6738a"},
        {many.substr(0, 63), "7d3e74a05d7db15bce4ad9ec0658ea98e3f06eeecf16b4c6fff2da457ddc2f34"},
        {many.substr(0, 64), "ffe054fe7ae0cb6dc65c3af9b61d5209f439851db43d0ba5997337df154668eb"},
        {many.substr(0, 65), "635361c48bb9eab14198e76ea8ab7f1a41685d6ad62aa9146d301d4f17eb0ae0"},
        {many, "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0"}};
    for (const auto& [text, digest] : known) {
        require(sha256_text(text) == digest, "digest of " + std::to_string(text.size()) + " bytes");
    }
    // Files are read in pieces, and each one continues where the last one ended in a block.
    const auto name = "nvcr_sha256_test_" + std::to_string(std::random_device{}());  // tests may run side by side
    std::vector<std::filesystem::path> files;
    std::string all;
    for (const std::size_t size : {std::size_t{100}, std::size_t{0}, std::size_t{28}, (std::size_t{1} << 20U) + 7U}) {
        files.push_back(std::filesystem::temp_directory_path() / (name + "_" + std::to_string(files.size())));
        const auto part = many.substr(0, size) + std::string(size > many.size() ? size - many.size() : 0U, 'b');
        std::ofstream(files.back(), std::ios::binary) << part;
        all += part;
    }
    const auto digest = sha256_files(files, "test");
    for (const auto& file : files) std::filesystem::remove(file);
    require(digest && digest.value() == sha256_text(all), "digest of several files");
    require(!sha256_files(files, "test"), "files that are gone have no digest");
    std::cout << "SHA-256 tests passed\n";
}
