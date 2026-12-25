#pragma once

// Shared native artifact/cache identity; extracted unchanged from CellModeling.
#include <algorithm>
#include <array>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>

namespace ecc_placeopt {
class Sha256 {
 public:
  Sha256() : state_({0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
                     0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u}) {}

  void update(const void* data, size_t length) {
    const auto* bytes = static_cast<const uint8_t*>(data);
    while (length) {
      const auto count = std::min(length, block_.size() - used_);
      std::copy(bytes, bytes + count, block_.begin() + static_cast<std::ptrdiff_t>(used_));
      used_ += count;
      bytes += count;
      length -= count;
      bit_length_ += static_cast<uint64_t>(count) * 8;
      if (used_ == block_.size()) {
        transform(block_.data());
        used_ = 0;
      }
    }
  }

  void update(std::string_view text) { update(text.data(), text.size()); }

  std::string digest() const {
    auto copy = *this;
    const auto original_length = copy.bit_length_;
    const uint8_t one = 0x80;
    copy.update(&one, 1);
    const uint8_t zero = 0;
    while (copy.used_ != 56) copy.update(&zero, 1);
    std::array<uint8_t, 8> length{};
    for (int index = 0; index < 8; ++index) {
      length[7 - index] = static_cast<uint8_t>(original_length >> (index * 8));
    }
    copy.update(length.data(), length.size());
    std::ostringstream result;
    result << std::hex << std::setfill('0');
    for (const auto word : copy.state_) result << std::setw(8) << word;
    return result.str();
  }

 private:
  static constexpr std::array<uint32_t, 64> constants_ = {
      0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u,
      0x923f82a4u, 0xab1c5ed5u, 0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u,
      0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u, 0xe49b69c1u, 0xefbe4786u,
      0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
      0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u,
      0x06ca6351u, 0x14292967u, 0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u,
      0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u, 0xa2bfe8a1u, 0xa81a664bu,
      0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
      0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au,
      0x5b9cca4fu, 0x682e6ff3u, 0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u,
      0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u};

  static uint32_t rotate_right(uint32_t value, int count) {
    return (value >> count) | (value << (32 - count));
  }
  static uint32_t choose(uint32_t e, uint32_t f, uint32_t g) { return (e & f) ^ (~e & g); }
  static uint32_t majority(uint32_t a, uint32_t b, uint32_t c) { return (a & b) ^ (a & c) ^ (b & c); }

  void transform(const uint8_t* block) {
    std::array<uint32_t, 64> words{};
    for (int index = 0; index < 16; ++index) {
      words[index] = (static_cast<uint32_t>(block[index * 4]) << 24) |
                     (static_cast<uint32_t>(block[index * 4 + 1]) << 16) |
                     (static_cast<uint32_t>(block[index * 4 + 2]) << 8) |
                     static_cast<uint32_t>(block[index * 4 + 3]);
    }
    for (int index = 16; index < 64; ++index) {
      const auto s0 = rotate_right(words[index - 15], 7) ^ rotate_right(words[index - 15], 18) ^ (words[index - 15] >> 3);
      const auto s1 = rotate_right(words[index - 2], 17) ^ rotate_right(words[index - 2], 19) ^ (words[index - 2] >> 10);
      words[index] = words[index - 16] + s0 + words[index - 7] + s1;
    }
    auto a = state_[0], b = state_[1], c = state_[2], d = state_[3];
    auto e = state_[4], f = state_[5], g = state_[6], h = state_[7];
    for (int index = 0; index < 64; ++index) {
      const auto s1 = rotate_right(e, 6) ^ rotate_right(e, 11) ^ rotate_right(e, 25);
      const auto temporary1 = h + s1 + choose(e, f, g) + constants_[index] + words[index];
      const auto s0 = rotate_right(a, 2) ^ rotate_right(a, 13) ^ rotate_right(a, 22);
      const auto temporary2 = s0 + majority(a, b, c);
      h = g; g = f; f = e; e = d + temporary1;
      d = c; c = b; b = a; a = temporary1 + temporary2;
    }
    state_[0] += a; state_[1] += b; state_[2] += c; state_[3] += d;
    state_[4] += e; state_[5] += f; state_[6] += g; state_[7] += h;
  }

  std::array<uint32_t, 8> state_;
  std::array<uint8_t, 64> block_{};
  size_t used_ = 0;
  uint64_t bit_length_ = 0;
};




inline std::string sha256_file(const std::string& path) {
  std::ifstream input(path, std::ios::binary);
  if (!input) throw std::runtime_error("Cannot hash file: " + path);
  Sha256 digest;
  std::array<char, 65536> buffer;
  while (input) {
    input.read(buffer.data(), buffer.size());
    digest.update(buffer.data(), static_cast<size_t>(input.gcount()));
  }
  if (!input.eof()) throw std::runtime_error("Cannot finish hashing file: " + path);
  return digest.digest();
}
}  // namespace ecc_placeopt
