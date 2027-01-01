#pragma once

#include <cstddef>
#include <cstdint>
#include <type_traits>

#define XXH_STATIC_LINKING_ONLY
#include <xxhash.h>
#ifdef AURORA_XXH_DISPATCH
// (patch 0047) x86_64: xxHash's own run-time dispatch (xxh_x86dispatch.c): the same XXH3 hashes, bit for bit,
// computed with AVX2 where the processor has it and with the plain SSE2 code otherwise.
#include <xxh_x86dispatch.h>
#endif

namespace aurora {
#if INTPTR_MAX == INT32_MAX
using HashType = XXH32_hash_t;
#else
using HashType = XXH64_hash_t;
#endif

inline HashType xxh3_hash_s(const void* input, size_t len, HashType seed = 0) {
#ifdef AURORA_XXH_DISPATCH
  return static_cast<HashType>(XXH3_64bits_withSeed_dispatch(input, len, seed));
#else
  return static_cast<HashType>(XXH3_64bits_withSeed(input, len, seed));
#endif
}

// XXH3 128-bit hash of a larger block (texture contents).
inline XXH128_hash_t xxh3_128(const void* input, size_t len) {
#ifdef AURORA_XXH_DISPATCH
  return XXH3_128bits_dispatch(input, len);
#else
  return XXH3_128bits(input, len);
#endif
}

template <typename T>
HashType xxh3_hash(const T& input, HashType seed = 0) {
  static_assert(std::has_unique_object_representations_v<T>);
  return xxh3_hash_s(&input, sizeof(T), seed);
}

class Hasher {
public:
  explicit Hasher(XXH64_hash_t seed = 0) {
    XXH3_INITSTATE(&m_state);
    XXH3_64bits_reset_withSeed(&m_state, seed);
  }

  void update(const void* data, size_t size) {
#ifdef AURORA_XXH_DISPATCH
    XXH3_64bits_update_dispatch(&m_state, data, size);
#else
    XXH3_64bits_update(&m_state, data, size);
#endif
  }

  template <typename T>
  void update(const T& data) {
    static_assert(std::has_unique_object_representations_v<T>);
    update(&data, sizeof(T));
  }

  [[nodiscard]] XXH64_hash_t digest() const { return XXH3_64bits_digest(&m_state); }

private:
  XXH3_state_t m_state;
};
} // namespace aurora
