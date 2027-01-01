#include "texture.hpp"

#include "../gfx/hash.hpp"
#include "../gfx/lru_cache.hpp"
#include "../gfx/recording.hpp"
#include "../gfx/tex_copy_conv.hpp"
#include "../gfx/tex_palette_conv.hpp"
#include "../gfx/texture_convert.hpp"
#include "../gfx/texture_replacement.hpp"
#include "command_processor.hpp"
#include "gx_perf.hpp"
#include "mem_dirty.hpp"
#include "shader_info.hpp"

#include <absl/container/flat_hash_map.h>
#include <absl/container/flat_hash_set.h>
#include <tracy/Tracy.hpp>
#include <xxhash.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdarg>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <map>
#include <mutex>
#include <optional>
#include <utility>
#include <vector>

namespace aurora::gx {
namespace {
constexpr Module Log{"aurora::gx::texture"};

struct DynamicPaletteKey {
  const void* sourceIdentity = nullptr;
  u32 width = 0;
  u32 height = 0;
  u32 format = 0;

  bool operator==(const DynamicPaletteKey& rhs) const = default;
  template <typename H>
  friend H AbslHashValue(H h, const DynamicPaletteKey& key) {
    return H::combine(std::move(h), key.sourceIdentity, key.width, key.height, key.format);
  }
};

struct DynamicPaletteEntry {
  gfx::TextureHandle handle;
  u32 sourceRevision = 0;
  u32 tlutDataVersion = 0;
  uint64_t lastUsedFrame = 0;
};

struct CachedTextureEntry {
  gfx::TextureHandle handle;
  u32 texDataVersion = 0;
  u32 tlutObjId = 0;
  u32 tlutDataVersion = 0;
  uint64_t replacementId = 0;
  uint64_t lastUsedFrame = 0;
};

struct CachedTlutTextureEntry {
  gfx::TextureHandle handle;
  u32 tlutDataVersion = 0;
};

struct TlutObjectCache {
  CachedTlutTextureEntry tlutTexture;
  absl::flat_hash_map<DynamicPaletteKey, DynamicPaletteEntry> dynamicPaletteTextures;
  absl::flat_hash_set<u32> staticTextureUsers;
  uint64_t lastUsedFrame = 0;
};

struct TextureContentKey {
  XXH128_hash_t textureHash{};
  u32 width = 0;
  u32 height = 0;
  u32 format = 0;
  u32 mipCount = 0;
  XXH128_hash_t tlutHash{};
  u32 tlutFormat = 0;
  u16 tlutEntries = 0;

  bool operator==(const TextureContentKey& rhs) const noexcept {
    return textureHash.low64 == rhs.textureHash.low64 && textureHash.high64 == rhs.textureHash.high64 &&
           width == rhs.width && height == rhs.height && format == rhs.format && mipCount == rhs.mipCount &&
           tlutHash.low64 == rhs.tlutHash.low64 && tlutHash.high64 == rhs.tlutHash.high64 &&
           tlutFormat == rhs.tlutFormat && tlutEntries == rhs.tlutEntries;
  }

  template <typename H>
  friend H AbslHashValue(H h, const TextureContentKey& key) {
    return H::combine(std::move(h), key.textureHash.low64, key.textureHash.high64, key.width, key.height, key.format,
                      key.mipCount, key.tlutHash.low64, key.tlutHash.high64, key.tlutFormat, key.tlutEntries);
  }
};

constexpr size_t SourceKeyCacheMaxEntries = 16384;

struct SourceKeyCacheEntry {
  aurora::texture::TextureSourceKey sourceKey;
  uint32_t minTlutIndex = UINT32_MAX;
  uint32_t maxTlutIndex = 0;
};

struct SourceKeyCacheKey {
  XXH128_hash_t hash;

  bool operator==(const SourceKeyCacheKey& rhs) const noexcept {
    return hash.low64 == rhs.hash.low64 && hash.high64 == rhs.hash.high64;
  }

  template <typename H>
  friend H AbslHashValue(H h, const SourceKeyCacheKey& key) {
    return H::combine(std::move(h), key.hash.low64, key.hash.high64);
  }
};

absl::flat_hash_map<u32, CachedTextureEntry> s_textureObjectCaches;
absl::flat_hash_map<u32, TlutObjectCache> s_tlutObjectCaches;
absl::flat_hash_map<SourceKeyCacheKey, SourceKeyCacheEntry> s_sourceKeyCache;
absl::flat_hash_map<uint64_t, absl::flat_hash_set<u32>> s_replacementUsers;
TextureStats s_stats;
gfx::LruCache<TextureContentKey, gfx::TextureHandle> s_contentCache{
    {.bytes = texture::ContentCacheBudgetBytes},
    [](const gfx::TextureHandle&) { ++s_stats.evictions; },
};
void retire_copy_texture(const GXState::CopyTextureRef& copy);
gfx::LruCache<GXState::CopyTextureKey, GXState::CopyTextureRef> s_copyCache{
    gfx::RenderTextureCacheLimits,
    retire_copy_texture,
};
uint64_t s_frameCount = 0;
uint64_t s_bindGeneration = 1;
std::atomic<uint64_t> s_pendingInvalidations = 0;
std::atomic<uint64_t> s_pendingCacheClears = 0;

#if DEBUG
constexpr bool BuildSourceKeyForDebug = true;
#else
constexpr bool BuildSourceKeyForDebug = false;
#endif

constexpr uint32_t div_ceil(uint32_t value, uint32_t divisor) noexcept { return (value + divisor - 1) / divisor; }

// (patch 0065) Test-only stress switches: they make the cache sweeps and evictions that a long session reaches after hours
// happen in minutes. A picture must not change with any of them (tools/lostpics: same run, switches on and off, every picture hashed).
//   XD_TEX_STRESS_BUDGET_MB=<n>  content cache budget (default 128)   XD_TEX_STRESS_IDLE=<frames>  object cache idle limit (default 600)
//   XD_TEX_STRESS_SWEEP=<frames> sweep period (default 64)
uint64_t stress_value(const char* name, uint64_t fallback) {
  const char* v = std::getenv(name);
  return (v != nullptr && v[0] != 0) ? std::strtoull(v, nullptr, 10) : fallback;
}
uint64_t object_idle_frames() {
  static const uint64_t v = stress_value("XD_TEX_STRESS_IDLE", texture::ObjectCacheIdleFrames);
  return v;
}
uint64_t sweep_period() {
  static const uint64_t v = std::max<uint64_t>(1, stress_value("XD_TEX_STRESS_SWEEP", 64));
  return v;
}

void do_clear_static_texture_cache() noexcept {
  s_textureObjectCaches.clear();
  s_replacementUsers.clear();
  for (auto& [_, cache] : s_tlutObjectCaches) {
    cache.staticTextureUsers.clear();
  }
}

void apply_pending_invalidations() noexcept {
  const uint64_t pendingCacheClears = s_pendingCacheClears.exchange(0, std::memory_order_acq_rel);
  const uint64_t pendingInvalidations = s_pendingInvalidations.exchange(0, std::memory_order_acq_rel);
  if (pendingCacheClears != 0) {
    do_clear_static_texture_cache();
  }
  s_bindGeneration += pendingCacheClears + pendingInvalidations;
  if (s_bindGeneration == 0) {
    s_bindGeneration = 1;
  }
}

DynamicPaletteKey make_dynamic_palette_key(const GXTexObj_& obj, const GXState::CopyTextureRef& source) {
  return {
      .sourceIdentity = source.handle.get(),
      .width = obj.width(),
      .height = obj.height(),
      .format = obj.format(),
  };
}

void clear_texture_dependency(u32 texObjId, u32 tlutObjId, uint64_t replacementId) {
  if (texObjId == 0) {
    return;
  }
  if (tlutObjId != 0) {
    if (auto it = s_tlutObjectCaches.find(tlutObjId); it != s_tlutObjectCaches.end()) {
      it->second.staticTextureUsers.erase(texObjId);
      if (!it->second.tlutTexture.handle && it->second.dynamicPaletteTextures.empty() &&
          it->second.staticTextureUsers.empty()) {
        s_tlutObjectCaches.erase(it);
      }
    }
  }
  if (replacementId != 0) {
    if (auto it = s_replacementUsers.find(replacementId); it != s_replacementUsers.end()) {
      it->second.erase(texObjId);
      if (it->second.empty()) {
        s_replacementUsers.erase(it);
      }
    }
  }
}

void clear_texture_dependency(u32 texObjId, const CachedTextureEntry& entry) {
  clear_texture_dependency(texObjId, entry.tlutObjId, entry.replacementId);
}

void store_cached_texture(const GXTexObj_& obj, gfx::TextureHandle handle, u32 tlutObjId = 0, u32 tlutDataVersion = 0,
                          uint64_t replacementId = 0) {
  if (obj.texObjId == 0) {
    return;
  }

  auto& entry = s_textureObjectCaches[obj.texObjId];
  if (entry.tlutObjId != tlutObjId || entry.replacementId != replacementId) {
    clear_texture_dependency(obj.texObjId, entry);
  }

  entry.handle = std::move(handle);
  entry.texDataVersion = obj.texDataVersion;
  entry.tlutObjId = tlutObjId;
  entry.tlutDataVersion = tlutDataVersion;
  entry.replacementId = replacementId;
  entry.lastUsedFrame = s_frameCount;

  if (tlutObjId != 0) {
    auto& cache = s_tlutObjectCaches[tlutObjId];
    cache.staticTextureUsers.insert(obj.texObjId);
    cache.lastUsedFrame = s_frameCount;
  }
  if (replacementId != 0) {
    s_replacementUsers[replacementId].insert(obj.texObjId);
  }
}

gfx::TextureHandle find_content_texture(const TextureContentKey& key) {
  if (const auto* handle = s_contentCache.find(key)) {
    ++s_stats.contentHits;
    return *handle;
  }
  return {};
}

uint64_t texture_handle_size(const gfx::TextureHandle& handle) noexcept {
  if (!handle) {
    return 0;
  }
  return gfx::calc_texture_size(handle->format, handle->size.width, handle->size.height, handle->mipCount);
}

void update_cache_stats() {
  s_stats.contentCacheBytes = s_contentCache.cached_bytes();
  s_stats.contentCacheEntries = s_contentCache.cached_count();
  s_stats.copyCacheBytes = s_copyCache.cached_bytes();
  s_stats.copyCacheEntries = s_copyCache.cached_count();
  s_stats.currentCopyBytes = s_copyCache.pinned_bytes();
}

void retire_copy_texture(const GXState::CopyTextureRef& copy) {
  for (auto& [_, cache] : s_tlutObjectCaches) {
    absl::erase_if(cache.dynamicPaletteTextures,
                   [&](const auto& entry) { return entry.first.sourceIdentity == copy.handle.get(); });
  }
  ++s_stats.copyCacheEvictions;
}

void cache_content_texture(TextureContentKey key, const gfx::TextureHandle& handle) {
  const uint64_t bytes = texture_handle_size(handle);
  if (bytes == 0 || bytes > s_contentCache.budget()) {
    return;
  }
  s_contentCache.insert(std::move(key), handle, bytes);
  update_cache_stats();
}

struct TextureKeys {
  TextureContentKey contentKey;
  std::optional<aurora::texture::TextureSourceKey> sourceKey;
};

// (patch 0060) The contents hash of a texture (or palette) is kept for the rest of the batch being decoded: the
// game's memory cannot change meanwhile (see command_processor.cpp's array hash memo, patch 0042), and the game
// makes a new texture object for most uses, so one texture was read in full again at each draw that names it.
// A new batch asks again: nothing is assumed about memory between batches. fifo::batch_epoch() is 0 outside a
// batch (then the memo is not used). XD_GX_TEXMEMO=0 turns it off.
struct SourceHashMemo {
  const void* data = nullptr;
  size_t bytes = 0;
  uint64_t epoch = 0;
  XXH128_hash_t hash{};
};
std::array<SourceHashMemo, 256> s_sourceHashMemos;

// (patch 0064) Hash on write (lib/gx/mem_dirty.hpp): the contents hash of a texture / palette is kept for the next pictures
// as long as no write to its memory was announced (cache flushes, disc reads, ARAM copies, the movie decoder,
// GXInvalidateTexAll). XD_TEX_DIRTY=0 reads every texture's bytes for the hash again (the old way), =verify does that
// anyway and reports each texture whose bytes changed with no announcement ("[texdirty] MISS ...").
enum class DirtyMode { Off, On, Verify };
DirtyMode dirty_mode() {
  static const DirtyMode mode = [] {
    const char* v = std::getenv("XD_TEX_DIRTY");
    if (v == nullptr) {
      return DirtyMode::On; // (default on: PERFORMANCE.md section 17; XD_TEX_DIRTY=0 = the old way)
    }
    if (std::strcmp(v, "verify") == 0) {
      return DirtyMode::Verify;
    }
    return v[0] == '0' ? DirtyMode::Off : DirtyMode::On;
  }();
  return mode;
}

struct SourceRangeKey {
  const void* data;
  size_t bytes;
  bool operator==(const SourceRangeKey& o) const noexcept { return data == o.data && bytes == o.bytes; }
  template <typename H>
  friend H AbslHashValue(H h, const SourceRangeKey& k) {
    return H::combine(std::move(h), k.data, k.bytes);
  }
};
struct SourceRangeEntry {
  XXH128_hash_t hash{};
  uint64_t stamp = 0;        // memdirty::now() taken before the bytes were hashed
  std::vector<uint8_t> copy; // (verify mode only) the bytes that were hashed
};
absl::flat_hash_map<SourceRangeKey, SourceRangeEntry> s_sourceRanges;
uint64_t s_verifyMisses = 0, s_verifyChecked = 0, s_verifyFalseDirty = 0;
uint64_t s_dirtyByTag[16] = {};

// (verify mode) a line to stderr and, with XD_TEX_DIRTY_LOG=<file>, appended to that file (a check set runs many programs)
void texdirty_log(const char* fmt, ...) {
  char buf[1400];
  va_list ap;
  va_start(ap, fmt);
  std::vsnprintf(buf, sizeof buf, fmt, ap);
  va_end(ap);
  std::fputs(buf, stderr);
  if (const char* path = std::getenv("XD_TEX_DIRTY_LOG"); path != nullptr && path[0] != 0) {
    if (std::FILE* f = std::fopen(path, "a")) {
      const char* label = std::getenv("XD_RUN_LABEL");
      std::fprintf(f, "%s%s", label != nullptr ? label : "", label != nullptr ? " " : "");
      std::fputs(buf, f);
      std::fclose(f);
    }
  }
}

const char* writer_name(uint8_t tag) {
  switch (tag) {
  case 1: return "cache flush";
  case 2: return "cache flush (no sync)";
  case 3: return "cache invalidate";
  case 4: return "DCZeroRange";
  case 5: return "locked cache";
  case 6: return "disc read";
  case 7: return "ARAM copy";
  case 8: return "movie decoder";
  case 9: return "GXInvalidateTexAll";
  case 10: return "port code";
  default: return "none";
  }
}

XXH128_hash_t hash_source_bytes_raw(const void* data, size_t bytes) {
  const bool stats = perf::stats_on();
  const uint64_t t0 = stats ? perf::now_ns() : 0;
  const XXH128_hash_t hash = aurora::xxh3_128(data, bytes);
  if (stats) {
    perf::g.texNs += perf::now_ns() - t0;
    ++perf::g.texCalls;
    perf::g.texBytes += bytes;
    // (what a write watch could skip: the same address and size with the same bytes as the last time it was read)
    static std::map<std::pair<const void*, size_t>, XXH128_hash_t> seen;
    auto [it, fresh] = seen.try_emplace({data, bytes}, hash);
    if (fresh) {
      ++perf::g.texNew;
    } else if (it->second.low64 == hash.low64 && it->second.high64 == hash.high64) {
      ++perf::g.texSameAsBefore;
      perf::g.texSameBytes += bytes;
    } else {
      ++perf::g.texChanged;
      it->second = hash;
    }
  }
  return hash;
}

// The hash of the bytes at `data`, from the dirty tracking when it can be trusted, else read from memory.
XXH128_hash_t hash_source_bytes_tracked(const void* data, size_t bytes) {
  const DirtyMode mode = dirty_mode();
  if (mode == DirtyMode::Off || !memdirty::tracked(data, bytes)) {
    return hash_source_bytes_raw(data, bytes);
  }
  const bool stats = perf::stats_on();
  auto it = s_sourceRanges.find(SourceRangeKey{data, bytes});
  if (it != s_sourceRanges.end()) {
    auto& e = it->second;
    const bool clean = memdirty::clean_since(data, bytes, e.stamp);
    if (clean && mode == DirtyMode::On) {
      if (stats) {
        ++perf::g.texDirtySkipped;
        perf::g.texDirtySkippedBytes += bytes;
      }
      return e.hash;
    }
    const uint64_t stamp = memdirty::now();
    const XXH128_hash_t hash = hash_source_bytes_raw(data, bytes);
    const bool same = hash.low64 == e.hash.low64 && hash.high64 == e.hash.high64;
    if (mode == DirtyMode::Verify) {
      ++s_verifyChecked;
      if (clean && !same) {
        ++s_verifyMisses;
        size_t at = 0;
        const auto* now = static_cast<const uint8_t*>(data);
        while (at < e.copy.size() && at < bytes && now[at] == e.copy[at]) {
          ++at;
        }
        uint8_t tag = 0;
        const uint64_t newest = memdirty::newest_mark(data, bytes, &tag);
        if (s_verifyMisses <= 200) {
          texdirty_log(
                       "[texdirty] MISS #%llu frame %llu addr %p (offset 0x%zx) bytes %zu: changed with no mark; first different byte at +0x%zx "
                       "(was %02x now %02x); last mark on the range: stamp %llu by %s (entry stamp %llu, now %llu)\n",
                       static_cast<unsigned long long>(s_verifyMisses), static_cast<unsigned long long>(s_frameCount), data,
                       memdirty::offset_of(data), bytes, at, at < e.copy.size() ? e.copy[at] : 0, at < bytes ? now[at] : 0,
                       static_cast<unsigned long long>(newest), writer_name(tag), static_cast<unsigned long long>(e.stamp),
                       static_cast<unsigned long long>(stamp));
        }
      } else if (!clean && same) {
        ++s_verifyFalseDirty;
        uint8_t tag = 0;
        memdirty::newest_mark(data, bytes, &tag);
        ++s_dirtyByTag[tag & 15];
      }
      e.copy.assign(static_cast<const uint8_t*>(data), static_cast<const uint8_t*>(data) + bytes);
    } else if (stats) {
      ++perf::g.texDirtyRehash;
      if (same) {
        ++perf::g.texDirtyRehashSame;
      }
    }
    e.hash = hash;
    e.stamp = stamp;
    return hash;
  }
  if (s_sourceRanges.size() >= 16384) {
    s_sourceRanges.clear();
  }
  const uint64_t stamp = memdirty::now();
  const XXH128_hash_t hash = hash_source_bytes_raw(data, bytes);
  auto& e = s_sourceRanges[SourceRangeKey{data, bytes}];
  e.hash = hash;
  e.stamp = stamp;
  if (mode == DirtyMode::Verify) {
    e.copy.assign(static_cast<const uint8_t*>(data), static_cast<const uint8_t*>(data) + bytes);
  }
  return hash;
}

XXH128_hash_t hash_source_bytes(const void* data, size_t bytes) {
  static const bool memoOn = perf::option("XD_GX_TEXMEMO");
  const uint64_t epoch = memoOn ? fifo::batch_epoch() : 0;
  SourceHashMemo* memo = nullptr;
  if (epoch != 0) {
    const auto slot = static_cast<size_t>((reinterpret_cast<uintptr_t>(data) >> 5) ^ bytes ^ (bytes >> 9)) & 255;
    memo = &s_sourceHashMemos[slot];
    if (memo->epoch == epoch && memo->data == data && memo->bytes == bytes) {
      if (perf::stats_on()) {
        ++perf::g.texMemoHits;
        perf::g.texMemoBytes += bytes;
      }
      return memo->hash;
    }
  }
  const XXH128_hash_t hash = hash_source_bytes_tracked(data, bytes);
  if (memo != nullptr) {
    *memo = {data, bytes, epoch, hash};
  }
  return hash;
}

TextureKeys hash_texture_source(const GXTexObj_& obj, const GXTlutObj_* tlut, bool buildSourceKey) {
  ZoneScoped;
  const size_t textureBytes = texture::texture_source_size(obj.format(), obj.width(), obj.height(), obj.mip_count());
  CHECK(obj.has_data() && textureBytes != 0, "invalid texture source for content hash");

  TextureKeys keys;
  keys.contentKey = {
      .textureHash = hash_source_bytes(obj.data, textureBytes),
      .width = obj.width(),
      .height = obj.height(),
      .format = obj.format(),
      .mipCount = obj.mip_count(),
  };
  s_stats.hashedBytes += textureBytes;

  uint32_t minTlutIndex = UINT32_MAX;
  uint32_t maxTlutIndex = 0;
  if (buildSourceKey) {
    if (const auto it = s_sourceKeyCache.find(SourceKeyCacheKey{keys.contentKey.textureHash});
        it != s_sourceKeyCache.end()) {
      keys.sourceKey = it->second.sourceKey;
      minTlutIndex = it->second.minTlutIndex;
      maxTlutIndex = it->second.maxTlutIndex;
      buildSourceKey = false;
    }
  }
  if (buildSourceKey) {
    const size_t baseBytes = texture::texture_source_size(obj.format(), obj.width(), obj.height(), 1);
    keys.sourceKey = aurora::texture::TextureSourceKey{
        .textureHash = XXH64(obj.data, baseBytes, 0),
        .width = obj.width(),
        .height = obj.height(),
        .format = obj.format(),
        .hasTlut = is_palette_format(obj.format()),
    };

    const auto* textureData = static_cast<const uint8_t*>(obj.data);
    switch (obj.format()) {
    case GX_TF_C4:
      for (size_t i = 0; i < baseBytes; ++i) {
        minTlutIndex = std::min(
            {minTlutIndex, static_cast<uint32_t>(textureData[i] & 0xf), static_cast<uint32_t>(textureData[i] >> 4)});
        maxTlutIndex = std::max(
            {maxTlutIndex, static_cast<uint32_t>(textureData[i] & 0xf), static_cast<uint32_t>(textureData[i] >> 4)});
      }
      break;
    case GX_TF_C8:
      for (size_t i = 0; i < baseBytes; ++i) {
        minTlutIndex = std::min(minTlutIndex, static_cast<uint32_t>(textureData[i]));
        maxTlutIndex = std::max(maxTlutIndex, static_cast<uint32_t>(textureData[i]));
      }
      break;
    case GX_TF_C14X2:
      for (size_t i = 0; i + sizeof(uint16_t) <= baseBytes; i += sizeof(uint16_t)) {
        uint16_t value = 0;
        std::memcpy(&value, textureData + i, sizeof(value));
        const uint32_t index = bswap(value) & 0x3fff;
        minTlutIndex = std::min(minTlutIndex, index);
        maxTlutIndex = std::max(maxTlutIndex, index);
      }
      break;
    default:
      break;
    }

    if (s_sourceKeyCache.size() >= SourceKeyCacheMaxEntries) {
      s_sourceKeyCache.clear();
    }
    s_sourceKeyCache.emplace(SourceKeyCacheKey{keys.contentKey.textureHash},
                             SourceKeyCacheEntry{*keys.sourceKey, minTlutIndex, maxTlutIndex});
  }

  if (tlut != nullptr) {
    const size_t tlutBytes = texture::tlut_source_size(tlut->numEntries);
    CHECK(tlut->data != nullptr && tlutBytes != 0, "invalid TLUT source for content hash");
    keys.contentKey.tlutHash = hash_source_bytes(tlut->data, tlutBytes);
    keys.contentKey.tlutFormat = static_cast<u32>(tlut->format);
    keys.contentKey.tlutEntries = tlut->numEntries;
    s_stats.hashedBytes += tlutBytes;

    if (keys.sourceKey.has_value() && minTlutIndex != UINT32_MAX) {
      const size_t tlutOffset = static_cast<size_t>(minTlutIndex) * sizeof(uint16_t);
      const size_t referencedBytes = static_cast<size_t>(maxTlutIndex + 1 - minTlutIndex) * sizeof(uint16_t);
      if (tlutOffset + referencedBytes <= tlutBytes) {
        const auto* tlutData = static_cast<const uint8_t*>(tlut->data);
        keys.sourceKey->tlutHash = XXH64(tlutData + tlutOffset, referencedBytes, 0);
      }
    }
  }
  return keys;
}

gfx::TextureHandle get_tlut_texture(const GXTlutObj_& tlut) {
  if (tlut.tlutObjId != 0) {
    auto& cache = s_tlutObjectCaches[tlut.tlutObjId];
    cache.lastUsedFrame = s_frameCount;
    if (cache.tlutTexture.handle && cache.tlutTexture.tlutDataVersion == tlut.tlutDataVersion) {
      return cache.tlutTexture.handle;
    }
    cache.dynamicPaletteTextures.clear();
    for (const u32 texObjId : cache.staticTextureUsers) {
      if (const auto textureIt = s_textureObjectCaches.find(texObjId); textureIt != s_textureObjectCaches.end()) {
        const uint64_t replacementId = textureIt->second.replacementId;
        s_textureObjectCaches.erase(textureIt);
        clear_texture_dependency(texObjId, 0, replacementId);
      }
    }
    cache.staticTextureUsers.clear();
  }

  const size_t sourceBytes = texture::tlut_source_size(tlut.numEntries);
  const auto handle = gfx::new_static_texture_2d(tlut.numEntries, 1, 1, gfx::tlut_texture_format(tlut.format),
                                                 {static_cast<const u8*>(tlut.data), sourceBytes}, true, "Loaded TLUT");
  if (tlut.tlutObjId != 0) {
    auto& cache = s_tlutObjectCaches[tlut.tlutObjId];
    cache.tlutTexture.handle = handle;
    cache.tlutTexture.tlutDataVersion = tlut.tlutDataVersion;
    cache.lastUsedFrame = s_frameCount;
  }
  return handle;
}

gfx::TextureHandle resolve_dynamic_palette_texture(const GXTexObj_& obj, const GXState::CopyTextureRef& source,
                                                   const GXTlutObj_& tlut) {
  ZoneScoped;

  const auto tlutHandle = get_tlut_texture(tlut);
  auto& tlutCache = s_tlutObjectCaches[tlut.tlutObjId];
  tlutCache.lastUsedFrame = s_frameCount;
  auto& entry = tlutCache.dynamicPaletteTextures[make_dynamic_palette_key(obj, source)];
  entry.lastUsedFrame = s_frameCount;
  if (!entry.handle) {
    // Use source size instead of target (logical) size.
    entry.handle = gfx::new_conv_texture(source.handle->size.width, source.handle->size.height, GX_TF_RGBA8,
                                         "GX Dynamic Palette Texture");
  }
  if (entry.sourceRevision != source.revision || entry.tlutDataVersion != tlut.tlutDataVersion) {
    gfx::queue_palette_conv({
        .variant = obj.format() == GX_TF_C4 ? gfx::tex_palette_conv::Variant::FromFloat4
                                            : gfx::tex_palette_conv::Variant::FromFloat8,
        .src = source.handle,
        .dst = entry.handle,
        .tlut = tlutHandle,
    });
    entry.sourceRevision = source.revision;
    entry.tlutDataVersion = tlut.tlutDataVersion;
  }
  return entry.handle;
}

u32 resolved_format_for_handle(const gfx::TextureHandle& handle) {
  if (!handle) {
    return GX_TF_RGBA8;
  }
  if (handle->gxFormat != gfx::InvalidTextureFormat) {
    return handle->gxFormat;
  }
  return GX_TF_RGBA8_PC;
}

void touch_bound_texture(const GXTexObj_& obj) {
  if (auto it = s_textureObjectCaches.find(obj.texObjId); it != s_textureObjectCaches.end()) {
    it->second.lastUsedFrame = s_frameCount;
    if (it->second.tlutObjId != 0) {
      if (auto tlutIt = s_tlutObjectCaches.find(it->second.tlutObjId); tlutIt != s_tlutObjectCaches.end()) {
        tlutIt->second.lastUsedFrame = s_frameCount;
      }
    }
  }

  if (!is_palette_format(obj.format()) || obj.tlut >= g_gxState.loadedTluts.size()) {
    return;
  }
  const auto copyIt = g_gxState.copyTextures.find(obj.data);
  if (copyIt == g_gxState.copyTextures.end()) {
    return;
  }
  const auto& tlut = g_gxState.loadedTluts[obj.tlut];
  if (auto tlutIt = s_tlutObjectCaches.find(tlut.tlutObjId); tlutIt != s_tlutObjectCaches.end()) {
    tlutIt->second.lastUsedFrame = s_frameCount;
    if (auto dynamicIt = tlutIt->second.dynamicPaletteTextures.find(make_dynamic_palette_key(obj, copyIt->second));
        dynamicIt != tlutIt->second.dynamicPaletteTextures.end()) {
      dynamicIt->second.lastUsedFrame = s_frameCount;
    }
  }
}

void sweep_object_caches() {
  const auto expired = [](uint64_t lastUsedFrame) {
    return s_frameCount > lastUsedFrame && s_frameCount - lastUsedFrame > object_idle_frames();
  };

  for (auto it = s_textureObjectCaches.begin(); it != s_textureObjectCaches.end();) {
    if (expired(it->second.lastUsedFrame)) {
      const u32 texObjId = it->first;
      const CachedTextureEntry entry = it->second;
      s_textureObjectCaches.erase(it++);
      clear_texture_dependency(texObjId, entry);
    } else {
      ++it;
    }
  }

  for (auto cacheIt = s_tlutObjectCaches.begin(); cacheIt != s_tlutObjectCaches.end();) {
    auto& cache = cacheIt->second;
    for (auto it = cache.dynamicPaletteTextures.begin(); it != cache.dynamicPaletteTextures.end();) {
      if (expired(it->second.lastUsedFrame)) {
        cache.dynamicPaletteTextures.erase(it++);
      } else {
        ++it;
      }
    }
    if (expired(cache.lastUsedFrame) && cache.staticTextureUsers.empty() && cache.dynamicPaletteTextures.empty()) {
      s_tlutObjectCaches.erase(cacheIt++);
    } else {
      ++cacheIt;
    }
  }
}

bool use_replacement(std::optional<gfx::texture_replacement::ReplacementResult> replacement, gfx::TextureHandle& handle,
                     uint64_t& replacementId) noexcept {
  if (!replacement.has_value()) {
    return false;
  }
  handle = std::move(replacement->handle);
  replacementId = replacement->id;
  if (handle) {
    ++s_stats.replacementHits;
  }
  return true;
}

// ---------------------------------------------------------------------------------------------------------------------
// (patch 0065) Which texture is which: a note per texture made (address, format, size, contents hash, TLUT), the textures
// every draw of the last picture sampled (written into F10's textures.txt: numbers and hashes only, never pixels), and a
// self-check for tests (XD_TEX_AUDIT=1): at every use the bytes in memory are hashed again, without the memo and without
// the hash-on-write skip, and compared with the hash the cached picture was made from. A difference means the cache hands
// out a picture that no longer matches the game's memory ("STALE"), a difference between the hash and the upload at
// creation means the bytes changed while being read ("TORN"). Costs a second read of every texture used: tests only.
// ---------------------------------------------------------------------------------------------------------------------
enum PathKind : uint8_t { PathNone = 0, PathObject = 1, PathContent = 2, PathNew = 3, PathReplacement = 4, PathBound = 5, PathCopy = 6 };
const char* path_name(uint8_t p) {
  switch (p) {
  case PathObject: return "object-cache";
  case PathContent: return "content-cache";
  case PathNew: return "new";
  case PathReplacement: return "replacement";
  case PathBound: return "still-bound";
  case PathCopy: return "efb-copy";
  default: return "?";
  }
}

struct TexInfo {
  const void* addr = nullptr;
  size_t bytes = 0;
  u32 width = 0, height = 0, format = 0, mips = 0;
  XXH128_hash_t hash{};
  const void* tlutAddr = nullptr;
  u32 tlutEntries = 0, tlutFormat = 0;
  XXH128_hash_t tlutHash{};
  uint64_t createdFrame = 0;
  u32 texObjId = 0;
  bool hasTlut = false;
};
absl::flat_hash_map<const void*, TexInfo> s_texInfo; // by the picture's handle (decoder thread only)
uint8_t s_lastPath = PathNone;

bool audit_on() {
  static const bool on = [] {
    const char* v = std::getenv("XD_TEX_AUDIT");
    return v != nullptr && v[0] != '0';
  }();
  return on;
}

struct PicTex {
  TexInfo info;
  bool known = false;
  uint8_t path = PathNone;
  u32 slot = 0;
  const void* handle = nullptr;
  u32 width = 0, height = 0, handleFormat = 0;
  uint64_t seenFrame = 0;
};
struct AuditFail {
  const char* kind = "";
  uint8_t path = PathNone;
  TexInfo info;
  XXH128_hash_t now{};
  const void* addr = nullptr;
  uint64_t frame = 0;
  bool tlutPart = false;
};
std::mutex s_reportMutex;
std::vector<PicTex> s_curPic, s_lastPic;
std::vector<AuditFail> s_failRing; // the newest 64
uint64_t s_auditChecks = 0, s_auditStale = 0, s_auditTorn = 0;

void audit_log(const AuditFail& f) {
  std::fprintf(stderr,
               "[texaudit] %s%s frame %llu path %s addr %p (mem offset 0x%zx) %ux%u fmt %u mips %u bytes %zu: made from hash %016llx%016llx at frame %llu, "
               "memory now %016llx%016llx\n",
               f.kind, f.tlutPart ? " (palette)" : "", static_cast<unsigned long long>(f.frame), path_name(f.path), f.addr,
               memdirty::offset_of(f.addr), f.info.width, f.info.height, f.info.format, f.info.mips, f.info.bytes,
               static_cast<unsigned long long>(f.info.hash.high64), static_cast<unsigned long long>(f.info.hash.low64),
               static_cast<unsigned long long>(f.info.createdFrame), static_cast<unsigned long long>(f.now.high64),
               static_cast<unsigned long long>(f.now.low64));
}

void audit_fail(const char* kind, uint8_t path, const TexInfo& info, XXH128_hash_t now, const void* addr, bool tlutPart) {
  AuditFail f{kind, path, info, now, addr, s_frameCount, tlutPart};
  if (kind[0] == 'S') {
    ++s_auditStale;
  } else {
    ++s_auditTorn;
  }
  if (s_auditStale + s_auditTorn <= 400) {
    audit_log(f);
  }
  std::lock_guard lock{s_reportMutex};
  if (s_failRing.size() >= 64) {
    s_failRing.erase(s_failRing.begin());
  }
  s_failRing.push_back(f);
}

bool same_hash(const XXH128_hash_t& a, const XXH128_hash_t& b) noexcept { return a.low64 == b.low64 && a.high64 == b.high64; }

TexInfo make_info(const GXTexObj_& obj, const GXTlutObj_* tlut, const TextureKeys& keys) {
  TexInfo i;
  i.addr = obj.data;
  i.bytes = texture::texture_source_size(obj.format(), obj.width(), obj.height(), obj.mip_count());
  i.width = obj.width();
  i.height = obj.height();
  i.format = obj.format();
  i.mips = obj.mip_count();
  i.hash = keys.contentKey.textureHash;
  i.createdFrame = s_frameCount;
  i.texObjId = obj.texObjId;
  if (tlut != nullptr) {
    i.hasTlut = true;
    i.tlutAddr = tlut->data;
    i.tlutEntries = tlut->numEntries;
    i.tlutFormat = static_cast<u32>(tlut->format);
    i.tlutHash = keys.contentKey.tlutHash;
  }
  return i;
}

void note_texture(const gfx::TextureHandle& handle, const TexInfo& info) {
  if (!handle) {
    return;
  }
  if (s_texInfo.size() >= 20000) {
    s_texInfo.clear();
  }
  s_texInfo[handle.get()] = info;
}

// Check what the cache handed out against the memory now (XD_TEX_AUDIT=1).
void audit_use(const GXTexObj_& obj, const GXTlutObj_* tlut, const gfx::TextureHandle& handle, uint8_t path) {
  if (!audit_on() || !handle || path == PathReplacement) {
    return;
  }
  const auto it = s_texInfo.find(handle.get());
  if (it == s_texInfo.end()) {
    return;
  }
  const TexInfo& info = it->second;
  ++s_auditChecks;
  if (info.width != obj.width() || info.height != obj.height() || info.format != obj.format()) {
    audit_fail("STALE-SHAPE", path, info, {}, obj.data, false);
    return;
  }
  const size_t bytes = texture::texture_source_size(obj.format(), obj.width(), obj.height(), obj.mip_count());
  const XXH128_hash_t now = aurora::xxh3_128(obj.data, bytes);
  if (!same_hash(now, info.hash)) {
    audit_fail("STALE", path, info, now, obj.data, false);
  }
  if (tlut != nullptr && info.hasTlut) {
    const XXH128_hash_t tnow = aurora::xxh3_128(tlut->data, texture::tlut_source_size(tlut->numEntries));
    if (!same_hash(tnow, info.tlutHash)) {
      audit_fail("STALE", path, info, tnow, tlut->data, true);
    }
  }
}

// Right after a picture was made from the bytes: were they still the ones that were hashed?
void audit_made(const GXTexObj_& obj, const GXTlutObj_* tlut, const gfx::TextureHandle& handle, const TexInfo& info) {
  if (!audit_on() || !handle) {
    return;
  }
  ++s_auditChecks;
  const XXH128_hash_t now = aurora::xxh3_128(obj.data, info.bytes);
  if (!same_hash(now, info.hash)) {
    audit_fail("TORN", PathNew, info, now, obj.data, false);
  }
  if (tlut != nullptr) {
    const XXH128_hash_t tnow = aurora::xxh3_128(tlut->data, texture::tlut_source_size(tlut->numEntries));
    if (!same_hash(tnow, info.tlutHash)) {
      audit_fail("TORN", PathNew, info, tnow, tlut->data, true);
    }
  }
}

void note_sampled(u32 slot, const GXTexObj_& obj, const gfx::TextureHandle& handle, uint8_t path) {
  if (!handle) {
    return;
  }
  PicTex t;
  t.handle = handle.get();
  t.slot = slot;
  t.path = path;
  t.width = handle->size.width;
  t.height = handle->size.height;
  t.handleFormat = handle->gxFormat;
  t.seenFrame = s_frameCount;
  if (const auto it = s_texInfo.find(handle.get()); it != s_texInfo.end()) {
    t.info = it->second;
    t.known = true;
  } else {
    t.info.addr = obj.data;
    t.info.texObjId = obj.texObjId;
  }
  std::lock_guard lock{s_reportMutex};
  if (s_curPic.size() < 600) {
    for (const auto& e : s_curPic) {
      if (e.handle == t.handle && e.slot == t.slot) {
        return;
      }
    }
    s_curPic.push_back(std::move(t));
  }
}

// (patch 0072) Live sources (aurora::texture::set_live_source): a picture the program makes from a game texture's bytes,
// drawn in its place. Registry under a lock (set from any thread); the made pictures are kept per source by content
// hash on the resolving thread only (a few: a texture the game rewrites every frame comes back to earlier states).
struct LiveEntry {
  const void* data = nullptr;
  aurora::texture::LiveSource source;
};
std::mutex s_liveMutex;
std::vector<LiveEntry> s_liveSources;
std::atomic<uint32_t> s_liveCount{0};
std::atomic<uint64_t> s_liveGeneration{1};
struct LiveMade {
  const void* data = nullptr;
  TextureContentKey key;
  gfx::TextureHandle handle;
  uint64_t lastUsed = 0;
};
std::vector<LiveMade> s_liveMade; // resolving thread only
uint64_t s_liveSeenGeneration = 0, s_liveTick = 0;
constexpr size_t LiveKeepPerSource = 6;
} // namespace

const TextureStats& texture_stats() noexcept { return s_stats; }

namespace texture {
GXState::CopyTextureRef resolve_copy_texture(const GXState::CopyTextureKey& key) noexcept {
  ZoneScoped;
  auto* copy = s_copyCache.pin(key);
  auto& current = g_gxState.copyTextures[key.dest];
  if (current && current.key != key) {
    s_copyCache.unpin(current.key);
  }
  if (copy) {
    ++s_stats.copyCacheHits;
  } else {
    auto handle = gfx::tex_copy_conv::needs_conversion(key.format)
                      ? gfx::new_conv_texture(key.width, key.height, key.format, "Copy Conv Texture")
                      : gfx::new_render_texture(key.width, key.height, GX_TF_RGBA8, "Resolved Texture");
    const uint64_t bytes = texture_handle_size(handle);
    copy = &s_copyCache.insert_pinned(key, {.handle = std::move(handle), .key = key}, bytes);
    ++s_stats.copyCacheMisses;
  }
  ++copy->revision;
  current = *copy;
  update_cache_stats();
  invalidate_bindings();
  return current;
}

size_t texture_source_size(u32 format, u32 width, u32 height, u32 mipCount) noexcept {
  if (width == 0 || height == 0 || mipCount == 0) {
    return 0;
  }

  uint64_t total = 0;
  for (u32 mip = 0; mip < mipCount; ++mip) {
    const uint64_t mipWidth = std::max(width >> mip, 1u);
    const uint64_t mipHeight = std::max(height >> mip, 1u);
    switch (format) {
    case GX_TF_R8_PC:
      total += mipWidth * mipHeight;
      break;
    case GX_TF_RG8_PC:
      total += mipWidth * mipHeight * 2;
      break;
    case GX_TF_RGBA8_PC:
      total += mipWidth * mipHeight * 4;
      break;
    case GX_TF_BC1_PC:
      total += div_ceil(static_cast<u32>(mipWidth), 4) * div_ceil(static_cast<u32>(mipHeight), 4) * 8;
      break;
    case GX_TF_I4:
    case GX_TF_C4:
    case GX_TF_CMPR:
      total += div_ceil(static_cast<u32>(mipWidth), 8) * div_ceil(static_cast<u32>(mipHeight), 8) * 32;
      break;
    case GX_TF_I8:
    case GX_TF_IA4:
    case GX_TF_C8:
      total += div_ceil(static_cast<u32>(mipWidth), 8) * div_ceil(static_cast<u32>(mipHeight), 4) * 32;
      break;
    case GX_TF_IA8:
    case GX_TF_RGB565:
    case GX_TF_RGB5A3:
    case GX_TF_C14X2:
      total += div_ceil(static_cast<u32>(mipWidth), 4) * div_ceil(static_cast<u32>(mipHeight), 4) * 32;
      break;
    case GX_TF_RGBA8:
      total += div_ceil(static_cast<u32>(mipWidth), 4) * div_ceil(static_cast<u32>(mipHeight), 4) * 64;
      break;
    default:
      return 0;
    }
  }
  CHECK(total <= SIZE_MAX, "texture source size overflow");
  return static_cast<size_t>(total);
}

size_t tlut_source_size(u16 numEntries) noexcept { return static_cast<size_t>(numEntries) * sizeof(u16); }

void invalidate_bindings() noexcept { s_pendingInvalidations.fetch_add(1, std::memory_order_release); }

uint64_t current_bind_generation() noexcept {
  apply_pending_invalidations();
  return s_bindGeneration;
}

void invalidate_replacement(uint64_t replacementId) noexcept {
  const auto users = s_replacementUsers.find(replacementId);
  if (users == s_replacementUsers.end()) {
    return;
  }

  auto texObjIds = std::move(users->second);
  s_replacementUsers.erase(users);
  for (const u32 texObjId : texObjIds) {
    const auto it = s_textureObjectCaches.find(texObjId);
    if (it == s_textureObjectCaches.end()) {
      continue;
    }
    const CachedTextureEntry entry = it->second;
    s_textureObjectCaches.erase(it);
    clear_texture_dependency(texObjId, entry.tlutObjId, 0);
  }
}

// (patch 0072) The live source's picture for this texture, or none (then the texture is resolved as always).
gfx::TextureHandle resolve_live_texture(const GXTexObj_& obj) {
  LiveEntry entry;
  {
    std::lock_guard lk(s_liveMutex);
    for (const LiveEntry& e : s_liveSources) {
      if (e.data == obj.data) {
        entry = e;
        break;
      }
    }
  }
  const uint64_t generation = s_liveGeneration.load(std::memory_order_acquire);
  if (generation != s_liveSeenGeneration) {
    s_liveMade.clear();
    s_liveSeenGeneration = generation;
  }
  if (entry.source.make == nullptr || !obj.has_data() || obj.mip_count() != 1) {
    return {};
  }
  const TextureKeys keys = hash_texture_source(obj, nullptr, false);
  ++s_liveTick;
  size_t count = 0, oldest = SIZE_MAX;
  for (size_t i = 0; i < s_liveMade.size(); ++i) {
    LiveMade& m = s_liveMade[i];
    if (m.data != obj.data) {
      continue;
    }
    if (m.key == keys.contentKey) {
      m.lastUsed = s_liveTick;
      return m.handle;
    }
    ++count;
    if (oldest == SIZE_MAX || m.lastUsed < s_liveMade[oldest].lastUsed) {
      oldest = i;
    }
  }
  std::vector<uint8_t> out;
  uint32_t outW = 0, outH = 0, outFormat = 0;
  if (!entry.source.make(entry.source.userData, obj.data, obj.width(), obj.height(), obj.format(), out, outW, outH,
                         outFormat) ||
      outW == 0 || outH == 0 || (outFormat != GX_TF_R8_PC && outFormat != GX_TF_RGBA8_PC) ||
      out.size() < static_cast<size_t>(outW) * outH * (outFormat == GX_TF_R8_PC ? 1 : 4)) {
    return {};
  }
  gfx::TextureHandle handle =
      gfx::new_static_texture_2d(outW, outH, 1, outFormat, {out.data(), out.size()}, false, "Live Texture");
  ++s_stats.misses;
  s_stats.uploadBytes += texture_handle_size(handle);
  if (count >= LiveKeepPerSource && oldest != SIZE_MAX) {
    s_liveMade.erase(s_liveMade.begin() + static_cast<std::ptrdiff_t>(oldest));
  }
  s_liveMade.push_back({obj.data, keys.contentKey, handle, s_liveTick});
  return handle;
}

gfx::TextureHandle resolve_static_texture(const GXTexObj_& obj) {
  ZoneScoped;

  if (obj.texObjId != 0) {
    if (const auto it = s_textureObjectCaches.find(obj.texObjId); it != s_textureObjectCaches.end()) {
      auto& entry = it->second;
      if (entry.handle && entry.texDataVersion == obj.texDataVersion && entry.tlutObjId == 0) {
        entry.lastUsedFrame = s_frameCount;
        ++s_stats.objectHits;
        s_lastPath = PathObject;
        audit_use(obj, nullptr, entry.handle, PathObject);
        return entry.handle;
      }
    }
  }

  gfx::TextureHandle handle;
  uint64_t replacementId = 0;
  std::optional<TextureKeys> keys;
  if (s_liveCount.load(std::memory_order_acquire) != 0) { // (patch 0072)
    if (gfx::TextureHandle live = resolve_live_texture(obj)) {
      s_lastPath = PathReplacement;
      if (!obj.no_cache()) {
        store_cached_texture(obj, live, 0, 0, 0);
      }
      return live;
    }
  }
  if (!use_replacement(gfx::texture_replacement::find_pointer_replacement(obj), handle, replacementId)) {
    const bool buildSourceKey = gfx::texture_replacement::should_build_source_key() || BuildSourceKeyForDebug;
    keys = hash_texture_source(obj, nullptr, buildSourceKey);
    if (keys->sourceKey.has_value()) {
      use_replacement(gfx::texture_replacement::find_source_replacement(obj, *keys->sourceKey), handle, replacementId);
    }
  }
  if (!handle) {
    if (!keys.has_value()) {
      keys = hash_texture_source(obj, nullptr, BuildSourceKeyForDebug);
    }
    handle = find_content_texture(keys->contentKey);
    s_lastPath = handle ? PathContent : PathNew;
    if (handle) {
      audit_use(obj, nullptr, handle, PathContent);
    }
    if (!handle) {
#if DEBUG
      const auto name = gfx::texture_replacement::build_texture_replacement_name(*keys->sourceKey);
      const auto nameStr = name.c_str();
#else
      const auto nameStr = "GX Static Texture";
#endif
      const size_t sourceBytes = texture_source_size(obj.format(), obj.width(), obj.height(), obj.mip_count());
      handle = gfx::new_static_texture_2d(obj.width(), obj.height(), obj.mip_count(), obj.format(),
                                          {static_cast<const uint8_t*>(obj.data), sourceBytes}, false, nameStr);
      ++s_stats.misses;
      s_stats.uploadBytes += texture_handle_size(handle);
      {
        const TexInfo info = make_info(obj, nullptr, *keys);
        note_texture(handle, info);
        audit_made(obj, nullptr, handle, info);
      }
      cache_content_texture(std::move(keys->contentKey), handle);
    }
  } else {
    s_lastPath = PathReplacement;
  }
  if (!obj.no_cache()) {
    store_cached_texture(obj, handle, 0, 0, replacementId);
  }
  return handle;
}

gfx::TextureHandle resolve_static_palette_texture(const GXTexObj_& obj, const GXTlutObj_& tlut) {
  ZoneScoped;

  if (obj.texObjId != 0) {
    if (const auto it = s_textureObjectCaches.find(obj.texObjId); it != s_textureObjectCaches.end()) {
      auto& entry = it->second;
      if (entry.handle && entry.texDataVersion == obj.texDataVersion && entry.tlutObjId == tlut.tlutObjId &&
          entry.tlutDataVersion == tlut.tlutDataVersion) {
        entry.lastUsedFrame = s_frameCount;
        if (auto tlutIt = s_tlutObjectCaches.find(tlut.tlutObjId); tlutIt != s_tlutObjectCaches.end()) {
          tlutIt->second.lastUsedFrame = s_frameCount;
        }
        ++s_stats.objectHits;
        s_lastPath = PathObject;
        audit_use(obj, &tlut, entry.handle, PathObject);
        return entry.handle;
      }
    }
  }

  gfx::TextureHandle handle;
  uint64_t replacementId = 0;
  std::optional<TextureKeys> keys;
  if (!use_replacement(gfx::texture_replacement::find_pointer_replacement(obj), handle, replacementId)) {
    keys = hash_texture_source(obj, &tlut, gfx::texture_replacement::should_build_source_key());
    if (keys->sourceKey.has_value()) {
      use_replacement(gfx::texture_replacement::find_source_replacement(obj, *keys->sourceKey), handle, replacementId);
    }
  }
  if (!handle) {
    if (!keys.has_value()) {
      keys = hash_texture_source(obj, &tlut, false);
    }
    handle = find_content_texture(keys->contentKey);
    s_lastPath = handle ? PathContent : PathNew;
    if (handle) {
      audit_use(obj, &tlut, handle, PathContent);
    }
    if (!handle) {
      const size_t textureBytes = texture_source_size(obj.format(), obj.width(), obj.height(), obj.mip_count());
      const size_t tlutBytes = tlut_source_size(tlut.numEntries);
      auto converted = gfx::convert_texture_palette(obj.format(), obj.width(), obj.height(), obj.mip_count(),
                                                    {static_cast<const u8*>(obj.data), textureBytes}, tlut.format,
                                                    tlut.numEntries, {static_cast<const u8*>(tlut.data), tlutBytes});
      if (converted.data.empty()) {
        return {};
      }
      handle = gfx::new_static_texture_2d(obj.width(), obj.height(), obj.mip_count(), GX_TF_RGBA8_PC,
                                          {converted.data.data(), converted.data.size()}, false,
                                          "GX Static Palette Texture");
      handle->hasArbitraryMips = converted.hasArbitraryMips;
      ++s_stats.misses;
      s_stats.uploadBytes += texture_handle_size(handle);
      {
        const TexInfo info = make_info(obj, &tlut, *keys);
        note_texture(handle, info);
        audit_made(obj, &tlut, handle, info);
      }
      cache_content_texture(std::move(keys->contentKey), handle);
    }
  } else {
    s_lastPath = PathReplacement;
  }
  if (!obj.no_cache() && !tlut.no_cache()) {
    store_cached_texture(obj, handle, tlut.tlutObjId, tlut.tlutDataVersion, replacementId);
  }
  return handle;
}

void end_frame() noexcept {
  const auto streamingStats = gfx::texture_replacement::process_streaming();
  s_stats.pendingLoads = streamingStats.pendingLoads;
  s_stats.publishes = streamingStats.publishes;
  s_stats.publishBytes = streamingStats.publishBytes;
  TracyPlot("aurora: textureUploadBytes", static_cast<int64_t>(s_stats.uploadBytes));
  TracyPlot("aurora: textureHashedBytes", static_cast<int64_t>(s_stats.hashedBytes));
  TracyPlot("aurora: textureObjectHits", static_cast<int64_t>(s_stats.objectHits));
  TracyPlot("aurora: textureContentHits", static_cast<int64_t>(s_stats.contentHits));
  TracyPlot("aurora: textureCacheBytes", static_cast<int64_t>(s_contentCache.cached_bytes()));
  TracyPlot("aurora: textureCacheEntries", static_cast<int64_t>(s_contentCache.cached_count()));
  TracyPlot("aurora: copyTextureCacheBytes", static_cast<int64_t>(s_stats.copyCacheBytes));
  TracyPlot("aurora: copyTextureCacheEntries", static_cast<int64_t>(s_stats.copyCacheEntries));
  TracyPlot("aurora: copyTextureCacheHits", static_cast<int64_t>(s_stats.copyCacheHits));
  TracyPlot("aurora: copyTextureCacheMisses", static_cast<int64_t>(s_stats.copyCacheMisses));
  TracyPlot("aurora: copyTextureCacheEvictions", static_cast<int64_t>(s_stats.copyCacheEvictions));
  TracyPlot("aurora: currentCopyTextureBytes", static_cast<int64_t>(s_copyCache.pinned_bytes()));
  TracyPlot("aurora: texturePendingReplacementLoads", static_cast<int64_t>(s_stats.pendingLoads));
  TracyPlot("aurora: textureReplacementPublishes", static_cast<int64_t>(s_stats.publishes));
  TracyPlot("aurora: textureReplacementPublishBytes", static_cast<int64_t>(s_stats.publishBytes));

  if (perf::stats_on()) {
    auto& g = perf::g;
    if (++g.frames % 600 == 0) {
      const double f = 600.0;
      std::fprintf(stderr,
                   "[gxperf] per frame: process %.3f ms (%.1f batches) | tex hash %.3f ms (%.1f calls, %.0f KB; memo hits %.1f = %.0f KB; "
                   "same-as-before %.1f = %.0f KB, changed %.1f, new %.1f) | arrays hashed %.1f (%.0f KB, %.3f ms) fast %.1f copied %.1f | "
                   "scan %.3f ms (%.0f verts) | drain wait %.3f ms (%.1f calls)\n",
                   g.processNs / f / 1e6, g.batches / f, g.texNs / f / 1e6, g.texCalls / f, g.texBytes / f / 1024,
                   g.texMemoHits / f, g.texMemoBytes / f / 1024, g.texSameAsBefore / f, g.texSameBytes / f / 1024,
                   g.texChanged / f, g.texNew / f, g.arrHashed / f, g.arrHashBytes / f / 1024, g.arrNs / f / 1e6,
                   g.arrFast / f, g.arrFastCopied / f, g.scanNs / f / 1e6, g.scanVerts / f, g.drainNs / f / 1e6, g.drainCalls / f);
      const uint64_t frames = g.frames;
      g = {};
      g.frames = frames;
    }
  }
  {
    std::lock_guard lock{s_reportMutex};
    if (!s_curPic.empty()) {
      s_lastPic = std::move(s_curPic);
      s_curPic.clear();
    }
  }
  if (audit_on() && (s_frameCount % 1800) == 0 && s_frameCount != 0) {
    std::fprintf(stderr, "[texaudit] frame %llu: %llu checks, %llu STALE, %llu TORN\n", static_cast<unsigned long long>(s_frameCount),
                 static_cast<unsigned long long>(s_auditChecks), static_cast<unsigned long long>(s_auditStale),
                 static_cast<unsigned long long>(s_auditTorn));
  }
  s_stats = {};
  s_stats.pendingLoads = streamingStats.pendingLoads;
  s_stats.publishes = streamingStats.publishes;
  s_stats.publishBytes = streamingStats.publishBytes;
  ++s_frameCount;
  apply_pending_invalidations();
  // Port patch 0029: the sweep walks every texture object seen in the last ObjectCacheIdleFrames frames (tens of
  // thousands when a game sets up its texture objects anew each frame), on the game's thread at every frame end;
  // doing it every 64th frame keeps entries at most 64 frames longer and costs 1/64 of the time.
  if ((s_frameCount % sweep_period()) == 0) {
    sweep_object_caches();
  }
  if (s_frameCount == 1) {
    if (const uint64_t mb = stress_value("XD_TEX_STRESS_BUDGET_MB", 0); mb != 0) {
      s_contentCache.set_budget(mb * 1024ull * 1024ull);
      std::fprintf(stderr, "[texstress] content cache budget %llu MB\n", static_cast<unsigned long long>(mb));
    }
  }
  s_copyCache.end_frame();
  s_contentCache.end_frame();
  update_cache_stats();
  if (dirty_mode() == DirtyMode::Verify && (s_frameCount % 600) == 0) {
    texdirty_log("[texdirty] verify frame %llu: %llu re-checks, %llu misses, %llu marked but unchanged\n",
                 static_cast<unsigned long long>(s_frameCount), static_cast<unsigned long long>(s_verifyChecked),
                 static_cast<unsigned long long>(s_verifyMisses), static_cast<unsigned long long>(s_verifyFalseDirty));
    for (int t = 0; t < 16; ++t) {
      if (s_dirtyByTag[t] != 0) {
        texdirty_log("[texdirty]   marked but unchanged, last mark by %s: %llu\n", writer_name(static_cast<uint8_t>(t)),
                     static_cast<unsigned long long>(s_dirtyByTag[t]));
      }
    }
  }
}

void shutdown() noexcept {
  clear_copy_texture_cache();
  s_copyCache.set_budget(gfx::RenderTextureCacheLimits.bytes);
  s_textureObjectCaches.clear();
  s_tlutObjectCaches.clear();
  s_replacementUsers.clear();
  s_contentCache.clear();
  s_sourceKeyCache.clear();
  s_liveMade.clear(); // (patch 0072)
  s_contentCache.set_budget(ContentCacheBudgetBytes);
  s_frameCount = 0;
  s_bindGeneration = 1;
  s_pendingInvalidations.store(0, std::memory_order_release);
  s_pendingCacheClears.store(0, std::memory_order_release);
  s_stats = {};
}

void set_content_cache_budget_for_testing(uint64_t bytes) noexcept {
  s_contentCache.set_budget(bytes);
  update_cache_stats();
}

void set_copy_cache_budget_for_testing(uint64_t bytes) noexcept {
  s_copyCache.set_budget(bytes);
  update_cache_stats();
}
} // namespace texture

void evict_texture_object(u32 texObjId) noexcept {
  if (const auto it = s_textureObjectCaches.find(texObjId); it != s_textureObjectCaches.end()) {
    const CachedTextureEntry entry = it->second;
    s_textureObjectCaches.erase(it);
    clear_texture_dependency(texObjId, entry);
  }
  // If there is a loaded slot with this ID, mark it as no_cache to avoid inserting it when it's resolved.
  // This also handles the case where the texture was created, loaded, and immediately destroyed before we resolved it.
  for (auto& obj : g_gxState.loadedTextures) {
    if (obj.texObjId == texObjId) {
      obj.set_no_cache(true);
    }
  }
}

void evict_tlut_object(u32 tlutObjId) noexcept {
  if (const auto it = s_tlutObjectCaches.find(tlutObjId); it != s_tlutObjectCaches.end()) {
    for (const u32 texObjId : it->second.staticTextureUsers) {
      if (const auto textureIt = s_textureObjectCaches.find(texObjId); textureIt != s_textureObjectCaches.end()) {
        const uint64_t replacementId = textureIt->second.replacementId;
        s_textureObjectCaches.erase(textureIt);
        clear_texture_dependency(texObjId, 0, replacementId);
      }
    }
    s_tlutObjectCaches.erase(it);
  }
  for (auto& obj : g_gxState.loadedTluts) {
    if (obj.tlutObjId == tlutObjId) {
      obj.set_no_cache(true);
    }
  }
  texture::invalidate_bindings();
}

void clear_copy_texture_cache() noexcept {
  g_gxState.copyTextures.clear();
  s_copyCache.clear();
  update_cache_stats();
  texture::invalidate_bindings();
}

void clear_static_texture_cache() noexcept { s_pendingCacheClears.fetch_add(1, std::memory_order_release); }

// (patch 0078) EFB copies that stop standing for their memory.
// A copy made to `dest` lives on the graphics side only; the game's memory at `dest` was never written. When the game frees
// the buffer and loads another texture to the same address (a Pokemon's model after a screen-copy effect), the pointer lookup
// still found the copy, and the model wore the picture of the screen ("the world map on Axew"). On the console the copy
// really wrote the memory, so a later write wins. Here: a data write announced to the first whole blocks of the destination
// since the copy (mem_dirty.hpp) AND different bytes there (the announcements are rough: a flush next to the buffer, or of
// the same bytes again, changes nothing) drops the copy. XD_COPY_STALE=0 turns it off (tests).
namespace {
constexpr size_t kGuardBytes = 1024;
bool copy_guard_enabled() {
  static const bool on = [] {
    const char* v = std::getenv("XD_COPY_STALE");
    return v == nullptr || v[0] != '0';
  }();
  return on;
}
void guard_hash(const void* p, uint64_t out[2]) {
  const XXH128_hash_t h = aurora::xxh3_128(p, kGuardBytes);
  out[0] = h.low64;
  out[1] = h.high64;
}
uint64_t s_copyStaleDrops = 0;
uint64_t s_copyGuarded = 0, s_copyUnguarded = 0, s_copyRewrittenSame = 0;
bool copy_guard_log() {
  static const bool on = std::getenv("XD_COPY_STALE_LOG") != nullptr;
  return on;
}
} // namespace

void guard_copy(GXState::CopyTextureRef& copy, const void* dest, u32 bytesAtLeast) noexcept {
  copy.guardPtr = nullptr;
  copy.guardStamp = 0;
  if (!copy_guard_enabled() || dest == nullptr || !memdirty::tracked(dest, 1)) {
    return;
  }
  const size_t off = memdirty::offset_of(dest);
  const size_t first = (off + 255) & ~static_cast<size_t>(255); // the first whole block
  const size_t skip = first - off;
  if (static_cast<size_t>(bytesAtLeast) < skip + kGuardBytes || off + skip + kGuardBytes > memdirty::kMemBytes) {
    ++s_copyUnguarded; // too small to say anything about
    return;
  }
  const void* at = static_cast<const uint8_t*>(dest) + skip;
  copy.guardStamp = memdirty::now();
  guard_hash(at, copy.guardHash);
  copy.guardPtr = at;
  ++s_copyGuarded;
  if (copy_guard_log() && s_copyGuarded <= 40) {
    std::fprintf(stderr, "[texcopy] copy made at memory offset 0x%zx (%ux%u), guarded from stamp %llu\n", off, copy.width, copy.height,
                 static_cast<unsigned long long>(copy.guardStamp));
  }
}

const GXState::CopyTextureRef* live_copy(const void* data) noexcept {
  const auto it = g_gxState.copyTextures.find(data);
  if (it == g_gxState.copyTextures.end()) {
    return nullptr;
  }
  auto& copy = it->second;
  if (copy.guardPtr == nullptr || !memdirty::data_written_since(copy.guardPtr, kGuardBytes, copy.guardStamp)) {
    return &copy;
  }
  const uint64_t stamp = memdirty::now();
  uint64_t now[2];
  guard_hash(copy.guardPtr, now);
  if (now[0] == copy.guardHash[0] && now[1] == copy.guardHash[1]) {
    copy.guardStamp = stamp; // written with the same bytes: still the copy
    ++s_copyRewrittenSame;
    return &copy;
  }
  ++s_copyStaleDrops;
  if (s_copyStaleDrops <= 50) {
    std::fprintf(stderr,
                 "[texcopy] dropped an EFB copy at memory offset 0x%zx (%ux%u): the game wrote a new texture there after the copy (#%llu)\n",
                 memdirty::offset_of(data), copy.width, copy.height, static_cast<unsigned long long>(s_copyStaleDrops));
  }
  evict_copy_texture(data);
  return nullptr;
}

void evict_copy_texture(const void* dest) noexcept {
  g_gxState.copyTextures.erase(dest);
  s_copyCache.erase_if([&](const auto& key) { return key.dest == dest; });
  update_cache_stats();
  texture::invalidate_bindings();
}

void resolve_sampled_textures(const ShaderInfo& info) noexcept {
  ZoneScoped;
  apply_pending_invalidations();

  for (u32 i = 0; i < MaxTextures; ++i) {
    if (!info.sampledTextures.test(i)) {
      continue;
    }

    GXTexObj_ obj = g_gxState.loadedTextures[i];
    auto& textureBind = g_gxState.textures[i];
    if (textureBind.generation == s_bindGeneration && obj.texObjId != 0 &&
        obj.texObjId == textureBind.texObj.texObjId && obj.texDataVersion == textureBind.texObj.texDataVersion) {
      touch_bound_texture(obj);
      note_sampled(i, obj, textureBind.ref, PathBound);
      continue;
    }
    s_lastPath = PathNone;

    gfx::TextureHandle handle;
    const GXState::CopyTextureRef* copyRef = live_copy(obj.data);
    if (is_palette_format(obj.format())) {
      const auto tlutIdx = static_cast<size_t>(obj.tlut);
      if (tlutIdx < g_gxState.loadedTluts.size()) {
        const auto& tlut = g_gxState.loadedTluts[tlutIdx];
        if (tlut.data != nullptr) {
          if (copyRef != nullptr) {
            handle = resolve_dynamic_palette_texture(obj, *copyRef, tlut);
          } else if (obj.has_data()) {
            handle = texture::resolve_static_palette_texture(obj, tlut);
          }
        }
      }
    } else if (copyRef != nullptr) {
      handle = copyRef->handle;
    } else if (obj.has_data()) {
      handle = texture::resolve_static_texture(obj);
    }

    note_sampled(i, obj, handle, copyRef != nullptr && !is_palette_format(obj.format()) ? PathCopy : s_lastPath);
    obj.mFormat = resolved_format_for_handle(handle);
    textureBind = gfx::TextureBind{obj, std::move(handle), s_bindGeneration};
  }
}
// F10: what the last picture sampled, as text: addresses, formats, sizes, hashes, ages. No pixels.
void write_texture_report(const char* path) {
  std::vector<PicTex> pic;
  std::vector<AuditFail> fails;
  {
    std::lock_guard lock{s_reportMutex};
    pic = s_lastPic.empty() ? s_curPic : s_lastPic;
    fails = s_failRing;
  }
  std::FILE* f = std::fopen(path, "wb");
  if (f == nullptr) {
    return;
  }
  std::fprintf(f,
               "textures of the last picture (numbers and hashes only, no pixels). frame %llu\r\n"
               "tracking: hash-on-write %s, self-check (XD_TEX_AUDIT) %s\r\n"
               "caches: %llu pictures / %llu bytes in the content cache, object cache %llu, texture notes %llu\r\n"
               "self-check totals: %llu checks, %llu STALE, %llu TORN\r\n"
               "efb copies (since start): %llu guarded, %llu too small to guard, %llu dropped as rewritten by the game, %llu announced rewrites with the same bytes\r\n\r\n",
               static_cast<unsigned long long>(s_frameCount),
               dirty_mode() == DirtyMode::Off ? "off" : (dirty_mode() == DirtyMode::Verify ? "verify" : "on"), audit_on() ? "on" : "off",
               static_cast<unsigned long long>(s_contentCache.cached_count()),
               static_cast<unsigned long long>(s_contentCache.cached_bytes()),
               static_cast<unsigned long long>(s_textureObjectCaches.size()), static_cast<unsigned long long>(s_texInfo.size()),
               static_cast<unsigned long long>(s_auditChecks), static_cast<unsigned long long>(s_auditStale),
               static_cast<unsigned long long>(s_auditTorn), static_cast<unsigned long long>(s_copyGuarded),
               static_cast<unsigned long long>(s_copyUnguarded), static_cast<unsigned long long>(s_copyStaleDrops),
               static_cast<unsigned long long>(s_copyRewrittenSame));
  std::fprintf(f, "slot path           handle           memory offset  fmt  size      mips hash(texture)                     palette(offset/entries/fmt/hash)                 age(frames) object\r\n");
  for (const auto& t : pic) {
    const TexInfo& i = t.info;
    const size_t off = i.addr != nullptr ? memdirty::offset_of(i.addr) : SIZE_MAX;
    char offs[32];
    if (off == SIZE_MAX) {
      std::snprintf(offs, sizeof offs, "outside");
    } else {
      std::snprintf(offs, sizeof offs, "0x%07zx", off);
    }
    if (t.known) {
      char pal[120] = "-";
      if (i.hasTlut) {
        const size_t toff = memdirty::offset_of(i.tlutAddr);
        std::snprintf(pal, sizeof pal, "0x%07zx/%u/%u/%016llx%016llx", toff == SIZE_MAX ? 0 : toff, i.tlutEntries, i.tlutFormat,
                      static_cast<unsigned long long>(i.tlutHash.high64), static_cast<unsigned long long>(i.tlutHash.low64));
      }
      std::fprintf(f, "%-4u %-14s %p %-13s  %-4u %ux%-5u %-4u %016llx%016llx %-52s %-11llu %u\r\n", t.slot, path_name(t.path), t.handle, offs,
                   i.format, i.width, i.height, i.mips, static_cast<unsigned long long>(i.hash.high64),
                   static_cast<unsigned long long>(i.hash.low64), pal,
                   static_cast<unsigned long long>(t.seenFrame >= i.createdFrame ? t.seenFrame - i.createdFrame : 0), i.texObjId);
    } else {
      std::fprintf(f, "%-4u %-14s %p %-13s  (not a plain texture: render copy, replacement or unnoted)  %ux%u fmt %u\r\n", t.slot,
                   path_name(t.path), t.handle, offs, t.width, t.height, t.handleFormat);
    }
  }
  if (!fails.empty()) {
    std::fprintf(f, "\r\nself-check differences (newest %zu)\r\n", fails.size());
    for (const auto& x : fails) {
      std::fprintf(f, "%s%s frame %llu %s offset 0x%zx %ux%u fmt %u made-from %016llx%016llx (frame %llu) now %016llx%016llx\r\n", x.kind,
                   x.tlutPart ? "(palette)" : "", static_cast<unsigned long long>(x.frame), path_name(x.path), memdirty::offset_of(x.addr),
                   x.info.width, x.info.height, x.info.format, static_cast<unsigned long long>(x.info.hash.high64),
                   static_cast<unsigned long long>(x.info.hash.low64), static_cast<unsigned long long>(x.info.createdFrame),
                   static_cast<unsigned long long>(x.now.high64), static_cast<unsigned long long>(x.now.low64));
    }
  }
  std::fclose(f);
}
} // namespace aurora::gx

// (patch 0072) aurora::texture's live sources (include/aurora/texture.hpp)
namespace aurora::texture {
void set_live_source(const void* data, LiveSource source) {
  {
    std::lock_guard lk(aurora::gx::s_liveMutex);
    auto& v = aurora::gx::s_liveSources;
    v.erase(std::remove_if(v.begin(), v.end(), [&](const aurora::gx::LiveEntry& e) { return e.data == data; }), v.end());
    if (source.make != nullptr && data != nullptr) {
      v.push_back({data, source});
    }
    aurora::gx::s_liveCount.store(static_cast<uint32_t>(v.size()), std::memory_order_release);
  }
  aurora::gx::s_liveGeneration.fetch_add(1, std::memory_order_acq_rel);
  aurora::gx::clear_static_texture_cache(); // textures in use are resolved again
}
void clear_live_sources() {
  {
    std::lock_guard lk(aurora::gx::s_liveMutex);
    aurora::gx::s_liveSources.clear();
    aurora::gx::s_liveCount.store(0, std::memory_order_release);
  }
  aurora::gx::s_liveGeneration.fetch_add(1, std::memory_order_acq_rel);
  aurora::gx::clear_static_texture_cache();
}
} // namespace aurora::texture

extern "C" void aurora_texture_report(const char* path) { aurora::gx::write_texture_report(path); }
