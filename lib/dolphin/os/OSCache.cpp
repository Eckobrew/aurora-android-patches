#include <dolphin/os/OSCache.h>

#include "../../gx/mem_dirty.hpp"

#include <cstddef>
#include <cstdint>
#include <cstring>

// Where the game's main memory is (dolphin/os); a weak reference, see lib/gx/regs.cpp.
#if defined(_MSC_VER)
extern void* MEM1Start;
#else
extern void* MEM1Start __attribute__((weak));
#endif

// (patch 0064) see lib/gx/mem_dirty.hpp
namespace aurora::memdirty {
std::atomic<uint64_t> g_seq{1};
std::atomic<uint64_t> g_floor{0};
std::atomic<uint64_t> g_slots[kSlots];
uint8_t g_tags[kSlots];
std::atomic<uint64_t> g_dataSlots[kSlots];

size_t offset_of(const void* p) noexcept {
  if (&MEM1Start == nullptr || MEM1Start == nullptr) {
    return SIZE_MAX;
  }
  const uintptr_t base = reinterpret_cast<uintptr_t>(MEM1Start);
  const uintptr_t a = reinterpret_cast<uintptr_t>(p);
  if (a - base < kMemBytes) {
    return a - base;
  }
  // the same memory through the uncached view (0xC0000000 when main memory is at 0x80000000)
  if (base == 0x80000000u && a - 0xC0000000u < kMemBytes) {
    return a - 0xC0000000u;
  }
  return SIZE_MAX;
}

void mark(const void* p, size_t n, Tag tag) noexcept {
  if (n == 0) {
    return;
  }
  const size_t off = offset_of(p);
  if (off == SIZE_MAX) {
    return;
  }
  const size_t end = off + n > kMemBytes ? kMemBytes : off + n;
  const uint64_t s = g_seq.fetch_add(1, std::memory_order_seq_cst) + 1;
  const bool wrote = tag != TagInvalidate && tag != TagTexAll;
  for (size_t b = off >> kShift; b <= (end - 1) >> kShift; ++b) {
    uint64_t cur = g_slots[b].load(std::memory_order_relaxed);
    while (cur < s && !g_slots[b].compare_exchange_weak(cur, s, std::memory_order_relaxed)) {
    }
    g_tags[b] = tag;
    if (wrote) {
      uint64_t d = g_dataSlots[b].load(std::memory_order_relaxed);
      while (d < s && !g_dataSlots[b].compare_exchange_weak(d, s, std::memory_order_relaxed)) {
      }
    }
  }
}

void mark_all() noexcept {
  const uint64_t s = g_seq.fetch_add(1, std::memory_order_seq_cst) + 1;
  uint64_t cur = g_floor.load(std::memory_order_relaxed);
  while (cur < s && !g_floor.compare_exchange_weak(cur, s, std::memory_order_relaxed)) {
  }
}

bool tracked(const void* p, size_t n) noexcept {
  const size_t off = offset_of(p);
  return off != SIZE_MAX && n != 0 && off + n <= kMemBytes;
}

bool clean_since(const void* p, size_t n, uint64_t since) noexcept {
  if (!tracked(p, n)) {
    return false;
  }
  if (g_floor.load(std::memory_order_seq_cst) > since) {
    return false;
  }
  const size_t off = offset_of(p);
  for (size_t b = off >> kShift; b <= (off + n - 1) >> kShift; ++b) {
    if (g_slots[b].load(std::memory_order_relaxed) > since) {
      return false;
    }
  }
  return true;
}

bool data_written_since(const void* p, size_t n, uint64_t since) noexcept {
  if (!tracked(p, n)) {
    return false;
  }
  const size_t off = offset_of(p);
  for (size_t b = off >> kShift; b <= (off + n - 1) >> kShift; ++b) {
    if (g_dataSlots[b].load(std::memory_order_relaxed) > since) {
      return true;
    }
  }
  return false;
}

uint64_t newest_mark(const void* p, size_t n, uint8_t* tagOut) noexcept {
  uint64_t best = g_floor.load(std::memory_order_relaxed);
  uint8_t tag = best != 0 ? static_cast<uint8_t>(TagTexAll) : 0;
  if (tracked(p, n)) {
    const size_t off = offset_of(p);
    for (size_t b = off >> kShift; b <= (off + n - 1) >> kShift; ++b) {
      const uint64_t v = g_slots[b].load(std::memory_order_relaxed);
      if (v > best) {
        best = v;
        tag = g_tags[b];
      }
    }
  }
  if (tagOut != nullptr) {
    *tagOut = tag;
  }
  return best;
}
} // namespace aurora::memdirty

extern "C" {
void AuroraMemDirty(const void* addr, size_t nBytes) {
  aurora::memdirty::mark(addr, nBytes, aurora::memdirty::TagPort);
}
void AuroraMemDirtyAll(void) { aurora::memdirty::mark_all(); }
}

namespace {
alignas(32) u8 s_lcData[16 * 1024];

u32 copy_data(void* dest, const void* src, u32 nBytes) {
  const size_t numBlocks = (static_cast<size_t>(nBytes) + 31) / 32;
  if (numBlocks != 0) {
    std::memcpy(dest, src, numBlocks * 32);
    aurora::memdirty::mark(dest, numBlocks * 32, aurora::memdirty::TagLockedCache);
  }
  return static_cast<u32>((numBlocks + 127) / 128);
}
} // namespace

extern "C" {
// (patch 0064) every call that says "memory changed here" marks the range (lib/gx/mem_dirty.hpp)
void DCInvalidateRange(void* addr, u32 nBytes) { aurora::memdirty::mark(addr, nBytes, aurora::memdirty::TagInvalidate); }
void DCFlushRange(void* addr, u32 nBytes) { aurora::memdirty::mark(addr, nBytes, aurora::memdirty::TagCacheFlush); }
void DCStoreRange(void* addr, u32 nBytes) { aurora::memdirty::mark(addr, nBytes, aurora::memdirty::TagCacheFlush); }
void DCFlushRangeNoSync(void* addr, u32 nBytes) { aurora::memdirty::mark(addr, nBytes, aurora::memdirty::TagCacheNoSync); }
void DCStoreRangeNoSync(void* addr, u32 nBytes) { aurora::memdirty::mark(addr, nBytes, aurora::memdirty::TagCacheNoSync); }
void DCZeroRange(void* addr, u32 nBytes) {
  if (nBytes != 0) {
    std::memset(addr, 0, nBytes);
    aurora::memdirty::mark(addr, nBytes, aurora::memdirty::TagZero);
  }
}
void DCTouchRange(void*, u32) {}
void ICInvalidateRange(void*, u32) {}

void* LCGetBase() { return s_lcData; }
void LCEnable() {}
void LCDisable() {}

void LCLoadBlocks(void* destTag, void* srcAddr, u32 numBlocks) {
  std::memcpy(destTag, srcAddr, (numBlocks != 0 ? static_cast<size_t>(numBlocks) : 128) * 32);
  aurora::memdirty::mark(destTag, (numBlocks != 0 ? static_cast<size_t>(numBlocks) : 128) * 32, aurora::memdirty::TagLockedCache);
}
void LCStoreBlocks(void* destAddr, void* srcTag, u32 numBlocks) {
  std::memcpy(destAddr, srcTag, (numBlocks != 0 ? static_cast<size_t>(numBlocks) : 128) * 32);
  aurora::memdirty::mark(destAddr, (numBlocks != 0 ? static_cast<size_t>(numBlocks) : 128) * 32, aurora::memdirty::TagLockedCache);
}
u32 LCLoadData(void* destAddr, void* srcAddr, u32 nBytes) { return copy_data(destAddr, srcAddr, nBytes); }
u32 LCStoreData(void* destAddr, void* srcAddr, u32 nBytes) { return copy_data(destAddr, srcAddr, nBytes); }

u32 LCQueueLength(void) { return 0; }
void LCQueueWait(u32) {}
void LCFlushQueue(void) {}
void __OSCacheInit(void) {}
}
