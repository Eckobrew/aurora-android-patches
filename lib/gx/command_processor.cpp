#include "command_processor.hpp"

#include "../gfx/hash.hpp"
#include "../gfx/recording.hpp"
#include "../internal.hpp"
#include "dolphin/gd/GDGeometry.h"
#include "dolphin/gx/GXAurora.h"
#include "gx.hpp"
#include "gx_perf.hpp"
#include "pipeline.hpp"
#include "readback.hpp"
#include "regs.hpp"
#include "shader_info.hpp"
#include "../gfx/efb.hpp" // widescreen
#include <bit>
#include <cfloat>
#include "texture.hpp"

#include <absl/container/flat_hash_map.h>
#include <tracy/Tracy.hpp>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <span>
#include <vector>

// Where the game's main memory is (dolphin/os); a weak reference, see lib/gx/regs.cpp.
#if defined(_MSC_VER)
extern void* MEM1Start;
#else
extern void* MEM1Start __attribute__((weak));
#endif

namespace aurora::gx::fifo {
namespace {
constexpr Module Log{"aurora::gx::fifo"};

// Called lists kept with a kept picture (GXAurora.h AuroraSetCalledListTap).
std::atomic<AuroraCalledListTap> sCalledListTap{nullptr};
const AuroraCalledList* sReplayLists = nullptr;
uint32_t sReplayCount = 0;
uint32_t sReplayNext = 0;

// (patch 0040) The indices are written straight into the buffer after one capacity check, not one append()
// (capacity check + copy call) per value. Same bytes, same order.
inline void store_u16(u8* out, u16 value) noexcept { std::memcpy(out, &value, sizeof(value)); }

u16 prepare_idx_buffer(ByteBuffer& buf, GXPrimitive prim, u16 vtxStart, u16 vtxCount) noexcept {
  u16 numIndices = 0;
  if (prim == GX_QUADS) {
    const u32 quads = (static_cast<u32>(vtxCount) + 3) / 4; // (a count that is no multiple of 4 still runs its last, partial quad as before)
    if (quads != 0) {
      u8* out = buf.extend(static_cast<size_t>(quads) * 6 * sizeof(u16));
      for (u16 v = 0; v < vtxCount; v += 4, out += 6 * sizeof(u16)) {
        const u16 idx0 = vtxStart + v;
        const u16 idx1 = vtxStart + v + 1;
        const u16 idx2 = vtxStart + v + 2;
        const u16 idx3 = vtxStart + v + 3;
        store_u16(out, idx0);
        store_u16(out + 2, idx1);
        store_u16(out + 4, idx2);
        store_u16(out + 6, idx2);
        store_u16(out + 8, idx3);
        store_u16(out + 10, idx0);
        numIndices += 6;
      }
    }
  } else if (prim == GX_TRIANGLES) {
    if (vtxCount != 0) {
      u8* out = buf.extend(static_cast<size_t>(vtxCount) * sizeof(u16));
      for (u16 v = 0; v < vtxCount; ++v, out += sizeof(u16)) {
        store_u16(out, static_cast<u16>(vtxStart + v));
      }
      numIndices = vtxCount;
    }
  } else if (prim == GX_TRIANGLEFAN) {
    if (vtxCount != 0) {
      const u32 count = vtxCount < 3 ? vtxCount : 3 + (static_cast<u32>(vtxCount) - 3) * 3;
      u8* out = buf.extend(static_cast<size_t>(count) * sizeof(u16));
      for (u16 v = 0; v < vtxCount; ++v) {
        const u16 idx = vtxStart + v;
        if (v < 3) {
          store_u16(out, idx);
          out += 2;
          ++numIndices;
          continue;
        }
        store_u16(out, vtxStart);
        store_u16(out + 2, static_cast<u16>(idx - 1));
        store_u16(out + 4, idx);
        out += 6;
        numIndices += 3;
      }
    }
  } else if (prim == GX_TRIANGLESTRIP) {
    if (vtxCount != 0) {
      const u32 count = vtxCount < 3 ? vtxCount : 3 + (static_cast<u32>(vtxCount) - 3) * 3;
      u8* out = buf.extend(static_cast<size_t>(count) * sizeof(u16));
      for (u16 v = 0; v < vtxCount; ++v) {
        const u16 idx = vtxStart + v;
        if (v < 3) {
          store_u16(out, idx);
          out += 2;
          ++numIndices;
          continue;
        }
        if ((v & 1) == 0) {
          store_u16(out, static_cast<u16>(idx - 2));
          store_u16(out + 2, static_cast<u16>(idx - 1));
        } else {
          store_u16(out, static_cast<u16>(idx - 1));
          store_u16(out + 2, static_cast<u16>(idx - 2));
        }
        store_u16(out + 4, idx);
        out += 6;
        numIndices += 3;
      }
    }
  } else if (prim == GX_LINES || prim == GX_LINESTRIP || prim == GX_POINTS) {
    u8* out = buf.extend(6 * sizeof(u16));
    store_u16(out, 0);
    store_u16(out + 2, 1);
    store_u16(out + 4, 3);
    store_u16(out + 6, 3);
    store_u16(out + 8, 2);
    store_u16(out + 10, 0);
    numIndices = 6;
  } else
    UNLIKELY FATAL("unsupported primitive type {}", static_cast<u32>(prim));
  return numIndices;
}

// GX FIFO opcodes - use CP_ prefix to avoid clashing with GXCommandList.h macros
constexpr u8 CP_CMD_NOP = GX_NOP;
constexpr u8 CP_CMD_LOAD_CP_REG = GX_LOAD_CP_REG;
constexpr u8 CP_CMD_LOAD_XF_REG = GX_LOAD_XF_REG;
constexpr u8 CP_CMD_LOAD_INDX_A = GX_LOAD_INDX_A;
constexpr u8 CP_CMD_LOAD_INDX_B = GX_LOAD_INDX_B;
constexpr u8 CP_CMD_LOAD_INDX_C = GX_LOAD_INDX_C;
constexpr u8 CP_CMD_LOAD_INDX_D = GX_LOAD_INDX_D;
constexpr u8 CP_CMD_CALL_DL = GX_CMD_CALL_DL;
constexpr u8 CP_CMD_INVAL_VTX = GX_CMD_INVL_VC;
constexpr u8 CP_CMD_LOAD_BP_REG = GX_LOAD_BP_REG & GX_OPCODE_MASK;

// Primitive type mask
constexpr u8 CP_OPCODE_MASK = GX_OPCODE_MASK;
constexpr u8 CP_VAT_MASK = GX_VAT_MASK;

struct FogRangeLutKey {
  std::array<u16, 10> rangeK;
  f32 rangeCenter;
  f32 renderWidth;
  u32 targetWidth;

  bool operator==(const FogRangeLutKey&) const = default;
};

struct FogRangeLutEntry {
  FogRangeLutKey key;
  std::vector<f32> factors;
};

constexpr size_t MaxFogRangeLuts = 32;
std::vector<FogRangeLutEntry> sFogRangeLuts;

struct DrawCache {
  uint64_t targetLayoutKey = 0;
  PipelineConfig config{};
  ShaderInfo shaderInfo{};
  gfx::PipelineRef pipelineRef{};
  GXBindGroups bindGroups{};
  uint64_t bindGeneration = 0;
  GXVtxFmt fmt = GX_MAX_VTXFMT;
  u8 lineMode = 0;
  bool hasPipeline = false;
  gfx::Range uniformRange{};
  gfx::Range fogRange{};
  FogRangeLutKey fogRangeKey{};
  bool hasFogRange = false;
  GXVtxFmt lastDrawFmt = GX_MAX_VTXFMT;
};
DrawCache sDrawCache;

// Vertex arrays copied to the GPU this frame, by address, length and contents. Games invalidate the vertex
// cache (GXInvalidateVtxCache) before most draws, which drops every array's cached copy; copying them all
// again for each draw overflowed the frame's storage buffer in busy scenes, though the data rarely changes.
// Unchanged data reuses this frame's copy; changed data (CPU-written vertices) is copied again.
struct ArrayUploadKey {
  const void* data;
  u32 length;
  u64 hash;
  bool operator==(const ArrayUploadKey&) const = default;
};
struct ArrayUploadKeyHash {
  size_t operator()(const ArrayUploadKey& k) const noexcept { return static_cast<size_t>(k.hash ^ k.length); }
};
absl::flat_hash_map<ArrayUploadKey, gfx::Range, ArrayUploadKeyHash> sArrayUploads; // (patch 0040: was std::unordered_map, a heap node per new upload)

// (patch 0042) The contents hash of an array is kept for the rest of the command batch being decoded. While a
// batch is decoded (one top-level process() call) the game is not running (its thread waits in drain(), or the
// decoder runs on the game's own thread), so the memory the commands point at cannot change; a draw that
// names the same array again used to hash all of it again. A new batch (process() entered at the top) or a
// new frame starts again from nothing.
static int sProcessDepth = 0; // how deep process() is (see process())
u64 sArrayHashEpoch = 1;
struct ArrayHashMemo {
  const void* data = nullptr;
  u32 length = 0;
  u64 epoch = 0;
  u64 hash = 0;
};
std::array<ArrayHashMemo, 256> sArrayHashMemos;

u64 array_hash(const void* data, u32 length) noexcept {
  const auto slot = static_cast<size_t>((reinterpret_cast<uintptr_t>(data) >> 4) ^ length ^ (length >> 8)) & 255;
  auto& memo = sArrayHashMemos[slot];
  if (memo.epoch == sArrayHashEpoch && memo.data == data && memo.length == length) {
    return memo.hash;
  }
  const u64 hash = xxh3_hash_s(data, length);
  memo = {data, length, sArrayHashEpoch, hash};
  return hash;
}

// (patch 0060) Vertex arrays are mostly new data every picture (measured: they repeat neither inside a frame
// beyond what one batch shows nor from the picture before), so hashing every array's bytes to find a copy
// that is not there was pure cost. While a batch is decoded the memory cannot change (see above), so an array
// named again in the same batch is the same bytes: found by address, length and batch, with no hash. A new
// batch asks again (the bytes may have changed); the data is copied once more instead of hashed. The copies
// of one picture are capped (a frame's storage buffer is 16 MiB): past the cap, and while in-between pictures
// are made (they rely on the content-shared copies staying known), the by-content path below is used.
struct FastArrayKey {
  const void* data;
  u32 length;
  u64 epoch;
  bool operator==(const FastArrayKey&) const = default;
};
struct FastArrayKeyHash {
  size_t operator()(const FastArrayKey& k) const noexcept {
    return static_cast<size_t>((reinterpret_cast<uintptr_t>(k.data) * 0x9E3779B97F4A7C15ull) ^ (k.epoch << 20) ^ k.length);
  }
};
absl::flat_hash_map<FastArrayKey, gfx::Range, FastArrayKeyHash> sFastArrayUploads;
u64 sFastArrayBytes = 0; // copied by the fast path in this picture
constexpr u64 FastArrayBytesCap = 3u << 20;
bool sArraysKept = false; // (clear_draw_cache(true): in-between pictures are being made)
// (patch 0062) A frame's storage buffer is 16 MiB (8 before) and pushing past its end aborted the program (a room full of Ultra Sun
// models in a tester's game: the by-address copies of the fast path above come on top of the by-content ones).
// The fast path now leaves half of the buffer's last quarter alone (it is never the one that fills the frame), and
// an array that does not fit at all is not copied: sArrayNoRoom makes draw_prim leave that one draw out (one
// missing piece for one picture, logged) instead of stopping the game.
size_t fast_array_storage_ceiling() noexcept { return (gfx::storage_capacity() / 8) * 5; }
bool sArrayNoRoom = false;
u64 sArrayNoRoomDraws = 0;
// (patch 0067) A draw was left out because a frame buffer (vertices, indices, uniforms) was full: the next draw does
// not merge into the one before it (its vertices are no longer right behind that draw's).
bool sNoMerge = false;

gfx::Range push_array(const void* data, u32 length) {
  static const bool fast = perf::option("XD_GX_ARRAYFAST");
  const bool stats = perf::stats_on();
  if (stats) {
    ++perf::g.arrCalls;
  }
  if (fast && !sArraysKept && sProcessDepth > 0 && sFastArrayBytes + length <= FastArrayBytesCap &&
      gfx::storage_used() + length <= fast_array_storage_ceiling() && !interp_recording() &&
      !interp_active()) {
    const FastArrayKey key{data, length, sArrayHashEpoch};
    if (const auto it = sFastArrayUploads.find(key); it != sFastArrayUploads.end()) {
      if (stats) {
        ++perf::g.arrFast;
      }
      return it->second;
    }
    if (!gfx::storage_has_room(length)) {
      sArrayNoRoom = true;
      return {};
    }
    const auto range = gfx::push_storage(static_cast<const uint8_t*>(data), length);
    sFastArrayUploads.emplace(key, range);
    sFastArrayBytes += length;
    if (stats) {
      ++perf::g.arrFastCopied;
    }
    return range;
  }
  const u64 t0 = stats ? perf::now_ns() : 0;
  const ArrayUploadKey key{data, length, array_hash(data, length)};
  if (stats) {
    perf::g.arrNs += perf::now_ns() - t0;
    ++perf::g.arrHashed;
    perf::g.arrHashBytes += length;
  }
  if (const auto it = sArrayUploads.find(key); it != sArrayUploads.end()) {
    return it->second;
  }
  if (!gfx::storage_has_room(length)) {
    sArrayNoRoom = true;
    return {};
  }
  const auto range = gfx::push_storage(static_cast<const uint8_t*>(data), length);
  sArrayUploads.emplace(key, range);
  return range;
}

FogRangeLutKey fog_range_lut_key() noexcept {
  const auto& state = g_gxState.fog;
  const f32 logicalWidth = std::max(g_gxState.logicalViewport.width, 1.f);
  const f32 renderWidth = std::max(g_gxState.renderViewport.width, 1.f);
  return {
      .rangeK = state.rangeK,
      .rangeCenter = ((static_cast<f32>(state.rangeCenter) - g_gxState.logicalViewport.left) / logicalWidth) * 2.f -
                     1.f + (g_gxState.renderViewport.left / renderWidth) * 2.f,
      .renderWidth = renderWidth,
      .targetWidth = gfx::get_render_target_size().x,
  };
}

std::vector<f32> build_fog_range_lut(const FogRangeLutKey& key) {
  std::array<f32, 10> rangeK;
  for (u32 i = 0; i < rangeK.size(); ++i) {
    const u32 source = (i & ~1u) | (1u - (i & 1u));
    rangeK[i] = static_cast<f32>(key.rangeK[source]) / 64.f;
  }

  std::vector<f32> lut(key.targetWidth);
  for (u32 x = 0; x < key.targetWidth; ++x) {
    const f32 screenX = ((static_cast<f32>(x) + 0.5f) / key.renderWidth) * 2.f - 1.f;
    const f32 offset = screenX - key.rangeCenter;
    const f32 rangeIndex = std::clamp(9.f - std::abs(offset) * 9.f, 0.f, 9.f);
    const u32 lower = static_cast<u32>(rangeIndex);
    const u32 upper = std::min(lower + 1, 9u);
    const f32 fraction = rangeIndex - static_cast<f32>(lower);
    const f32 k = std::max(rangeK[lower] * (1.f - fraction) + rangeK[upper] * fraction, 0.000001f);
    lut[x] = std::sqrt(offset * offset + k * k) / k;
  }
  return lut;
}

const std::vector<f32>& resolve_fog_range_lut(const FogRangeLutKey& key) {
  for (const auto& entry : sFogRangeLuts) {
    if (entry.key == key) {
      return entry.factors;
    }
  }
  if (sFogRangeLuts.size() == MaxFogRangeLuts) {
    sFogRangeLuts.erase(sFogRangeLuts.begin());
  }
  sFogRangeLuts.emplace_back(FogRangeLutEntry{key, build_fog_range_lut(key)});
  return sFogRangeLuts.back().factors;
}

gfx::Range push_fog_range_lut(const FogRangeLutKey& key) {
  const auto& lut = resolve_fog_range_lut(key);
  return gfx::push_storage(reinterpret_cast<const u8*>(lut.data()), lut.size() * sizeof(f32));
}

u8 line_mode_for_prim(GXPrimitive prim) noexcept {
  switch (prim) {
  case GX_LINES:
    return 1;
  case GX_LINESTRIP:
    return 2;
  case GX_POINTS:
    return 3;
  default:
    return 0;
  }
}
} // namespace

static void handle_draw(u8 cmd, ByteReader& reader) noexcept;
static void handle_aurora(ByteReader& reader) noexcept;

// Command taps (photo modes, fifo.hpp set_command_tap): a display copy was made, and how deep process() is (a
// display list called from the stream runs in a nested call). Chunks end after the top-level command that made
// the copy.
static bool sCopiedDisplay = false;
// (sProcessDepth: declared above, before the array uploads)

bool take_display_copy_flag() noexcept {
  const bool copied = sCopiedDisplay;
  sCopiedDisplay = false;
  return copied;
}

ProcessResult process(const u8* data, u32 size) noexcept {
  ZoneScoped;
  ByteReader reader{{data, size}};
  if (sProcessDepth == 0) {
    ++sArrayHashEpoch; // (patch 0042: a new batch: nothing remembered about the memory's contents)
  }
  struct Depth {
    Depth() { ++sProcessDepth; }
    ~Depth() { --sProcessDepth; }
  } depth;

  while (!reader.empty()) {
    if (sCopiedDisplay && sProcessDepth == 1 && reader.offset() != 0)
      UNLIKELY { // (a display list called just before made a display copy)
        sCopiedDisplay = false;
        return {static_cast<u32>(reader.offset()), false, true};
      }
    const u8 cmd = reader.read<u8>();
    u8 opcode = cmd & CP_OPCODE_MASK;

    switch (opcode) {
    case CP_CMD_NOP:
      continue;

    case CP_CMD_LOAD_BP_REG: {
      const u32 value = reader.read<u32>();
      handle_bp(value);
      if (reg_get(value, 8, 24) == GX_BP_REG_DRAWDONE) {
        return {static_cast<u32>(reader.offset()), true};
      }
      if (reg_get(value, 8, 24) == 0x52 && reg_get(value, 1, 14) != 0) {
        interp_end_picture(); // in-between pictures: this picture's list of draws is whole (nothing when off)
      }
      if (reg_get(value, 8, 24) == 0x52 && reg_get(value, 1, 14) != 0 && has_command_tap()) {
        sCopiedDisplay = true;
        if (sProcessDepth == 1) {
          sCopiedDisplay = false;
          return {static_cast<u32>(reader.offset()), false, true};
        }
      }
      break;
    }

    case CP_CMD_LOAD_CP_REG: {
      const u8 addr = reader.read<u8>();
      handle_cp(addr, reader.read<u32>());
      break;
    }

    case CP_CMD_LOAD_XF_REG: {
      const u32 header = reader.read<u32>();
      const u32 count = ((header >> 16) & 0xFFFF) + 1;
      const u16 addr = header & 0xFFFF;
      handle_xf(addr, reader.take(count * sizeof(u32)));
      break;
    }

    case CP_CMD_LOAD_INDX_A:
    case CP_CMD_LOAD_INDX_B:
    case CP_CMD_LOAD_INDX_C:
    case CP_CMD_LOAD_INDX_D: {
      ZoneScopedN("LOAD_INDX");
      const u32 arrayType = GX_POS_MTX_ARRAY + (opcode - CP_CMD_LOAD_INDX_A) / 0x08;
      const u16 srcArrayIdx = reader.read<u16>();
      const u16 addrLen = reader.read<u16>();

      const u16 len = (addrLen >> 12) + 1;
      const u16 dstAddr = addrLen & 0x0FFF;
      auto const& array = g_gxState.arrays[arrayType];
      const u32 srcOffset = static_cast<u32>(srcArrayIdx) * array.stride;
      const u32 srcSize = static_cast<u32>(len) * sizeof(u32);
      AURORA_ASSERT(array.data != nullptr, "indexed XF load from unmapped array {}", arrayType);
      AURORA_ASSERT(array.size == GX_ARRAY_SIZE_UNKNOWN || (srcOffset <= array.size && srcSize <= array.size - srcOffset),
                    "indexed XF load outside array {}: offset={}, size={}, array size={}", arrayType, srcOffset,
                    srcSize, array.size);
      auto const* srcData = static_cast<const u8*>(array.data) + srcOffset;
      if (!copy_xf_data(dstAddr, srcData, len, array.le ? std::endian::little : std::endian::big)) {
#ifndef NDEBUG
        Log.debug("Unimplemented indexed XF load (opcode 0x{:02X}, dstAddr=%04x)", opcode, dstAddr);
#endif
      }
      break;
    }

    case CP_CMD_CALL_DL: {
      // Call display list: address + size. A list in the game's main memory (GXCallDisplayListAt) is run
      // now, when the chip would read it; the hardware doesn't follow a call inside a called list.
      static bool sInCalledList = false;
      const u32 address = reader.read<u32>();
      const u32 length = reader.read<u32>();
      const u32 offset = address & 0x01FFFFFF;
      if (sInCalledList || &MEM1Start == nullptr || MEM1Start == nullptr || offset >= 0x1800000 ||
          length > 0x1800000 - offset) {
        Log.warn("Ignoring GX_CMD_CALL_DL 0x{:08X} ({} bytes)", address, length);
        break;
      }
      const u8* listData = static_cast<const u8*>(MEM1Start) + offset;
      if (sReplayLists != nullptr) {
        // A kept picture drawn again: the list as it was when the picture was first decoded.
        for (uint32_t n = 0; n < sReplayCount; ++n) {
          const uint32_t i = (sReplayNext + n) % sReplayCount;
          if (sReplayLists[i].address == address && sReplayLists[i].length == length) {
            listData = static_cast<const u8*>(sReplayLists[i].data);
            sReplayNext = i + 1;
            break;
          }
        }
      } else if (const auto tap = sCalledListTap.load(std::memory_order_acquire); tap != nullptr) {
        tap(address, listData, length);
      }
      sInCalledList = true;
      process(listData, length);
      sInCalledList = false;
      break;
    }

    case CP_CMD_INVAL_VTX: {
      for (auto& array : g_gxState.arrays) {
        array.cachedRange = {};
      }
      g_gxState.dirty |= DirtyImmediates;
      break;
    }

    case GX_AURORA: {
      handle_aurora(reader);
      break;
    }

    // Draw commands: 0x80-0xBF
    case GX_DRAW_QUADS:
    case GX_DRAW_TRIANGLES:
    case GX_DRAW_TRIANGLE_STRIP:
    case GX_DRAW_TRIANGLE_FAN:
    case GX_DRAW_LINES:
    case GX_DRAW_LINE_STRIP:
    case GX_DRAW_POINTS: {
      handle_draw(cmd, reader);
      break;
    }

    default:
      // Check if it's a draw command (0x80-0xBF range)
      if (cmd >= 0x80) {
        handle_draw(cmd, reader);
      } else {
        // Hex dump surrounding bytes for debugging
        {
          const size_t pos = reader.offset();
          size_t dumpStart = (pos > 17) ? pos - 17 : 0;
          size_t dumpEnd = (pos + 16 < size) ? pos + 16 : size;
          std::string hex;
          for (size_t i = dumpStart; i < dumpEnd; i++) {
            if (i == pos - 1)
              hex += fmt::format("[{:02x}]", data[i]);
            else
              hex += fmt::format(" {:02x}", data[i]);
          }
          Log.error("  hex dump (pos {}-{}):{}", dumpStart, dumpEnd - 1, hex);
        }
        FATAL("command_processor: unknown opcode 0x{:02X} at pos {}", cmd, reader.offset() - 1);
      }
      break;
    }
  }
  return {size, false};
}

// Widescreen (gx.hpp, WideMap): is this draw a full-screen layer to stretch over the wide EFB? Only while
// widescreen is on, for an orthographic projection with a full-width viewport and a few vertices: their
// positions are read (as the vertex shader will: position matrix, then projection) and must reach both
// sides of the logical picture; the draw must be untextured or sample only EFB copies (a full-width copy
// holds the wide picture, so it goes back 1:1). Textured art (menu backgrounds) stays 4:3.
// Also a camera-facing veil: a PERSPECTIVE, blended draw of at most 8 vertices whose projected corners fit the
// whole 4:3 view exactly (x and y both -1..1 after the divide by w; the sunlight glow of Sunny Day is one). Its
// projection is not squeezed to the 4:3 area then, so it covers the wide picture too (patch 0037).
static float wide_read_comp(const u8* p, GXCompType type, u8 frac, bool le) noexcept {
  const auto u16v = [&](const u8* q) { return le ? static_cast<u16>(q[0] | q[1] << 8) : static_cast<u16>(q[0] << 8 | q[1]); };
  const float scale = 1.f / static_cast<float>(1u << frac);
  switch (type) {
  case GX_U8:
    return p[0] * scale;
  case GX_S8:
    return static_cast<s8>(p[0]) * scale;
  case GX_U16:
    return u16v(p) * scale;
  case GX_S16:
    return static_cast<s16>(u16v(p)) * scale;
  case GX_F32:
  default: {
    const u32 bits = le ? (p[0] | p[1] << 8 | p[2] << 16 | static_cast<u32>(p[3]) << 24)
                        : (static_cast<u32>(p[0]) << 24 | p[1] << 16 | p[2] << 8 | p[3]);
    return std::bit_cast<float>(bits);
  }
  }
}

static bool wide_stretch_draw(GXVtxFmt fmt, const u8* vtx, u16 vtxCount, u32 vtxSize) noexcept {
  const auto& state = g_gxState;
  const bool persp = state.projType == GX_PERSPECTIVE;
  if ((state.projType != GX_ORTHOGRAPHIC && !persp) || vtxCount == 0 || vtxCount > 64 ||
      (persp && (vtxCount > 8 || state.blendMode != GX_BM_BLEND))) {
    return false;
  }
  const auto wide = wide_map();
  if (!wide.on || !wide.full_width(state.logicalViewport.left, state.logicalViewport.width)) {
    return false;
  }
  for (u32 i = 0; i < state.numTevStages && !persp; ++i) {
    const auto map = state.tevStages[i].texMapId;
    if ((map & 0xFF) == GX_TEXMAP_NULL || (map & 0x100) != 0 || (map & 0xFF) >= MaxTextures) {
      continue;
    }
    const auto& tex = state.loadedTextures[map & 0xFF];
    const void* data = tex.data;
    // (0026) A tiny texture (16x16 or less) spread over the whole screen is a fill (a fade, a dimming layer:
    // the opening's 8x8 fade over the starfield), not art: stretched too.
    if (data != nullptr && tex.width() <= 16 && tex.height() <= 16) {
      continue;
    }
    if (data == nullptr || live_copy(data) == nullptr) {
      return false;
    }
  }
  const auto& vtxFmt = state.vtxFmts[fmt];
  u32 offset = 0, posOffset = UINT32_MAX, mtxOffset = UINT32_MAX;
  for (int i = GX_VA_PNMTXIDX; i <= GX_VA_TEX7; ++i) {
    const auto attr = static_cast<GXAttr>(i);
    const auto desc = state.vtxDesc[i];
    if (desc == GX_NONE) {
      continue;
    }
    if (i == GX_VA_POS) {
      posOffset = offset;
    } else if (i == GX_VA_PNMTXIDX && desc == GX_DIRECT) {
      mtxOffset = offset;
    }
    const auto& attrFmt = vtxFmt.attrs[i];
    if (desc == GX_DIRECT) {
      offset += comp_type_size(attr, attrFmt.type) * comp_cnt_count(attr, attrFmt.cnt);
    } else {
      offset += (desc == GX_INDEX16 ? 2 : 1) * (i == GX_VA_NRM && attrFmt.cnt == GX_NRM_NBT3 ? 3 : 1);
    }
  }
  if (posOffset == UINT32_MAX) {
    return false;
  }
  const auto& posFmt = vtxFmt.attrs[GX_VA_POS];
  const u32 cnt = posFmt.cnt == GX_POS_XYZ ? 3 : 2;
  const u32 compSize = comp_type_size(GX_VA_POS, posFmt.type);
  const auto posDesc = state.vtxDesc[GX_VA_POS];
  const auto& array = state.arrays[GX_VA_POS];
  float minX = FLT_MAX, maxX = -FLT_MAX, minY = FLT_MAX, maxY = -FLT_MAX;
  for (u32 v = 0; v < vtxCount; ++v) {
    const u8* base = vtx + v * vtxSize;
    const u8* p = base + posOffset;
    bool le = false;
    if (posDesc != GX_DIRECT) {
      const u32 idx = posDesc == GX_INDEX16 ? (static_cast<u32>(p[0]) << 8 | p[1]) : p[0];
      if (array.data == nullptr || idx == (posDesc == GX_INDEX16 ? 0xFFFFu : 0xFFu)) {
        return false;
      }
      p = static_cast<const u8*>(array.data) + idx * array.stride;
      le = array.le;
    }
    const float x = wide_read_comp(p, posFmt.type, posFmt.frac, le);
    const float y = wide_read_comp(p + compSize, posFmt.type, posFmt.frac, le);
    const float z = cnt == 3 ? wide_read_comp(p + 2 * compSize, posFmt.type, posFmt.frac, le) : 0.f;
    const u32 mtx = mtxOffset != UINT32_MAX ? base[mtxOffset] / 3 : state.currentPnMtx;
    if (mtx >= MaxPnMtx) {
      return false;
    }
    const auto& m = state.pnMtx[mtx].pos;
    const float vx = m.m0[0] * x + m.m0[1] * y + m.m0[2] * z + m.m0[3];
    const float vy = m.m1[0] * x + m.m1[1] * y + m.m1[2] * z + m.m1[3];
    const float vz = m.m2[0] * x + m.m2[1] * y + m.m2[2] * z + m.m2[3];
    const auto& pr = state.proj.m0;
    float ndcX = pr[0] * vx + pr[1] * vy + pr[2] * vz + pr[3];
    float ndcY = 0.f;
    if (persp) {
      // (the divide by w; a corner behind the camera: not a veil)
      const auto& pw = state.proj.m3;
      const float w = pw[0] * vx + pw[1] * vy + pw[2] * vz + pw[3];
      if (w < 1e-4f) {
        return false;
      }
      const auto& py = state.proj.m1;
      ndcX /= w;
      ndcY = (py[0] * vx + py[1] * vy + py[2] * vz + py[3]) / w;
    }
    minX = std::min(minX, ndcX);
    maxX = std::max(maxX, ndcX);
    minY = std::min(minY, ndcY);
    maxY = std::max(maxY, ndcY);
  }
  if (persp) {
    // (exactly the view: a bigger plane, such as a sky, is real 3D and stays where the camera puts it)
    return minX <= -0.99f && maxX >= 0.99f && minY <= -0.99f && maxY >= 0.99f && maxX <= 1.02f && minX >= -1.02f &&
           maxY <= 1.02f && minY >= -1.02f;
  }
  return minX <= -0.99f && maxX >= 0.99f;
}

[[noreturn]] static void handle_draw_overrun(size_t totalVtxBytes, const ByteReader& reader) noexcept {
  // Hex dump around the draw command for debugging
  const size_t pos = reader.offset();
  const size_t size = reader.size();
  const u8* data = reader.data();
  size_t cmdPos = pos - 2 - 1; // opcode byte position (before vtxCount and pos++)
  size_t dumpStart = (cmdPos > 16) ? cmdPos - 16 : 0;
  size_t dumpEnd = (cmdPos + 32 < size) ? cmdPos + 32 : size;
  std::string hex;
  for (size_t i = dumpStart; i < dumpEnd; i++) {
    if (i == cmdPos)
      hex += fmt::format("[{:02x}]", data[i]);
    else
      hex += fmt::format(" {:02x}", data[i]);
  }
  Log.error("  hex dump around draw cmd (pos {}-{}):{}", dumpStart, dumpEnd - 1, hex);
  FATAL("draw vertex data overrun: need {} bytes at pos {}, have {}", totalVtxBytes, pos, reader.remaining());
}

static u32 calc_vtx_size(GXVtxFmt fmt) noexcept {
  u32 vtxSize = 0;
  const auto& vtxFmt = g_gxState.vtxFmts[fmt];
  for (int i = GX_VA_PNMTXIDX; i <= GX_VA_TEX7; ++i) {
    const auto& attrFmt = vtxFmt.attrs[i];
    switch (g_gxState.vtxDesc[i]) {
    case GX_NONE:
      break;
    case GX_DIRECT: {
      const auto attr = static_cast<GXAttr>(i);
      vtxSize += comp_type_size(attr, attrFmt.type) * comp_cnt_count(attr, attrFmt.cnt);
      break;
    }
    case GX_INDEX8:
      vtxSize += i == GX_VA_NRM && attrFmt.cnt == GX_NRM_NBT3 ? 3 : 1;
      break;
    case GX_INDEX16:
      vtxSize += i == GX_VA_NRM && attrFmt.cnt == GX_NRM_NBT3 ? 6 : 2;
      break;
    }
  }
  g_gxState.lastVtxFmt = fmt;
  g_gxState.lastVtxSize = vtxSize;
  return vtxSize;
}

// (patch 0060) Largest index of `count` vertices `stride` bytes apart, the index being 1 or 2 (big-endian) bytes at
// `p`; with `skipAllOnes` a vertex whose index is all ones is not counted (a skipped position). Four independent
// running maxima over unrolled vertices (the older loop was one dependent chain with a branch per vertex); the
// answer is the same: the largest index over the counted vertices (0 when none) and whether any vertex counted.
template <bool Two, bool Skip>
static inline u32 scan_max_index(const u8* p, u32 count, u32 stride, bool& any) noexcept {
  constexpr u32 skip = Two ? 0xFFFFu : 0xFFu;
  const auto load = [](const u8* q) noexcept -> u32 { return Two ? (static_cast<u32>(q[0]) << 8 | q[1]) : q[0]; };
  u32 m0 = 0, m1 = 0, m2 = 0, m3 = 0, counted = 0;
  u32 v = 0;
  for (; v + 4 <= count; v += 4, p += 4 * static_cast<size_t>(stride)) {
    const u32 i0 = load(p), i1 = load(p + stride), i2 = load(p + 2 * static_cast<size_t>(stride)),
              i3 = load(p + 3 * static_cast<size_t>(stride));
    if constexpr (Skip) {
      counted |= static_cast<u32>(i0 != skip) | static_cast<u32>(i1 != skip) | static_cast<u32>(i2 != skip) |
                 static_cast<u32>(i3 != skip);
      m0 = std::max(m0, i0 == skip ? 0u : i0);
      m1 = std::max(m1, i1 == skip ? 0u : i1);
      m2 = std::max(m2, i2 == skip ? 0u : i2);
      m3 = std::max(m3, i3 == skip ? 0u : i3);
    } else {
      m0 = std::max(m0, i0);
      m1 = std::max(m1, i1);
      m2 = std::max(m2, i2);
      m3 = std::max(m3, i3);
    }
  }
  for (; v < count; ++v, p += stride) {
    const u32 i = load(p);
    if constexpr (Skip) {
      counted |= static_cast<u32>(i != skip);
      m0 = std::max(m0, i == skip ? 0u : i);
    } else {
      m0 = std::max(m0, i);
    }
  }
  any = Skip ? counted != 0 : count != 0;
  return std::max(std::max(m0, m1), std::max(m2, m3));
}

// Arrays set with GX_ARRAY_SIZE_UNKNOWN: upload as much as this draw's indices reach. Returns true if
// an upload changed (the draw then can't be merged into the previous one, which used the old upload).
static bool upload_unsized_arrays(GXVtxFmt fmt, const u8* vtx, u16 vtxCount, u32 vtxSize) noexcept {
  bool changed = false;
  const auto& vtxFmt = g_gxState.vtxFmts[fmt];
  u32 offset = 0;
  for (int i = GX_VA_PNMTXIDX; i <= GX_VA_TEX7; ++i) {
    const auto attr = static_cast<GXAttr>(i);
    const auto& attrFmt = vtxFmt.attrs[i];
    const auto desc = g_gxState.vtxDesc[i];
    if (desc == GX_NONE) {
      continue;
    }
    if (desc == GX_DIRECT) {
      offset += comp_type_size(attr, attrFmt.type) * comp_cnt_count(attr, attrFmt.cnt);
      continue;
    }
    const u32 idxSize = desc == GX_INDEX16 ? 2 : 1;
    const u32 numIdx = i == GX_VA_NRM && attrFmt.cnt == GX_NRM_NBT3 ? 3 : 1;
    auto& array = g_gxState.arrays[i];
    if (array.size == GX_ARRAY_SIZE_UNKNOWN && array.data != nullptr) {
      const u32 skip = idxSize == 2 ? 0xFFFF : 0xFF; // a position index of all ones skips the vertex
      u32 maxIdx = 0;
      bool any = false;
      // (patch 0040) The same scan with the per-vertex pointer step hoisted and the one-index cases on their own
      // loops; the answer (largest index, any vertex counted) is the same.
      const u8* p = vtx + offset;
      if (numIdx == 1) {
        static const bool fastScan = perf::option("XD_GX_FASTSCAN");
        if (fastScan) {
          if (idxSize == 1) {
            maxIdx = i == GX_VA_POS ? scan_max_index<false, true>(p, vtxCount, vtxSize, any)
                                    : scan_max_index<false, false>(p, vtxCount, vtxSize, any);
          } else {
            maxIdx = i == GX_VA_POS ? scan_max_index<true, true>(p, vtxCount, vtxSize, any)
                                    : scan_max_index<true, false>(p, vtxCount, vtxSize, any);
          }
          static const bool check = std::getenv("XD_GX_SCANCHECK") != nullptr;
          if (check) {
            u32 refMax = 0;
            bool refAny = false;
            const u8* q = p;
            for (u32 v = 0; v < vtxCount; ++v, q += vtxSize) {
              const u32 idx = idxSize == 2 ? (static_cast<u32>(q[0]) << 8 | q[1]) : q[0];
              if (i == GX_VA_POS && idx == skip) {
                continue;
              }
              refMax = std::max(refMax, idx);
              refAny = true;
            }
            if (refMax != maxIdx || refAny != any) {
              FATAL("XD_GX_SCANCHECK: vertex scan differs (new {} {}, old {} {})", maxIdx, any, refMax, refAny);
            }
          }
        } else if (idxSize == 1) {
          if (i == GX_VA_POS) {
            for (u32 v = 0; v < vtxCount; ++v, p += vtxSize) {
              const u32 idx = p[0];
              if (idx == skip) {
                continue;
              }
              maxIdx = idx > maxIdx ? idx : maxIdx;
              any = true;
            }
          } else {
            for (u32 v = 0; v < vtxCount; ++v, p += vtxSize) {
              const u32 idx = p[0];
              maxIdx = idx > maxIdx ? idx : maxIdx;
            }
            any = vtxCount != 0;
          }
        } else {
          if (i == GX_VA_POS) {
            for (u32 v = 0; v < vtxCount; ++v, p += vtxSize) {
              const u32 idx = static_cast<u32>(p[0]) << 8 | p[1];
              if (idx == skip) {
                continue;
              }
              maxIdx = idx > maxIdx ? idx : maxIdx;
              any = true;
            }
          } else {
            for (u32 v = 0; v < vtxCount; ++v, p += vtxSize) {
              const u32 idx = static_cast<u32>(p[0]) << 8 | p[1];
              maxIdx = idx > maxIdx ? idx : maxIdx;
            }
            any = vtxCount != 0;
          }
        }
      } else {
        for (u32 v = 0; v < vtxCount; ++v, p += vtxSize) {
          for (u32 k = 0; k < numIdx; ++k) {
            const u32 idx = idxSize == 2 ? (static_cast<u32>(p[2 * k]) << 8 | p[2 * k + 1]) : p[k];
            if (i == GX_VA_POS && idx == skip) {
              continue;
            }
            maxIdx = std::max(maxIdx, idx);
            any = true;
          }
        }
      }
      if (any) {
        const u32 elemSize = std::max<u32>(comp_type_size(attr, attrFmt.type) * comp_cnt_count(attr, attrFmt.cnt), 1);
        const u32 need = maxIdx * array.stride + elemSize;
        if (need > array.cachedRange.size) {
          array.cachedRange = push_array(array.data, need);
          changed = true;
        }
      }
    }
    offset += idxSize * numIdx;
  }
  return changed;
}

// (patch 0062) Every array an indexed attribute reads has its copy before the draw's vertices are pushed. False when
// one could not be copied (the storage buffer is full): the draw is then left out as a whole.
static bool prepare_index_arrays() noexcept {
  auto& state = g_gxState;
  for (int i = GX_VA_POS; i <= GX_VA_TEX7; ++i) {
    if (state.vtxDesc[i] != GX_INDEX8 && state.vtxDesc[i] != GX_INDEX16) {
      continue;
    }
    auto& array = state.arrays[i];
    if (array.cachedRange.size == 0) {
      const u32 size = array.size == GX_ARRAY_SIZE_UNKNOWN ? std::max<u32>(array.stride, 4) : array.size;
      array.cachedRange = push_array(array.data, size);
      if (sArrayNoRoom) {
        return false;
      }
    }
  }
  return true;
}

// The draw is dropped: noted once in a while (the first, then every 1000th).
static void drop_draw_for_full_storage(u32 totalVtxBytes, ByteReader& reader) noexcept {
  sArrayNoRoom = false;
  reader.take(totalVtxBytes);
  if (sArrayNoRoomDraws++ % 1000 == 0) {
    Log.warn("A frame's storage buffer is full ({} bytes used): {} draw(s) left out so far", gfx::storage_used(),
             sArrayNoRoomDraws);
  }
}

static void push_gx_draw(GXPrimitive prim, GXVtxFmt fmt, u16 vtxCount, gfx::Range vertRange, gfx::Range idxRange,
                         u32 numIndices) noexcept {
  auto& state = g_gxState;
  auto& cache = sDrawCache;

  DrawImmediateData immediates{.vtxStart = vertRange.offset, .currentPnMtx = state.currentPnMtx};
  for (int i = GX_VA_POS; i <= GX_VA_TEX7; ++i) {
    if (state.vtxDesc[i] != GX_INDEX8 && state.vtxDesc[i] != GX_INDEX16) {
      continue;
    }
    auto& array = state.arrays[i];
    if (array.cachedRange.size == 0) {
      // (unknown size: upload_unsized_arrays has normally uploaded it; if no vertex used it, one entry)
      const u32 size = array.size == GX_ARRAY_SIZE_UNKNOWN ? std::max<u32>(array.stride, 4) : array.size;
      array.cachedRange = push_array(array.data, size);
    }
    immediates.arrayStart[i - GX_VA_POS] = array.cachedRange.offset;
  }

  // Widescreen: a screen effect sampling a wide EFB copy is stretched whatever its shape (gx.hpp, patch 0022).
  if (!g_wideStretchDraw && wide_copy_stretch_draw()) {
    g_wideStretchDraw = true;
    state.dirty |= DirtyUniform;
  }

  const u8 lineMode = line_mode_for_prim(prim);
  const auto targetLayoutKey = gfx::get_render_target_layout().key;
  const bool pipelineValid = cache.hasPipeline && (state.dirty & DirtyPipeline) == 0 && cache.fmt == fmt &&
                             cache.lineMode == lineMode && cache.targetLayoutKey == targetLayoutKey;
  if (!pipelineValid) {
    const bool hadPipeline = cache.hasPipeline;
    const auto prevSampledTextures = cache.shaderInfo.sampledTextures;
    const auto prevSampledIndTextures = cache.shaderInfo.sampledIndTextures;
    populate_pipeline_config(cache.config, prim, fmt);
    cache.shaderInfo = build_shader_info(cache.config.shaderConfig);
#ifndef NDEBUG
    validate_shader_config(cache.config.shaderConfig, cache.shaderInfo, g_gxState.numTexGens);
#endif
    cache.pipelineRef = gfx::pipeline_ref(cache.config);
    cache.targetLayoutKey = targetLayoutKey;
    cache.fmt = fmt;
    cache.lineMode = lineMode;
    cache.hasPipeline = true;
    state.dirty = (state.dirty & ~DirtyPipeline) | DirtyUniform;
    if (!hadPipeline || prevSampledTextures != cache.shaderInfo.sampledTextures ||
        prevSampledIndTextures != cache.shaderInfo.sampledIndTextures) {
      cache.bindGeneration = 0;
    }
  }

  const bool bindGroupsValid =
      (state.dirty & DirtyTextures) == 0 && cache.bindGeneration == texture::current_bind_generation();
  if (!bindGroupsValid) {
    const auto prevBindGroup = cache.bindGroups.textureBindGroup;
    resolve_sampled_textures(cache.shaderInfo);
    cache.bindGroups = build_bind_groups(cache.shaderInfo);
    cache.bindGeneration = texture::current_bind_generation();
    state.dirty &= ~DirtyTextures;
    // For texture_size_bias uniform
    if (cache.bindGroups.textureBindGroup != prevBindGroup) {
      state.dirty |= DirtyUniform;
    }
  }

  const bool uniformValid = (state.dirty & DirtyUniform) == 0 && cache.uniformRange.size != 0;
  if (!uniformValid) {
    cache.uniformRange = build_uniform(cache.shaderInfo);
    state.dirty &= ~DirtyUniform;
  }
  if (cache.config.shaderConfig.fogRangeEnabled) {
    const auto key = fog_range_lut_key();
    if (!cache.hasFogRange || cache.fogRangeKey != key) {
      cache.fogRange = push_fog_range_lut(key);
      cache.fogRangeKey = key;
      cache.hasFogRange = true;
    }
  }
  immediates.fogRangeBase = cache.fogRange.offset / sizeof(u32);

  state.dirty &= ~DirtyImmediates;

  uint32_t instanceCount = 1;
  if (prim == GX_LINES) {
    instanceCount = vtxCount / 2;
  } else if (prim == GX_LINESTRIP) {
    instanceCount = vtxCount - 1;
  } else if (prim == GX_POINTS) {
    instanceCount = vtxCount;
  }
  if (gfx::take_push_overflow()) {
    // (patch 0067) the uniforms (or the fog table) did not fit in the frame's buffer: this draw is left out
    // (logged by the push), and the next one builds them again
    cache.uniformRange = {};
    cache.hasFogRange = false;
    state.dirty |= DirtyUniform;
    sNoMerge = true;
    return;
  }
  sNoMerge = false;
  cache.lastDrawFmt = fmt;
  gfx::push_draw_command(DrawData{
      .pipeline = cache.pipelineRef,
      .bindGroups = cache.bindGroups,
      .vertRange = vertRange,
      .idxRange = idxRange,
      .uniformRange = cache.uniformRange,
      .immediateData = immediates,
      .vtxCount = vtxCount,
      .indexCount = numIndices,
      .instanceCount = instanceCount,
      .dstAlpha = state.dstAlpha,
  });
}

static void handle_draw_unmerged(GXPrimitive prim, GXVtxFmt fmt, u16 vtxCount, gfx::Range vertRange) noexcept {
  ZoneScoped;
  u32 numIndices = 0;
  gfx::Range idxRange;

  if (prim != GX_TRIANGLES) {
    ZoneScopedN("build idx buffer");
    static ByteBuffer idxBuf;
    numIndices = prepare_idx_buffer(idxBuf, prim, 0, vtxCount);
    idxRange = gfx::push_indices(idxBuf.data(), idxBuf.size(), 4);
    idxBuf.clear();
    if (gfx::take_push_overflow()) { // (patch 0067) no room for the indices: the draw is left out
      sNoMerge = true;
      return;
    }
  }

  push_gx_draw(prim, fmt, vtxCount, vertRange, idxRange, numIndices);
}

static void draw_prim(GXPrimitive prim, GXVtxFmt fmt, u16 vtxCount, ByteReader& reader) noexcept {
  ZoneScoped;
  u32 vtxSize;
  if (g_gxState.lastVtxFmt == fmt)
    LIKELY { vtxSize = g_gxState.lastVtxSize; }
  else
    UNLIKELY { vtxSize = calc_vtx_size(fmt); }

  u32 totalVtxBytes = vtxCount * vtxSize;
  if (g_skipDraws.load(std::memory_order_relaxed))
    UNLIKELY {
      reader.take(std::min<size_t>(totalVtxBytes, reader.remaining())); // (patch 0066: testing only, no draw)
      return;
    }
  // A vertex whose position index is all ones (0xFF / 0xFFFF) is not drawn by the GX hardware: it is dropped
  // from the primitive and the next vertex takes its place. Drawn as an ordinary vertex, the shader reads array
  // element 0xFFFF, far past the array. So such vertices are taken out of the stream here and the rest is drawn.
  if (const auto posDesc = g_gxState.vtxDesc[GX_VA_POS];
      (posDesc == GX_INDEX8 || posDesc == GX_INDEX16) && vtxSize != 0 && totalVtxBytes <= reader.remaining()) {
    u32 posOff = 0;
    for (int i = GX_VA_PNMTXIDX; i < GX_VA_POS; ++i) {
      const auto d = g_gxState.vtxDesc[i];
      if (d == GX_DIRECT) {
        const auto attr = static_cast<GXAttr>(i);
        const auto& af = g_gxState.vtxFmts[fmt].attrs[i];
        posOff += comp_type_size(attr, af.type) * comp_cnt_count(attr, af.cnt);
      } else if (d == GX_INDEX8) {
        ++posOff;
      } else if (d == GX_INDEX16) {
        posOff += 2;
      }
    }
    const bool wide = posDesc == GX_INDEX16;
    const u8* src = reader.data() + reader.offset();
    auto skipped = [&](u16 v) {
      const u8* p = src + static_cast<size_t>(v) * vtxSize + posOff;
      return wide ? (p[0] == 0xFF && p[1] == 0xFF) : p[0] == 0xFF;
    };
    u16 kept = 0;
    {
      // (patch 0040) the count of vertices that stay, stepping a pointer instead of multiplying per vertex
      const u8* q = src + posOff;
      if (wide) {
        for (u16 v = 0; v < vtxCount; ++v, q += vtxSize) {
          kept += (q[0] == 0xFF && q[1] == 0xFF) ? 0 : 1;
        }
      } else {
        for (u16 v = 0; v < vtxCount; ++v, q += vtxSize) {
          kept += q[0] == 0xFF ? 0 : 1;
        }
      }
    }
    if (kept != vtxCount) {
      static std::vector<u8> compact;
      compact.clear();
      compact.reserve(static_cast<size_t>(kept) * vtxSize);
      for (u16 v = 0; v < vtxCount; ++v) {
        if (!skipped(v)) {
          compact.insert(compact.end(), src + static_cast<size_t>(v) * vtxSize,
                         src + static_cast<size_t>(v + 1) * vtxSize);
        }
      }
      reader.take(totalVtxBytes);
      if (kept != 0) {
        ByteReader sub(compact.data(), compact.size()); // (no all-ones index left: the nested call keeps it as is)
        draw_prim(prim, fmt, kept, sub);
      }
      return;
    }
  }
  // Widescreen: a full-screen layer is stretched (wide_stretch_draw); a change can't merge with the last draw.
  if (const bool stretch = gfx::efb::wide_aspect() != 0.f && totalVtxBytes <= reader.remaining() &&
                           wide_stretch_draw(fmt, reader.data() + reader.offset(), vtxCount, vtxSize);
      stretch != g_wideStretchDraw) {
    g_wideStretchDraw = stretch;
    g_gxState.dirty |= DirtyUniform;
  }
  if (totalVtxBytes > reader.remaining())
    UNLIKELY { handle_draw_overrun(totalVtxBytes, reader); }

  const u64 scanT0 = perf::stats_on() ? perf::now_ns() : 0;
  if (upload_unsized_arrays(fmt, reader.data() + reader.offset(), vtxCount, vtxSize)) {
    g_gxState.dirty |= DirtyImmediates;
  }
  if (scanT0 != 0) {
    perf::g.scanNs += perf::now_ns() - scanT0;
    perf::g.scanVerts += vtxCount;
  }
  if (sArrayNoRoom || !prepare_index_arrays()) {
    drop_draw_for_full_storage(totalVtxBytes, reader);
    return;
  }

  const bool cleanState = g_gxState.dirty == 0 && fmt == sDrawCache.lastDrawFmt && sDrawCache.lineMode == 0 &&
                          prim != GX_LINES && prim != GX_LINESTRIP && prim != GX_POINTS;
  auto* lastDraw = cleanState ? gfx::get_last_draw_command<DrawData>() : nullptr;
  const bool canMerge = lastDraw != nullptr && lastDraw->instanceCount == 1 && !sNoMerge;
  // Photo modes: 2D hidden (AuroraSetViewOverride).
  if (view_override_hides_draw())
    UNLIKELY {
      reader.take(totalVtxBytes);
      return;
    }

  // Push raw vertex data to buffer. Merged draws must remain contiguous with the previous range.
  const auto vertexData = reader.take(totalVtxBytes);
  // In-between pictures (AuroraInterpSetMode): what this draw is, so the same draw is found in the next picture.
  // A model (indexed positions): its primitive, vertex layout, indices (the mesh itself: they don't change while
  // the model moves) and the addresses of its vertex arrays; loosely, the same without the addresses. A sprite,
  // glyph or particle (positions in the command): its layout and its corners and texture coordinates (the same
  // piece of the same picture, not its colours: fades); loosely, its layout alone. Not the textures (animated
  // ones change every picture). And the position matrices its vertices really use.
  // (While a picture is drawn again only the draws that have transforms built are looked up.)
  const bool interp = interp_recording() || (!canMerge && interp_active());
  u16 interpSlots = 0;
  if (interp)
    UNLIKELY {
      const auto& state = g_gxState;
      const bool indexed = state.vtxDesc[GX_VA_POS] == GX_INDEX8 || state.vtxDesc[GX_VA_POS] == GX_INDEX16;
      const u32 shape[3] = {static_cast<u32>(prim), static_cast<u32>(fmt), indexed ? vtxCount : 0u};
      HashType loose = xxh3_hash_s(state.vtxDesc.data(), sizeof(state.vtxDesc), 1);
      loose = xxh3_hash_s(shape, sizeof(shape), loose);
      HashType id = loose;
      if (indexed) {
        loose = xxh3_hash_s(vertexData.data(), vertexData.size(), loose);
        id = loose;
        for (int i = GX_VA_POS; i <= GX_VA_TEX7; ++i) {
          if (state.vtxDesc[i] == GX_INDEX8 || state.vtxDesc[i] == GX_INDEX16) {
            id = xxh3_hash_s(&state.arrays[i].data, sizeof(void*), id);
          }
        }
      } else if (vtxSize != 0) {
        // (every attribute but the two colours, vertex by vertex)
        const auto& vtxFmt = state.vtxFmts[fmt];
        u32 offset = 0, skipFrom = UINT32_MAX, skipTo = 0;
        for (int i = GX_VA_PNMTXIDX; i <= GX_VA_TEX7; ++i) {
          const auto attr = static_cast<GXAttr>(i);
          u32 size = 0;
          if (state.vtxDesc[i] == GX_DIRECT) {
            size = comp_type_size(attr, vtxFmt.attrs[i].type) * comp_cnt_count(attr, vtxFmt.attrs[i].cnt);
          } else if (state.vtxDesc[i] == GX_INDEX8) {
            size = i == GX_VA_NRM && vtxFmt.attrs[i].cnt == GX_NRM_NBT3 ? 3 : 1;
          } else if (state.vtxDesc[i] == GX_INDEX16) {
            size = i == GX_VA_NRM && vtxFmt.attrs[i].cnt == GX_NRM_NBT3 ? 6 : 2;
          }
          if ((i == GX_VA_CLR0 || i == GX_VA_CLR1) && size != 0) {
            skipFrom = std::min(skipFrom, offset);
            skipTo = offset + size;
          }
          offset += size;
        }
        const u8* vtx = vertexData.data();
        id = xxh3_hash_s(&vtxCount, sizeof(vtxCount), id);
        if (skipFrom >= vtxSize || skipTo > vtxSize) {
          id = xxh3_hash_s(vtx, vertexData.size(), id);
        } else {
          for (u32 v = 0; v < vtxCount; ++v, vtx += vtxSize) {
            if (skipFrom != 0) {
              id = xxh3_hash_s(vtx, skipFrom, id);
            }
            if (skipTo < vtxSize) {
              id = xxh3_hash_s(vtx + skipTo, vtxSize - skipTo, id);
            }
          }
        }
      }
      if (!interp_recording()) {
        // (the record has them)
      } else if (state.vtxDesc[GX_VA_PNMTXIDX] == GX_DIRECT && vtxSize != 0) {
        const u8* vtx = vertexData.data();
        for (u32 v = 0; v < vtxCount; ++v, vtx += vtxSize) {
          const u32 slot = vtx[0] / 3u;
          interpSlots |= slot < MaxPnMtx ? static_cast<u16>(1u << slot) : u16{0};
        }
      } else {
        interpSlots = static_cast<u16>(1u << (state.currentPnMtx % MaxPnMtx));
      }
      interp_set_draw(id != 0 ? id : 1, loose != 0 ? loose : 1, !indexed);
    }
  gfx::take_push_overflow();
  gfx::Range vertRange = gfx::push_verts(vertexData.data(), vertexData.size(), canMerge ? 0 : 4);
  if (gfx::take_push_overflow()) {
    // (patch 0067) no room for the vertices in the frame's buffer: this draw is left out (logged by the push)
    sNoMerge = true;
    if (interp)
      UNLIKELY { interp_draw_done(interpSlots); }
    return;
  }

  // Try to merge with previous draw call
  if (canMerge) {
    u32 numIndices = 0;
    gfx::Range idxRange;
    static ByteBuffer idxBuf;
    const bool hadIndexRange = lastDraw->idxRange.size != 0;
    const u32 prevIndexCount = lastDraw->indexCount;
    if (lastDraw->indexCount == 0 && prim != GX_TRIANGLES) {
      // Generate triangle index buffer for previous draw
      lastDraw->indexCount = prepare_idx_buffer(idxBuf, GX_TRIANGLES, 0, lastDraw->vtxCount);
    }
    if (lastDraw->indexCount != 0) {
      numIndices += prepare_idx_buffer(idxBuf, prim, lastDraw->vtxCount, vtxCount);
      idxRange = gfx::push_indices(idxBuf.data(), idxBuf.size(), hadIndexRange ? 0 : 4);
      idxBuf.clear();
      if (gfx::take_push_overflow()) {
        // (patch 0067) no room for the indices: this draw is left out and the one before stays as it was
        lastDraw->indexCount = prevIndexCount;
        sNoMerge = true;
        if (interp)
          UNLIKELY { interp_draw_done(interpSlots); }
        return;
      }
    }
    CHECK(lastDraw->vertRange.offset + lastDraw->vertRange.size == vertRange.offset,
          "Non-consecutive vertex ranges ({} < {})", lastDraw->vertRange.offset + lastDraw->vertRange.size,
          vertRange.offset);
    if (hadIndexRange) {
      CHECK(lastDraw->idxRange.offset + lastDraw->idxRange.size == idxRange.offset,
            "Non-consecutive index ranges ({} < {})", lastDraw->idxRange.offset + lastDraw->idxRange.size,
            idxRange.offset);
    }
    lastDraw->vertRange.size += vertRange.size;
    if (lastDraw->idxRange.size == 0) {
      lastDraw->idxRange = idxRange;
    } else {
      lastDraw->idxRange.size += idxRange.size;
    }
    lastDraw->vtxCount += vtxCount;
    lastDraw->indexCount += numIndices;
    gfx::detail::increment_merged_draw_count();
    if (interp)
      UNLIKELY { interp_draw_done(interpSlots); }
    return;
  }

  handle_draw_unmerged(prim, fmt, vtxCount, vertRange);
  if (interp)
    UNLIKELY { interp_draw_done(interpSlots); }
}

static void handle_draw(u8 cmd, ByteReader& reader) noexcept {
  const auto fmt = static_cast<GXVtxFmt>(cmd & CP_VAT_MASK);
  const auto prim = static_cast<GXPrimitive>(cmd & CP_OPCODE_MASK);
  draw_prim(prim, fmt, reader.read<u16>(), reader);
}

void handle_aurora(ByteReader& reader) noexcept {
  ZoneScoped;
  const u16 subCmd = reader.read<u16>();

  if (subCmd == GX_AURORA_LOAD_VIEWPORT_RENDER) {
    const f32 left = reader.read<f32>();
    const f32 top = reader.read<f32>();
    const f32 width = reader.read<f32>();
    const f32 height = reader.read<f32>();
    const f32 nearZ = reader.read<f32>();
    const f32 farZ = reader.read<f32>();
    set_render_viewport({
        .left = left,
        .top = top,
        .width = width,
        .height = height,
        .znear = nearZ,
        .zfar = farZ,
    });
  } else if (subCmd == GX_AURORA_LOAD_SCISSOR_RENDER) {
    const s32 left = reader.read<s32>();
    const s32 top = reader.read<s32>();
    const s32 width = reader.read<s32>();
    const s32 height = reader.read<s32>();
    set_render_scissor({left, top, width, height});
  } else if (subCmd == GX_AURORA_LOAD_PROJECTION_FULL) {
    auto& proj = g_gxState.proj;
    for (int r = 0; r < 4; ++r) {
      for (int c = 0; c < 4; ++c) {
        proj[r][c] = reader.read<f32>();
      }
    }
    // Invalidate projection XF regs
    for (u32 reg = 0x20; reg <= 0x26; ++reg) {
      g_gxState.xfRegValid.reset(reg);
    }
    g_gxState.dirty |= DirtyUniform;
  } else if (subCmd >= GX_AURORA_LOAD_ARRAYBASE && subCmd <= (GX_AURORA_LOAD_ARRAYBASE | 0x0f)) {
    const u32 attrIdx = subCmd - GX_AURORA_LOAD_ARRAYBASE + GX_VA_POS;
    const u64 arrayAddr = reader.read<u64>();
    const u32 arraySize = reader.read<u32>();
    const bool le = reader.read<u8>() == 1;

    auto& array = g_gxState.arrays[attrIdx];
    const auto newData = reinterpret_cast<void*>(arrayAddr);
    if (array.data != newData || array.size != arraySize || array.le != le) {
      if (array.le != le) {
        // Endianness is baked into the shader
        g_gxState.dirty |= DirtyPipeline;
      }
      array.data = newData;
      array.size = arraySize;
      array.le = le;
      array.cachedRange = {};
      g_gxState.dirty |= DirtyImmediates;
    }
  } else if (subCmd == GX_AURORA_LOAD_TEXOBJ) {
    const auto texMapId = reader.read<u8>();
    CHECK(texMapId < MaxTextures, "invalid texture map id {}", texMapId);
    auto& slot = g_gxState.loadedTextures[texMapId];
    const auto newData = reinterpret_cast<const void*>(reader.read<u64>());
    const u32 newWidth = reader.read<u32>();
    const u32 newHeight = reader.read<u32>();
    const auto newFormat = static_cast<GXTexFmt>(reader.read<u32>());
    const auto newTlut = static_cast<GXTlut>(reader.read<u32>());
    u8 newFlags = slot.flags & ~0x80u; // Reset no-cache flag
    if (reader.read<u8>() != 0) {
      newFlags |= 1u;
    } else {
      newFlags &= ~1u;
    }
    const u32 newTexObjId = reader.read<u32>();
    const u32 newTexDataVersion = reader.read<u32>();
    if (slot.data != newData || slot.mWidth != newWidth || slot.mHeight != newHeight ||
        slot.mFormat != static_cast<u32>(newFormat) || slot.tlut != newTlut || slot.flags != newFlags ||
        slot.texObjId != newTexObjId || slot.texDataVersion != newTexDataVersion) {
      slot.data = newData;
      slot.mWidth = newWidth;
      slot.mHeight = newHeight;
      slot.mFormat = newFormat;
      slot.tlut = newTlut;
      slot.flags = newFlags;
      slot.texObjId = newTexObjId;
      slot.texDataVersion = newTexDataVersion;
      g_gxState.dirty |= DirtyTextures;
    }
  } else if (subCmd == GX_AURORA_SET_TEX_IMG_PTR) {
    const auto texMapId = reader.read<u8>();
    CHECK(texMapId < MaxTextures, "invalid texture map id {}", texMapId);
    auto& slot = g_gxState.loadedTextures[texMapId];
    const auto newData = reinterpret_cast<const void*>(reader.read<u64>());
    if (slot.data != newData) {
      slot.data = newData;
      slot.texObjId = 0;
      slot.texDataVersion = 0;
      g_gxState.dirty |= DirtyTextures;
    }
  } else if (subCmd == GX_AURORA_LOAD_TLUT) {
    const auto idx = reader.read<u8>();
    CHECK(idx < MaxTluts, "invalid tlut slot {}", idx);
    auto& slot = g_gxState.loadedTluts[idx];
    const auto newData = reinterpret_cast<const void*>(reader.read<u64>());
    const auto newFormat = static_cast<GXTlutFmt>(reader.read<u32>());
    const u16 newNumEntries = reader.read<u16>();
    const u32 newTlutObjId = reader.read<u32>();
    const u32 newTlutDataVersion = reader.read<u32>();
    const u8 newFlags = slot.flags & ~0x80u; // Reset no-cache flag
    if (slot.data != newData || slot.format != newFormat || slot.numEntries != newNumEntries ||
        slot.tlutObjId != newTlutObjId || slot.tlutDataVersion != newTlutDataVersion || slot.flags != newFlags) {
      if (slot.tlutObjId != newTlutObjId || slot.tlutDataVersion != newTlutDataVersion) {
        texture::invalidate_bindings();
      }
      slot.data = newData;
      slot.format = newFormat;
      slot.numEntries = newNumEntries;
      slot.tlutObjId = newTlutObjId;
      slot.tlutDataVersion = newTlutDataVersion;
      slot.flags = newFlags;
      g_gxState.dirty |= DirtyTextures;
    }
  } else if (subCmd == GX2_SET_POLYGON_OFFSET) {
    const f32 frontOffset = reader.read<f32>();
    const f32 frontScale = reader.read<f32>();
    const f32 backOffset = reader.read<f32>();
    const f32 backScale = reader.read<f32>();
    const f32 clamp = reader.read<f32>();
    if (g_gxState.frontOffset != frontOffset || g_gxState.frontScale != frontScale ||
        g_gxState.backOffset != backOffset || g_gxState.backScale != backScale || g_gxState.clamp != clamp) {
      g_gxState.frontOffset = frontOffset;
      g_gxState.frontScale = frontScale;
      g_gxState.backOffset = backOffset;
      g_gxState.backScale = backScale;
      g_gxState.clamp = clamp;
      g_gxState.dirty |= DirtyPipeline;
    }
  } else if (subCmd == GX_AURORA_SET_DRAWS_BLOCKING) {
    const bool blocking = reader.read<u8>() != 0;
    if (g_gxState.drawsBlocking != blocking) {
      g_gxState.drawsBlocking = blocking;
      g_gxState.dirty |= DirtyPipeline;
    }
  } else if (subCmd == GX_AURORA_LOAD_COPY_SRC) {
    const s32 left = reader.read<s32>();
    const s32 top = reader.read<s32>();
    const s32 width = reader.read<s32>();
    const s32 height = reader.read<s32>();
    g_gxState.texCopySrc = {left, top, width, height};
  } else if (subCmd == GX_AURORA_LOAD_COPY_DST) {
    g_gxState.texCopyDstWidth = reader.read<u32>();
    g_gxState.texCopyDstHeight = reader.read<u32>();
    g_gxState.texCopyFmt = static_cast<GXTexFmt>(reader.read<u32>());
    reader.skip(1); // mipmap is not implemented, but remains part of the command payload
    g_gxState.texCopyDstWide = true;
  } else if (subCmd == GX_AURORA_LOAD_COPY_DEST) {
    g_gxState.texCopyDest = reinterpret_cast<const void*>(reader.read<u64>());
  } else if (subCmd == GX_AURORA_LOAD_DISP_COPY_SRC) {
    const s32 left = reader.read<s32>();
    const s32 top = reader.read<s32>();
    const s32 width = reader.read<s32>();
    const s32 height = reader.read<s32>();
    g_gxState.dispCopySrc = {left, top, width, height};
  } else if (subCmd == GX_AURORA_READBACK_CAPTURE_PEEKS) {
    readback::handle_capture_peeks(reader);
  } else if (subCmd == GX_AURORA_READBACK_CAPTURE_COPIES) {
    readback::handle_capture_copies(reader);
  } else if (subCmd == GX_AURORA_READBACK_CAPTURE_COLOR) {
    readback::handle_capture_color(reader);
  } else if (subCmd == GX_AURORA_BEGIN_OFFSCREEN) {
    const u32 width = reader.read<u32>();
    const u32 height = reader.read<u32>();
    gfx::begin_offscreen(width, height);
  } else if (subCmd == GX_AURORA_END_OFFSCREEN) {
    gfx::end_offscreen();
  } else if (subCmd == GX_AURORA_DESTROY_TEXOBJ) {
    evict_texture_object(reader.read<u32>());
  } else if (subCmd == GX_AURORA_DESTROY_TLUT) {
    evict_tlut_object(reader.read<u32>());
  } else if (subCmd == GX_AURORA_DESTROY_COPY_TEX) {
    evict_copy_texture(reinterpret_cast<const void*>(reader.read<u64>()));
  } else if (subCmd == GX_AURORA_DRAW_SIZED) {
    const u8 cmd = reader.read<u8>();
    const u32 byteLen = reader.read<u32>();
    const GXVtxFmt fmt = static_cast<GXVtxFmt>(cmd & CP_VAT_MASK);
    const GXPrimitive prim = static_cast<GXPrimitive>(cmd & CP_OPCODE_MASK);
    if (byteLen != 0) {
      u32 vtxSize;
      if (g_gxState.lastVtxFmt == fmt) {
        vtxSize = g_gxState.lastVtxSize;
      } else {
        vtxSize = calc_vtx_size(fmt);
      }
      AURORA_ASSERT(vtxSize != 0 && byteLen % vtxSize == 0,
                    "GX_AURORA_DRAW_SIZED: {} bytes is not a whole number of size-{} vertices", byteLen, vtxSize);
      u32 vtxCount = byteLen / vtxSize;
      AURORA_ASSERT(vtxCount <= 0xFFFF, "GX_AURORA_DRAW_SIZED: too many vertices ({})", vtxCount);
      draw_prim(prim, fmt, static_cast<u16>(vtxCount), reader);
    }
  } else if (subCmd == GX_AURORA_DRAW_INDEXED) {
    ZoneScopedN("DRAW_INDEXED");
    const u8 cmd = reader.read<u8>();
    const u16 vtxCount = reader.read<u16>();
    const u32 indexCount = reader.read<u32>();
    const GXVtxFmt fmt = static_cast<GXVtxFmt>(cmd & CP_VAT_MASK);
    const GXPrimitive prim = static_cast<GXPrimitive>(cmd & CP_OPCODE_MASK);
    AURORA_ASSERT(prim == GX_TRIANGLES, "GX_AURORA_DRAW_INDEXED: primitive must be GX_TRIANGLES, got {}",
                  static_cast<u32>(prim));
    const size_t idxBytes = static_cast<size_t>(indexCount) * sizeof(u16);
    // Index data is always host-endian; push it to the GPU buffer as-is
    const auto indexData = reader.take(idxBytes);
    gfx::take_push_overflow();
    const gfx::Range idxRange = gfx::push_indices(indexData.data(), indexData.size(), 4);
    u32 vtxSize;
    if (g_gxState.lastVtxFmt == fmt) {
      vtxSize = g_gxState.lastVtxSize;
    } else {
      vtxSize = calc_vtx_size(fmt);
    }
    const u32 totalVtxBytes = vtxCount * vtxSize;
    const auto vertexData = reader.take(totalVtxBytes);
    const gfx::Range vertRange = gfx::push_verts(vertexData.data(), vertexData.size(), 4);
    const bool noRoom = gfx::take_push_overflow(); // (patch 0067) the draw is left out (logged by the push)
    if (noRoom) {
      sNoMerge = true;
    }
    interp_set_draw(0, 0, false); // (in-between pictures: not a draw that can be told apart)
    if (indexCount != 0 && !noRoom && !g_skipDraws.load(std::memory_order_relaxed) && !view_override_hides_draw()) {
      push_gx_draw(prim, fmt, vtxCount, vertRange, idxRange, indexCount);
      interp_draw_done(static_cast<u16>((1u << MaxPnMtx) - 1));
    }
  } else if (subCmd == GX_AURORA_DEBUG_GROUP_PUSH) {
    auto label = reader.read_string();
    gfx::push_debug_group(std::move(label));
  } else if (subCmd == GX_AURORA_DEBUG_GROUP_POP) {
    pop_debug_group();
  } else if (subCmd == GX_AURORA_DEBUG_MARKER_INSERT) {
    auto label = reader.read_string();
    gfx::insert_debug_marker(std::move(label));
  } else if (subCmd == GX_AURORA_CLEAR) {
    const auto flags = reader.read<u8>();
    const gfx::ClipRect rect{
        .x = static_cast<int32_t>(reader.read<u32>()),
        .y = static_cast<int32_t>(reader.read<u32>()),
        .width = static_cast<int32_t>(reader.read<u32>()),
        .height = static_cast<int32_t>(reader.read<u32>()),
    };
    const GXColor color{reader.read<u8>(), reader.read<u8>(), reader.read<u8>(), reader.read<u8>()};
    const auto z = reader.read<u32>();
    clear_efb(rect, (flags & 0x08) != 0, (flags & 0x01) != 0, (flags & 0x02) != 0, (flags & 0x04) != 0, color, z);
  }

  else {
    Log.error("Unknown Aurora subcommand: {:04X}", subCmd);
  }
}

uint64_t batch_epoch() noexcept { return sProcessDepth > 0 ? sArrayHashEpoch : 0; }

void clear_draw_cache(bool keepArrays) noexcept {
  ++sArrayHashEpoch;
  sFastArrayUploads.clear();
  sFastArrayBytes = 0;
  sArraysKept = keepArrays;
  sDrawCache.bindGeneration = 0;
  sDrawCache.uniformRange = {};
  sDrawCache.fogRange = {};
  sDrawCache.hasFogRange = false;
  if (!keepArrays) {
    sArrayUploads.clear();
  }
}

void set_called_list_tap(AuroraCalledListTap tap) noexcept { sCalledListTap.store(tap, std::memory_order_release); }

void set_called_list_replay(const AuroraCalledList* lists, uint32_t count) noexcept {
  sReplayLists = count > 0 ? lists : nullptr;
  sReplayCount = count;
  sReplayNext = 0;
}

} // namespace aurora::gx::fifo
