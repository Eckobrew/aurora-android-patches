#include "gpu_prof.hpp"

#include "../internal.hpp"
#include "gpu.hpp"

#include <tracy/Tracy.hpp>

// Port patch 0028 (gpu-timing): the profiler also runs without Tracy when aurora_set_gpu_timing() asked for it
// before start-up, and then logs how long the GPU took per frame and per pass (see report_window below).
#ifdef TRACY_ENABLE
#include <tracy/TracyC.h>
#endif

#include <aurora/gfx.h>
#include <aurora/gpu_timing.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <bitset>
#include <chrono>
#include <cctype>
#include <cstring>
#include <map>
#include <string>
#include <utility>
#include <vector>

#include <absl/container/flat_hash_map.h>
#include <magic_enum.hpp>

namespace aurora::webgpu::gpu_prof {
namespace {
Module Log("aurora::webgpu::gpu_prof");

// Each zone consumes a begin/end timestamp pair.
// The last pair is reserved for the frame zone.
constexpr uint32_t MaxZones = 511; // (patch 0028: was 127; the game's frames can have more passes)
constexpr uint32_t QueryCount = MaxZones * 2 + 2;
constexpr uint32_t FrameBeginQuery = MaxZones * 2;
constexpr uint32_t FrameEndQuery = MaxZones * 2 + 1;
constexpr uint64_t ReadbackSize = QueryCount * sizeof(uint64_t);
constexpr size_t RingDepth = 4;
constexpr uint8_t ContextId = 0;
constexpr uint64_t SaneFrameGapNs = UINT64_C(5'000'000'000);

enum class EventKind : uint8_t {
  ZoneBegin,
  PassBegin,
  End,
};

struct Event {
  const char* name; // static lifetime; nullptr for End
  uint32_t query;
  EventKind kind;
};

enum class SlotState : uint8_t {
  Free,
  Recording,
  InFlight,
  Mapped,
  Failed,
};

struct Slot {
  wgpu::Buffer readback;
  std::vector<Event> events;
  uint32_t passCount = 0;
  int64_t submitNs = 0;
  std::atomic<SlotState> state{SlotState::Free};
};

struct TimestampBounds {
  uint64_t begin = 0;
  uint64_t end = 0;

  bool valid() const { return begin != 0 && end > begin; }
};

bool g_enabled = false;
bool g_timestampsEnabled = false;
wgpu::QuerySet g_querySet;
wgpu::Buffer g_resolveBuffer;
std::array<Slot, RingDepth> g_slots;
size_t g_recordSlot = 0;
size_t g_emitSlot = 0;
bool g_frameActive = false;
bool g_framePending = false;
uint32_t g_zoneCount = 0;

bool g_contextEmitted = false;
uint16_t g_queryId = 0;
uint64_t g_lastEmittedTs = 0;
uint64_t g_lastFrameEnd = 0;

int64_t now_ns() {
  return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch())
      .count();
}

// Tracy keeps references to zone names; intern them for static lifetime.
const char* intern_name(std::string_view name) {
  static absl::flat_hash_map<std::string, const char*> names;
  const auto it = names.find(name);
  if (it != names.end()) {
    return it->second;
  }
  char* stable = new char[name.size() + 1];
  std::memcpy(stable, name.data(), name.size());
  stable[name.size()] = '\0';
  names.emplace(name, stable);
  return stable;
}

// --- Patch 0028: GPU timing without Tracy ---------------------------------------------------------------
// Totals over a reporting window (default 10 s), logged by after_submit() on the render worker. GPU times come
// from the timestamp queries above (a frame = first to last timestamp of one GX frame packet; a pass = its
// begin/end pair; a zone includes the passes recorded inside it). CPU times: "record" = the GX thread from
// begin_frame to end_frame, "worker" = the render worker's encode + submit of that frame.
float g_reportSeconds = 0.f;
struct NameTotal {
  uint64_t ns = 0;
  uint32_t count = 0;
};
struct Window {
  int64_t startNs = 0;
  uint32_t frames = 0;
  uint64_t gpuNs = 0;
  uint64_t busyNs = 0;
  std::vector<uint32_t> frameUs;
  std::map<std::string, NameTotal> names;
  uint32_t overflowFrames = 0;
  // Bytes sent to the GPU per frame (AuroraStats, summed at each frame_end) and draws.
  uint64_t statFrames = 0, verts = 0, uniforms = 0, indices = 0, storage = 0, textures = 0, draws = 0;
};
Window g_window;
std::atomic_int64_t g_cpuNs[2]{};
std::atomic_uint32_t g_cpuCount[2]{};
std::atomic_uint32_t g_cpuMaxUs[2]{};
std::atomic_bool g_overflowed{false};
int64_t g_workerStartNs = 0; // (render worker only)

void report_window(int64_t now) {
  auto& w = g_window;
  const double seconds = double(now - w.startNs) * 1e-9;
  if (w.frames == 0) {
    Log.info("[gpu timing] {:.1f} s: {} frames ({:.1f}/s), GPU time not measured (no timestamp queries here)",
             seconds, w.statFrames, w.statFrames / seconds);
  } else {
    std::sort(w.frameUs.begin(), w.frameUs.end());
    const double avg = double(w.gpuNs) * 1e-6 / w.frames;
    const double p95 = w.frameUs[std::min<size_t>(w.frameUs.size() - 1, w.frameUs.size() * 95 / 100)] * 1e-3;
    const double mx = w.frameUs.back() * 1e-3;
    Log.info("[gpu timing] {:.1f} s: {} frames ({:.1f}/s), GPU {:.2f} ms/frame (passes busy {:.2f}, p95 {:.2f}, max "
             "{:.2f}){}",
             seconds, w.frames, w.frames / seconds, avg, double(w.busyNs) * 1e-6 / w.frames, p95, mx,
             w.overflowFrames != 0 ? fmt::format(", {} frames had more than {} passes (rest not timed)",
                                                 w.overflowFrames, MaxZones)
                                   : std::string{});
    std::vector<std::pair<std::string, NameTotal>> sorted(w.names.begin(), w.names.end());
    std::sort(sorted.begin(), sorted.end(), [](const auto& a, const auto& b) { return a.second.ns > b.second.ns; });
    for (const auto& [name, total] : sorted) {
      Log.info("[gpu timing]   {:<22} {:7.3f} ms/frame {:5.1f}%  {:6.1f} per frame", name,
               double(total.ns) * 1e-6 / w.frames, 100.0 * double(total.ns) / double(std::max<uint64_t>(1, w.gpuNs)),
               double(total.count) / w.frames);
    }
  }
  if (w.statFrames != 0) {
    const double n = double(w.statFrames) * 1024.0;
    Log.info("[gpu timing]   uploads per frame: vertices {:.0f} KB, uniforms {:.0f} KB, indices {:.0f} KB, storage "
             "{:.0f} KB, textures {:.0f} KB; {:.0f} draws",
             w.verts / n, w.uniforms / n, w.indices / n, w.storage / n, w.textures / n,
             double(w.draws) / double(w.statFrames));
  }
  static constexpr const char* CpuNames[2] = {"record (GX thread)", "worker (encode+submit)"};
  for (int i = 0; i < 2; ++i) {
    const uint32_t n = g_cpuCount[i].exchange(0);
    const int64_t ns = g_cpuNs[i].exchange(0);
    const uint32_t mxUs = g_cpuMaxUs[i].exchange(0);
    if (n != 0) {
      Log.info("[gpu timing]   CPU {:<22} {:7.3f} ms/frame (max {:.2f}), {} frames", CpuNames[i],
               double(ns) * 1e-6 / n, mxUs * 1e-3, n);
    }
  }
  w = Window{};
  w.startNs = now;
}

void accumulate(const Slot& slot, const uint64_t* ts, uint64_t frameBegin, uint64_t frameEnd) {
  if (g_reportSeconds <= 0.f) {
    return;
  }
  auto& w = g_window;
  const int64_t now = now_ns();
  if (w.startNs == 0) {
    w.startNs = now;
  }
  ++w.frames;
  w.gpuNs += frameEnd - frameBegin;
  w.frameUs.push_back(static_cast<uint32_t>(std::min<uint64_t>((frameEnd - frameBegin) / 1000, UINT32_MAX)));
  if (g_overflowed.exchange(false)) {
    ++w.overflowFrames;
  }
  std::vector<std::pair<const char*, uint64_t>> open;
  uint64_t topEnd = 0;
  for (const auto& event : slot.events) {
    const uint64_t t = ts[event.query];
    if (event.kind != EventKind::End) {
      open.emplace_back(event.name, t);
      continue;
    }
    if (open.empty()) {
      continue;
    }
    const auto [name, begin] = open.back();
    open.pop_back();
    if (begin == 0 || t < begin) {
      continue; // never written (e.g. no encoder timestamps on this backend)
    }
    std::string_view key{name}; // "EFB 3" -> "EFB": passes counted by kind, not by their place in the frame
    while (!key.empty() && (std::isdigit(static_cast<unsigned char>(key.back())) || key.back() == ' ')) {
      key.remove_suffix(1);
    }
    auto& total = w.names[std::string{key.empty() ? std::string_view{name} : key}];
    total.ns += t - begin;
    ++total.count;
    if (open.empty()) { // top level: busy time without the gaps between passes, nested time not counted twice
      w.busyNs += t - std::max(begin, topEnd);
      topEnd = std::max(topEnd, t);
    }
  }
  if (double(now - w.startNs) * 1e-9 >= g_reportSeconds) {
    report_window(now);
  }
}

#ifdef TRACY_ENABLE
// tracy::GpuContextType not exposed through TracyC.h
uint8_t tracy_context_type(wgpu::BackendType backend) {
  switch (backend) {
  case wgpu::BackendType::OpenGL:
  case wgpu::BackendType::OpenGLES:
    return 1; // OpenGl
  case wgpu::BackendType::Vulkan:
    return 2; // Vulkan
  case wgpu::BackendType::D3D12:
    return 4; // Direct3D12
  case wgpu::BackendType::D3D11:
    return 5; // Direct3D11
  case wgpu::BackendType::Metal:
    return 6; // Metal
  default:
    return 7; // Custom
  }
}

void emit_context(const Slot& slot, uint64_t frameBegin) {
  // Tracy has no notion of WebGPU's opaque timestamp epoch, so the context
  // anchor pairs a GPU timestamp with "now" at emission. Shift the timestamp
  // by the time elapsed since this frame was submitted, so the frame zone
  // lands at the submit point on the timeline instead of trailing it by the
  // readback latency. Residual error is the GPU's submit-to-execute delay.
  const int64_t anchor = static_cast<int64_t>(frameBegin) + (now_ns() - slot.submitNs);
  ___tracy_emit_gpu_new_context_serial({
      .gpuTime = anchor,
      .period = 1.0f,
      .context = ContextId,
      .flags = 0,
      .type = tracy_context_type(g_backendType),
  });
  const std::string name =
      fmt::format("{} ({})", std::string_view{g_adapterInfo.device}, magic_enum::enum_name(g_backendType));
  ___tracy_emit_gpu_context_name_serial({
      .context = ContextId,
      .name = name.c_str(),
      .len = static_cast<uint16_t>(std::min<size_t>(name.size(), UINT16_MAX)),
  });
}

void emit_zone_begin(const char* name, uint64_t gpuNs) {
  const uint64_t srcloc = ___tracy_alloc_srcloc_name(0, "aurora", 6, "gpu_prof", 8, name, std::strlen(name), 0);
  const uint16_t queryId = g_queryId++;
  ___tracy_emit_gpu_zone_begin_alloc_serial({.srcloc = srcloc, .queryId = queryId, .context = ContextId});
  ___tracy_emit_gpu_time_serial({.gpuTime = int64_t(gpuNs), .queryId = queryId, .context = ContextId});
}

void emit_zone_end(uint64_t gpuNs) {
  const uint16_t queryId = g_queryId++;
  ___tracy_emit_gpu_zone_end_serial({.queryId = queryId, .context = ContextId});
  ___tracy_emit_gpu_time_serial({.gpuTime = int64_t(gpuNs), .queryId = queryId, .context = ContextId});
}
#endif

TimestampBounds event_bounds(const Slot& slot, const uint64_t* ts) {
  TimestampBounds bounds;
  for (const auto& event : slot.events) {
    const uint64_t t = ts[event.query];
    if (t == 0) {
      continue;
    }
    if (bounds.begin == 0 || t < bounds.begin) {
      bounds.begin = t;
    }
    if (t > bounds.end) {
      bounds.end = t;
    }
  }
  return bounds;
}

void emit_frame(Slot& slot) {
  const auto* ts = static_cast<const uint64_t*>(slot.readback.GetConstMappedRange(0, ReadbackSize));
  if (ts == nullptr) {
    return;
  }

  // Prefer recorded work bounds. Some backends expose encoder timestamps but
  // report startup/epoch values that are not stable enough to anchor Tracy's
  // GPU context, while pass timestamps are already what the emitted zones use.
  const TimestampBounds zoneBounds = event_bounds(slot, ts);
  uint64_t frameBegin = zoneBounds.begin;
  uint64_t frameEnd = zoneBounds.end;
  if (!zoneBounds.valid() && g_timestampsEnabled) {
    frameBegin = ts[FrameBeginQuery];
    frameEnd = ts[FrameEndQuery];
  }
  if (frameBegin == 0 || frameEnd <= frameBegin) {
    return;
  }
  accumulate(slot, ts, frameBegin, frameEnd);

  const uint64_t lastFrameEnd = std::exchange(g_lastFrameEnd, frameEnd);
  if (lastFrameEnd != 0) {
    if (frameBegin < lastFrameEnd) {
      if (frameEnd <= lastFrameEnd || frameEnd - lastFrameEnd >= SaneFrameGapNs) {
        return;
      }
      // Some Dawn/Metal timestamp query begins can remain pinned to an old
      // value while end timestamps advance normally. Use consecutive frame
      // ends to keep Tracy's timeline monotonic in that case.
      frameBegin = lastFrameEnd;
    } else if (frameBegin - lastFrameEnd >= SaneFrameGapNs) {
      return;
    }
  }

#ifndef TRACY_ENABLE
}
#else
  if (!TracyIsConnected) {
    return;
  }

  if (!g_contextEmitted) {
    if (lastFrameEnd == 0) {
      return;
    }
    emit_context(slot, frameBegin);
    g_contextEmitted = true;
  }

  // Tracy requires GPU zones within a context to be properly nested in
  // time, and treats large backward jumps as timer wraparound. The recorded
  // events mirror encode order, which matches GPU execution order. Clamp
  // to keep the stream monotonic.
  uint64_t prev = std::max(g_lastEmittedTs, frameBegin);
  const uint64_t endBound = std::max(frameEnd, prev);
  const auto clamped = [&prev, endBound](uint64_t t) {
    prev = std::min(std::max(t, prev), endBound);
    return prev;
  };

  emit_zone_begin(intern_name("Frame"), clamped(frameBegin));
  uint32_t depth = 0;
  uint64_t topLevelEnd = prev;
  uint64_t idleNs = 0;
  // Zones whose timestamps were never written resolve to 0 (e.g. Metal
  // cannot sample encoder-level timestamps); drop those to keep the stream
  // balanced.
  std::bitset<MaxZones> dropped;
  for (const auto& event : slot.events) {
    if (event.kind == EventKind::End) {
      if (dropped[event.query / 2]) {
        continue;
      }
      const uint64_t t = clamped(ts[event.query]);
      emit_zone_end(t);
      if (--depth == 0) {
        topLevelEnd = t;
      }
    } else {
      if (ts[event.query] == 0 && ts[event.query + 1] == 0) {
        dropped[event.query / 2] = true;
        continue;
      }
      const uint64_t t = clamped(ts[event.query]);
      if (depth++ == 0 && t > topLevelEnd) {
        idleNs += t - topLevelEnd;
      }
      emit_zone_begin(event.name, t);
    }
  }
  const uint64_t end = clamped(frameEnd);
  if (end > topLevelEnd) {
    idleNs += end - topLevelEnd;
  }
  emit_zone_end(end);
  g_lastEmittedTs = prev;

  TracyPlot("aurora: gpuFrameMs", double(frameEnd - frameBegin) * 1e-6);
  TracyPlot("aurora: gpuIdleMs", double(idleNs) * 1e-6);
  TracyPlot("aurora: gpuPasses", int64_t(slot.passCount));
}
#endif

Slot& record_slot() { return g_slots[g_recordSlot]; }

uint32_t alloc_zone() {
  if (g_frameActive && g_zoneCount >= MaxZones) {
    g_overflowed = true;
  }
  if (!g_frameActive || g_zoneCount >= MaxZones) {
    return UINT32_MAX;
  }
  return g_zoneCount++;
}
} // namespace

void initialize() {
  // (patch 0079) The device has the feature whenever the adapter does; the profiler runs only when asked for.
  g_enabled = requested() && g_device.HasFeature(wgpu::FeatureName::TimestampQuery);
  if (!g_enabled) {
    if (requested()) {
      Log.info("Timestamp queries unsupported; GPU profiling disabled");
    }
    return;
  }
  g_timestampsEnabled = true; // TODO: check if allow_unsafe_apis enabled?
  constexpr wgpu::QuerySetDescriptor querySetDescriptor{
      .label = "GPU profiler timestamps",
      .type = wgpu::QueryType::Timestamp,
      .count = QueryCount,
  };
  g_querySet = g_device.CreateQuerySet(&querySetDescriptor);
  constexpr wgpu::BufferDescriptor resolveDescriptor{
      .label = "GPU profiler resolve",
      .usage = wgpu::BufferUsage::QueryResolve | wgpu::BufferUsage::CopySrc,
      .size = ReadbackSize,
  };
  g_resolveBuffer = g_device.CreateBuffer(&resolveDescriptor);
  constexpr wgpu::BufferDescriptor readbackDescriptor{
      .label = "GPU profiler readback",
      .usage = wgpu::BufferUsage::MapRead | wgpu::BufferUsage::CopyDst,
      .size = ReadbackSize,
  };
  for (auto& slot : g_slots) {
    slot.readback = g_device.CreateBuffer(&readbackDescriptor);
    slot.events.reserve(MaxZones * 2);
    slot.state = SlotState::Free;
  }
  g_recordSlot = 0;
  g_emitSlot = 0;
  g_framePending = false;
  TracyPlotConfig("aurora: gpuFrameMs", tracy::PlotFormatType::Number, false, true, 0);
  TracyPlotConfig("aurora: gpuIdleMs", tracy::PlotFormatType::Number, false, true, 0);
  TracyPlotConfig("aurora: gpuPasses", tracy::PlotFormatType::Number, true, true, 0);
  Log.info("GPU profiling enabled ({} zones max)", MaxZones);
}

void shutdown() {
  g_querySet = {};
  g_resolveBuffer = {};
  for (auto& slot : g_slots) {
    slot.readback = {};
    slot.events.clear();
    slot.passCount = 0;
    slot.state = SlotState::Free;
  }
  g_enabled = false;
  g_timestampsEnabled = false;
  g_frameActive = false;
  g_framePending = false;
}

void frame_begin(const wgpu::CommandEncoder& encoder) {
  if (!g_enabled) {
    return;
  }
  auto& slot = record_slot();
  if (slot.state != SlotState::Free) {
    g_frameActive = false;
    return;
  }
  slot.state = SlotState::Recording;
  slot.events.clear();
  slot.passCount = 0;
  g_zoneCount = 0;
  g_frameActive = true;
  if (g_timestampsEnabled) {
    encoder.WriteTimestamp(g_querySet, FrameBeginQuery);
  }
}

void frame_end() {
  if (g_workerStartNs != 0) { // (patch 0028)
    cpu_sample(1, now_ns() - g_workerStartNs);
    g_workerStartNs = 0;
    if (const AuroraStats* stats = aurora_get_stats()) {
      auto& w = g_window;
      ++w.statFrames;
      w.verts += stats->lastVertSize;
      w.uniforms += stats->lastUniformSize;
      w.indices += stats->lastIndexSize;
      w.storage += stats->lastStorageSize;
      w.textures += stats->lastTextureUploadSize;
      w.draws += stats->drawCallCount;
    }
  }
  if (!g_enabled || !g_frameActive) {
    return;
  }
  g_frameActive = false;
  auto& slot = record_slot();
  if (slot.events.empty() && !g_timestampsEnabled) {
    slot.state = SlotState::Free;
    return;
  }

  constexpr wgpu::CommandEncoderDescriptor encoderDescriptor{.label = "Profiler resolve encoder"};
  const auto encoder = g_device.CreateCommandEncoder(&encoderDescriptor);
  if (g_timestampsEnabled) {
    encoder.WriteTimestamp(g_querySet, FrameEndQuery);
  }
  encoder.ResolveQuerySet(g_querySet, 0, QueryCount, g_resolveBuffer, 0);
  encoder.CopyBufferToBuffer(g_resolveBuffer, 0, slot.readback, 0, ReadbackSize);
  constexpr wgpu::CommandBufferDescriptor bufferDescriptor{.label = "Profiler resolve command buffer"};
  const auto buffer = encoder.Finish(&bufferDescriptor);
  {
    ZoneScopedN("Queue Submit");
    g_queue.Submit(1, &buffer);
  }
  g_framePending = true;
}

void after_submit() {
  if (!g_enabled) {
    // (patch 0028) No timestamp queries on this backend (Dawn's D3D11): the CPU and upload numbers still count.
    if (g_reportSeconds > 0.f) {
      const int64_t now = now_ns();
      if (g_window.startNs == 0) {
        g_window.startNs = now;
      } else if (double(now - g_window.startNs) * 1e-9 >= g_reportSeconds) {
        report_window(now);
      }
    }
    return;
  }
  if (g_framePending) {
    g_framePending = false;
    auto& slot = record_slot();
    slot.submitNs = now_ns();
    slot.state = SlotState::InFlight;
    slot.readback.MapAsync(wgpu::MapMode::Read, 0, ReadbackSize, wgpu::CallbackMode::AllowSpontaneous,
                           [&slot](wgpu::MapAsyncStatus status, wgpu::StringView) {
                             slot.state =
                                 status == wgpu::MapAsyncStatus::Success ? SlotState::Mapped : SlotState::Failed;
                           });
    g_recordSlot = (g_recordSlot + 1) % RingDepth;
  }
  {
    ZoneScopedN("ProcessEvents");
    g_instance.ProcessEvents();
  }
  while (true) {
    auto& slot = g_slots[g_emitSlot];
    const auto state = slot.state.load(std::memory_order_acquire);
    if (state == SlotState::Mapped) {
      emit_frame(slot);
      slot.readback.Unmap();
    } else if (state != SlotState::Failed) {
      break;
    }
    slot.state.store(SlotState::Free, std::memory_order_release);
    g_emitSlot = (g_emitSlot + 1) % RingDepth;
  }
}

const wgpu::PassTimestampWrites* pass_writes(std::string_view name) {
  const uint32_t index = alloc_zone();
  if (index == UINT32_MAX) {
    return nullptr;
  }
  auto& slot = record_slot();
  slot.events.push_back({intern_name(name), index * 2, EventKind::PassBegin});
  slot.events.push_back({nullptr, index * 2 + 1, EventKind::End});
  ++slot.passCount;

  static std::array<wgpu::PassTimestampWrites, 4> writes;
  static size_t writesIndex = 0;
  auto& out = writes[writesIndex++ % writes.size()];
  out = {
      .querySet = g_querySet,
      .beginningOfPassWriteIndex = index * 2,
      .endOfPassWriteIndex = index * 2 + 1,
  };
  return &out;
}

Zone::Zone(const wgpu::CommandEncoder& encoder, std::string_view name) {
  if (!g_timestampsEnabled) {
    return;
  }
  const uint32_t index = alloc_zone();
  if (index == UINT32_MAX) {
    return;
  }
  record_slot().events.push_back({intern_name(name), index * 2, EventKind::ZoneBegin});
  encoder.WriteTimestamp(g_querySet, index * 2);
  m_encoder = &encoder;
  m_endQuery = index * 2 + 1;
}

Zone::~Zone() {
  if (m_encoder == nullptr) {
    return;
  }
  record_slot().events.push_back({nullptr, m_endQuery, EventKind::End});
  m_encoder->WriteTimestamp(g_querySet, m_endQuery);
}

bool requested() {
#ifdef TRACY_ENABLE
  return true;
#else
  return g_reportSeconds > 0.f;
#endif
}

void cpu_sample(int which, int64_t ns) {
  if (g_reportSeconds <= 0.f || which < 0 || which > 1) {
    return;
  }
  g_cpuNs[which] += ns;
  ++g_cpuCount[which];
  const uint32_t us = static_cast<uint32_t>(std::min<int64_t>(ns / 1000, UINT32_MAX));
  uint32_t prev = g_cpuMaxUs[which].load();
  while (us > prev && !g_cpuMaxUs[which].compare_exchange_weak(prev, us)) {
  }
}

void worker_begin() {
  if (g_reportSeconds > 0.f) {
    g_workerStartNs = now_ns();
  }
}

} // namespace aurora::webgpu::gpu_prof

namespace aurora::webgpu::gpu_prof {
namespace {
bool g_fallbackAdapter = false;
}
bool fallback_adapter() { return g_fallbackAdapter; }
} // namespace aurora::webgpu::gpu_prof

void aurora_set_gpu_fallback_adapter(bool fallback) { aurora::webgpu::gpu_prof::g_fallbackAdapter = fallback; }

void aurora_set_gpu_timing(float reportSeconds) { aurora::webgpu::gpu_prof::g_reportSeconds = reportSeconds; }
