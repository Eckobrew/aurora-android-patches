#include "sampler_keeper.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <map>
#include <mutex>
#include <utility>
#include <vector>

// Dawn's D3D12 backend shares the CPU descriptors of a bind group's samplers between all bind groups
// that use the same samplers in the same order: SamplerHeapCache, an unsynchronised absl hash set of
// SamplerHeapCacheEntry. A bind group is created under Dawn's device lock (GetOrCreate: find, insert),
// but releasing one (wgpu*Release) never takes that lock: when the last bind group with a sampler set
// goes away, ~SamplerHeapCacheEntry erases the entry from the set on whatever thread released it. With
// Aurora creating bind groups on the GX processor thread and the render worker, and releasing them on
// those and the recording thread, an erase can run at the same time as another thread's find/insert or
// erase, which corrupts the set; a later find then probes for ever (a stuck report: the FIFO thread at
// 100% CPU in raw_hash_set<SamplerHeapCacheEntry*>::find_large under SamplerHeapCache::GetOrCreate, from
// wgpuDeviceCreateBindGroup), or the heap breaks. Dawn (encounter/dawn 1155e0ed) has the same code
// upstream; the other state a release touches (bind group slab allocators, staging descriptor
// allocators, object lists) is behind its own mutexes.
//
// Workaround without changing Dawn: an entry is only erased when its last reference goes. For every
// distinct sampler set we keep one extra bind group (with a layout of just those samplers, created under
// Dawn's lock like any other) for as long as the device lives, so no entry made for Aurora's bind groups
// is ever erased, and the set is only ever changed under Dawn's lock. Cost: one small bind group per
// distinct sampler combination (no textures or buffers are kept; samplers are cached for ever anyway).
// Other backends ignore it (no shared sampler entries there).

namespace aurora::webgpu {
namespace {

// WebGPU's maxSamplersPerShaderStage default; bind groups with more samplers aren't kept.
constexpr size_t MaxKeptSamplers = 16;

std::mutex g_mutex;
std::array<wgpu::BindGroupLayout, MaxKeptSamplers + 1> g_layouts;
std::map<std::vector<WGPUSampler>, wgpu::BindGroup> g_keepers;

const wgpu::BindGroupLayout& layout_for(const wgpu::Device& device, size_t count) {
  auto& layout = g_layouts[count];
  if (!layout) {
    std::array<wgpu::BindGroupLayoutEntry, MaxKeptSamplers> entries{};
    for (size_t i = 0; i < count; ++i) {
      entries[i] = {
          .binding = static_cast<uint32_t>(i),
          .visibility = wgpu::ShaderStage::Fragment,
          // Filtering accepts every sampler but comparison ones (Aurora makes none).
          .sampler = {.type = wgpu::SamplerBindingType::Filtering},
      };
    }
    const wgpu::BindGroupLayoutDescriptor descriptor{
        .label = "Sampler keeper layout",
        .entryCount = count,
        .entries = entries.data(),
    };
    layout = device.CreateBindGroupLayout(&descriptor);
  }
  return layout;
}

} // namespace

size_t keep_sampler_set(const wgpu::Device& device, const WGPUBindGroupDescriptor& descriptor) {
  if (!device || descriptor.entryCount == 0) {
    return 0;
  }
  // Dawn orders a layout's samplers by binding number (SortBindingsCompare), so the set is the samplers
  // sorted by binding.
  std::array<std::pair<uint32_t, WGPUSampler>, MaxKeptSamplers> samplers;
  size_t count = 0;
  for (size_t i = 0; i < descriptor.entryCount; ++i) {
    const auto& entry = descriptor.entries[i];
    if (entry.sampler == nullptr) {
      continue;
    }
    if (count == MaxKeptSamplers) {
      return 0;
    }
    samplers[count++] = {entry.binding, entry.sampler};
  }
  if (count == 0) {
    return 0;
  }
  std::sort(samplers.begin(), samplers.begin() + count,
            [](const auto& a, const auto& b) { return a.first < b.first; });
  std::vector<WGPUSampler> key(count);
  for (size_t i = 0; i < count; ++i) {
    key[i] = samplers[i].second;
  }

  std::lock_guard lock{g_mutex};
  if (g_keepers.contains(key)) {
    return 0;
  }
  std::array<wgpu::BindGroupEntry, MaxKeptSamplers> entries{};
  for (size_t i = 0; i < count; ++i) {
    entries[i].binding = static_cast<uint32_t>(i);
    entries[i].sampler = wgpu::Sampler{key[i]}; // adds a reference
  }
  const wgpu::BindGroupDescriptor keeperDescriptor{
      .label = "Sampler keeper",
      .layout = layout_for(device, count),
      .entryCount = count,
      .entries = entries.data(),
  };
  g_keepers.emplace(std::move(key), device.CreateBindGroup(&keeperDescriptor));
  return g_keepers.size();
}

wgpu::BindGroup create_bind_group(const wgpu::Device& device, const wgpu::BindGroupDescriptor& descriptor) {
  auto bindGroup = device.CreateBindGroup(&descriptor);
  keep_sampler_set(device, *reinterpret_cast<const WGPUBindGroupDescriptor*>(&descriptor));
  return bindGroup;
}

void shutdown_sampler_keeper() {
  std::lock_guard lock{g_mutex};
  g_keepers.clear();
  g_layouts.fill({});
}

size_t sampler_keeper_count() {
  std::lock_guard lock{g_mutex};
  return g_keepers.size();
}

} // namespace aurora::webgpu
