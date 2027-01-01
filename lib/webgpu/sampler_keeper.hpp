#pragma once

#include <cstddef>

#include <webgpu/webgpu_cpp.h>

namespace aurora::webgpu {

// Works around a Dawn D3D12 race (see sampler_keeper.cpp): call keep_sampler_set right after creating a
// bind group that has samplers, before the bind group can be released, or create it with create_bind_group.
// Returns the number of sets kept when this call added one, else 0.
size_t keep_sampler_set(const wgpu::Device& device, const WGPUBindGroupDescriptor& descriptor);
wgpu::BindGroup create_bind_group(const wgpu::Device& device, const wgpu::BindGroupDescriptor& descriptor);

// Releases the kept bind groups (device shutdown, when no other thread uses Dawn any more).
void shutdown_sampler_keeper();

// Number of distinct sampler sets kept (tests, logs).
size_t sampler_keeper_count();

} // namespace aurora::webgpu
