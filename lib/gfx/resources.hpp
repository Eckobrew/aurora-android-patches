#pragma once

#include "types.hpp"

namespace aurora::gfx {
inline constexpr bool UseTextureBuffer = true;
inline constexpr uint64_t UniformBufferSize = 25165824; // 24 MiB
inline constexpr uint64_t TextureUploadSize = 25165824; // 24 MiB
// Vertex, index and storage buffers start at these sizes and grow when a frame overflows one
// (the frame is cut short; the buffers are recreated larger before the next one).
inline constexpr uint64_t InitialVertexBufferSize = 5242880;  // 5 MiB
inline constexpr uint64_t InitialIndexBufferSize = 2097152;   // 2 MiB
inline constexpr uint64_t InitialStorageBufferSize = 8388608; // 8 MiB

namespace detail {
struct Resources {
  wgpu::Buffer vertexBuffer;
  wgpu::Buffer uniformBuffer;
  wgpu::Buffer indexBuffer;
  wgpu::Buffer storageBuffer;
  uint64_t vertexBufferSize = InitialVertexBufferSize;
  uint64_t indexBufferSize = InitialIndexBufferSize;
  uint64_t storageBufferSize = InitialStorageBufferSize;
  wgpu::BindGroupLayout staticBindGroupLayout;
  wgpu::BindGroup staticBindGroup;
  wgpu::BindGroupLayout uniformBindGroupLayout;
  wgpu::BindGroup uniformBindGroup;
  wgpu::Limits limits;
  AuroraStats stats{};
};

Resources& resources() noexcept;
} // namespace detail
} // namespace aurora::gfx
