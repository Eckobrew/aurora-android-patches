#pragma once

#include "resources.hpp"
#include "frame_packet.hpp"

#include <optional>

namespace aurora::gfx::detail {

inline constexpr size_t FrameSlotCount = 2;
inline constexpr size_t StagingBufferCount = FrameSlotCount + 3;
// Staging buffer layout: vertices, uniforms, indices, storage, texture uploads.
struct StagingLayout {
  uint64_t verts, uniforms, indices, storage, textureUpload, size;
};
StagingLayout staging_layout() noexcept;

const wgpu::Buffer& staging_buffer(size_t slot);

// A frame ran out of room in one of its buffers: the rest of it is dropped, and the buffer is grown
// to at least `needed` bytes before the next frame begins.
enum class FrameBufferKind { Vertex, Uniform, Index, Storage };
void request_buffer_growth(FrameBufferKind kind, uint64_t needed) noexcept;

struct RegisteredDrawType {
  DrawCallback draw = nullptr;
  void* userdata = nullptr;
};

struct RegisteredEncoderTaskType {
  EncoderTaskCallback callback = nullptr;
  void* userdata = nullptr;
  EncoderTaskCompletionCallback afterSubmit = nullptr;
};

std::optional<RegisteredDrawType> find_runtime_draw_type(DrawTypeId id);
std::optional<RegisteredEncoderTaskType> find_runtime_encoder_task_type(EncoderTaskId id);

} // namespace aurora::gfx::detail

namespace aurora::gfx {
void initialize();
void shutdown();
bool begin_frame();
void end_frame(EndFrameCallback callback);
uint32_t current_frame() noexcept;
void gpu_synchronize();
void after_present() noexcept;
float calculate_fps() noexcept;
} // namespace aurora::gfx
