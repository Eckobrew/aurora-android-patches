#pragma once

#include "resources.hpp"
#include "frame_packet.hpp"

#include <optional>

namespace aurora::gfx::detail {

// 3 slots exist; one is held back (set_frame_slots) unless a frame rate above 60 asks for it: the in-between pictures of
// one game picture are queued as several frames at once.
inline constexpr size_t FrameSlotCount = 3;
inline constexpr size_t StagingBufferCount = FrameSlotCount + 3;
inline constexpr uint64_t StagingBufferSize = UniformBufferSize + VertexBufferSize + IndexBufferSize +
                                              StorageBufferSize + (UseTextureBuffer ? TextureUploadSize : 0);

const wgpu::Buffer& staging_buffer(size_t slot);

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
void set_frame_slots(uint32_t count) noexcept; // aurora_set_frame_slots
void gpu_synchronize();
void before_present() noexcept; // aurora_set_present_hooks
void after_present() noexcept;
float calculate_fps() noexcept;
} // namespace aurora::gfx
