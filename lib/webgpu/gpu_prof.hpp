#pragma once

#include <cstdint>
#include <string_view>

#include <webgpu/webgpu_cpp.h>

namespace aurora::webgpu::gpu_prof {

void initialize();
void shutdown();

void frame_begin(const wgpu::CommandEncoder& encoder);
void frame_end();
void after_submit();
const wgpu::PassTimestampWrites* pass_writes(std::string_view name);
// Patch 0028: should the device ask for timestamp queries (Tracy, or aurora_set_gpu_timing before start-up)?
bool requested();
// Patch 0028: a CPU time for the timing report: 0 = recording a frame (GX thread), 1 = encoding + submitting it.
void cpu_sample(int which, int64_t ns);
// Patch 0028: the render worker starts encoding a frame (its time ends at frame_end).
void worker_begin();
// Patch 0028: aurora_set_gpu_fallback_adapter was called (ask for the software adapter).
bool fallback_adapter();

class Zone {
public:
  Zone(const wgpu::CommandEncoder& encoder, std::string_view name);
  ~Zone();
  Zone(const Zone&) = delete;
  Zone& operator=(const Zone&) = delete;

private:
  const wgpu::CommandEncoder* m_encoder = nullptr;
  uint32_t m_endQuery = 0;
};

} // namespace aurora::webgpu::gpu_prof
