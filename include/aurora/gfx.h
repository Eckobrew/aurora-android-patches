#ifndef AURORA_GFX_H
#define AURORA_GFX_H

#ifdef __cplusplus
#include <cstdint>

extern "C" {
#else
#include "stdint.h"
#endif

#if !defined(NDEBUG) && !defined(AURORA_GFX_DEBUG_GROUPS)
#define AURORA_GFX_DEBUG_GROUPS
#endif

void push_debug_group(const char* label);
void pop_debug_group();

typedef struct {
  uint32_t queuedPipelines;
  uint32_t createdPipelines;
  uint32_t drawCallCount;
  uint32_t mergedDrawCallCount;
  uint32_t lastVertSize;
  uint32_t lastUniformSize;
  uint32_t lastIndexSize;
  uint32_t lastStorageSize;
  uint32_t lastTextureUploadSize;
} AuroraStats;

/**
 * Testing what a program does when the GPU goes away. `removeDevice`: the driver removes the device, as a GPU
 * reset does (D3D12 only; elsewhere, and when false, Dawn is told the device is lost).
 */
void aurora_debug_lose_device(bool removeDevice);
/** Testing: the render worker stops at its next item for `seconds` (0: for good), as a worker stuck in a driver. */
void aurora_debug_stall_render_worker(unsigned seconds);
/** (patch 0065) F10: writes the textures the last picture sampled (address, format, size, hash, palette, age; numbers only) to a text file. */
void aurora_texture_report(const char* path);

const AuroraStats* aurora_get_stats();
float aurora_get_fps();

void aurora_enable_vsync(bool enabled);

/**
 * Anisotropic filtering for every texture the game samples with linear filters (video.texture_filtering): the
 * most taps along the long axis of the footprint, 1 (the default) = as the game asks. Applies from the next draw.
 */
void aurora_set_forced_anisotropy(uint16_t level);

/**
 * Post-process anti-aliasing of the finished picture, in the present resample pass (video.anti_aliasing "fxaa"):
 * 0 = off (the default), 1 = FXAA (edge-directed blur along luma edges, at the picture's own resolution).
 */
void aurora_set_post_aa(uint32_t mode);

/**
 * How many frames may be in flight at once: 2 (the default) or 3 (frame rates above 60: the in-between pictures of one
 * game picture are queued as several frames). Between frames, from the game thread.
 */
void aurora_set_frame_slots(uint32_t count);

/**
 * Frame pacing hooks, called on the render worker for the primary surface: `before` right before a picture is
 * handed to the window (it may wait, to present at an even rhythm), `after` right after Present returned (for
 * measuring). Either may be NULL. Keep them short: they run on every present.
 */
void aurora_set_present_hooks(void (*before)(void), void (*after)(void));

#ifdef __cplusplus
}
#endif

#endif
