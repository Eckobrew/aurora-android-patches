#ifndef AURORA_GPU_TIMING_H
#define AURORA_GPU_TIMING_H

#ifdef __cplusplus
extern "C" {
#endif

/**
 * Port patch 0028: measure the GPU with timestamp queries and log every `reportSeconds` how long each frame and
 * each kind of pass took ("[gpu timing]" lines), plus the CPU time to record and submit a frame. Call before
 * aurora_initialize (the device must ask for timestamp queries); 0 = off (default).
 */
void aurora_set_gpu_timing(float reportSeconds);
/**
 * Port patch 0028, testing: ask for the system's software adapter (D3D12/D3D11: Microsoft's WARP, which draws on the
 * CPU) instead of the real GPU: a very slow "GPU" for trying what a weak graphics chip does. Before aurora_initialize.
 */
void aurora_set_gpu_fallback_adapter(bool fallback);

#ifdef __cplusplus
}
#endif

#endif
