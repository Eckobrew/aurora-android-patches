#pragma once

// (patch 0076) Android: the graphics driver's surface query (Dawn's SurfaceCapabilities / Configure, which reaches the Vulkan loader's
// AHardwareBuffer format check) can leave the system's gralloc lock held on some Qualcomm phones (Android 15, vendor API 32): the game
// then stops at its first frame. One cheap AHardwareBuffer_isSupported call after each such query lets the lock go. It changes nothing
// the game draws; it is looked up with dlsym because the app runs on Android 7 and up (the call exists from Android 10).
#if defined(__ANDROID__)
#include <android/hardware_buffer.h>
#include <dlfcn.h>
#endif

namespace aurora::webgpu {
inline void release_gralloc_lock() noexcept {
#if defined(__ANDROID__)
  using Fn = int (*)(const AHardwareBuffer_Desc*);
  static const Fn isSupported = [] {
    void* lib = dlopen("libnativewindow.so", RTLD_NOW);
    return lib ? reinterpret_cast<Fn>(dlsym(lib, "AHardwareBuffer_isSupported")) : nullptr;
  }();
  if (!isSupported) return;
  AHardwareBuffer_Desc d{};
  d.width = d.height = d.layers = 1;
  d.format = AHARDWAREBUFFER_FORMAT_R8G8B8A8_UNORM;
  d.usage = AHARDWAREBUFFER_USAGE_GPU_SAMPLED_IMAGE | AHARDWAREBUFFER_USAGE_GPU_FRAMEBUFFER |
            AHARDWAREBUFFER_USAGE_COMPOSER_OVERLAY;
  isSupported(&d);
#endif
}
}
