#include "efb.hpp"

#include "frame.hpp"
#include "../dolphin/vi/vi_internal.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <mutex>
#include <optional>

namespace aurora::gfx::efb {
namespace {

std::mutex g_configMutex;
AuroraWindowSize g_displaySize{};
std::optional<State> g_applied;
float g_scale = 0.f;
bool g_aspectFit = false;
std::atomic<float> g_wideAspect{0.f}; // AuroraSetWidescreen (read by the GX decoder too)

uint32_t extent(double value) {
  return static_cast<uint32_t>(std::clamp(std::round(value), 1.0, static_cast<double>(UINT32_MAX)));
}

AuroraWindowSize display_size(uint32_t width, uint32_t height, float scale) {
  scale = std::isfinite(scale) && scale > 0.f ? scale : 1.f;
  return {
      .width = width ? extent(width / static_cast<double>(scale)) : 0,
      .height = height ? extent(height / static_cast<double>(scale)) : 0,
      .native_fb_width = width,
      .native_fb_height = height,
      .scale = scale,
  };
}

// The GameCube's EFB holds up to 528 lines, also when the display shows only 480 (NTSC): games render
// textures into the lines below the picture (XD's 512x512 battle shadow map). Those lines are never shown.
constexpr uint32_t EfbMaxLines = 528;

uint32_t texture_height(uint32_t visibleHeight, uint32_t baseHeight) {
  if (baseHeight == 0 || baseHeight >= EfbMaxLines) {
    return visibleHeight;
  }
  return static_cast<uint32_t>(
      std::ceil(static_cast<double>(visibleHeight) * static_cast<double>(EfbMaxLines) / baseHeight));
}

} // namespace

AuroraWindowSize calculate_size(AuroraWindowSize size, uint32_t baseWidth, uint32_t baseHeight,
                                float frameBufferScale, bool aspectFit) noexcept {
  baseWidth = std::max(1u, baseWidth);
  baseHeight = std::max(1u, baseHeight);
  if (!std::isfinite(size.scale) || size.scale <= 0.f) {
    size.scale = 1.f;
  }

  const uint32_t nativeWidth = size.native_fb_width ? size.native_fb_width : baseWidth;
  const uint32_t nativeHeight = size.native_fb_height ? size.native_fb_height : baseHeight;
  if (size.width == 0) {
    size.width = extent(nativeWidth / static_cast<double>(size.scale));
  }
  if (size.height == 0) {
    size.height = extent(nativeHeight / static_cast<double>(size.scale));
  }
  const double baseAspect = static_cast<double>(baseWidth) / baseHeight;
  const double nativeAspect = static_cast<double>(nativeWidth) / nativeHeight;

  const float wideAspect = wide_aspect();
  // Widescreen: the EFB gets the wide aspect (a fixed one, or the window's but never narrower than the
  // logical picture), at the scale's height or fitted into the window; the present letterboxes it.
  if (std::isfinite(wideAspect) && wideAspect != 0.f) {
    const double aspect = wideAspect > 0.f ? static_cast<double>(wideAspect) : std::max(baseAspect, nativeAspect);
    if (std::isfinite(frameBufferScale) && frameBufferScale > 0.f) {
      size.fb_height = extent(baseHeight * static_cast<double>(frameBufferScale));
      size.fb_width = extent(size.fb_height * aspect);
    } else if (nativeAspect > aspect) {
      size.fb_width = extent(nativeHeight * aspect);
      size.fb_height = nativeHeight;
    } else {
      size.fb_width = nativeWidth;
      size.fb_height = extent(nativeWidth / aspect);
    }
    return size;
  }

  if (std::isfinite(frameBufferScale) && frameBufferScale > 0.f) {
    size.fb_width = extent(baseWidth * static_cast<double>(frameBufferScale));
    size.fb_height = extent(baseHeight * static_cast<double>(frameBufferScale));
    if (!aspectFit) {
      if (nativeAspect >= baseAspect) {
        size.fb_width = extent(size.fb_height * nativeAspect);
      } else {
        size.fb_height = extent(size.fb_width / nativeAspect);
      }
    }
  } else {
    size.fb_width = nativeWidth;
    size.fb_height = nativeHeight;
    if (aspectFit) {
      if (nativeAspect > baseAspect) {
        size.fb_width = extent(nativeHeight * baseAspect);
      } else {
        size.fb_height = extent(nativeWidth / baseAspect);
      }
    }
  }

  return size;
}

void initialize(const AuroraSurfaceDesc& desc) {
  std::lock_guard lock{g_configMutex};
  g_displaySize = display_size(desc.width, desc.height, desc.scale);
  g_applied.reset();
  g_scale = 0.f;
  g_aspectFit = false;
}

void shutdown() {
  std::lock_guard lock{g_configMutex};
  g_applied.reset();
}

void set_display_size(uint32_t width, uint32_t height, float scale) {
  std::lock_guard lock{g_configMutex};
  g_displaySize = display_size(width, height, scale);
}

bool set_scale(float scale) {
  std::lock_guard lock{g_configMutex};
  scale = std::isfinite(scale) ? std::max(0.f, scale) : 0.f;
  if (g_scale == scale) {
    return false;
  }

  g_scale = scale;
  return true;
}

bool set_aspect_fit(bool fit) {
  std::lock_guard lock{g_configMutex};
  if (g_aspectFit == fit) {
    return false;
  }

  g_aspectFit = fit;
  return true;
}

bool set_wide_aspect(float aspect) {
  std::lock_guard lock{g_configMutex};
  aspect = std::isfinite(aspect) ? aspect : 0.f;
  if (g_wideAspect.load(std::memory_order_relaxed) == aspect) {
    return false;
  }
  g_wideAspect.store(aspect, std::memory_order_release);
  return true;
}

float wide_aspect() noexcept { return g_wideAspect.load(std::memory_order_acquire); }

AuroraWindowSize resolve_size(AuroraWindowSize size) {
  const auto [baseWidth, baseHeight] = vi::configured_fb_size();
  std::lock_guard lock{g_configMutex};
  return calculate_size(size, baseWidth, baseHeight, g_scale, g_aspectFit);
}

AuroraWindowSize pending_size() {
  const auto target = present::snapshot(xfb_target(), true);
  const auto [baseWidth, baseHeight] = vi::configured_fb_size();
  std::lock_guard lock{g_configMutex};
  auto size = target.state ? target.size : g_displaySize;
  if (!target.state) {
    if (!size.native_fb_width) {
      size.native_fb_width = baseWidth;
    }
    if (!size.native_fb_height) {
      size.native_fb_height = baseHeight;
    }
  }

  return calculate_size(size, baseWidth, baseHeight, g_scale, g_aspectFit);
}

AuroraWindowSize applied_size() {
  {
    std::lock_guard lock{g_configMutex};
    if (g_applied) {
      return g_applied->size;
    }
  }

  return pending_size();
}

State capture_state() {
  return {
      .size = applied_size(),
      .color = webgpu::g_frameBuffer,
      .resolvedColor = webgpu::g_frameBufferResolved,
      .depth = webgpu::g_depthBuffer,
      .normal = webgpu::g_normalBuffer,
      .layout = scene_render_target_layout(),
  };
}

State prepare_frame(bool commit) {
  const auto target = present::snapshot(xfb_target(), true);
  const auto [baseWidth, baseHeight] = vi::configured_fb_size();
  AuroraWindowSize size;
  {
    std::lock_guard lock{g_configMutex};
    size = target.state ? target.size : g_displaySize;
    if (!target.state) {
      if (!size.native_fb_width) {
        size.native_fb_width = baseWidth;
      }
      if (!size.native_fb_height) {
        size.native_fb_height = baseHeight;
      }
    }
    size = calculate_size(size, baseWidth, baseHeight, g_scale, g_aspectFit);
  }

  // The EFB textures get the hardware's hidden lines below the display: size.fb_height stays the displayed part.
  webgpu::resize_efb(size.fb_width, texture_height(size.fb_height, baseHeight));
  auto state = capture_state();
  state.size = size;
  state.xfb = target;

  if (commit) {
    std::lock_guard lock{g_configMutex};
    g_applied = state;
  }

  return state;
}

State applied_state() {
  std::lock_guard lock{g_configMutex};
  return g_applied.value_or(State{});
}

} // namespace aurora::gfx::efb
