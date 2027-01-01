#include "gx.hpp"

#include "pipeline.hpp"
#include "texture.hpp"
#include "../dolphin/vi/vi_internal.hpp"
#include "../webgpu/gpu.hpp"
#include "../internal.hpp"
#include "../window.hpp"
#include "../gfx/efb.hpp"
#include "../gfx/resources.hpp"
#include "../gfx/recording.hpp"
#include "../gfx/resource_cache.hpp"
#include "../gfx/texture.hpp"
#include "../gfx/hash.hpp" // in-between pictures
#include "gx_fmt.hpp"
#include "vertex_fetch_check.hpp"

#include <absl/container/flat_hash_map.h>
#include <tracy/Tracy.hpp>

#include <atomic>
#include <bit>
#include <cfloat>
#include <cmath>
#include <mutex>
#include <utility>

static aurora::Module Log("aurora::gx");

namespace aurora::gx {
using webgpu::g_device;
using webgpu::g_graphicsConfig;

GXState g_gxState{};
wgpu::BindGroup g_emptyTextureBindGroup;

namespace {
wgpu::Sampler sEmptySampler;
wgpu::Texture sEmptyTexture;
wgpu::TextureView sEmptyTextureView;
wgpu::BindGroupLayout sTextureBindGroupLayout;
wgpu::PipelineLayout sPipelineLayout;

std::atomic<int> sPendingViewportPolicy{-1};

template <typename T>
T round_away_from_zero(float value) noexcept {
  return static_cast<T>(value < 0.0f ? std::floor(value) : std::ceil(value));
}

std::pair<f32, f32> polygon_offset_for_cull_mode(GXCullMode cullMode) noexcept {
  if (cullMode == GX_CULL_FRONT) {
    return {g_gxState.backOffset, g_gxState.backScale};
  }
  return {g_gxState.frontOffset, g_gxState.frontScale};
}

wgpu::BlendFactor to_blend_factor(GXBlendFactor fac, bool isDst) {
  switch (fac) {
    DEFAULT_FATAL("invalid blend factor {}", underlying(fac));
  case GX_BL_ZERO:
    return wgpu::BlendFactor::Zero;
  case GX_BL_ONE:
    return wgpu::BlendFactor::One;
  case GX_BL_SRCCLR: // + GX_BL_DSTCLR
    if (isDst) {
      return wgpu::BlendFactor::Src;
    } else {
      return wgpu::BlendFactor::Dst;
    }
  case GX_BL_INVSRCCLR: // + GX_BL_INVDSTCLR
    if (isDst) {
      return wgpu::BlendFactor::OneMinusSrc;
    } else {
      return wgpu::BlendFactor::OneMinusDst;
    }
  case GX_BL_SRCALPHA:
    return wgpu::BlendFactor::SrcAlpha;
  case GX_BL_INVSRCALPHA:
    return wgpu::BlendFactor::OneMinusSrcAlpha;
  case GX_BL_DSTALPHA:
    return wgpu::BlendFactor::DstAlpha;
  case GX_BL_INVDSTALPHA:
    return wgpu::BlendFactor::OneMinusDstAlpha;
  }
}

wgpu::CompareFunction to_compare_function(GXCompare func) {
  switch (func) {
    DEFAULT_FATAL("invalid depth fn {}", underlying(func));
  case GX_NEVER:
    return wgpu::CompareFunction::Never;
  case GX_LESS:
    return UseReversedZ ? wgpu::CompareFunction::Greater : wgpu::CompareFunction::Less;
  case GX_EQUAL:
    return wgpu::CompareFunction::Equal;
  case GX_LEQUAL:
    return UseReversedZ ? wgpu::CompareFunction::GreaterEqual : wgpu::CompareFunction::LessEqual;
  case GX_GREATER:
    return UseReversedZ ? wgpu::CompareFunction::Less : wgpu::CompareFunction::Greater;
  case GX_NEQUAL:
    return wgpu::CompareFunction::NotEqual;
  case GX_GEQUAL:
    return UseReversedZ ? wgpu::CompareFunction::LessEqual : wgpu::CompareFunction::GreaterEqual;
  case GX_ALWAYS:
    return wgpu::CompareFunction::Always;
  }
}

wgpu::BlendState to_blend_state(GXBlendMode mode, GXBlendFactor srcFac, GXBlendFactor dstFac, GXLogicOp op,
                                u32 dstAlpha, bool dualSource) {
  wgpu::BlendComponent colorBlendComponent;
  switch (mode) {
    DEFAULT_FATAL("unsupported blend mode {}", underlying(mode));
  case GX_BM_NONE:
    colorBlendComponent = {
        .operation = wgpu::BlendOperation::Add,
        .srcFactor = wgpu::BlendFactor::One,
        .dstFactor = wgpu::BlendFactor::Zero,
    };
    break;
  case GX_BM_BLEND:
    colorBlendComponent = {
        .operation = wgpu::BlendOperation::Add,
        .srcFactor = to_blend_factor(srcFac, false),
        .dstFactor = to_blend_factor(dstFac, true),
    };
    break;
  case GX_BM_SUBTRACT:
    colorBlendComponent = {
        .operation = wgpu::BlendOperation::ReverseSubtract,
        .srcFactor = wgpu::BlendFactor::One,
        .dstFactor = wgpu::BlendFactor::One,
    };
    break;
  case GX_BM_LOGIC:
    switch (op) {
      DEFAULT_FATAL("unsupported logic op {}", underlying(op));
    case GX_LO_CLEAR:
      colorBlendComponent = {
          .operation = wgpu::BlendOperation::Add,
          .srcFactor = wgpu::BlendFactor::Zero,
          .dstFactor = wgpu::BlendFactor::Zero,
      };
      break;
    case GX_LO_COPY:
      colorBlendComponent = {
          .operation = wgpu::BlendOperation::Add,
          .srcFactor = wgpu::BlendFactor::One,
          .dstFactor = wgpu::BlendFactor::Zero,
      };
      break;
    case GX_LO_NOOP:
      colorBlendComponent = {
          .operation = wgpu::BlendOperation::Add,
          .srcFactor = wgpu::BlendFactor::Zero,
          .dstFactor = wgpu::BlendFactor::One,
      };
      break;
    }
    break;
  }
  if (dualSource) {
    const auto remap = [](wgpu::BlendFactor factor) {
      if (factor == wgpu::BlendFactor::SrcAlpha) {
        return wgpu::BlendFactor::Src1Alpha;
      }
      if (factor == wgpu::BlendFactor::OneMinusSrcAlpha) {
        return wgpu::BlendFactor::OneMinusSrc1Alpha;
      }
      return factor;
    };
    colorBlendComponent.srcFactor = remap(colorBlendComponent.srcFactor);
    colorBlendComponent.dstFactor = remap(colorBlendComponent.dstFactor);
  }
  wgpu::BlendComponent alphaBlendComponent;
  if (dstAlpha != UINT32_MAX) {
    alphaBlendComponent = wgpu::BlendComponent{
        .operation = wgpu::BlendOperation::Add,
        .srcFactor = wgpu::BlendFactor::Constant,
        .dstFactor = wgpu::BlendFactor::Zero,
    };
  } else {
    alphaBlendComponent = colorBlendComponent;
  }
  return {
      .color = colorBlendComponent,
      .alpha = alphaBlendComponent,
  };
}

wgpu::ColorWriteMask to_write_mask(bool colorUpdate, bool alphaUpdate) {
  wgpu::ColorWriteMask writeMask = wgpu::ColorWriteMask::None;
  if (colorUpdate) {
    writeMask |= wgpu::ColorWriteMask::Red | wgpu::ColorWriteMask::Green | wgpu::ColorWriteMask::Blue;
  }
  if (alphaUpdate) {
    writeMask |= wgpu::ColorWriteMask::Alpha;
  }
  return writeMask;
}

wgpu::PrimitiveState to_primitive_state(GXCullMode gx_cullMode) {
  auto cullMode = wgpu::CullMode::None;
  switch (gx_cullMode) {
    DEFAULT_FATAL("unsupported cull mode {}", underlying(gx_cullMode));
  case GX_CULL_FRONT:
    cullMode = wgpu::CullMode::Front;
    break;
  case GX_CULL_BACK:
    cullMode = wgpu::CullMode::Back;
    break;
  case GX_CULL_NONE:
    break;
  }
  return {
      .topology = wgpu::PrimitiveTopology::TriangleList,
      .stripIndexFormat = wgpu::IndexFormat::Undefined,
      .frontFace = wgpu::FrontFace::CW,
      .cullMode = cullMode,
  };
}
} // namespace

void set_viewport_policy(AuroraViewportPolicy policy) noexcept {
  sPendingViewportPolicy.store(policy, std::memory_order_release);
}

void update() noexcept {
  if (const int pending = sPendingViewportPolicy.exchange(-1, std::memory_order_acq_rel); pending != -1) {
    const auto policy = static_cast<AuroraViewportPolicy>(pending);
    g_gxState.viewportPolicy = policy;
    window::set_frame_buffer_aspect_fit(policy == AURORA_VIEWPORT_FIT);
  }
}

Vec2<uint32_t> logical_fb_size() noexcept {
  return gfx::is_offscreen() ? gfx::get_render_target_size() : vi::configured_fb_size();
}

WideMap wide_map() noexcept {
  WideMap map;
  if (gfx::efb::wide_aspect() == 0.f || g_gxState.viewportPolicy == AURORA_VIEWPORT_NATIVE || gfx::is_offscreen()) {
    return map;
  }
  const auto [logicalFbWidth, logicalFbHeight] = logical_fb_size();
  const auto [targetWidth, targetHeight] = gfx::get_render_target_display_size();
  if (logicalFbWidth == 0 || logicalFbHeight == 0 || targetWidth == 0 || targetHeight == 0) {
    return map;
  }
  map.logicalWidth = static_cast<float>(logicalFbWidth);
  map.targetWidth = static_cast<float>(targetWidth);
  map.scaleX = static_cast<float>(targetWidth) / static_cast<float>(logicalFbWidth);
  map.scaleY = static_cast<float>(targetHeight) / static_cast<float>(logicalFbHeight);
  // Only wider than the logical picture (a rounding pixel doesn't count).
  map.on = map.scaleX > map.scaleY * 1.01f;
  map.projScale = map.on ? map.scaleY / map.scaleX : 1.f;
  return map;
}

bool g_wideStretchDraw = false;

float wide_projection_shift() noexcept {
  const auto map = wide_map();
  if (!map.on || g_wideStretchDraw || !map.full_width(g_gxState.logicalViewport.left, g_gxState.logicalViewport.width)) {
    return 0.f;
  }
  return map.edge_shift_ndc();
}

float wide_projection_scale() noexcept {
  const auto map = wide_map();
  if (!map.on || g_wideStretchDraw || !map.full_width(g_gxState.logicalViewport.left, g_gxState.logicalViewport.width)) {
    return 1.f;
  }
  return map.projScale;
}

// A mapped viewport lies on whole pixels, the same pixels map_logical_scissor takes (floor / ceil). With a scale
// that is not a whole number (the window's own size, e.g. 919 lines for the GameCube's 480) a sub-viewport such as
// XD's 384x384 shadow map came out with fractional edges: the scissor, the clear and the copy took the whole
// pixels around it, so the copy's last row and column held only the clear colour, and the ground that samples the
// copy past its footprint (clamped to its edge) turned black. The small tolerance keeps exact scales (every whole
// scale, 720 / 900 / 960 lines) exactly as they were.
gfx::Viewport snap_viewport(const gfx::Viewport& v) noexcept {
  constexpr float tolerance = 1e-3f;
  const float left = std::floor(v.left + tolerance);
  const float top = std::floor(v.top + tolerance);
  const float right = std::ceil(v.left + v.width - tolerance);
  const float bottom = std::ceil(v.top + v.height - tolerance);
  return {
      .left = left,
      .top = top,
      .width = std::max(right - left, 1.f),
      .height = std::max(bottom - top, 1.f),
      .znear = v.znear,
      .zfar = v.zfar,
  };
}

gfx::Viewport map_logical_viewport(const gfx::Viewport& logicalViewport) noexcept {
  if (g_gxState.viewportPolicy == AURORA_VIEWPORT_NATIVE) {
    return logicalViewport;
  }

  const auto [logicalFbWidth, logicalFbHeight] = logical_fb_size();
  // Scaled by the displayed part: the EFB's hidden lines below it continue at the same scale.
  const auto [targetWidth, targetHeight] = gfx::get_render_target_display_size();
  if (logicalFbWidth == 0 || logicalFbHeight == 0 || targetWidth == 0 || targetHeight == 0) {
    return logicalViewport;
  }
  if (const auto wide = wide_map(); wide.on && !wide.full_width(logicalViewport.left, logicalViewport.width)) {
    // Widescreen, a sub-viewport: its 4:3 place in the centred 4:3 area (see WideMap).
    return snap_viewport({
        .left = wide.map_x(logicalViewport.left),
        .top = logicalViewport.top * wide.scaleY,
        .width = logicalViewport.width * wide.scaleY,
        .height = logicalViewport.height * wide.scaleY,
        .znear = logicalViewport.znear,
        .zfar = logicalViewport.zfar,
    });
  }

  const float scaleX = static_cast<float>(targetWidth) / static_cast<float>(logicalFbWidth);
  const float scaleY = static_cast<float>(targetHeight) / static_cast<float>(logicalFbHeight);
  return snap_viewport({
      .left = logicalViewport.left * scaleX,
      .top = logicalViewport.top * scaleY,
      .width = logicalViewport.width * scaleX,
      .height = logicalViewport.height * scaleY,
      .znear = logicalViewport.znear,
      .zfar = logicalViewport.zfar,
  });
}

gfx::ClipRect map_logical_scissor(const gfx::ClipRect& logicalScissor) noexcept {
  if (g_gxState.viewportPolicy == AURORA_VIEWPORT_NATIVE) {
    return logicalScissor;
  }

  const auto [logicalFbWidth, logicalFbHeight] = logical_fb_size();
  // Scaled by the displayed part, clamped to the whole target: the EFB's hidden lines below the display
  // are drawn into and copied from like the rest (the hardware's EFB has 528 lines).
  const auto [displayWidth, displayHeight] = gfx::get_render_target_display_size();
  const auto [targetWidth, targetHeight] = gfx::get_render_target_size();
  if (logicalFbWidth == 0 || logicalFbHeight == 0 || displayWidth == 0 || displayHeight == 0) {
    return logicalScissor;
  }

  const float scaleX = static_cast<float>(displayWidth) / static_cast<float>(logicalFbWidth);
  const float scaleY = static_cast<float>(displayHeight) / static_cast<float>(logicalFbHeight);

  const float left = static_cast<float>(logicalScissor.x) * scaleX;
  const float top = static_cast<float>(logicalScissor.y) * scaleY;
  const float right = static_cast<float>(logicalScissor.x + logicalScissor.width) * scaleX;
  const float bottom = static_cast<float>(logicalScissor.y + logicalScissor.height) * scaleY;
  // Widescreen: a rectangle across the whole picture reaches the EFB's borders (as full-width viewports do);
  // a narrower one keeps its 4:3 place, like a sub-viewport (pictures drawn there for copying line up).
  const auto wide = wide_map();
  const bool wideFull = wide.full_width(static_cast<float>(logicalScissor.x), static_cast<float>(logicalScissor.width));
  const auto wideEdge = [&](int32_t x, float plain) {
    if (!wide.on || wideFull) {
      return plain;
    }
    return wide.map_x(static_cast<float>(x));
  };
  const float leftEdge = wideEdge(logicalScissor.x, left);
  const float rightEdge = wideEdge(logicalScissor.x + logicalScissor.width, right);

  const auto mappedLeft = std::clamp(static_cast<int32_t>(std::floor(leftEdge)), 0, static_cast<int32_t>(targetWidth));
  const auto mappedTop = std::clamp(static_cast<int32_t>(std::floor(top)), 0, static_cast<int32_t>(targetHeight));
  const auto mappedRight =
      std::clamp(static_cast<int32_t>(std::ceil(rightEdge)), mappedLeft, static_cast<int32_t>(targetWidth));
  const auto mappedBottom =
      std::clamp(static_cast<int32_t>(std::ceil(bottom)), mappedTop, static_cast<int32_t>(targetHeight));

  return {
      .x = mappedLeft,
      .y = mappedTop,
      .width = mappedRight - mappedLeft,
      .height = mappedBottom - mappedTop,
  };
}

void set_logical_viewport(const gfx::Viewport& viewport) noexcept {
  if (viewport.left != g_gxState.logicalViewport.left || viewport.width != g_gxState.logicalViewport.width ||
      viewport.height != g_gxState.logicalViewport.height) {
    g_gxState.dirty |= DirtyUniform;
  }
  g_gxState.logicalViewport = viewport;
  set_render_viewport(map_logical_viewport(viewport));
}

void set_render_viewport(const gfx::Viewport& viewport) noexcept {
  if (viewport.left != g_gxState.renderViewport.left || viewport.width != g_gxState.renderViewport.width ||
      viewport.height != g_gxState.renderViewport.height) {
    g_gxState.dirty |= DirtyUniform;
  }
  g_gxState.renderViewport = viewport;
  gfx::set_viewport(viewport);
}

void set_logical_scissor(const gfx::ClipRect& scissor) noexcept {
  g_gxState.logicalScissor = scissor;
  set_render_scissor(map_logical_scissor(g_gxState.logicalScissor));
}

void set_render_scissor(const gfx::ClipRect& scissor) noexcept {
  g_gxState.renderScissor = scissor;
  gfx::set_scissor(scissor);
}

const gfx::TextureBind& get_texture(GXTexMapID id) noexcept { return g_gxState.textures[static_cast<size_t>(id)]; }

// Widescreen, wide EFB copies (gx.hpp).
static bool samples_wide_copy(u32 map) noexcept {
  const u32 id = map & 0xFF;
  if (id == GX_TEXMAP_NULL || (map & 0x100) != 0 || id >= MaxTextures) {
    return false;
  }
  const void* data = g_gxState.loadedTextures[id].data;
  if (data == nullptr) {
    return false;
  }
  const auto* copy = live_copy(data);
  return copy != nullptr && copy->wideUvScale > 0.f;
}

bool wide_copy_stretch_draw() noexcept {
  const auto& state = g_gxState;
  if (gfx::efb::wide_aspect() == 0.f || state.projType != GX_ORTHOGRAPHIC) {
    return false;
  }
  if (const auto wide = wide_map(); !wide.on || !wide.full_width(state.logicalViewport.left, state.logicalViewport.width)) {
    return false;
  }
  for (u32 i = 0; i < state.numTevStages; ++i) {
    if (samples_wide_copy(state.tevStages[i].texMapId)) {
      return true;
    }
  }
  for (u32 i = 0; i < state.numIndStages; ++i) {
    if (samples_wide_copy(state.indStages[i].texMapId)) {
      return true;
    }
  }
  return false;
}

float wide_copy_uv_scale(const void* data) noexcept {
  if (gfx::efb::wide_aspect() == 0.f || g_wideStretchDraw || data == nullptr) {
    return 0.f;
  }
  const auto* copy = live_copy(data);
  return copy != nullptr ? copy->wideUvScale : 0.f;
}

wgpu::RenderPipeline build_pipeline(const PipelineConfig& config, const gfx::RenderTargetLayout& layout,
                                    const PipelineOptions& options, ArrayRef<wgpu::VertexBufferLayout> vtxBuffers,
                                    wgpu::ShaderModule shader, const char* label) noexcept {
  ZoneScoped;
  const float depthBias = (UseReversedZ ? -1.0f : 1.0f) * std::bit_cast<float>(config.polygonOffsetBits);
  const float depthBiasSlopeScale = (UseReversedZ ? -1.0f : 1.0f) * std::bit_cast<float>(config.polygonOffsetScaleBits);
  const float depthBiasClamp = webgpu::g_hasCoreFeatures ? std::bit_cast<float>(config.polygonOffsetClampBits) : 0.0f;
  const bool writesDepth = config.depthCompare && options.depthUpdate;
  const wgpu::DepthStencilState depthStencil{
      .format = layout.depthStencilFormat,
      .depthWriteEnabled = writesDepth,
      .depthCompare = config.depthCompare ? to_compare_function(config.depthFunc) : wgpu::CompareFunction::Always,
      .depthBias = round_away_from_zero<int32_t>(depthBias),
      .depthBiasSlopeScale = depthBiasSlopeScale,
      .depthBiasClamp = depthBiasClamp,
  };
  const auto blendState = to_blend_state(config.blendMode, config.blendFacSrc, config.blendFacDst, config.blendOp,
                                         config.dstAlpha, options.dstAlphaMode == DstAlphaMode::DualSource);
  std::array<wgpu::ColorTargetState, gfx::MaxColorAttachments> colorTargets{};
  for (uint32_t i = 0; i < layout.colorAttachmentCount; ++i) {
    colorTargets[i] = {
        .format = layout.colorAttachments[i].format,
        .writeMask = layout.colorAttachments[i].semantic == gfx::ColorAttachmentSemantic::Normal && writesDepth
                         ? wgpu::ColorWriteMask::All
                         : wgpu::ColorWriteMask::None,
    };
  }
  colorTargets[gfx::SceneColorAttachmentIndex].blend = &blendState;
  colorTargets[gfx::SceneColorAttachmentIndex].writeMask = to_write_mask(options.colorUpdate, options.alphaUpdate);
  const wgpu::FragmentState fragmentState{
      .module = shader,
      .entryPoint = "fs_main",
      .targetCount = layout.colorAttachmentCount,
      .targets = colorTargets.data(),
  };
  const wgpu::RenderPipelineDescriptor descriptor{
      .label = label,
      .layout = sPipelineLayout,
      .vertex =
          {
              .module = shader,
              .entryPoint = "vs_main",
              .bufferCount = static_cast<uint32_t>(vtxBuffers.size()),
              .buffers = vtxBuffers.data(),
          },
      .primitive = to_primitive_state(config.cullMode),
      .depthStencil = layout.depthStencilFormat != wgpu::TextureFormat::Undefined ? &depthStencil : nullptr,
      .multisample = wgpu::MultisampleState{.count = layout.sampleCount},
      .fragment = &fragmentState,
  };
  return g_device.CreateRenderPipeline(&descriptor);
}

void populate_pipeline_config(PipelineConfig& config, GXPrimitive primitive, GXVtxFmt fmt) noexcept {
  ZoneScoped;

  const auto& vtxFmt = g_gxState.vtxFmts[fmt];
  config.shaderConfig = {};
  config.shaderConfig.fogType = g_gxState.fog.type;
  config.shaderConfig.fogRangeEnabled = g_gxState.fog.rangeEnabled;
  u8 vtxOffset = 0;
  for (int i = GX_VA_PNMTXIDX; i <= GX_VA_TEX7; ++i) {
    const auto attr = static_cast<GXAttr>(i);
    const auto type = g_gxState.vtxDesc[i];
    auto& mapping = config.shaderConfig.attrs[i];
    if (type == GX_NONE) {
      mapping = {};
      continue;
    }
    const auto& attrFmt = vtxFmt.attrs[i];
    const auto cnt = comp_cnt_count(attr, attrFmt.cnt);
    const bool nbt3 = attr == GX_VA_NRM && attrFmt.cnt == GX_NRM_NBT3;
    mapping = AttrConfig{
        .attrType = static_cast<u8>(type),
        .cnt = cnt,
        .compType = static_cast<u8>(attrFmt.type),
        .offset = vtxOffset,
        .stride = 0,
        .frac = attrFmt.frac,
        .le = false,
        .nbt3 = nbt3,
    };
    switch (type) {
    case GX_DIRECT: {
      vtxOffset += comp_type_size(attr, attrFmt.type) * cnt;
      break;
    }
    case GX_INDEX8:
      mapping.stride = g_gxState.arrays[i].stride;
      mapping.le = g_gxState.arrays[i].le;
      vtxOffset += nbt3 ? 3 : 1;
      break;
    case GX_INDEX16:
      mapping.stride = g_gxState.arrays[i].stride;
      mapping.le = g_gxState.arrays[i].le;
      vtxOffset += nbt3 ? 6 : 2;
      break;
    default:
      Log.fatal("populate_pipeline_config: Invalid vertex type {}", type);
    }
  }
  config.shaderConfig.vtxStride = vtxOffset;
  if (primitive == GX_LINES) {
    config.shaderConfig.lineMode = 1;
  } else if (primitive == GX_LINESTRIP) {
    config.shaderConfig.lineMode = 2;
  } else if (primitive == GX_POINTS) {
    config.shaderConfig.lineMode = 3;
  } else {
    config.shaderConfig.lineMode = 0;
  }
  config.shaderConfig.tevSwapTable = g_gxState.tevSwapTable;
  for (u8 i = 0; i < g_gxState.numTevStages; ++i) {
    config.shaderConfig.tevStages[i] = g_gxState.tevStages[i];
  }
  config.shaderConfig.tevStageCount = g_gxState.numTevStages;
  for (u8 i = 0; i < g_gxState.numIndStages; ++i) {
    config.shaderConfig.indStages[i] = g_gxState.indStages[i];
  }
  config.shaderConfig.numIndStages = g_gxState.numIndStages;
  for (u8 i = 0; i < MaxColorChannels; ++i) {
    const auto& cc = g_gxState.colorChannelConfig[i];
    if (cc.lightingEnabled) {
      config.shaderConfig.colorChannels[i] = cc;
    } else {
      // Only matSrc matters when lighting disabled
      config.shaderConfig.colorChannels[i] = {
          .matSrc = cc.matSrc,
      };
    }
  }
  for (u8 i = 0; i < g_gxState.numTexGens; ++i) {
    config.shaderConfig.tcgs[i] = g_gxState.tcgs[i];
  }
  if (g_gxState.alphaCompare) {
    config.shaderConfig.alphaCompare = g_gxState.alphaCompare;
  }
  const auto cullMode = config.shaderConfig.lineMode == 0 ? g_gxState.cullMode : GX_CULL_NONE;
  const auto [polygonOffset, polygonOffsetScale] = polygon_offset_for_cull_mode(cullMode);
  const bool hasAlpha = efb_has_alpha(g_gxState.pixelFmt);
  const bool alphaUpdate = hasAlpha && g_gxState.alphaUpdate;
  const auto blendFactor = [hasAlpha](GXBlendFactor factor) {
    if (!hasAlpha) {
      if (factor == GX_BL_DSTALPHA) {
        return GX_BL_ONE;
      }
      if (factor == GX_BL_INVDSTALPHA) {
        return GX_BL_ZERO;
      }
    }
    return factor;
  };
  config = {
      .shaderConfig = config.shaderConfig,
      .depthFunc = g_gxState.depthFunc,
      .cullMode = cullMode,
      .blendMode = g_gxState.blendMode,
      .blendFacSrc = blendFactor(g_gxState.blendFacSrc),
      .blendFacDst = blendFactor(g_gxState.blendFacDst),
      .blendOp = g_gxState.blendOp,
      .dstAlpha = alphaUpdate ? g_gxState.dstAlpha : UINT32_MAX,
      .polygonOffsetBits = std::bit_cast<uint32_t>(polygonOffset),
      .polygonOffsetScaleBits = std::bit_cast<uint32_t>(polygonOffsetScale),
      .polygonOffsetClampBits = std::bit_cast<uint32_t>(g_gxState.clamp),
      .depthCompare = g_gxState.depthCompare,
      .depthUpdate = g_gxState.depthUpdate,
      .alphaUpdate = alphaUpdate,
      .colorUpdate = g_gxState.colorUpdate,
  };
}

GXBindGroups build_bind_groups(const ShaderInfo& info) noexcept {
  ZoneScoped;

  if (!info.sampledTextures.any() && !info.sampledIndTextures.any()) {
    // Don't bother re-binding anything
    return {};
  }

  // Using C WGPU types instead of C++ wrappers to avoid destructor overhead
  std::array<WGPUBindGroupEntry, MaxTextures * 2> textureEntries{};
  for (u32 i = 0; i < MaxTextures; ++i) {
    const auto& tex = g_gxState.textures[i];
    WGPUBindGroupEntry& textureEntry = textureEntries[i * 2];
    WGPUBindGroupEntry& samplerEntry = textureEntries[i * 2 + 1];
    textureEntry.binding = i * 2;
    samplerEntry.binding = i * 2 + 1;
    if (tex && (info.sampledTextures[i] || info.sampledIndTextures[i])) {
      textureEntry.textureView = tex.ref->sampleTextureView.Get();
      samplerEntry.sampler = gfx::sampler_ref(tex.get_descriptor()).Get();
    } else {
      textureEntry.textureView = sEmptyTextureView.Get();
      samplerEntry.sampler = sEmptySampler.Get();
    }
  }
  const WGPUBindGroupDescriptor textureBindGroupDescriptor{
      .label = {"GX Texture Bind Group", WGPU_STRLEN},
      .layout = sTextureBindGroupLayout.Get(),
      .entryCount = textureEntries.size(),
      .entries = textureEntries.data(),
  };
  return {
      .textureBindGroup = gfx::bind_group_ref(textureBindGroupDescriptor),
  };
}

void initialize() noexcept {
  {
    std::array<wgpu::BindGroupLayoutEntry, MaxTextures * 2> textureEntries;
    for (u32 i = 0; i < MaxTextures; ++i) {
      textureEntries[i * 2] = {
          .binding = i * 2,
          .visibility = wgpu::ShaderStage::Fragment,
          .texture =
              {
                  .sampleType = wgpu::TextureSampleType::Float,
                  .viewDimension = wgpu::TextureViewDimension::e2D,
              },
      };
      textureEntries[i * 2 + 1] = {
          .binding = i * 2 + 1,
          .visibility = wgpu::ShaderStage::Fragment,
          .sampler = {.type = wgpu::SamplerBindingType::Filtering},
      };
    }
    const wgpu::BindGroupLayoutDescriptor descriptor{
        .label = "GX Texture Bind Group Layout",
        .entryCount = textureEntries.size(),
        .entries = textureEntries.data(),
    };
    sTextureBindGroupLayout = g_device.CreateBindGroupLayout(&descriptor);
  }
  {
    constexpr wgpu::SamplerDescriptor descriptor{.label = "Empty sampler"};
    sEmptySampler = gfx::sampler_ref(descriptor);
  }
  {
    constexpr wgpu::TextureDescriptor descriptor{
        .label = "Empty texture",
        .usage = wgpu::TextureUsage::TextureBinding,
        .size = {1, 1},
        .format = wgpu::TextureFormat::RGBA8Unorm,
    };
    sEmptyTexture = g_device.CreateTexture(&descriptor);
    sEmptyTextureView = sEmptyTexture.CreateView();
  }
  {
    std::array<wgpu::BindGroupEntry, MaxTextures * 2> entries;
    for (u32 i = 0; i < MaxTextures; ++i) {
      entries[i * 2] = {
          .binding = i * 2,
          .textureView = sEmptyTextureView,
      };
      entries[i * 2 + 1] = {
          .binding = i * 2 + 1,
          .sampler = sEmptySampler,
      };
    }
    const wgpu::BindGroupDescriptor desc{
        .label = "GX Empty Texture Bind Group",
        .layout = sTextureBindGroupLayout,
        .entryCount = entries.size(),
        .entries = entries.data(),
    };
    g_emptyTextureBindGroup = g_device.CreateBindGroup(&desc);
  }
  {
    const std::array layouts{
        gfx::detail::resources().staticBindGroupLayout,
        gfx::detail::resources().uniformBindGroupLayout,
        sTextureBindGroupLayout,
    };
    const wgpu::PipelineLayoutDescriptor desc{
        .label = "GX Pipeline Layout",
        .bindGroupLayoutCount = layouts.size(),
        .bindGroupLayouts = layouts.data(),
        .immediateSize = sizeof(DrawImmediateData),
    };
    sPipelineLayout = g_device.CreatePipelineLayout(&desc);
  }
  vertex_fetch::initialize(); // (patch 0074) before any GX shader is made
}

void shutdown() noexcept {
  // TODO we should probably store this all in g_state.gx instead
  sTextureBindGroupLayout = {};
  for (auto& item : g_gxState.textures) {
    item.ref.reset();
  }
  g_gxState.loadedTextures.fill({});
  g_gxState.loadedTluts.fill({});
  texture::shutdown();
}

namespace {
// Set between frames (after the command stream has been processed), read while processing.
AuroraViewOverride s_viewOverride{};
Mat3x4<float> s_overrideView{};
std::atomic<float> s_overrideFovY{0.f};
// The perspective projections over a large viewport seen since the override was set, in order of first use.
constexpr u32 MaxOverrideProjections = 16;
std::array<AuroraViewProjection, MaxOverrideProjections> s_projections{};
u32 s_projectionCount = 0;
u32 s_drawCount = 0;

bool same_projection(const Mat4x4<float>& p, const f32 (&q)[4][4]) noexcept {
  for (int r = 0; r < 4; ++r) {
    for (int c = 0; c < 4; ++c) {
      const float a = p[r][c], b = q[r][c];
      if (std::fabs(a - b) > 1e-5f * std::max(1.f, std::max(std::fabs(a), std::fabs(b)))) {
        return false;
      }
    }
  }
  return true;
}

// Whether the current draw is one the camera applies to: perspective over a large viewport and, with sceneOnly,
// the scene's own projection (games draw on-screen displays with perspective layers of their own too).
bool is_scene_draw() noexcept {
  if (g_gxState.projType != GX_PERSPECTIVE || g_gxState.logicalViewport.width < s_viewOverride.minViewportWidth) {
    return false;
  }
  if (s_viewOverride.sceneOnly && s_viewOverride.sceneFirst) {
    return s_projectionCount > 0 && same_projection(g_gxState.proj, s_projections[0].proj);
  }
  return !s_viewOverride.sceneOnly || same_projection(g_gxState.proj, s_viewOverride.sceneProj);
}
} // namespace

void set_view_override(const AuroraViewOverride* override) noexcept {
  s_viewOverride = override != nullptr ? *override : AuroraViewOverride{};
  if (override != nullptr) {
    const auto& v = override->view;
    s_overrideView = {{v[0][0], v[0][1], v[0][2], v[0][3]},
                      {v[1][0], v[1][1], v[1][2], v[1][3]},
                      {v[2][0], v[2][1], v[2][2], v[2][3]}};
  }
  s_projectionCount = 0;
  s_drawCount = 0;
}

float view_override_fov_y() noexcept { return s_overrideFovY.load(std::memory_order_relaxed); }

u32 view_override_projections(AuroraViewProjection* out, u32 max) noexcept {
  const u32 n = std::min(max, s_projectionCount);
  for (u32 i = 0; i < n; ++i) {
    out[i] = s_projections[i];
  }
  return s_projectionCount;
}

const Mat3x4<float>* view_override_for_draw(float* zoom) noexcept {
  if (!s_viewOverride.active || !is_scene_draw()) {
    return nullptr;
  }
  const float p11 = g_gxState.proj.m1[1];
  if (p11 > 0.f) {
    s_overrideFovY.store(2.f * std::atan(1.f / p11) * 57.2957795f, std::memory_order_relaxed);
  }
  *zoom = s_viewOverride.zoom > 0.f ? s_viewOverride.zoom : 1.f;
  if (s_viewOverride.targetFovY > 0.f && p11 > 0.f) {
    *zoom = 1.f / (p11 * std::tan(s_viewOverride.targetFovY * 0.5f * 0.0174532925f));
  }
  return &s_overrideView;
}

std::atomic<bool> g_skipDraws{false};

bool view_override_hides_draw() noexcept {
  const auto& state = g_gxState;
  if (!s_viewOverride.active) {
    return false;
  }
  const u32 order = s_drawCount++;
  const bool large = state.logicalViewport.width >= s_viewOverride.minViewportWidth;
  if (large && state.projType == GX_PERSPECTIVE) {
    u32 i = 0;
    for (; i < s_projectionCount; ++i) {
      if (same_projection(state.proj, s_projections[i].proj)) {
        break;
      }
    }
    if (i == s_projectionCount && i < MaxOverrideProjections) {
      auto& p = s_projections[s_projectionCount++];
      for (int r = 0; r < 4; ++r) {
        for (int c = 0; c < 4; ++c) {
          p.proj[r][c] = state.proj[r][c];
        }
      }
      p.draws = 0;
      p.firstDraw = order;
    }
    if (i < MaxOverrideProjections) {
      s_projections[i].draws++;
    }
  }
  // 2D to hide: orthographic, or another perspective layer than the scene's, sampling a texture that isn't an EFB
  // copy, over a large viewport.
  if (!s_viewOverride.hide2D || !large || (state.projType == GX_PERSPECTIVE && is_scene_draw())) {
    return false;
  }
  for (u32 i = 0; i < state.numTevStages; ++i) {
    const auto map = state.tevStages[i].texMapId;
    if ((map & 0xFF) == GX_TEXMAP_NULL || (map & 0x100) != 0 || (map & 0xFF) >= MaxTextures) {
      continue;
    }
    const void* data = state.loadedTextures[map & 0xFF].data;
    if (data != nullptr && live_copy(data) == nullptr) {
      return true;
    }
  }
  return false;
}

// ── In-between pictures (AuroraInterpSetMode, GXAurora.h) ───────────────────────────────────────────────
// Written while commands are decoded (the FIFO worker, or the caller's thread when draining); the mode and
// the comparison are read and set by the caller only after a drain, so the two never run at once. The
// comparison's numbers are also behind a lock (they may be asked for at any time).
//
// A "record" is one set of transforms sent to the GPU and every draw that used it (the draw that had it built and
// the draws after it that share it or were merged into it). When a picture is whole (its display copy), every
// record of it is paired with a record of the picture before and the decision "blend or not" is taken once, there
// (interp_end_picture); a replay of the picture only looks the decision up.
namespace {
struct InterpRecord {
  u64 first = 0;      // what the draw that had the transforms built is (the replay finds the record by it)
  u64 identity = 0;   // what all the record's draws are (0: can't be told)
  u64 loose = 0;      // the same without the vertex arrays' addresses (models whose arrays are double-buffered)
  u64 id = 0;         // identity + which occurrence of it in the picture
  u16 used = 0;       // the position matrices the record's draws really use (bit per slot)
  u8 slot = 0;        // the position matrix current when it was built
  bool perspective = false;
  bool direct = false; // positions in the commands themselves (sprites, text, particles), not in a vertex array
  bool unknown = false;
  bool blend = false;  // drawn half way to `partner` in an in-between picture
  bool hasVel = false; // found again in the picture before: `vel` is how far it moved since
  s32 partner = -1;    // the same record in the picture before
  Mat3x4<float> vel{};
  InterpTransforms t;
};
// All the records of a picture that look the same to the decoder (one identity): how many, and whether they all had
// the same transforms (then it doesn't matter which is paired with which).
struct InterpKind {
  u32 count = 0;
  u64 transforms = 0;
  bool allSame = true;
};
struct InterpPicture {
  std::vector<InterpRecord> records;
  absl::flat_hash_map<u64, u32> byId;    // identity + occurrence
  absl::flat_hash_map<u64, u32> byLoose; // loose identity + occurrence
  absl::flat_hash_map<u64, u32> byFirst; // first draw + occurrence
  absl::flat_hash_map<u64, InterpKind> kinds; // by identity
  absl::flat_hash_map<u64, InterpKind> looseKinds; // by loose identity
  void clear() {
    records.clear();
    byId.clear();
    byLoose.clear();
    byFirst.clear();
    kinds.clear();
    looseKinds.clear();
  }
};
InterpPicture s_interpPictures[3];
InterpPicture* s_interpBuilding = &s_interpPictures[0];
InterpPicture* s_interpCurrent = &s_interpPictures[1];
InterpPicture* s_interpPrevious = &s_interpPictures[2];
absl::flat_hash_map<u64, u32> s_interpOccurrences; // replay: first draw -> times seen
AuroraInterpMode s_interpMode = AURORA_INTERP_OFF;
float s_interpBlend = 1.f;
u64 s_interpDraw = 0, s_interpDrawLoose = 0;
bool s_interpDrawDirect = false;
bool s_interpFresh = false; // the draw being decoded had the transforms built: the last record is its own
std::atomic<u32> s_interpPending{0}; // draws decoded since the last display copy (RECORD)
u32 s_interpBlended = 0, s_interpPlain = 0;         // in the replay going on
u32 s_interpLastBlended = 0, s_interpLastPlain = 0; // in the replay before the last mode switch
u32 s_interpSlipped = 0; // replayed records whose transforms were not the recorded ones (since the start)
std::mutex s_interpInfoMutex;
AuroraInterpInfo s_interpInfo{};

inline const float* flat(const Mat3x4<float>& m) { return reinterpret_cast<const float*>(&m); }

// Compares one record's transforms in two pictures: 0 the same, 1 changed, 2 changed too much to blend (more than
// about 35 degrees of turn, or a move of more than a third of its distance from the camera: a cut or a teleport,
// or two different objects that only look the same to the decoder). Only the matrices both really use count:
// the other slots hold whatever an earlier draw left there.
int interp_compare(const InterpRecord& a, const InterpRecord& b) {
  int result = 0;
  if (std::memcmp(&a.t.proj, &b.t.proj, sizeof a.t.proj) != 0) {
    result = 1;
    const float* p = reinterpret_cast<const float*>(&a.t.proj);
    const float* q = reinterpret_cast<const float*>(&b.t.proj);
    for (int i = 0; i < 16; ++i) {
      if (std::fabs(p[i] - q[i]) > 0.25f * std::max(std::fabs(p[i]), std::fabs(q[i])) + 1e-3f) {
        return 2;
      }
    }
  }
  const u16 used = a.used & b.used;
  for (u32 slot = 0; slot < MaxPnMtx; ++slot) {
    if ((used & (1u << slot)) == 0) {
      continue;
    }
    const float* p = flat(a.t.pn[slot].pos);
    const float* q = flat(b.t.pn[slot].pos);
    if (std::memcmp(p, q, sizeof(Mat3x4<float>)) == 0) {
      continue;
    }
    result = std::max(result, 1);
    float turn = 0.f, size = 0.f, move = 0.f, distP = 0.f, distQ = 0.f;
    for (int r = 0; r < 3; ++r) {
      for (int c = 0; c < 3; ++c) {
        const float d = p[r * 4 + c] - q[r * 4 + c];
        turn += d * d;
        size += q[r * 4 + c] * q[r * 4 + c];
      }
      const float d = p[r * 4 + 3] - q[r * 4 + 3];
      move += d * d;
      distP += p[r * 4 + 3] * p[r * 4 + 3];
      distQ += q[r * 4 + 3] * q[r * 4 + 3];
    }
    const float reach = 0.35f * std::sqrt(std::max(distP, distQ)) + 1.f;
    if (turn > 0.25f * size || move > reach * reach) {
      return 2;
    }
  }
  return result;
}

// Records of one identity are paired by their turn in the picture (first with first...). That is only safe when
// both pictures have equally many of them, or when in each picture they all share one set of transforms:
// otherwise one appeared or vanished and the turns no longer say which is which.
bool interp_pairing_safe(const InterpPicture& previous, const InterpPicture& current, u64 identity) {
  const auto a = previous.kinds.find(identity);
  const auto b = current.kinds.find(identity);
  if (a == previous.kinds.end() || b == current.kinds.end()) {
    return false;
  }
  return a->second.count == b->second.count || (a->second.allSame && b->second.allSame);
}

// The picture's list is whole: which occurrence each record is, and the lists by identity.
void interp_index(InterpPicture& pic) {
  absl::flat_hash_map<u64, u32> seen;
  for (u32 i = 0; i < pic.records.size(); ++i) {
    InterpRecord& rec = pic.records[i];
    if (rec.first != 0) {
      pic.byFirst.try_emplace(xxh3_hash(seen[rec.first ^ 0x9E3779B97F4A7C15ull]++, rec.first), i);
    }
    if (rec.unknown || rec.identity == 0) {
      rec.identity = 0;
      continue;
    }
    rec.id = xxh3_hash(seen[rec.identity]++, rec.identity);
    pic.byId.try_emplace(rec.id, i);
    if (!rec.perspective) {
      continue;
    }
    u64 transforms = xxh3_hash_s(&rec.t.proj, sizeof(rec.t.proj), rec.used);
    for (u32 slot = 0; slot < MaxPnMtx; ++slot) {
      if ((rec.used & (1u << slot)) != 0) {
        transforms = xxh3_hash_s(&rec.t.pn[slot].pos, sizeof(rec.t.pn[slot].pos), transforms);
      }
    }
    InterpKind& kind = pic.kinds[rec.identity];
    if (kind.count++ == 0) {
      kind.transforms = transforms;
    } else if (kind.transforms != transforms) {
      kind.allSame = false;
    }
    if (rec.loose != 0) {
      InterpKind& loose = pic.looseKinds[rec.loose];
      pic.byLoose.try_emplace(xxh3_hash(loose.count, rec.loose), i);
      if (loose.count++ == 0) {
        loose.transforms = transforms;
      } else if (loose.transforms != transforms) {
        loose.allSame = false;
      }
    }
  }
}

// The same record in the picture before, or -1.
s32 interp_partner(const InterpPicture& previous, const InterpPicture& current, const InterpRecord& rec,
                   absl::flat_hash_map<u64, u32>& looseSeen) {
  u32 looseTurn = 0;
  if (rec.loose != 0) {
    looseTurn = looseSeen[rec.loose]++;
  }
  if (previous.kinds.contains(rec.identity)) {
    if (!interp_pairing_safe(previous, current, rec.identity)) {
      return -1;
    }
    const auto it = previous.byId.find(rec.id);
    return it == previous.byId.end() ? -1 : static_cast<s32>(it->second);
  }
  // Not there at all. A model whose vertex arrays live at another address in every other picture (double-buffered
  // vertex data) looks new each time; so does a sprite whose content changed (a digit counting) and a particle
  // whose corners the game computed anew. Then by the looser description (a model without its arrays' addresses;
  // a sprite or particle by its vertex layout alone), by its turn among those: only while both pictures have
  // equally many of them and the one found isn't something that is in this picture under its exact description,
  // or while they all share one set of transforms anyway (particles drawn through the camera's matrix).
  if (rec.loose == 0) {
    return -1;
  }
  const auto a = previous.looseKinds.find(rec.loose);
  const auto b = current.looseKinds.find(rec.loose);
  if (a == previous.looseKinds.end() || b == current.looseKinds.end()) {
    return -1;
  }
  if (a->second.allSame && b->second.allSame) {
    const auto it = previous.byLoose.find(xxh3_hash(0u, rec.loose));
    return it == previous.byLoose.end() ? -1 : static_cast<s32>(it->second);
  }
  if (a->second.count != b->second.count) {
    return -1;
  }
  const auto it = previous.byLoose.find(xxh3_hash(looseTurn, rec.loose));
  if (it == previous.byLoose.end() || current.kinds.contains(previous.records[it->second].identity)) {
    return -1;
  }
  return static_cast<s32>(it->second);
}
} // namespace

void interp_set_mode(AuroraInterpMode mode, float blend) noexcept {
  if (mode == AURORA_INTERP_OFF || (mode == AURORA_INTERP_RECORD && s_interpMode == AURORA_INTERP_OFF)) {
    for (auto& picture : s_interpPictures) {
      picture.clear();
    }
    std::lock_guard lock{s_interpInfoMutex};
    s_interpInfo = {};
  }
  s_interpMode = mode;
  s_interpBlend = blend;
  s_interpOccurrences.clear();
  s_interpFresh = false;
  s_interpLastBlended = s_interpBlended;
  s_interpLastPlain = s_interpPlain;
  s_interpBlended = s_interpPlain = 0;
  if (mode == AURORA_INTERP_RECORD) {
    s_interpBuilding->clear(); // (a picture is recorded from its first draw: switch at a picture's end)
    s_interpPending.store(0, std::memory_order_relaxed);
  }
}

bool interp_active() noexcept { return s_interpMode != AURORA_INTERP_OFF; }
bool interp_recording() noexcept { return s_interpMode == AURORA_INTERP_RECORD; }

void interp_set_draw(u64 identity, u64 loose, bool direct) noexcept {
  s_interpDraw = identity;
  s_interpDrawLoose = loose;
  s_interpDrawDirect = direct;
  s_interpFresh = false;
  if (s_interpMode == AURORA_INTERP_RECORD) {
    s_interpPending.fetch_add(1, std::memory_order_relaxed);
  }
}

void interp_draw_done(u16 slots) noexcept {
  if (s_interpMode != AURORA_INTERP_RECORD || s_interpBuilding->records.empty()) {
    return;
  }
  InterpRecord& rec = s_interpBuilding->records.back();
  if (s_interpFresh) { // the record is this draw's own
    s_interpFresh = false;
    rec.first = s_interpDraw;
    rec.identity = s_interpDraw;
    rec.loose = s_interpDrawLoose;
    rec.direct = s_interpDrawDirect;
    rec.unknown = s_interpDraw == 0;
    rec.used = slots;
    return;
  }
  // One more draw with the transforms of the draw before it.
  if (s_interpDraw == 0) {
    rec.unknown = true;
  } else {
    rec.identity = xxh3_hash(s_interpDraw, rec.identity);
    rec.loose = xxh3_hash(s_interpDrawLoose, rec.loose);
  }
  rec.direct = rec.direct && s_interpDrawDirect;
  rec.used |= slots;
}

const InterpTransforms* interp_for_uniform(float* blend) noexcept {
  if (s_interpMode == AURORA_INTERP_OFF) {
    return nullptr;
  }
  if (s_interpMode == AURORA_INTERP_RECORD) {
    const auto& state = g_gxState;
    auto& rec = s_interpBuilding->records.emplace_back();
    rec.perspective = state.projType == GX_PERSPECTIVE;
    rec.slot = static_cast<u8>(state.currentPnMtx % MaxPnMtx);
    rec.used = static_cast<u16>(1u << rec.slot);
    rec.unknown = true; // until interp_draw_done says what it is
    rec.t.proj = state.proj;
    rec.t.pn = state.pnMtx;
    s_interpFresh = true;
    return nullptr;
  }
  // REPLAY (of the current picture's commands): what was decided for this record when the picture was whole.
  if (s_interpDraw == 0 || s_interpBlend >= 1.f) {
    return nullptr;
  }
  const u32 turn = s_interpOccurrences[s_interpDraw]++;
  const auto it = s_interpCurrent->byFirst.find(xxh3_hash(turn, s_interpDraw));
  if (it == s_interpCurrent->byFirst.end()) {
    return nullptr;
  }
  const InterpRecord& rec = s_interpCurrent->records[it->second];
  if (!rec.perspective || g_gxState.projType != GX_PERSPECTIVE) {
    return nullptr;
  }
  // The replay runs the picture's own commands, so the transforms being sent are the record's, bit for bit. If
  // they are not, the turn counting slipped (a draw that shared its transforms the first time): nothing is blended.
  // (Only the position matrices the record's draws use: the other slots, and the normal matrices of draws
  // without normals, hold what earlier commands left there.)
  bool same = std::memcmp(&rec.t.proj, &g_gxState.proj, sizeof rec.t.proj) == 0;
  for (u32 slot = 0; same && slot < MaxPnMtx; ++slot) {
    same = (rec.used & (1u << slot)) == 0 ||
           std::memcmp(&rec.t.pn[slot].pos, &g_gxState.pnMtx[slot].pos, sizeof rec.t.pn[slot].pos) == 0;
  }
  if (!same) {
    ++s_interpSlipped;
    ++s_interpPlain;
    return nullptr;
  }
  if (!rec.blend || rec.partner < 0 || static_cast<size_t>(rec.partner) >= s_interpPrevious->records.size()) {
    ++s_interpPlain;
    return nullptr;
  }
  ++s_interpBlended;
  *blend = s_interpBlend;
  return &s_interpPrevious->records[rec.partner].t;
}

void interp_end_picture() noexcept {
  if (s_interpMode != AURORA_INTERP_RECORD) {
    return;
  }
  InterpPicture& now = *s_interpBuilding;
  const InterpPicture& before = *s_interpCurrent;
  interp_index(now);
  AuroraInterpInfo info{};
  info.draws = static_cast<u32>(now.records.size());
  absl::flat_hash_map<u64, u32> looseSeen;
  u32 modelsFound = 0, modelsJumped = 0, blendable = 0;
  for (InterpRecord& rec : now.records) {
    if (!rec.perspective) {
      continue;
    }
    ++info.perspective;
    if (rec.identity == 0) {
      ++info.unknown;
      continue;
    }
    rec.partner = interp_partner(before, now, rec, looseSeen);
    if (rec.partner < 0 || !before.records[rec.partner].perspective) {
      rec.partner = -1;
      ++info.fresh;
      continue;
    }
    const InterpRecord& prev = before.records[rec.partner];
    ++info.matched;
    const int change = interp_compare(prev, rec);
    if (!rec.direct) {
      ++modelsFound;
      if (change == 2) {
        ++modelsJumped;
      }
    }
    if (change == 2) {
      ++info.jumped;
      continue;
    }
    if (rec.direct) {
      // Sprites, text and particles (positions in the commands, placed by their own matrix): many of them look
      // the same to the decoder, and the game moves them in one step as well as smoothly (a cursor to the next
      // row, two names changing places, a list scrolled). Half way only for a piece in steady motion: the same
      // piece moved in the picture before too, about as far and the same way. A piece that starts, stops, turns
      // round or is paired with another one fails that and is drawn where the game drew it.
      const float* p = flat(prev.t.pn[rec.slot].pos);
      const float* q = flat(rec.t.pn[rec.slot].pos);
      const float* v = flat(prev.vel);
      float* w = reinterpret_cast<float*>(&rec.vel);
      float diff = 0.f, sizeNow = 0.f, sizeBefore = 0.f;
      for (int i = 0; i < 12; ++i) {
        w[i] = q[i] - p[i];
        diff += (w[i] - v[i]) * (w[i] - v[i]);
        sizeNow += w[i] * w[i];
        sizeBefore += v[i] * v[i];
      }
      rec.hasVel = rec.slot == prev.slot;
      // ... or one that moved very little (under a hundredth of its distance from the camera, about 6 pixels
      // of a 640 wide screen for the menus' sprites, and hardly turned): even paired wrongly it stays within
      // its own place.
      float turn = 0.f, move = 0.f, dist = 0.f;
      for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) {
          turn += w[r * 4 + c] * w[r * 4 + c];
        }
        move += w[r * 4 + 3] * w[r * 4 + 3];
        dist += q[r * 4 + 3] * q[r * 4 + 3];
      }
      const bool little = rec.hasVel && move <= 1e-4f * dist && turn <= 1e-3f;
      if (change == 1) {
        ++info.moved;
        if (little ||
            (rec.hasVel && prev.hasVel && sizeBefore > 0.f && diff <= 0.36f * std::max(sizeNow, sizeBefore))) {
          rec.blend = true;
          ++info.sprites;
        } else {
          ++info.unsteady;
        }
      }
    } else if (change == 1) {
      ++info.moved;
      rec.blend = true;
    }
    if (rec.blend) {
      ++blendable;
    }
  }
  // A cut: most of the models found again jumped (every model's transforms hold the camera, so a cut moves them
  // all). One fast model among many is not a cut: it alone is drawn as it is; neither are new models appearing
  // (a Pokemon sent out), however many. Without any model (a screen of sprites) the sprites' own rule decides.
  const bool cut = modelsJumped * 2 > modelsFound;
  info.usable = blendable > 0 && !cut;
  std::swap(s_interpPrevious, s_interpCurrent); // previous <- current <- building
  std::swap(s_interpCurrent, s_interpBuilding);
  s_interpBuilding->clear();
  s_interpOccurrences.clear();
  s_interpFresh = false;
  s_interpPending.store(0, std::memory_order_relaxed);
  std::lock_guard lock{s_interpInfoMutex};
  info.pictures = s_interpInfo.pictures + 1;
  s_interpInfo = info;
}

void interp_info(AuroraInterpInfo* out) noexcept {
  std::lock_guard lock{s_interpInfoMutex};
  *out = s_interpInfo;
  out->pending = s_interpPending.load(std::memory_order_relaxed);
  out->slipped = s_interpSlipped;
}

void interp_replay_counts(u32* blended, u32* plain) noexcept {
  *blended = s_interpLastBlended;
  *plain = s_interpLastPlain;
}
} // namespace aurora::gx

extern "C" void AuroraSetSkipDraws(int on) { aurora::gx::g_skipDraws.store(on != 0, std::memory_order_relaxed); }
