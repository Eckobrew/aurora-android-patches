#include "gpu.hpp"

#include <algorithm>
#include <atomic>
#include <array>
#include <cmath>
#include <cstdlib>
#include <map>
#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <aurora/aurora.h>
#include <aurora/webgpu.hpp>
#include <aurora/gfx.h>
#include <magic_enum.hpp>
#include <webgpu/webgpu_cpp.h>

#include "../gx/gx.hpp"
#include "../gfx/efb.hpp"
#include "../gfx/frame.hpp"
#include "../gfx/present_target.hpp"
#include "../gfx/recording.hpp"
#include "../gfx/render_worker.hpp"
#include "../internal.hpp"
#include "../window.hpp"
#include "gpu_prof.hpp"
#include "gralloc_lock.hpp"
#include "sampler_keeper.hpp"

#ifdef WEBGPU_DAWN
#include "../dawn/TracyPlatform.hpp"
#include <dawn/native/DawnNative.h>
#ifdef _WIN32
// (patch 0073) what the D3D11 driver offers, for the log
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <dawn/native/D3D11Backend.h>
#include <d3d11_3.h>
#include <dxgi1_6.h>
#endif
#endif

namespace aurora::webgpu {
static Module Log("aurora::gpu");

wgpu::Device g_device;
wgpu::Queue g_queue;
wgpu::TextureFormat g_efbFormat = wgpu::TextureFormat::RGBA8Unorm;
wgpu::BackendType g_backendType;
bool g_singleLevelTextures = false;
GraphicsConfig g_graphicsConfig;
TextureWithSampler g_frameBuffer;
TextureWithSampler g_frameBufferResolved;
TextureWithSampler g_depthBuffer;
TextureWithSampler g_normalBuffer;

// EFB -> XFB copy pipeline
static wgpu::BindGroupLayout g_CopyBindGroupLayout;
static std::map<wgpu::TextureFormat, std::array<wgpu::RenderPipeline, 2>> g_CopyPipelines;
static std::atomic g_Resampler = SAMPLER_BILINEAR;
static std::atomic<uint32_t> g_postAa{0}; // aurora_set_post_aa
static wgpu::BindGroupLayout g_ResampleBindGroupLayout;
static wgpu::RenderPipeline g_ResamplePipeline;

wgpu::Adapter g_adapter;
wgpu::Instance g_instance;
wgpu::AdapterInfo g_adapterInfo;
bool g_hasCoreFeatures = false;
bool g_dualSourceBlendingSupported = false;
bool g_bcTexturesSupported = false;
bool g_astcTexturesSupported = false;
bool g_textureComponentSwizzleSupported = false;
static std::atomic_bool g_initialized = false;
static std::atomic_bool g_vsyncEnabled = true;

namespace {

AuroraLogLevel wgpu_log_level(wgpu::LoggingType type) {
  switch (type) {
  case wgpu::LoggingType::Verbose:
    return LOG_DEBUG;
  case wgpu::LoggingType::Info:
    return LOG_INFO;
  case wgpu::LoggingType::Warning:
    return LOG_WARNING;
  case wgpu::LoggingType::Error:
    return LOG_ERROR;
  default:
    return LOG_FATAL;
  }
}

void wgpu_log(wgpu::LoggingType type, wgpu::StringView message) {
  Log.report(wgpu_log_level(type), "WebGPU message: {}", message);
}

constexpr std::string_view resampleShaderSource = R"(
struct Uniforms {
    sampler_mode: u32,
    frame_width: f32,
    frame_height: f32,
    post_aa: u32,
};

struct VertexOutput {
    @builtin(position) position: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@group(0) @binding(0) var<uniform> uniforms: Uniforms;
@group(0) @binding(1) var s: sampler;
@group(0) @binding(2) var t: texture_2d<f32>;

var<private> pos: array<vec2<f32>, 3> = array<vec2<f32>, 3>(
    vec2(-1.0, 1.0),
    vec2(-1.0, -3.0),
    vec2(3.0, 1.0),
);
var<private> uvs: array<vec2<f32>, 3> = array<vec2<f32>, 3>(
    vec2(0.0, 0.0),
    vec2(0.0, 2.0),
    vec2(2.0, 0.0),
);

@vertex
fn vs_main(@builtin(vertex_index) vtxIdx: u32) -> VertexOutput {
    var out: VertexOutput;
    out.position = vec4<f32>(pos[vtxIdx], 0.0, 1.0);
    out.uv = uvs[vtxIdx];
    return out;
}

// BEGIN AREA SAMPLER REGION

fn sample_by_pixel(pixel: vec2<i32>) -> vec4<f32> {
    let source_dims = textureDimensions(t);
    let max_coord = vec2<i32>(source_dims) - vec2<i32>(1, 1);
    let coord = clamp(pixel, vec2<i32>(0, 0), max_coord);
    return textureLoad(t, coord, 0);
}

fn sample_area(frag_position: vec4<f32>) -> vec4<f32> {
    let source_size = vec2<f32>(textureDimensions(t));
    let target_size = max(vec2<f32>(uniforms.frame_width, uniforms.frame_height), vec2<f32>(1.0, 1.0));

    let source_min = clamp((frag_position.xy - vec2<f32>(0.5, 0.5)) / target_size,
                           vec2<f32>(0.0, 0.0), vec2<f32>(1.0, 1.0)) * source_size;
    let source_max = clamp((frag_position.xy + vec2<f32>(0.5, 0.5)) / target_size,
                           vec2<f32>(0.0, 0.0), vec2<f32>(1.0, 1.0)) * source_size;

    let first_pixel = vec2<i32>(floor(source_min));
    let last_pixel = vec2<i32>(ceil(source_max));
    let max_iterations: i32 = 16;

    var avg_color = vec4<f32>(0.0, 0.0, 0.0, 0.0);
    var total_weight = 0.0;

    for (var iy: i32 = 0; iy < max_iterations; iy = iy + 1) {
        let source_y = first_pixel.y + iy;
        if (source_y < last_pixel.y) {
            let y0 = f32(source_y);
            let weight_y = max(min(source_max.y, y0 + 1.0) - max(source_min.y, y0), 0.0);

            for (var ix: i32 = 0; ix < max_iterations; ix = ix + 1) {
                let source_x = first_pixel.x + ix;
                if (source_x < last_pixel.x) {
                    let x0 = f32(source_x);
                    let weight_x = max(min(source_max.x, x0 + 1.0) - max(source_min.x, x0), 0.0);
                    let weight = weight_x * weight_y;
                    avg_color += weight * sample_by_pixel(vec2<i32>(source_x, source_y));
                    total_weight += weight;
                }
            }
        }
    }

    return avg_color / max(total_weight, 0.000001);
}

// END AREA SAMPLER REGION

// FXAA (post-process anti-aliasing): the classic edge-directed blur. Looks at the luma of the four diagonal
// neighbours, finds the direction of the edge, and averages samples along it; falls back to the shorter blur when
// the wider one leaves the local luma range. The picture's own texel size is the step.
fn fxaa_luma(c: vec3<f32>) -> f32 {
    return dot(c, vec3<f32>(0.299, 0.587, 0.114));
}

fn fxaa(uv: vec2<f32>) -> vec3<f32> {
    let px = vec2<f32>(1.0, 1.0) / vec2<f32>(textureDimensions(t));
    let rgbNW = textureSampleLevel(t, s, uv + vec2<f32>(-1.0, -1.0) * px, 0.0).rgb;
    let rgbNE = textureSampleLevel(t, s, uv + vec2<f32>(1.0, -1.0) * px, 0.0).rgb;
    let rgbSW = textureSampleLevel(t, s, uv + vec2<f32>(-1.0, 1.0) * px, 0.0).rgb;
    let rgbSE = textureSampleLevel(t, s, uv + vec2<f32>(1.0, 1.0) * px, 0.0).rgb;
    let rgbM = textureSampleLevel(t, s, uv, 0.0).rgb;
    let lNW = fxaa_luma(rgbNW);
    let lNE = fxaa_luma(rgbNE);
    let lSW = fxaa_luma(rgbSW);
    let lSE = fxaa_luma(rgbSE);
    let lM = fxaa_luma(rgbM);
    let lMin = min(lM, min(min(lNW, lNE), min(lSW, lSE)));
    let lMax = max(lM, max(max(lNW, lNE), max(lSW, lSE)));
    if (lMax - lMin < max(0.0312, lMax * 0.125)) {
        return rgbM; // no edge here
    }
    var dir = vec2<f32>(-((lNW + lNE) - (lSW + lSE)), (lNW + lSW) - (lNE + lSE));
    let dirReduce = max((lNW + lNE + lSW + lSE) * 0.25 * 0.125, 1.0 / 128.0);
    let rcpDirMin = 1.0 / (min(abs(dir.x), abs(dir.y)) + dirReduce);
    dir = clamp(dir * rcpDirMin, vec2<f32>(-8.0, -8.0), vec2<f32>(8.0, 8.0)) * px;
    let rgbA = 0.5 * (textureSampleLevel(t, s, uv + dir * (1.0 / 3.0 - 0.5), 0.0).rgb +
                      textureSampleLevel(t, s, uv + dir * (2.0 / 3.0 - 0.5), 0.0).rgb);
    let rgbB = rgbA * 0.5 + 0.25 * (textureSampleLevel(t, s, uv + dir * -0.5, 0.0).rgb +
                                    textureSampleLevel(t, s, uv + dir * 0.5, 0.0).rgb);
    let lB = fxaa_luma(rgbB);
    if (lB < lMin || lB > lMax) {
        return rgbA;
    }
    return rgbB;
}

@fragment
fn fs_main(in: VertexOutput) -> @location(0) vec4<f32> {
    var color = textureSample(t, s, in.uv);
    if (uniforms.sampler_mode == 1u) {
        color = sample_area(in.position);
    }
    if (uniforms.post_aa == 1u) {
        let smoothed = fxaa(in.uv);
        color = vec4<f32>(smoothed, 1.0);
    }
    return vec4(color.rgb, 1.0);
}
)"sv;

uint32_t sampler_mode(AuroraSampler sampler) noexcept {
  switch (sampler) {
  case SAMPLER_AREA:
    return 1;
  case SAMPLER_BILINEAR:
  default:
    return 0;
  }
}

} // namespace

bool vsync_enabled() noexcept { return g_vsyncEnabled.load(std::memory_order_acquire); }

wgpu::PresentMode select_present_mode(const wgpu::SurfaceCapabilities& capabilities) noexcept {
  return select_present_mode(capabilities, vsync_enabled());
}

wgpu::PresentMode select_present_mode(const wgpu::SurfaceCapabilities& capabilities, bool vsync) noexcept {
  return select_present_mode({capabilities.presentModes, capabilities.presentModeCount}, vsync);
}

wgpu::PresentMode select_present_mode(std::span<const wgpu::PresentMode> modes, bool vsync) noexcept {
  const auto supports = [modes](const wgpu::PresentMode candidate) {
    return std::ranges::any_of(modes, [&](const wgpu::PresentMode mode) { return mode == candidate; });
  };
  if (vsync) {
    if (supports(wgpu::PresentMode::FifoRelaxed)) {
      return wgpu::PresentMode::FifoRelaxed;
    }
  } else {
    // Dawn only disables CAMetalLayer displaySyncEnabled for Immediate on Metal
    if (g_backendType != wgpu::BackendType::Metal && supports(wgpu::PresentMode::Mailbox)) {
      return wgpu::PresentMode::Mailbox;
    }
    if (supports(wgpu::PresentMode::Immediate)) {
      return wgpu::PresentMode::Immediate;
    }
  }
  return wgpu::PresentMode::Fifo;
}

TextureWithSampler create_render_texture(uint32_t width, uint32_t height, bool multisampled) {
  const wgpu::Extent3D size{
      .width = width,
      .height = height,
      .depthOrArrayLayers = 1,
  };
  const auto format = g_efbFormat;
  uint32_t sampleCount = 1;
  if (multisampled) {
    sampleCount = g_graphicsConfig.msaaSamples;
  }
  if (width == 0 || height == 0) {
    Log.fatal("Invalid render texture size! {}x{}, multisampled {}, format {}", width, height,
              static_cast<uint32_t>(format), multisampled);
  }
  const wgpu::TextureDescriptor textureDescriptor{
      .label = "Render texture",
      .usage = wgpu::TextureUsage::RenderAttachment | wgpu::TextureUsage::TextureBinding | wgpu::TextureUsage::CopySrc |
               wgpu::TextureUsage::CopyDst,
      .dimension = wgpu::TextureDimension::e2D,
      .size = size,
      .format = format,
      .mipLevelCount = 1,
      .sampleCount = sampleCount,
  };
  auto texture = g_device.CreateTexture(&textureDescriptor);

  constexpr wgpu::TextureViewDescriptor viewDescriptor{
      .label = "Render texture view",
      .dimension = wgpu::TextureViewDimension::e2D,
  };
  auto view = texture.CreateView(&viewDescriptor);

  constexpr wgpu::SamplerDescriptor samplerDescriptor{
      .label = "Render sampler",
      .addressModeU = wgpu::AddressMode::ClampToEdge,
      .addressModeV = wgpu::AddressMode::ClampToEdge,
      .addressModeW = wgpu::AddressMode::ClampToEdge,
      .magFilter = wgpu::FilterMode::Linear,
      .minFilter = wgpu::FilterMode::Linear,
      .mipmapFilter = wgpu::MipmapFilterMode::Linear,
      .lodMinClamp = 0.f,
      .lodMaxClamp = 1000.f,
      .maxAnisotropy = 1,
  };
  auto sampler = g_device.CreateSampler(&samplerDescriptor);

  return {
      .texture = std::move(texture),
      .view = std::move(view),
      .size = size,
      .format = format,
      .sampler = std::move(sampler),
  };
}

void set_resampler(AuroraSampler sampler) noexcept {
  switch (sampler) {
  case SAMPLER_AREA:
  case SAMPLER_BILINEAR:
    g_Resampler = sampler;
    return;
  default:
    g_Resampler = SAMPLER_BILINEAR;
    return;
  }
}

void set_post_aa(uint32_t mode) noexcept { g_postAa.store(mode == 1 ? 1u : 0u, std::memory_order_release); }

AuroraSampler get_resampler() noexcept { return g_Resampler; }

Viewport calculate_present_viewport(uint32_t surface_width, uint32_t surface_height, uint32_t content_width,
                                    uint32_t content_height) noexcept {
  if (surface_width == 0 || surface_height == 0 || content_width == 0 || content_height == 0) {
    return {};
  }

  uint32_t viewport_width = surface_width;
  uint32_t viewport_height = std::min<uint32_t>(
      surface_height, std::max<uint32_t>(1u, static_cast<uint32_t>(std::lround(static_cast<double>(viewport_width) *
                                                                               static_cast<double>(content_height) /
                                                                               static_cast<double>(content_width)))));
  if (viewport_height == surface_height) {
    viewport_width = std::min<uint32_t>(
        surface_width, std::max<uint32_t>(1u, static_cast<uint32_t>(std::lround(static_cast<double>(viewport_height) *
                                                                                static_cast<double>(content_width) /
                                                                                static_cast<double>(content_height)))));
  }

  return {
      .left = static_cast<float>((surface_width - viewport_width) / 2),
      .top = static_cast<float>((surface_height - viewport_height) / 2),
      .width = static_cast<float>(viewport_width),
      .height = static_cast<float>(viewport_height),
      .znear = 0.f,
      .zfar = 1.f,
  };
}

static TextureWithSampler create_depth_texture(uint32_t width, uint32_t height) {
  const wgpu::Extent3D size{
      .width = width,
      .height = height,
      .depthOrArrayLayers = 1,
  };
  const auto format = g_graphicsConfig.depthFormat;
  const wgpu::TextureDescriptor textureDescriptor{
      .label = "Depth texture",
      .usage = wgpu::TextureUsage::RenderAttachment | wgpu::TextureUsage::TextureBinding,
      .dimension = wgpu::TextureDimension::e2D,
      .size = size,
      .format = format,
      .mipLevelCount = 1,
      .sampleCount = g_graphicsConfig.msaaSamples,
  };
  auto texture = g_device.CreateTexture(&textureDescriptor);

  const wgpu::TextureViewDescriptor viewDescriptor{
      .label = "Depth texture view",
      .dimension = wgpu::TextureViewDimension::e2D,
  };
  auto view = texture.CreateView(&viewDescriptor);

  const wgpu::SamplerDescriptor samplerDescriptor{
      .label = "Depth sampler",
      .addressModeU = wgpu::AddressMode::ClampToEdge,
      .addressModeV = wgpu::AddressMode::ClampToEdge,
      .addressModeW = wgpu::AddressMode::ClampToEdge,
      .magFilter = wgpu::FilterMode::Linear,
      .minFilter = wgpu::FilterMode::Linear,
      .mipmapFilter = wgpu::MipmapFilterMode::Linear,
      .lodMinClamp = 0.f,
      .lodMaxClamp = 1000.f,
      .maxAnisotropy = 1,
  };
  auto sampler = g_device.CreateSampler(&samplerDescriptor);

  return {
      .texture = std::move(texture),
      .view = std::move(view),
      .size = size,
      .format = format,
      .sampler = std::move(sampler),
  };
}

static TextureWithSampler create_normal_texture(uint32_t width, uint32_t height) {
  const wgpu::Extent3D size{width, height, 1};
  const wgpu::TextureDescriptor desc{
      .label = "Scene normals",
      .usage = wgpu::TextureUsage::RenderAttachment | wgpu::TextureUsage::CopySrc,
      .size = size,
      .format = NormalBufferFormat,
  };
  auto texture = g_device.CreateTexture(&desc);
  auto view = texture.CreateView();
  return {.texture = std::move(texture), .view = std::move(view), .size = size, .format = NormalBufferFormat};
}

bool enable_normal_buffer() {
  if (g_graphicsConfig.normalBuffer) {
    return true;
  }
  if (!g_hasCoreFeatures || g_graphicsConfig.msaaSamples != 1 || !g_device || g_frameBuffer.size.width == 0 ||
      g_frameBuffer.size.height == 0) {
    return false;
  }
  g_normalBuffer = create_normal_texture(g_frameBuffer.size.width, g_frameBuffer.size.height);
  g_graphicsConfig.normalBuffer = true;
  return true;
}

wgpu::RenderPipeline copy_pipeline(wgpu::TextureFormat format, bool premultipliedAlpha) {
  if (const auto it = g_CopyPipelines.find(format); it != g_CopyPipelines.end()) {
    return it->second[premultipliedAlpha];
  }
  wgpu::ShaderSourceWGSL sourceDescriptor{};
  sourceDescriptor.code = R"""(
@group(0) @binding(0)
var efb_sampler: sampler;
@group(0) @binding(1)
var efb_texture: texture_2d<f32>;

struct VertexOutput {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

var<private> pos: array<vec2<f32>, 3> = array<vec2<f32>, 3>(
    vec2(-1.0, 1.0),
    vec2(-1.0, -3.0),
    vec2(3.0, 1.0),
);
var<private> uvs: array<vec2<f32>, 3> = array<vec2<f32>, 3>(
    vec2(0.0, 0.0),
    vec2(0.0, 2.0),
    vec2(2.0, 0.0),
);

@vertex
fn vs_main(@builtin(vertex_index) vtxIdx: u32) -> VertexOutput {
    var out: VertexOutput;
    out.pos = vec4<f32>(pos[vtxIdx], 0.0, 1.0);
    out.uv = uvs[vtxIdx];
    return out;
}

@fragment
fn fs_opaque(in: VertexOutput) -> @location(0) vec4<f32> {
    let color = textureSample(efb_texture, efb_sampler, in.uv);
    return vec4(color.rgb, 1.0);
}

@fragment
fn fs_premultiplied_alpha(in: VertexOutput) -> @location(0) vec4<f32> {
    return textureSample(efb_texture, efb_sampler, in.uv);
}
)""";
  const wgpu::ShaderModuleDescriptor moduleDescriptor{
      .nextInChain = &sourceDescriptor,
      .label = "XFB Copy Module",
  };
  auto module = g_device.CreateShaderModule(&moduleDescriptor);
  constexpr std::array bindGroupLayoutEntries{
      wgpu::BindGroupLayoutEntry{
          .binding = 0,
          .visibility = wgpu::ShaderStage::Fragment,
          .sampler =
              wgpu::SamplerBindingLayout{
                  .type = wgpu::SamplerBindingType::Filtering,
              },
      },
      wgpu::BindGroupLayoutEntry{
          .binding = 1,
          .visibility = wgpu::ShaderStage::Fragment,
          .texture =
              wgpu::TextureBindingLayout{
                  .sampleType = wgpu::TextureSampleType::Float,
                  .viewDimension = wgpu::TextureViewDimension::e2D,
              },
      },
  };
  const wgpu::BindGroupLayoutDescriptor bindGroupLayoutDescriptor{
      .entryCount = bindGroupLayoutEntries.size(),
      .entries = bindGroupLayoutEntries.data(),
  };
  if (!g_CopyBindGroupLayout) {
    g_CopyBindGroupLayout = g_device.CreateBindGroupLayout(&bindGroupLayoutDescriptor);
  }
  constexpr wgpu::PipelineLayoutDescriptor layoutDescriptor{
      .bindGroupLayoutCount = 1,
      .bindGroupLayouts = &g_CopyBindGroupLayout,
  };
  auto pipelineLayout = g_device.CreatePipelineLayout(&layoutDescriptor);

  const auto make_copy_pipeline = [&](const char* label, const char* fragmentEntryPoint,
                                      const wgpu::BlendState* blend) {
    const std::array colorTargets{wgpu::ColorTargetState{
        .format = format,
        .blend = blend,
        .writeMask = wgpu::ColorWriteMask::All,
    }};
    const wgpu::FragmentState fragmentState{
        .module = module,
        .entryPoint = fragmentEntryPoint,
        .targetCount = colorTargets.size(),
        .targets = colorTargets.data(),
    };
    const wgpu::RenderPipelineDescriptor pipelineDescriptor{
        .label = label,
        .layout = pipelineLayout,
        .vertex =
            wgpu::VertexState{
                .module = module,
                .entryPoint = "vs_main",
            },
        .primitive =
            wgpu::PrimitiveState{
                .topology = wgpu::PrimitiveTopology::TriangleList,
            },
        .multisample =
            wgpu::MultisampleState{
                .count = 1,
                .mask = UINT32_MAX,
            },
        .fragment = &fragmentState,
    };
    return g_device.CreateRenderPipeline(&pipelineDescriptor);
  };
  auto opaque = make_copy_pipeline("XFB Copy Pipeline", "fs_opaque", nullptr);

  constexpr wgpu::BlendState premultipliedAlphaBlend{
      .color =
          {
              .operation = wgpu::BlendOperation::Add,
              .srcFactor = wgpu::BlendFactor::One,
              .dstFactor = wgpu::BlendFactor::OneMinusSrcAlpha,
          },
      .alpha =
          {
              .operation = wgpu::BlendOperation::Add,
              .srcFactor = wgpu::BlendFactor::One,
              .dstFactor = wgpu::BlendFactor::OneMinusSrcAlpha,
          },
  };
  auto alpha =
      make_copy_pipeline("XFB Premultiplied Alpha Copy Pipeline", "fs_premultiplied_alpha", &premultipliedAlphaBlend);
  const auto [it, inserted] = g_CopyPipelines.emplace(format, std::array{std::move(opaque), std::move(alpha)});
  return it->second[premultipliedAlpha];
}

void create_resample_pipeline() {
  wgpu::ShaderSourceWGSL sourceDescriptor{};
  sourceDescriptor.code = resampleShaderSource;
  const wgpu::ShaderModuleDescriptor moduleDescriptor{
      .nextInChain = &sourceDescriptor,
      .label = "Present Resample Module",
  };
  auto module = g_device.CreateShaderModule(&moduleDescriptor);
  const std::array colorTargets{wgpu::ColorTargetState{
      .format = g_efbFormat,
      .writeMask = wgpu::ColorWriteMask::All,
  }};
  const wgpu::FragmentState fragmentState{
      .module = module,
      .entryPoint = "fs_main",
      .targetCount = colorTargets.size(),
      .targets = colorTargets.data(),
  };
  constexpr std::array bindGroupLayoutEntries{
      wgpu::BindGroupLayoutEntry{
          .binding = 0,
          .visibility = wgpu::ShaderStage::Fragment,
          .buffer =
              wgpu::BufferBindingLayout{
                  .type = wgpu::BufferBindingType::Uniform,
              },
      },
      wgpu::BindGroupLayoutEntry{
          .binding = 1,
          .visibility = wgpu::ShaderStage::Fragment,
          .sampler =
              wgpu::SamplerBindingLayout{
                  .type = wgpu::SamplerBindingType::Filtering,
              },
      },
      wgpu::BindGroupLayoutEntry{
          .binding = 2,
          .visibility = wgpu::ShaderStage::Fragment,
          .texture =
              wgpu::TextureBindingLayout{
                  .sampleType = wgpu::TextureSampleType::Float,
                  .viewDimension = wgpu::TextureViewDimension::e2D,
              },
      },
  };
  const wgpu::BindGroupLayoutDescriptor bindGroupLayoutDescriptor{
      .entryCount = bindGroupLayoutEntries.size(),
      .entries = bindGroupLayoutEntries.data(),
  };
  g_ResampleBindGroupLayout = g_device.CreateBindGroupLayout(&bindGroupLayoutDescriptor);
  constexpr wgpu::PipelineLayoutDescriptor layoutDescriptor{
      .bindGroupLayoutCount = 1,
      .bindGroupLayouts = &g_ResampleBindGroupLayout,
  };
  auto pipelineLayout = g_device.CreatePipelineLayout(&layoutDescriptor);
  const wgpu::RenderPipelineDescriptor pipelineDescriptor{
      .label = "Present Resample Pipeline",
      .layout = pipelineLayout,
      .vertex =
          wgpu::VertexState{
              .module = module,
              .entryPoint = "vs_main",
          },
      .primitive =
          wgpu::PrimitiveState{
              .topology = wgpu::PrimitiveTopology::TriangleList,
          },
      .multisample =
          wgpu::MultisampleState{
              .count = 1,
              .mask = UINT32_MAX,
          },
      .fragment = &fragmentState,
  };
  g_ResamplePipeline = g_device.CreateRenderPipeline(&pipelineDescriptor);
}

wgpu::BindGroup create_copy_bind_group(const TextureWithSampler& source) {
  const std::array bindGroupEntries{
      wgpu::BindGroupEntry{
          .binding = 0,
          .sampler = source.sampler,
      },
      wgpu::BindGroupEntry{
          .binding = 1,
          .textureView = source.view,
      },
  };
  const wgpu::BindGroupDescriptor bindGroupDescriptor{
      .layout = g_CopyBindGroupLayout,
      .entryCount = bindGroupEntries.size(),
      .entries = bindGroupEntries.data(),
  };
  return create_bind_group(g_device, bindGroupDescriptor);
}

ResampleUniformBlock resample_uniform(uint32_t width, uint32_t height) noexcept {
  return {
      .samplerMode = sampler_mode(g_Resampler.load(std::memory_order_acquire)),
      .frameWidth = static_cast<float>(width),
      .frameHeight = static_cast<float>(height),
      .postAa = g_postAa.load(std::memory_order_acquire),
  };
}

void resample(const wgpu::CommandEncoder& encoder, const TextureWithSampler& source,
              const TextureWithSampler& destination, const wgpu::Buffer& uniforms, uint32_t offset) {
  const auto width = destination.size.width;
  const auto height = destination.size.height;
  const std::array bindGroupEntries{
      wgpu::BindGroupEntry{
          .binding = 0,
          .buffer = uniforms,
          .offset = offset,
          .size = AURORA_ALIGN(sizeof(ResampleUniformBlock), 16),
      },
      wgpu::BindGroupEntry{
          .binding = 1,
          .sampler = source.sampler,
      },
      wgpu::BindGroupEntry{
          .binding = 2,
          .textureView = source.view,
      },
  };
  const wgpu::BindGroupDescriptor bindGroupDescriptor{
      .layout = g_ResampleBindGroupLayout,
      .entryCount = bindGroupEntries.size(),
      .entries = bindGroupEntries.data(),
  };
  const auto bindGroup = create_bind_group(g_device, bindGroupDescriptor);

  const std::array attachments{
      wgpu::RenderPassColorAttachment{
          .view = destination.view,
          .loadOp = wgpu::LoadOp::Clear,
          .storeOp = wgpu::StoreOp::Store,
      },
  };
  const wgpu::RenderPassDescriptor renderPassDescriptor{
      .label = "Present resample render pass",
      .colorAttachmentCount = attachments.size(),
      .colorAttachments = attachments.data(),
      .timestampWrites = gpu_prof::pass_writes("Present resample"),
  };
  const auto pass = encoder.BeginRenderPass(&renderPassDescriptor);
  pass.SetPipeline(g_ResamplePipeline);
  pass.SetBindGroup(0, bindGroup, 0, nullptr);
  pass.SetViewport(0.f, 0.f, static_cast<float>(width), static_cast<float>(height), 0.f, 1.f);
  pass.Draw(3);
  pass.End();
}

static wgpu::BackendType to_wgpu_backend(AuroraBackend backend) {
  switch (backend) {
  case BACKEND_WEBGPU:
    return wgpu::BackendType::WebGPU;
  case BACKEND_D3D11:
    return wgpu::BackendType::D3D11;
  case BACKEND_D3D12:
    return wgpu::BackendType::D3D12;
  case BACKEND_METAL:
    return wgpu::BackendType::Metal;
  case BACKEND_VULKAN:
    return wgpu::BackendType::Vulkan;
  case BACKEND_OPENGL:
    return wgpu::BackendType::OpenGL;
  case BACKEND_OPENGLES:
    return wgpu::BackendType::OpenGLES;
  default:
    return wgpu::BackendType::Null;
  }
}

bool initialize(AuroraBackend auroraBackend, bool allowCpu) {
  if (g_config.surface.type != AURORA_SURFACE_SDL_MANAGED && g_config.surface.type != AURORA_SURFACE_HEADLESS &&
      (!g_config.surface.width || !g_config.surface.height)) {
    Log.error("External surfaces require nonzero drawable dimensions");
    return false;
  }
  if (!g_instance) {
    Log.info("Creating WebGPU instance");
    constexpr std::array requiredInstanceFeatures{
        wgpu::InstanceFeatureName::TimedWaitAny,
    };
    wgpu::InstanceDescriptor instanceDescriptor{
        .requiredFeatureCount = requiredInstanceFeatures.size(),
        .requiredFeatures = requiredInstanceFeatures.data(),
    };
#ifdef WEBGPU_DAWN
    constexpr std::array instanceToggles{
        "allow_unsafe_apis",
    };
    wgpu::DawnTogglesDescriptor instanceTogglesDescriptor{wgpu::DawnTogglesDescriptor::Init{
        .enabledToggleCount = instanceToggles.size(),
        .enabledToggles = instanceToggles.data(),
    }};
    dawn::native::DawnInstanceDescriptor dawnInstanceDescriptor{};
    dawnInstanceDescriptor.nextInChain = &instanceTogglesDescriptor;
#ifdef AURORA_GFX_DEBUG_GROUPS
    dawnInstanceDescriptor.backendValidationLevel = auroraBackend == BACKEND_VULKAN
                                                        ? dawn::native::BackendValidationLevel::Partial
                                                        : dawn::native::BackendValidationLevel::Disabled;
#else
    dawnInstanceDescriptor.backendValidationLevel = dawn::native::BackendValidationLevel::Disabled;
#endif
    dawnInstanceDescriptor.SetLoggingCallback(wgpu_log);
#ifdef TRACY_ENABLE
    dawnInstanceDescriptor.platform = tracy_dawn_platform();
#endif
    instanceDescriptor.nextInChain = &dawnInstanceDescriptor;
#endif
    g_instance = wgpu::CreateInstance(&instanceDescriptor);
    if (!g_instance) {
      Log.error("Failed to create WebGPU instance");
      return false;
    }
  }
  const wgpu::BackendType backend = to_wgpu_backend(auroraBackend);
  Log.info("Attempting to initialize {}", magic_enum::enum_name(backend));
#if 0
  // D3D12's debug layer is very slow
  g_dawnInstance->EnableBackendValidation(backend != WGPUBackendType::D3D12);
#endif

  g_adapter = {};
  g_device = {};
  g_queue = {};
  auto startupSurface = [&] {
    window::SurfaceLock activityLock{g_config.surface.type == AURORA_SURFACE_SDL_MANAGED};
    return create_surface(g_instance, g_config.surface, "Startup surface");
  }();
  if (!startupSurface && g_config.surface.type != AURORA_SURFACE_HEADLESS) {
    return false;
  }
  {
    const wgpu::RequestAdapterOptions options{
        .featureLevel = wgpu::FeatureLevel::Compatibility,
        // (patch 0070) AURORA_POWER_PREFERENCE=low: the low-power (integrated) GPU, for tests of an Intel driver on a
        // PC that also has a discrete GPU.
        .powerPreference = [] {
          const char* v = std::getenv("AURORA_POWER_PREFERENCE");
          return v != nullptr && std::string_view{v} == "low" ? wgpu::PowerPreference::LowPower
                                                               : wgpu::PowerPreference::HighPerformance;
        }(),
        // Patch 0028: aurora_set_gpu_fallback_adapter (testing: a software GPU, e.g. WARP, as a very slow GPU).
        .forceFallbackAdapter = gpu_prof::fallback_adapter(),
        .backendType = backend,
        .compatibleSurface = startupSurface,
    };
    Log.info("Requesting adapter\n  Feature level: {}\n  Power preference: {}\n  Backend: {}\n  Compatible surface: {}",
             magic_enum::enum_name(options.featureLevel), magic_enum::enum_name(options.powerPreference),
             magic_enum::enum_name(options.backendType), static_cast<bool>(options.compatibleSurface));
    bool requestAdapterCallbackCompleted = false;
    wgpu::RequestAdapterStatus requestAdapterStatus = wgpu::RequestAdapterStatus::CallbackCancelled;
    std::string requestAdapterMessage;
    const auto future = g_instance.RequestAdapter(
        &options, wgpu::CallbackMode::WaitAnyOnly,
        [&](wgpu::RequestAdapterStatus status, wgpu::Adapter adapter, wgpu::StringView message) {
          requestAdapterCallbackCompleted = true;
          requestAdapterStatus = status;
          requestAdapterMessage = std::string{std::string_view{message}};
          if (status == wgpu::RequestAdapterStatus::Success) {
            g_adapter = std::move(adapter);
          } else {
            Log.warn("Adapter request failed: {}: {}", magic_enum::enum_name(status), message);
          }
        });
    const auto status = g_instance.WaitAny(future, 5000000000);
    if (status != wgpu::WaitStatus::Success) {
      if (requestAdapterCallbackCompleted) {
        Log.error("Failed to create adapter: wait status {}, request status {}, message: {}",
                  magic_enum::enum_name(status), magic_enum::enum_name(requestAdapterStatus), requestAdapterMessage);
      } else {
        Log.error("Failed to create adapter: wait status {}, request callback did not complete",
                  magic_enum::enum_name(status));
      }
      return false;
    }
    if (!g_adapter) {
      if (requestAdapterCallbackCompleted) {
        Log.error("Failed to create adapter: request status {}, message: {}",
                  magic_enum::enum_name(requestAdapterStatus), requestAdapterMessage);
      } else {
        Log.error("Failed to create adapter: request callback did not complete");
      }
      return false;
    }
  }
  g_adapter.GetInfo(&g_adapterInfo);
  auto adapterName = g_adapterInfo.device;
  if (adapterName.IsUndefined()) {
    adapterName = wgpu::StringView("Unknown");
  }
  if (!allowCpu && !gpu_prof::fallback_adapter() && g_adapterInfo.adapterType == wgpu::AdapterType::CPU && backend != wgpu::BackendType::Null) {
    Log.warn("Ignoring CPU adapter: {}", adapterName);
    g_adapterInfo = {};
    g_adapter = {};
    return false;
  }
  auto description = g_adapterInfo.description;
  if (description.IsUndefined()) {
    description = wgpu::StringView("Unknown");
  }
  g_backendType = g_adapterInfo.backendType;
  const auto backendName = magic_enum::enum_name(g_backendType);
  Log.info("Graphics adapter information\n  API: {}\n  Device: {} ({})\n  Driver: {}", backendName, adapterName,
           magic_enum::enum_name(g_adapterInfo.adapterType), description);

  {
    wgpu::Limits supportedLimits{};
    g_adapter.GetLimits(&supportedLimits);
    wgpu::CompatibilityModeLimits compatibilityModeLimits{wgpu::CompatibilityModeLimits::Init{
        .maxStorageBuffersInVertexStage = 2,
        .maxStorageBuffersInFragmentStage = 2,
    }};
    const wgpu::Limits requiredLimits{
        .nextInChain = &compatibilityModeLimits,
        // Use "best" supported limits
        .maxTextureDimension1D = supportedLimits.maxTextureDimension1D == 0 ? WGPU_LIMIT_U32_UNDEFINED
                                                                            : supportedLimits.maxTextureDimension1D,
        .maxTextureDimension2D = supportedLimits.maxTextureDimension2D == 0 ? WGPU_LIMIT_U32_UNDEFINED
                                                                            : supportedLimits.maxTextureDimension2D,
        .maxTextureDimension3D = supportedLimits.maxTextureDimension3D == 0 ? WGPU_LIMIT_U32_UNDEFINED
                                                                            : supportedLimits.maxTextureDimension3D,
        .maxTextureArrayLayers = supportedLimits.maxTextureArrayLayers == 0 ? WGPU_LIMIT_U32_UNDEFINED
                                                                            : supportedLimits.maxTextureArrayLayers,
        .maxStorageBuffersPerShaderStage = 2,
        .minUniformBufferOffsetAlignment =
            supportedLimits.minUniformBufferOffsetAlignment < 64 ? 64 : supportedLimits.minUniformBufferOffsetAlignment,
        .minStorageBufferOffsetAlignment =
            supportedLimits.minStorageBufferOffsetAlignment < 16 ? 16 : supportedLimits.minStorageBufferOffsetAlignment,
        .maxImmediateSize = sizeof(gx::DrawImmediateData),
    };
    Log.info(
        "Using limits:"
        "\n  maxTextureDimension1D: {}"
        "\n  maxTextureDimension2D: {}"
        "\n  maxTextureDimension3D: {}"
        "\n  maxTextureArrayLayers: {}"
        "\n  maxStorageBuffersPerShaderStage: {}"
        "\n  minUniformBufferOffsetAlignment: {}"
        "\n  minStorageBufferOffsetAlignment: {}"
        "\n  maxImmediateSize: {}",
        requiredLimits.maxTextureDimension1D, requiredLimits.maxTextureDimension2D,
        requiredLimits.maxTextureDimension3D, requiredLimits.maxTextureArrayLayers,
        requiredLimits.maxStorageBuffersPerShaderStage, requiredLimits.minUniformBufferOffsetAlignment,
        requiredLimits.minStorageBufferOffsetAlignment, requiredLimits.maxImmediateSize);
    std::vector<wgpu::FeatureName> requiredFeatures;
    g_hasCoreFeatures = false;
    g_bcTexturesSupported = false;
    g_astcTexturesSupported = false;
    g_textureComponentSwizzleSupported = false;
    g_dualSourceBlendingSupported = false;
    wgpu::SupportedFeatures supportedFeatures;
    g_adapter.GetFeatures(&supportedFeatures);
    [[maybe_unused]] bool hasImplicitSync = false;
    for (size_t i = 0; i < supportedFeatures.featureCount; ++i) {
      const auto feature = supportedFeatures.features[i];
      if (feature == wgpu::FeatureName::CoreFeaturesAndLimits || feature == wgpu::FeatureName::TextureCompressionBC ||
          feature == wgpu::FeatureName::TextureCompressionASTC ||
          feature == wgpu::FeatureName::TextureComponentSwizzle || feature == wgpu::FeatureName::DualSourceBlending) {
        if (feature == wgpu::FeatureName::CoreFeaturesAndLimits) {
          g_hasCoreFeatures = true;
        } else if (feature == wgpu::FeatureName::TextureCompressionBC) {
          g_bcTexturesSupported = true;
        } else if (feature == wgpu::FeatureName::TextureCompressionASTC) {
          g_astcTexturesSupported = true;
        } else if (feature == wgpu::FeatureName::TextureComponentSwizzle) {
          g_textureComponentSwizzleSupported = true;
        } else if (feature == wgpu::FeatureName::DualSourceBlending) {
          g_dualSourceBlendingSupported = true;
        }
        requiredFeatures.push_back(feature);
      }
#ifdef TRACY_ENABLE
      if (feature == wgpu::FeatureName::TimestampQuery) {
        requiredFeatures.push_back(feature);
      }
#endif
#ifdef WEBGPU_DAWN
      // The device is used from several threads at once (the GX command processor creates textures and
      // bind groups while the render worker encodes and submits, and the pipeline thread compiles);
      // without this Dawn's device is not thread-safe.
      if (feature == wgpu::FeatureName::ImplicitDeviceSynchronization) {
        requiredFeatures.push_back(feature);
        hasImplicitSync = true;
      }
#endif
    }
#ifdef WEBGPU_DAWN
    if (hasImplicitSync) {
      Log.info("Device: implicit device synchronization on (Dawn calls from several threads)");
    } else {
      Log.warn("Device: Dawn has no implicit device synchronization; calls from several threads may race");
    }
#endif
    std::string featureList;
    for (auto featureName : requiredFeatures) {
      featureList += "\n  ";
      featureList += magic_enum::enum_name(featureName);
    }
    Log.info("Enabling features: {}", featureList);
#ifndef TRACY_ENABLE
    // Patch 0028: timestamp queries also for aurora_set_gpu_timing (not only Tracy).
    // (patch 0079) Asked for whenever the adapter has it, timing or not: Dawn's shader cache keys include the device's
    // features, so a run without it (the launcher's shader preparation, test runs) filled the cache with entries a
    // player's run (timing on) never finds: every pipeline was compiled again at its first start. Only gpu_prof uses
    // it, and only when timing was asked for (gpu_prof::initialize).
    if (g_adapter.HasFeature(wgpu::FeatureName::TimestampQuery)) {
      requiredFeatures.push_back(wgpu::FeatureName::TimestampQuery);
      if (gpu_prof::requested()) {
        Log.info("GPU timing: timestamp queries on");
      }
    }
#endif
#ifdef WEBGPU_DAWN
    wgpu::DawnCacheDeviceDescriptor cacheDescriptor({.nextInChain = nullptr});
    cacheDescriptor.SetDawnLoadCacheDataCallback(
        [](std::span<const std::byte> key, std::span<std::byte> value) noexcept -> size_t {
          return load_from_cache(key.data(), key.size(), value.data(), value.size(), nullptr);
        });
    cacheDescriptor.SetDawnStoreCacheDataCallback(
        [](std::span<const std::byte> key, std::span<const std::byte> value) noexcept {
          store_to_cache(key.data(), key.size(), value.data(), value.size(), nullptr);
        });

    constexpr std::array enableToggles{
#if _WIN32
        "use_dxc",
#ifndef NDEBUG
        "emit_hlsl_debug_symbols",
#endif
#endif
#ifdef NDEBUG
        "skip_validation",
        "disable_robustness",
#endif
#ifndef ANDROID
        "use_user_defined_labels_in_backend",
#endif
        "disable_symbol_renaming",
        "enable_immediate_error_handling",
        "gl_allow_context_on_multi_threads",
    };
    constexpr std::array disableToggles{
        "timestamp_quantization",
        // Adreno strikes again!
        // https://github.com/TwilitRealm/dusklight/issues/2563
        "use_spirv_reconvergence_mode",
    };
    // (patch 0070) AURORA_DAWN_TOGGLES="name,-name": extra Dawn device toggles switched on (or, with "-", off) for
    // this run (tests: a toggle Dawn sets only for one kind of GPU, tried on another). Logged.
    static std::vector<std::string> extraOn;
    static std::vector<std::string> extraOff;
    extraOn.clear();
    extraOff.clear();
    if (const char* extra = std::getenv("AURORA_DAWN_TOGGLES")) {
      std::string_view rest{extra};
      while (!rest.empty()) {
        const size_t comma = rest.find(',');
        std::string_view item = rest.substr(0, comma);
        rest = comma == std::string_view::npos ? std::string_view{} : rest.substr(comma + 1);
        const bool off = !item.empty() && item.front() == '-';
        if (off) {
          item.remove_prefix(1);
        }
        if (!item.empty()) {
          (off ? extraOff : extraOn).emplace_back(item);
          Log.info("Dawn toggle from AURORA_DAWN_TOGGLES: {} {}", item, off ? "off" : "on");
        }
      }
    }
    // (patch 0070) Old Intel GPUs on D3D11 (Dawn refuses D3D12 on gen-7, so Haswell / Broadwell end up here): Dawn
    // uploads a texture by DRAWING the buffer into each mip level ("use_blit_for_b2t", on by default for D3D11).
    // A player's HD Graphics 4400 showed the mipmapped ground textures black / flickering (the level-0-only ones
    // were right), so on Intel + D3D11 the upload goes through D3D11's own copy instead. AURORA_DAWN_TOGGLES naming
    // use_blit_for_b2t (on or off) wins.
    if (g_backendType == wgpu::BackendType::D3D11 && g_adapterInfo.vendorID == 0x8086) {
      const auto named = [](const std::vector<std::string>& v) {
        return std::find(v.begin(), v.end(), "use_blit_for_b2t") != v.end();
      };
      if (!named(extraOn) && !named(extraOff)) {
        extraOff.emplace_back("use_blit_for_b2t");
        Log.info("Intel GPU on D3D11: texture uploads without Dawn's draw-based copy (use_blit_for_b2t off)");
      }
    }
    // (patch 0071) The same player's HD Graphics 4400 still drew the mipmapped ground black and flickering with
    // use_blit_for_b2t off (0.8.8), while every texture that has only its full-size level was right. So on Intel +
    // D3D11 a texture is made with its full-size level only: the GPU never samples a smaller level (far-away ground
    // shimmers a little more, as without mipmaps). AURORA_TEXTURE_MIPS=keep: as before; =single: on any GPU (tests).
    {
      const char* mipsEnv = std::getenv("AURORA_TEXTURE_MIPS");
      const std::string_view mipsMode = mipsEnv != nullptr ? std::string_view{mipsEnv} : std::string_view{};
      g_singleLevelTextures = mipsMode == "single" ||
                              (mipsMode != "keep" && g_backendType == wgpu::BackendType::D3D11 && g_adapterInfo.vendorID == 0x8086);
      if (g_singleLevelTextures) {
        Log.info("Textures with their full-size level only ({})",
                 mipsMode == "single" ? "AURORA_TEXTURE_MIPS=single" : "Intel GPU on D3D11; AURORA_TEXTURE_MIPS=keep turns it off");
      }
    }
    // (patch 0073) The same player's HD Graphics 4400 (driver 20.19.15.5058) still showed single pictures with the
    // floor drawn from another draw's data (water texture / flat-coloured screen-wide triangles) after 0070 + 0071.
    // Every frame's vertices, uniforms, indices and texture data reach the GPU through one large mapped "staging"
    // buffer. On a shared-memory GPU (every Intel chip) Dawn makes that buffer a D3D11 DEFAULT buffer mapped
    // directly ("map on default buffers", a D3D11.3 feature from 2015 that old drivers implement and games hardly
    // use); elsewhere it is a classic D3D11 STAGING buffer, the way every D3D11 game of that GPU's time uploads.
    // So on Intel + D3D11 with an old driver (Intel's numbering before 2021: the third number below 100) the
    // classic STAGING buffers are used ("d3d11_disable_map_on_default_buffers"). Not proven on such a GPU (none
    // here); chosen as the one Dawn path in this area that differs between the player's PC and the ones that
    // draw right. AURORA_INTEL_D3D11_FIX=on: on any D3D11 GPU (tests), =off: never; AURORA_DAWN_TOGGLES naming
    // the toggle wins.
    if (g_backendType == wgpu::BackendType::D3D11) {
      const char* fixEnv = std::getenv("AURORA_INTEL_D3D11_FIX");
      const std::string_view fixMode = fixEnv != nullptr ? std::string_view{fixEnv} : std::string_view{};
      // "D3D11 driver version 20.19.15.5058": the third number (15 here; 100 or more since Intel's 2021 drivers).
      std::string_view desc{g_adapterInfo.description.data, g_adapterInfo.description.length};
      int third = -1;
      if (const size_t at = desc.find("version "); at != std::string_view::npos) {
        std::string_view v = desc.substr(at + 8);
        for (int part = 0; part < 2; ++part) {
          const size_t dot = v.find('.');
          v = dot == std::string_view::npos ? std::string_view{} : v.substr(dot + 1);
        }
        if (!v.empty() && v.front() >= '0' && v.front() <= '9') {
          third = 0;
          for (size_t i = 0; i < v.size() && v[i] >= '0' && v[i] <= '9' && third < 100000; ++i) {
            third = third * 10 + (v[i] - '0');
          }
        }
      }
      const bool oldIntelDriver = g_adapterInfo.vendorID == 0x8086 && (third < 0 || third < 100);
      const bool apply = fixMode == "on" || (fixMode != "off" && oldIntelDriver);
      const auto named = [](const std::vector<std::string>& v) {
        return std::find(v.begin(), v.end(), "d3d11_disable_map_on_default_buffers") != v.end();
      };
      if (apply && !named(extraOn) && !named(extraOff)) {
        extraOn.emplace_back("d3d11_disable_map_on_default_buffers");
        Log.info("Intel D3D11 workaround: per-frame data through classic D3D11 staging buffers "
                 "(d3d11_disable_map_on_default_buffers; {}; AURORA_INTEL_D3D11_FIX=off turns it off)",
                 fixMode == "on" ? std::string{"AURORA_INTEL_D3D11_FIX=on"}
                                 : fmt::format("old Intel driver, {}", third < 0 ? "version not read" : desc));
      } else if (g_adapterInfo.vendorID == 0x8086) {
        Log.info("Intel D3D11 workaround: not used ({})",
                 fixMode == "off" ? "AURORA_INTEL_D3D11_FIX=off"
                 : apply          ? "AURORA_DAWN_TOGGLES names the toggle"
                                  : "driver from 2021 or later");
      }
    }
    std::vector<const char*> enabledList(enableToggles.begin(), enableToggles.end());
    std::vector<const char*> disabledList(disableToggles.begin(), disableToggles.end());
    for (const auto& t : extraOn) {
      enabledList.push_back(t.c_str());
    }
    for (const auto& t : extraOff) {
      disabledList.push_back(t.c_str());
    }
    wgpu::DawnTogglesDescriptor togglesDescriptor(wgpu::DawnTogglesDescriptor::Init{
        .nextInChain = &cacheDescriptor,
        .enabledToggleCount = enabledList.size(),
        .enabledToggles = enabledList.data(),
        .disabledToggleCount = disabledList.size(),
        .disabledToggles = disabledList.data(),
    });
#endif
    wgpu::DeviceDescriptor deviceDescriptor({
#ifdef WEBGPU_DAWN
        .nextInChain = &togglesDescriptor,
#endif
        .requiredFeatureCount = requiredFeatures.size(),
        .requiredFeatures = requiredFeatures.data(),
        .requiredLimits = &requiredLimits,
    });
    deviceDescriptor.SetUncapturedErrorCallback(
        [](const wgpu::Device& device, wgpu::ErrorType type, wgpu::StringView message) {
          if (g_initialized) {
            FATAL("WebGPU error {}: {}", underlying(type), message);
          } else {
            Log.warn("WebGPU error {}: {}", underlying(type), message);
          }
        });
    deviceDescriptor.SetDeviceLostCallback(
        wgpu::CallbackMode::AllowSpontaneous,
        [](const wgpu::Device& device, wgpu::DeviceLostReason reason, wgpu::StringView message) {
          if (g_initialized) {
            FATAL("Device lost: {}", message);
          } else {
            Log.warn("Device lost: {}", message);
          }
        });
    const auto future =
        g_adapter.RequestDevice(&deviceDescriptor, wgpu::CallbackMode::WaitAnyOnly,
                                [](wgpu::RequestDeviceStatus status, wgpu::Device device, wgpu::StringView message) {
                                  if (status == wgpu::RequestDeviceStatus::Success) {
                                    g_device = std::move(device);
                                  } else {
                                    Log.warn("Device request failed: {}", message);
                                  }
                                });
    const auto status = g_instance.WaitAny(future, 5000000000);
    if (status != wgpu::WaitStatus::Success) {
      Log.error("Failed to create device: {}", magic_enum::enum_name(status));
      return false;
    }
    if (!g_device) {
      return false;
    }
    g_device.SetLoggingCallback(wgpu_log);
#if defined(_WIN32) && defined(WEBGPU_DAWN)
    // (patch 0073) On D3D11: the driver's answers Dawn chooses its buffer paths by, and the toggles in force, so a
    // player's log tells which paths an old driver takes (reading only).
    if (g_backendType == wgpu::BackendType::D3D11) {
      if (auto d3d = dawn::native::d3d11::GetD3D11Device(g_device.Get())) {
        D3D11_FEATURE_DATA_D3D11_OPTIONS o0{};
        D3D11_FEATURE_DATA_D3D11_OPTIONS1 o1{};
        D3D11_FEATURE_DATA_D3D11_OPTIONS2 o2{};
        const bool h0 = SUCCEEDED(d3d->CheckFeatureSupport(D3D11_FEATURE_D3D11_OPTIONS, &o0, sizeof(o0)));
        const bool h1 = SUCCEEDED(d3d->CheckFeatureSupport(D3D11_FEATURE_D3D11_OPTIONS1, &o1, sizeof(o1)));
        const bool h2 = SUCCEEDED(d3d->CheckFeatureSupport(D3D11_FEATURE_D3D11_OPTIONS2, &o2, sizeof(o2)));
        const auto yn = [](bool known, BOOL v) { return known ? (v ? "yes" : "no") : "?"; };
        std::string fences = "?";
        Microsoft::WRL::ComPtr<IDXGIDevice> dxgiDevice;
        Microsoft::WRL::ComPtr<IDXGIAdapter> dxgiAdapter;
        Microsoft::WRL::ComPtr<IDXGIAdapter4> adapter4;
        DXGI_ADAPTER_DESC3 desc3{};
        if (SUCCEEDED(d3d.As(&dxgiDevice)) && SUCCEEDED(dxgiDevice->GetAdapter(&dxgiAdapter)) &&
            SUCCEEDED(dxgiAdapter.As(&adapter4)) && SUCCEEDED(adapter4->GetDesc3(&desc3))) {
          fences = fmt::format("monitored {}, non-monitored {}",
                               (desc3.Flags & DXGI_ADAPTER_FLAG3_SUPPORT_MONITORED_FENCES) ? "yes" : "no",
                               (desc3.Flags & DXGI_ADAPTER_FLAG3_SUPPORT_NON_MONITORED_FENCES) ? "yes" : "no");
        }
        Log.info("D3D11 driver: feature level {:x}, shared memory (UMA) {}, map on default buffers {}, "
                 "constant buffer offsetting {}, partial updates {}, fences: {}",
                 static_cast<unsigned>(d3d->GetFeatureLevel()), yn(h2, o2.UnifiedMemoryArchitecture),
                 yn(h1, o1.MapOnDefaultBuffers), yn(h0, o0.ConstantBufferOffsetting),
                 yn(h0, o0.ConstantBufferPartialUpdate), fences);
      }
      std::string used;
      for (const char* t : dawn::native::GetTogglesUsed(g_device.Get())) {
        used += used.empty() ? "" : ", ";
        used += t;
      }
      Log.info("Dawn toggles in use: {}", used);
    }
#endif
  }
  g_queue = g_device.GetQueue();

  g_efbFormat = wgpu::TextureFormat::RGBA8Unorm;
  if (startupSurface) {
    wgpu::SurfaceCapabilities caps;
    const auto capsStatus = startupSurface.GetCapabilities(g_adapter, &caps);
    release_gralloc_lock();
    if (capsStatus != wgpu::Status::Success || !caps.formatCount ||
        !caps.presentModeCount) {
      return false;
    }
    bool found = false;
    for (size_t i = 0; i < caps.formatCount; ++i) {
      const auto format = caps.formats[i];
      if (format == wgpu::TextureFormat::RGBA8Unorm || format == wgpu::TextureFormat::BGRA8Unorm) {
        g_efbFormat = format;
        found = true;
        break;
      }
    }
    if (!found) {
      return false;
    }
  }
  g_vsyncEnabled.store(g_config.vsync, std::memory_order_release);
  g_graphicsConfig = {
      .depthFormat = wgpu::TextureFormat::Depth32Float,
      .msaaSamples = g_config.msaa,
      .textureAnisotropy = g_config.maxTextureAnisotropy,
  };
  if (startupSurface && !gfx::present::bind_xfb_surface(std::move(startupSurface), g_config.surface)) {
    return false;
  }
  copy_pipeline(g_efbFormat);

  create_resample_pipeline();
  gpu_prof::initialize();
  gfx::efb::prepare_frame(false);
  g_initialized = true;
  return true;
}

void shutdown() {
  g_initialized = false;
  gfx::gpu_synchronize();
  gpu_prof::shutdown();
  g_CopyBindGroupLayout = {};
  gfx::present::shutdown();
  gfx::efb::shutdown();
  g_CopyPipelines.clear();
  g_ResampleBindGroupLayout = {};
  g_ResamplePipeline = {};
  g_frameBuffer = {};
  g_frameBufferResolved = {};
  g_depthBuffer = {};
  g_normalBuffer = {};
  g_graphicsConfig.normalBuffer = false;
  Log.info("Sampler keeper: {} sampler sets kept", sampler_keeper_count());
  shutdown_sampler_keeper();
  g_queue = {};
  g_device = {};
  g_adapter = {};
  g_instance = {};
  cache_shutdown();
}

void resize_efb(uint32_t width, uint32_t height) {
  if (!g_device || !width || !height ||
      (g_frameBuffer.size.width == width && g_frameBuffer.size.height == height && g_frameBuffer.view)) {
    return;
  }
  g_frameBuffer = create_render_texture(width, height, true);
  g_frameBufferResolved = create_render_texture(width, height, false);
  g_depthBuffer = create_depth_texture(width, height);
  if (g_graphicsConfig.normalBuffer) {
    g_normalBuffer = create_normal_texture(width, height);
  }
}
} // namespace aurora::webgpu

void aurora_enable_vsync(const bool enabled) {
  aurora::webgpu::g_vsyncEnabled.store(enabled, std::memory_order_release);
  aurora::gfx::present::set_vsync(enabled);
}
