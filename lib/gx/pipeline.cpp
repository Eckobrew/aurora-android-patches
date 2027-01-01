#include "pipeline.hpp"

#include "../gfx/encoding.hpp"
#include "../gfx/resources.hpp"
#include "../gfx/pipeline_cache.hpp"
#include "../gfx/resource_cache.hpp"

#include "gx_fmt.hpp"
#include "shader_info.hpp"

#include <tracy/Tracy.hpp>

namespace aurora::gx {

gfx::CompiledPipeline create_pipeline(const PipelineConfig& config, const gfx::RenderTargetLayout& layout) {
  ZoneScoped;
  const auto hash = xxh3_hash(layout.key, xxh3_hash(config, static_cast<HashType>(gfx::ShaderType::GX)));
  const auto create = [&](const PipelineOptions& options, const char* passName) {
    const auto shader = build_shader(config.shaderConfig, layout, options.dstAlphaMode);
    const auto label = fmt::format("GX Pipeline {:x} {}", hash, passName);
    return build_pipeline(config, layout, options, {}, shader, label.c_str());
  };

  PipelineOptions options{
      .colorUpdate = config.colorUpdate,
      .alphaUpdate = config.alphaUpdate,
      .depthUpdate = config.depthUpdate,
  };
  gfx::CompiledPipeline pipeline;
  if (config.alphaUpdate && config.dstAlpha != UINT32_MAX && config.dstAlpha != 0) {
    const auto usesSourceAlpha = [](GXBlendFactor factor) {
      return factor == GX_BL_SRCALPHA || factor == GX_BL_INVSRCALPHA;
    };
    const bool needsSourceAlpha = config.colorUpdate && config.blendMode == GX_BM_BLEND &&
                                  (usesSourceAlpha(config.blendFacSrc) || usesSourceAlpha(config.blendFacDst));
    if (!needsSourceAlpha) {
      options.dstAlphaMode = DstAlphaMode::Replace;
    } else if (webgpu::g_dualSourceBlendingSupported && layout.colorAttachmentCount == 1) {
      options.dstAlphaMode = DstAlphaMode::DualSource;
    } else {
      // Write alpha before RGB, no depth write
      auto alpha = options;
      alpha.dstAlphaMode = DstAlphaMode::Replace;
      alpha.colorUpdate = false;
      alpha.depthUpdate = false;
      pipeline.prepass = create(alpha, "alpha");
      if (!pipeline.prepass) {
        return {};
      }
      options.alphaUpdate = false;
    }
  }
  pipeline.main = create(options, "main");
  if (!pipeline.main) {
    return {};
  }
  return pipeline;
}

namespace {
// What the pass's encoder was last told by a GX draw (render worker thread only). A call that would repeat what the
// encoder already holds is left out: the commands that reach the GPU are the same ones, minus the repeats. Reset at the
// start of every pass and whenever anything else than a GX draw ran in it (reset_draw_state_cache).
struct DrawStateCache {
  bool pipelineValid = false;
  gfx::PipelineRef pipelineRef = 0;
  gfx::CompiledPipeline pipeline;
  bool uniformValid = false;
  uint32_t uniformOffset = 0;
  bool texValid = false;
  gfx::BindGroupRef texRef = 0;
  wgpu::BindGroup texGroup;
  bool indexValid = false;
  gfx::Range indexRange{};
  bool blendValid = false;
  uint32_t blendValue = 0;
};
DrawStateCache g_drawState;
} // namespace

void reset_draw_state_cache() { g_drawState = {}; }

void render(const DrawData& data, const wgpu::RenderPassEncoder& pass) {
  auto& st = g_drawState;
  if (!st.pipelineValid || st.pipelineRef != data.pipeline) {
    gfx::CompiledPipeline found;
    if (!gfx::get_pipeline(data.pipeline, found)) {
      gfx::note_skipped_draw();
      return;
    }
    st.pipeline = std::move(found);
    st.pipelineRef = data.pipeline;
    st.pipelineValid = true;
  }
  const auto& pipeline = st.pipeline;
  const auto& resources = gfx::detail::resources();
  pass.SetImmediates(0, &data.immediateData, sizeof(data.immediateData));
  if (!st.uniformValid || st.uniformOffset != data.uniformRange.offset) {
    const std::array offsets{data.uniformRange.offset};
    pass.SetBindGroup(1, resources.uniformBindGroup, offsets.size(), offsets.data());
    st.uniformValid = true;
    st.uniformOffset = data.uniformRange.offset;
  }
  if (data.bindGroups.textureBindGroup && (!st.texValid || st.texRef != data.bindGroups.textureBindGroup)) {
    st.texGroup = gfx::find_bind_group(data.bindGroups.textureBindGroup);
    pass.SetBindGroup(2, st.texGroup);
    st.texValid = true;
    st.texRef = data.bindGroups.textureBindGroup;
  }
  // (a draw without indices leaves the index buffer alone: nothing reads it)
  if (data.indexCount != 0 &&
      (!st.indexValid || st.indexRange.offset != data.idxRange.offset || st.indexRange.size != data.idxRange.size)) {
    pass.SetIndexBuffer(resources.indexBuffer, wgpu::IndexFormat::Uint16, data.idxRange.offset, data.idxRange.size);
    st.indexValid = true;
    st.indexRange = data.idxRange;
  }
  if (data.dstAlpha != UINT32_MAX && (!st.blendValid || st.blendValue != data.dstAlpha)) {
    const wgpu::Color color{0.f, 0.f, 0.f, data.dstAlpha / 255.f};
    pass.SetBlendConstant(&color);
    st.blendValid = true;
    st.blendValue = data.dstAlpha;
  }
  const auto draw = [&] {
    if (data.indexCount == 0) {
      pass.Draw(data.vtxCount, data.instanceCount);
    } else {
      pass.DrawIndexed(data.indexCount, data.instanceCount);
    }
  };
  if (pipeline.prepass) {
    gfx::bind_pipeline(pipeline.prepass, pass);
    draw();
  }
  gfx::bind_pipeline(pipeline.main, pass);
  draw();
}

} // namespace aurora::gx
