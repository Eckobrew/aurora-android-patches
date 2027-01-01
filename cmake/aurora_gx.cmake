add_library(aurora_gx STATIC
        lib/gfx/clear.cpp
        lib/gfx/device_watch.cpp
        lib/gfx/efb.cpp
        lib/gfx/encoding.cpp
        lib/gfx/frame.cpp
        lib/gfx/present_target.cpp
        lib/gfx/pipeline_cache.cpp
        lib/gfx/readback/color_layout.cpp
        lib/gfx/readback/copy_pack.cpp
        lib/gfx/readback/efb_gather.cpp
        lib/gfx/readback/gpu.cpp
        lib/gfx/readback/readback.cpp
        lib/gfx/recording.cpp
        lib/gfx/render_worker.cpp
        lib/gfx/resource_cache.cpp
        lib/gfx/dds_io.cpp
        lib/gfx/tex_copy_conv.cpp
        lib/gfx/tex_palette_conv.cpp
        lib/gfx/texture.cpp
        lib/gfx/texture_format.cpp
        lib/gfx/texture_convert.cpp
        lib/gfx/texture_replacement.cpp
        lib/gx/attr_fmt.cpp
        lib/gx/command_processor.cpp
        lib/gx/regs.cpp
        lib/gx/dl.cpp
        lib/gx/fifo.cpp
        lib/gx/gx.cpp
        lib/gx/vertex_fetch_check.cpp
        lib/gx/texture.cpp
        lib/gx/pipeline.cpp
        lib/gx/readback.cpp
        lib/gx/shader.cpp
        lib/gx/shader_info.cpp
        lib/dolphin/gx/GXBump.cpp
        lib/dolphin/gx/GXCull.cpp
        lib/dolphin/gx/GXCpu2Efb.cpp
        lib/dolphin/gx/GXDispList.cpp
        lib/dolphin/gx/GXDraw.cpp
        lib/dolphin/gx/GXExtra.cpp
        lib/dolphin/gx/GXFifo.cpp
        lib/dolphin/gx/GXFrameBuffer.cpp
        lib/dolphin/gx/GXGeometry.cpp
        lib/dolphin/gx/GXGet.cpp
        lib/dolphin/gx/GXLighting.cpp
        lib/dolphin/gx/GXManage.cpp
        lib/dolphin/gx/GXPerf.cpp
        lib/dolphin/gx/GXPixel.cpp
        lib/dolphin/gx/GXTev.cpp
        lib/dolphin/gx/GXTexture.cpp
        lib/dolphin/gx/GXTransform.cpp
        lib/dolphin/gx/GXVert.cpp
        lib/dolphin/gx/GXAurora.cpp
        lib/gfx/png_io.cpp
        lib/gfx/png_io.hpp
)
add_library(aurora::gx ALIAS aurora_gx)
set_target_properties(aurora_gx PROPERTIES FOLDER "aurora")

target_link_libraries(aurora_gx PUBLIC aurora::core dawn::webgpu_dawn xxHash::xxhash)
target_link_libraries(aurora_gx PRIVATE absl::btree absl::flat_hash_map sqlite3 Tracy::TracyClient PNG::PNG)
target_compile_definitions(aurora_gx PRIVATE WEBGPU_DAWN)

# (patch 0047) xxHash's run-time CPU dispatch on x86_64 (AVX2 where present, SSE2 otherwise; same hashes bit for bit).
# AVX-512 is left out on purpose (frequency drops on some processors).
if (CMAKE_SYSTEM_PROCESSOR MATCHES "^(AMD64|x86_64|x64|X64)$")
  FetchContent_GetProperties(xxhash SOURCE_DIR _aurora_xxhash_src)
  if (_aurora_xxhash_src AND EXISTS "${_aurora_xxhash_src}/xxh_x86dispatch.c")
    target_sources(aurora_gx PRIVATE "${_aurora_xxhash_src}/xxh_x86dispatch.c")
    set_source_files_properties("${_aurora_xxhash_src}/xxh_x86dispatch.c" PROPERTIES
      COMPILE_DEFINITIONS "XXH_DISPATCH_AVX512=0")
    target_compile_definitions(aurora_gx PUBLIC AURORA_XXH_DISPATCH=1)
  endif ()
endif ()

if (AURORA_ENABLE_RMLUI)
    target_sources(aurora_gx PRIVATE
        lib/rmlui/pipeline.cpp
        lib/rmlui/pipeline.hpp
    )
endif ()
