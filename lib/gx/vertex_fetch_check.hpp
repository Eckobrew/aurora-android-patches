#pragma once

// (patch 0074) How a GX shader reads the vertex data and the vertex arrays (the storage buffers vbuf / abuf), and a
// start-up check that the graphics driver reads them right.
//
// A phone (Adreno 730, Qualcomm driver 512.615 of 2025-05) drew the 2D and the particles but no 3D model at all: every
// draw whose positions come from the game's vertex arrays (abuf) came out empty, while draws with their data in the
// display list (vbuf) were fine. Nothing in the log. The check below draws a few points whose values are read the way
// the GX shaders read them, reads the picture back and says in the log what came out. When the shaders' way (helper
// functions that take a pointer to the buffer) reads wrong and another way reads right, every GX shader is written
// that other way from then on (only how the shader is worded changes, not what it computes).
//
// AURORA_GPU_SELF_CHECK=1 / 0: run the check / don't (default: on Android only).
// AURORA_VERTEX_FETCH=pointer|direct|direct_noguard: the way to use, without the check deciding (tests).
// AURORA_TEST_VERTEX_FETCH_FAIL=<way>[,<way>]: the check counts that way as reading wrong (tests of the fall-back).

#include <string>

namespace aurora::gx::vertex_fetch {
enum class Mode : int {
  Pointer = 0,       // as upstream: fn load_word(p: ptr<storage, array<u32>>, ...) called with &vbuf / &abuf
  Direct = 1,        // one copy of every helper per buffer, reading the buffer by name (arrayLength guard kept)
  DirectNoGuard = 2, // as Direct, without the arrayLength guard in load_word
};

Mode mode() noexcept;
const char* mode_name(Mode mode) noexcept;

// A GX shader's source rewritten for `mode` (Pointer: unchanged). On a source it can't rewrite it returns the source
// unchanged and says so once in the log.
std::string apply(const std::string& source, Mode mode);

// At start-up (gx::initialize, before any GX pipeline is made): decide the mode (environment, then the check).
void initialize() noexcept;
} // namespace aurora::gx::vertex_fetch
