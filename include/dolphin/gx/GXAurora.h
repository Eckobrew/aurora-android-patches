#ifndef DOLPHIN_GXAURORA_H
#define DOLPHIN_GXAURORA_H

#include <dolphin/types.h>
#include <dolphin/gx/GXEnum.h>
#include <dolphin/gx/GXStruct.h>

#if __cplusplus
extern "C" {
#endif

//
// Subcommands for GX_AURORA.
//

/**
 * Sets the actual render viewport in native framebuffer coordinates.
 * Must be followed by six f32 values: left, top, width, height, nearz, farz.
 */
#define GX_AURORA_LOAD_VIEWPORT_RENDER 0x0001

/**
 * Sets the actual render scissor in native framebuffer coordinates.
 * Must be followed by four u32 values: left, top, width, height.
 */
#define GX_AURORA_LOAD_SCISSOR_RENDER 0x0002

/**
 * Loads a full 4x4 projection matrix, bypassing GXSetProjection's 6-parameter
 * hardware encoding. Must be followed by sixteen f32 values in row-major order.
 */
#define GX_AURORA_LOAD_PROJECTION_FULL 0x0003

/**
 * Aurora equivalent of CP_REG_ARRAYBASE_ID: sets the base address and size of a vertex array.
 * This command must be followed by a 64-bit memory address, 32-bit size, and 1-byte little-endian flag.
 * The index of the vertex array is given by the lowest 4 bits of the command ID,
 * e.g. writing GX_AURORA_LOAD_ARRAYBASE + 5 will set the vertex array for the sixth vertex attribute.
 * To set strides, use the normal CP_REG_ARRAYSTRIDE_ID register.
 */
#define GX_AURORA_LOAD_ARRAYBASE 0x0010

/**
 * Pushes a debug group to the backend graphics API. These may show in debugging tools such as RenderDoc.
 * Must be followed by a u16 string length and that many UTF-8 characters (no null terminator required).
 * It is considered an error to have unpopped debug groups at the end of the frame. They will be automatically cleared.
 */
#define GX_AURORA_DEBUG_GROUP_PUSH 0x0020

/**
 * Pops a previously pushed debug group.
 * Followed by nothing.
 */
#define GX_AURORA_DEBUG_GROUP_POP 0x0021

/**
 * Sends a debug marker to the backend graphics API.
 * Must be followed by a u16 string length and that many UTF-8 characters (no null terminator required).
 */
#define GX_AURORA_DEBUG_MARKER_INSERT 0x0022

#define GX_AURORA_LOAD_TEXOBJ 0x0030

#define GX_AURORA_LOAD_TLUT 0x0031

#define GX_AURORA_DESTROY_TEXOBJ 0x0032

#define GX_AURORA_DESTROY_TLUT 0x0033

#define GX_AURORA_DESTROY_COPY_TEX 0x0034

#define GX_AURORA_LOAD_COPY_SRC 0x0035

#define GX_AURORA_LOAD_COPY_DST 0x0036

#define GX_AURORA_LOAD_COPY_DEST 0x0037

/**
 * Sets the image data pointer of a texture map, replacing TX_SETIMAGE3 (used by GDSetTexImgPtr).
 * The texture's size, format and other settings are unchanged.
 *
 * Command format:
 *   u8  texture map ID
 *   u64 image data pointer
 */
#define GX_AURORA_SET_TEX_IMG_PTR 0x0038

#define GX_AURORA_BEGIN_OFFSCREEN 0x0039

#define GX_AURORA_END_OFFSCREEN 0x003A

#define GX_AURORA_LOAD_DISP_COPY_SRC 0x003B

/**
 * Draw primitives with the vertex count derived from a byte length, as written by
 * GXBegin(prim, fmt, GX_AUTO). Must be followed by a u8 draw opcode (vtxfmt|prim),
 * a u32 vertex data byte length, then that many bytes of vertex data. The byte length
 * must be a whole multiple of the current vertex size or zero (no draw).
 */
#define GX_AURORA_DRAW_SIZED 0x0040

/**
 * Draw pre-merged triangles with a prebuilt index buffer, as written by the display
 * list optimizer (aurora::gx::dl::optimize). Must be followed by a u8 draw opcode
 * (vtxfmt | GX_TRIANGLES), a u16 vertex count, a u32 index count, that many u16
 * indices, then vertex count * vertex size bytes of packed vertex data. Index data
 * is always host-endian regardless of stream endianness.
 */
#define GX_AURORA_DRAW_INDEXED 0x0041

/** Sets whether subsequent draws wait for pipeline compilation. Followed by a u8 boolean. */
#define GX_AURORA_SET_DRAWS_BLOCKING 0x0042

/**
 * Asynchronous readback of EFB points.
 *
 * Command format:
 *   u64 stream
 *   u64 sequence
 *   u32 count
 *   u8  alphaReadMode            GXAlphaReadMode
 *   count times:
 *     u64 key
 *     u8  kind                   AuroraReadbackPeekKind
 *     u16 x
 *     u16 y
 */
#define GX_AURORA_READBACK_CAPTURE_PEEKS 0x0050

/**
 * Asynchronous readback of texture copies.
 *
 * Command format:
 *   u64 stream
 *   u64 sequence
 *   u32 count
 *   count times:
 *     u64 key
 *     u64 src                    GXCopyTex dest address
 */
#define GX_AURORA_READBACK_CAPTURE_COPIES 0x0051

/**
 * Clears the current EFB, or a rectangle of it.
 *
 * Command format:
 *   u8  flags (0x01 = color, 0x02 = alpha, 0x04 = depth, 0x08 = whole target)
 *   u32 left, top, width, height (EFB coordinates; ignored for the whole target)
 *   u8  r, g, b, a
 *   u32 z (24-bit, as in GXSetCopyClear)
 */
#define GX_AURORA_CLEAR 0x0052

/**
 * Asynchronous full-resolution colour readback of the current EFB/offscreen pass, at this point of the command
 * stream (AuroraReadbackCaptureColorInStream).
 *
 * Command format:
 *   u64 stream
 *   u64 sequence
 *   u32 count (always 1)
 *   u64 key
 */
#define GX_AURORA_READBACK_CAPTURE_COLOR 0x0053

#define GX2_SET_POLYGON_OFFSET 0x1000

/*
 * Debug marker stuff
 */

/**
 * Pushes a debug group to the backend graphics API. These may show in debugging tools such as RenderDoc.
 * It is considered an error to have unpopped debug groups at the end of the frame. They will be automatically cleared.
 */
void GXPushDebugGroup(const char* label);

/**
 * Pop a debug group previously pushed via GXPushDebugGroup().
 */
void GXPopDebugGroup();

/**
 * Sends a debug marker to the backend graphics API. These may show in debugging tools such as RenderDoc.
 */
void GXInsertDebugMarker(const char* label);

typedef enum _AuroraViewportPolicy {
  AURORA_VIEWPORT_FIT = 0,     // Preserve logical aspect in the content framebuffer
  AURORA_VIEWPORT_STRETCH = 1, // Match content framebuffer aspect to the native surface
  AURORA_VIEWPORT_NATIVE = 2,  // Use active framebuffer pixels directly
} AuroraViewportPolicy;

/**
 * Configures content framebuffer sizing and how GXSetViewport/GXSetScissor parameters are applied to rendering.
 * When AURORA_VIEWPORT_NATIVE is used, GXSetTexCopySrc/GXSetTexCopyDst will use native framebuffer resolution.
 */
void AuroraSetViewportPolicy(AuroraViewportPolicy policy);

/**
 * Widescreen: 0 = off (the content framebuffer keeps the logical picture's aspect, the default); > 0 = the
 * content framebuffer has this aspect (16.f / 9.f); < 0 = the window's aspect, but never narrower than the
 * logical picture. While it is wider, viewports spanning the whole logical width are stretched over it with
 * their projection's x row scaled to keep proportions (3D sees more at the sides, 2D stays centred in a
 * 4:3 area); narrower viewports, scissors and EFB copies keep their place inside that 4:3 area.
 */
void AuroraSetWidescreen(float aspect);

/**
 * Retrieves the current content framebuffer size.
 */
void AuroraGetRenderSize(u32* width, u32* height);

/**
 * Flush pending GX state and wait for FIFO processing without signaling a draw-done callback.
 */
void AuroraGXSync(void);

/**
 * When true, GX draws block and wait for their pipeline compilation to complete, if not already done.
 * When false, GX draws are skipped if their pipeline is not yet compiled.
 * Defaults to false ("async pipelines"). Applies to all future draws.
 */
void AuroraSetDrawsBlocking(bool blocking);

/**
 * Frame replay (photo modes). The tap sees every command the command processor has handled, in stream order, on
 * the thread that processes them. A chunk ends right after each display copy (GXCopyDisp, or the raw BP copy with
 * the display bit), and `displayCopy` says so, so a frame's commands can be kept and written into the command
 * stream again later. NULL: no tap.
 */
typedef void (*AuroraCommandTap)(const void* data, u32 size, GXBool displayCopy);
void AuroraSetCommandTap(AuroraCommandTap tap);

/**
 * Display lists called from main memory (GX_CMD_CALL_DL) are not part of the command stream the tap sees: the
 * decoder reads them from the game's memory when it reaches the call. A picture kept and drawn again later would
 * read whatever the game keeps there NOW (a list it built in a buffer it has freed or reused since: text, pointer
 * tables, another effect's list). So each called list's bytes are handed to a second tap, in call order, and a replay
 * takes them from a copy instead of from memory.
 * AuroraSetCalledListTap: `tap` sees every list run from memory (address, bytes; not while a replay is set). NULL: none.
 * AuroraSetCalledListReplay: while `lists` is not NULL, a CALL_DL takes its bytes from this array (the next entry at
 * or after the one used last, with the same address and length; wrapping round once; else from memory as before).
 * The array must stay valid until it is set to NULL again; call both only with the command stream drained.
 */
typedef void (*AuroraCalledListTap)(u32 address, const void* data, u32 length);
typedef struct {
  u32 address;
  u32 length;
  const void* data;
} AuroraCalledList;
void AuroraSetCalledListTap(AuroraCalledListTap tap);
void AuroraSetCalledListReplay(const AuroraCalledList* lists, u32 count);

/**
 * Draws perspective scenes as seen from another camera (photo modes). While `active`, every draw with a
 * perspective projection and a viewport of at least `minViewportWidth` (logical pixels) - with `sceneOnly`, only
 * those whose projection is `sceneProj` - gets `view` (a 3x4 row-major matrix: from the original camera's view
 * space to the new one's) applied after its position matrix, its rotation applied to the normals and to the
 * lights, and its projection's x and y scaled by `zoom`. With `hide2D`, the other draws over such a viewport
 * (orthographic, or another perspective projection than the scene's) that sample a texture other than an EFB copy
 * (menus, text, on-screen displays) are skipped. Copied; NULL: off. Setting it also starts a new list of the
 * perspective projections drawn (AuroraGetViewOverrideProjections).
 */
typedef struct {
  GXBool active;
  GXBool hide2D;
  GXBool sceneOnly;
  GXBool sceneFirst; /* with sceneOnly: the scene's projection is the first perspective one over a large viewport that the
                        picture draws (sceneProj is not used): a camera that moves, a live free camera */
  f32 targetFovY;    /* degrees; > 0: zoom so that the scene's vertical field of view is this (zoom is not used) */
  f32 view[3][4];
  f32 zoom;
  f32 minViewportWidth;
  f32 sceneProj[4][4];
} AuroraViewOverride;
void AuroraSetViewOverride(const AuroraViewOverride* override);
/** The vertical field of view (degrees) of the last projection the override applied to; 0 if none. */
f32 AuroraGetViewOverrideFovY(void);
/** A perspective projection drawn (over a large viewport) since the override was set: how many draws used it and
 * the number of the first of them (all draws counted). */
typedef struct {
  f32 proj[4][4];
  u32 draws;
  u32 firstDraw;
} AuroraViewProjection;
/** Copies up to `max` of them, in order of first use; returns how many there are. */
u32 AuroraGetViewOverrideProjections(AuroraViewProjection* out, u32 max);

/**
 * A copy of the command processor's state (matrices, vertex formats, TEV...), and putting one back (which frees
 * it). For drawing other commands in between (a replayed frame) and then carrying on where the stream was.
 * Both wait until the commands written so far have been processed. EFB copies made in between are kept.
 */
void* AuroraSaveGXState(void);
void AuroraRestoreGXState(void* saved);

/**
 * In-between pictures (frame interpolation by replaying a kept picture's commands, see AuroraSetCommandTap).
 * RECORD: for every set of transforms sent to the GPU, the decoder notes what the draws using it are (primitive,
 * vertex layout, indices and vertex arrays of a model; corners and texture coordinates of a sprite) and its
 * projection and position/normal matrices; a list per picture (ending at the display copy), the last two whole
 * pictures kept ("previous" and "current"). When a picture is whole each of its perspective sets is paired with
 * the same one in the picture before (same identity, same occurrence; only while both pictures have equally many
 * of that identity, or all of them share one set of transforms) and it is decided whether it is blended: it
 * moved, didn't jump, and - a sprite, glyph or particle - was in steady motion (moved about as far the same way
 * in the picture before).
 * REPLAY: nothing is noted, the kept lists stay. Each set of the current picture's commands that was decided to
 * be blended gets its projection and position/normal matrices blended: previous * (1 - blend) + its own * blend.
 * blend >= 1: nothing is blended (the picture exactly as its commands say). Everything else (orthographic draws,
 * new objects, jumps) is drawn as its commands say.
 * Call only when the command stream has been processed (AuroraSaveGXState does that). Nothing changes while OFF.
 */
typedef enum {
  AURORA_INTERP_OFF = 0,
  AURORA_INTERP_RECORD = 1,
  AURORA_INTERP_REPLAY = 2,
} AuroraInterpMode;
void AuroraInterpSetMode(AuroraInterpMode mode, f32 blend);
/** The last two whole pictures compared (RECORD): how many transform sets the current one has, how many of them
 * are perspective, found in the previous picture, changed at all, and changed too much to blend (a cut, a
 * teleport). `usable`: an in-between picture makes sense (something is blended and it is no cut: fewer than
 * half of the models found again jumped). `pictures`: whole pictures recorded so far; `pending`: draws decoded
 * since the last display copy (0: the EFB holds nothing of the next picture yet). `fresh`: perspective sets not in
 * the picture before; `unknown`: ones that can't be told apart at all; `unsteady`: sprites that moved but not in
 * steady motion (drawn as they are), `sprites`: ones that are (blended); `slipped`: replayed sets, since the start, that were not found as recorded
 * (drawn as they are; should stay 0). Waits until the commands written so far are processed. */
typedef struct {
  u32 pictures;
  u32 draws;
  u32 perspective;
  u32 matched;
  u32 moved;
  u32 jumped;
  u32 pending;
  u32 fresh;
  u32 unknown;
  u32 unsteady;
  u32 sprites;
  u32 slipped;
  GXBool usable;
} AuroraInterpInfo;
void AuroraInterpGetInfo(AuroraInterpInfo* out);
/** Perspective draws blended / drawn as they are in the replay that the last AuroraInterpSetMode call ended. */
void AuroraInterpGetReplayCounts(u32* blended, u32* plain);
/** How full the frame being drawn is: the fullest of its vertex, uniform, index and storage buffers (0..1; a
 * full one stops the program). Before drawing a kept picture again in the same frame. Waits for the commands
 * written so far. */
f32 AuroraGetFrameBufferUse(void);
/** In-between pictures: the picture the last display copy made is handed to the window now as its own present
 * (it must have been drawn: waits for the commands written so far); the frame's last picture is still presented
 * when the frame ends. False when there is nothing to present. */
GXBool AuroraPresentPicture(void);

/**
 * Sets the actual render viewport in native framebuffer coordinates.
 * Overrides the automatically scaled values set by the logical GXSetViewport.
 */
void GXSetViewportRender(f32 left, f32 top, f32 wd, f32 ht, f32 nearz, f32 farz);

/**
 * Sets the actual render scissor in native framebuffer coordinates.
 * Overrides the automatically scaled values set by the logical GXSetScissor.
 */
void GXSetScissorRender(u32 left, u32 top, u32 wd, u32 ht);

void GX2SetPolygonOffset(f32 mFrontOffset, f32 mFrontScale, f32 mBackOffset, f32 mBackScale, f32 mClamp);

/**
 * Load an arbitrary 4x4 projection matrix, avoiding the 6-parameter hardware encoding.
 */
void GXSetProjectionFull(const void* mtx);

/**
 * Create an offscreen framebuffer and switch rendering to it.
 * All subsequent GX rendering will target this framebuffer until GXRestoreFrameBuffer() is called.
 * Use GXCopyTex to resolve the offscreen content into a texture.
 */
void GXCreateFrameBuffer(u32 width, u32 height);

/**
 * Restore rendering to the main EFB framebuffer.
 * Must be called after GXCreateFrameBuffer() to resume normal rendering.
 */
void GXRestoreFrameBuffer(void);

/**
 * Clears the current EFB or offscreen framebuffer like GXCopyTex/GXCopyDisp with clear = true.
 * The color and z values match GXSetCopyClear.
 */
void GXClear(GXBool color, GXBool alpha, GXBool depth, GXColor clearColor, u32 clearZ);
/** Same as GXClear, limited to a rectangle in EFB coordinates. */
void GXClearSubrect(GXBool color, GXBool alpha, GXBool depth, GXColor clearColor, u32 clearZ, u32 left, u32 top,
                    u32 width, u32 height);

/*
 * Asynchronous readback APIs
 *
 * On original hardware, GXPeekZ and GXPeekARGB read the EFB contents directly, and GXCopyTex writes directly to
 * CPU-visible memory. On modern hardware, GPU work is broadly asynchronous and attempting to read data back right away
 * would stall our main thread until the GPU finishes all of its current work and writes the results, leaving the GPU
 * idle while we finish our current frame.
 *
 * Instead of trying to replicate the original behavior, Aurora's readback APIs request data and then allow it to be
 * read a few frames later, whenever the GPU has finished the work. For most cases, the delay is imperceptible: a
 * GXPeekZ that determines whether a lens flare is visible will simply have the visibility change delayed by a frame or
 * two.
 *
 * For simplicity's sake, the API is designed for multiple "peeks" or copies to be requested at once, where some games
 * may call GXPeekZ or GXCopyTex back-to-back for different points or formats/regions. Aurora will dispatch and deliver
 * the results in one go.
 *
 * To use it:
 * 1. Create a stream for each logical consumer, such as a lens flare probe.
 * 2. Where the game reads the data, first collect the results of an earlier capture with Get, then
 *    request a new one with Capture. A capture uses the EFB's contents at that point in the frame.
 * 3. Expect no results at first. Keep the previous value or use a default.
 *
 * Each item has a key that you choose and keep stable across frames, such as an actor ID. Results are
 * looked up by key. A stream only holds the results (and therefore keys) of its most recent completed capture.
 *
 *   // Once:
 *   AuroraReadbackStream stream = AuroraReadbackCreateStream();
 *
 *   // Each frame, where the game used to call GXPeekZ:
 *   u32 depth[2];
 *   AuroraReadbackDest results[] = {
 *       {0, &depth[0], sizeof(u32)},
 *       {1, &depth[1], sizeof(u32)},
 *   };
 *   if (AuroraReadbackGet(stream, results, 2)) {
 *     for (int i = 0; i < 2; ++i) {
 *       if (results[i].found) {
 *         visible[i] = depth[i] == 0xFFFFFF;
 *       }
 *     }
 *   }
 *   const AuroraReadbackPeekRequest points[] = {
 *       {0, AURORA_READBACK_PEEK_Z, x[0], y[0]},
 *       {1, AURORA_READBACK_PEEK_Z, x[1], y[1]},
 *   };
 *   AuroraReadbackCapturePeeks(stream, points, 2);
 */

/** Identifies a readback stream. 0 is never a valid stream. */
typedef u64 AuroraReadbackStream;

typedef enum _AuroraReadbackPeekKind {
  AURORA_READBACK_PEEK_Z,    // Depth (GXPeekZ)
  AURORA_READBACK_PEEK_ARGB, // Color (GXPeekARGB w/ alpha from GXPokeAlphaRead)
} AuroraReadbackPeekKind;

typedef struct {
  u64 key;
  AuroraReadbackPeekKind kind;
  u16 x;
  u16 y;
} AuroraReadbackPeekRequest;

typedef struct {
  u64 key;
  const void* src; // dest passed to GXCopyTex (unique identifier; not a real pointer)
} AuroraReadbackCopySrc;

typedef struct {
  u64 key;
  void* dest;   // Written when key found in the latest completed capture
  u32 size;     // Exact size of the result: sizeof(u32) for a peek, or the copy's size (see GXGetTexBufferSize)
  GXBool found; // Set to GX_TRUE when found & written
} AuroraReadbackDest;

/** Creates a stream for one consumer of readback results. */
AuroraReadbackStream AuroraReadbackCreateStream();
void AuroraReadbackDestroyStream(AuroraReadbackStream stream);

/**
 * Requests EFB values at this point in the frame's rendering.
 * Values are read back asynchronously and can be retrieved later with AuroraReadbackGet.
 *
 * Returns GX_TRUE if the capture was accepted. If GX_FALSE, either readback is unavailable (on this GPU, or with MSAA
 * enabled), or the request was invalid (and logged).
 */
GXBool AuroraReadbackCapturePeeks(AuroraReadbackStream stream, const AuroraReadbackPeekRequest* requests, u32 count);

/**
 * Requests the data of earlier GXCopyTex calls, as the hardware would have written it to main memory.
 * Texture data is read back asynchronously and can be retrieved later with AuroraReadbackGet.
 *
 * Returns GX_TRUE if the capture was accepted. If GX_FALSE, either readback is unavailable (on this GPU, or with MSAA
 * enabled), or the request was invalid (and logged).
 */
GXBool AuroraReadbackCaptureCopies(AuroraReadbackStream stream, const AuroraReadbackCopySrc* srcs, u32 count);

/**
 * Captures the current EFB/offscreen pass contents at full resolution RGBA8.
 * Texture data is read back asynchronously and can be retrieved later with AuroraReadbackGet.
 *
 * Returns GX_TRUE if the capture was accepted. If GX_FALSE, the request was invalid (and logged).
 */
GXBool AuroraReadbackCaptureColor(AuroraReadbackStream stream, u64 key, u32* width, u32* height);

/**
 * Like AuroraReadbackCaptureColor, but written into the command stream: the colour is taken when the GPU side
 * reaches this point, not when the CPU calls it. For commands recorded into a FIFO that is drawn later (an
 * offscreen pass recorded between other work). An offscreen pass is captured whole; the EFB without its hidden
 * lines. The result (RGBA8, row by row) is read with AuroraReadbackGet; its size is width * height * 4 of the pass.
 */
GXBool AuroraReadbackCaptureColorInStream(AuroraReadbackStream stream, u64 key);

/**
 * Retrieves results from the stream's most recent completed capture. A peek result is a u32, as GXPeekZ or GXPeekARGB
 * returns it; a copy result is the texture data as GXCopyTex would have written it to main memory.
 *
 * Returns GX_TRUE if any were found. Each destination's `found` allows you to check individual results. A destination
 * whose size doesn't match its result is not found (and logged).
 */
GXBool AuroraReadbackGet(AuroraReadbackStream stream, AuroraReadbackDest* dests, u32 count);

/**
 * Pipeline (shader) counters since start-up, for measuring first-visit stalls and for a shader preparation step.
 * skippedDraws: draws left out because their pipeline was still compiling (non-blocking draws).
 * waits / waitMicros / maxWaitMicros: blocking draws that had to wait for their pipeline, and how long.
 * knownPipelines: pipeline configurations known (from the cache files and this run).
 * queued / created: pipelines waiting to be compiled / compiled so far.
 */
typedef struct {
  u64 skippedDraws;
  u64 waits;
  u64 waitMicros;
  u64 maxWaitMicros;
  u32 knownPipelines;
  u32 queued;
  u32 created;
} AuroraPipelineStats;
void AuroraGetPipelineStats(AuroraPipelineStats* out);

/**
 * Shader/pipeline cache entries made by this run that are not in the cache files yet: queued for the writer thread,
 * or waiting in memory because another program holds the database (they are stored when it is free). A program that
 * ends without Aurora's shutdown can wait for 0 first.
 */
u32 AuroraCacheWritesPending(void);

#if __cplusplus
}
#endif

#endif
