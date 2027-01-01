#include "gx.hpp"
#include "__gx.h"

#include "../../gx/fifo.hpp"

#include <cstring>

static __GXData_struct sSavedGXData;

// Where the game's main memory is (dolphin/os); a weak reference, see lib/gx/regs.cpp.
#if defined(_MSC_VER)
extern void* MEM1Start;
#else
extern void* MEM1Start __attribute__((weak));
#endif

extern "C" {
void GXBeginDisplayList(void* list, u32 size) {
  CHECK(!aurora::gx::fifo::in_display_list(), "Display list began twice!");

  // Flush any pending dirty state before recording
  if (__gx->dirtyState != 0) {
    __GXSetDirtyState();
  }

  // Save current shadow register state if requested
  if (__gx->dlSaveContext != 0) {
    std::memcpy(&sSavedGXData, __gx, sizeof(sSavedGXData));
  }

  __gx->inDispList = 1;

  // Redirect FIFO writes to the user-provided buffer
  aurora::gx::fifo::begin_display_list(static_cast<u8*>(list), size);
}

u32 GXEndDisplayList() {
  // Flush any pending dirty state into the display list
  if (__gx->dirtyState != 0) {
    __GXSetDirtyState();
  }

  // End FIFO redirection and get the byte count (ROUNDUP32)
  u32 bytesWritten = aurora::gx::fifo::end_display_list();

  // Restore saved shadow register state
  if (__gx->dlSaveContext != 0) {
    std::memcpy(__gx, &sSavedGXData, sizeof(*__gx));
  }

  __gx->inDispList = 0;

  return bytesWritten;
}

void GXCallDisplayList(const void* data, u32 nbytes) {
  // Flush any pending dirty state before calling
  if (__gx->dirtyState != 0) {
    __GXSetDirtyState();
  }

  // Flush pending primitives
  if (*reinterpret_cast<u32*>(&__gx->vNum) != 0) {
    __GXSendFlushPrim();
  }

  // Write display list contents to the FIFO
  aurora::gx::fifo::write_data(data, nbytes);
  aurora::gx::fifo::publish();
}

// The hardware's "call display list" command (0x40, address, size) for a list in the game's main memory:
// the decoder runs the list when it reaches the command (lib/gx/command_processor.cpp), as the chip reads
// it from memory then. Lists elsewhere are copied in, as GXCallDisplayList does.
void GXCallDisplayListAt(const void* data, u32 nbytes) {
  const uintptr_t offset = reinterpret_cast<uintptr_t>(data) - reinterpret_cast<uintptr_t>(MEM1Start);
  if (&MEM1Start == nullptr || MEM1Start == nullptr || offset >= 0x1800000 || nbytes > 0x1800000 - offset) {
    GXCallDisplayList(data, nbytes);
    return;
  }
  if (__gx->dirtyState != 0) {
    __GXSetDirtyState();
  }
  if (*reinterpret_cast<u32*>(&__gx->vNum) != 0) {
    __GXSendFlushPrim();
  }
  aurora::gx::fifo::write_u8(GX_CMD_CALL_DL);
  aurora::gx::fifo::write_u32(0x80000000u | static_cast<u32>(offset));
  aurora::gx::fifo::write_u32(nbytes);
  aurora::gx::fifo::publish();
}

}
